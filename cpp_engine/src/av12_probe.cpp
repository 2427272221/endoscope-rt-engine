#include "d3d11_preprocessor.hpp"
#include "ffmpeg_media_io.hpp"
#include "preprocessor.hpp"
#include "rtp_udp_streamer.hpp"
#include "srtp_cipher.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <format>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::uint8_t>;
constexpr int side = 416;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
void require(bool success, const char* message) {
    if (!success) throw std::runtime_error(message);
}
void put32(Bytes& dst, std::size_t offset, std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) dst[offset + i] = static_cast<std::uint8_t>(value >> (24 - i * 8));
}
void roundtrip(rt::SrtpCipher& source, rt::SrtpCipher& sink, const Bytes& plain) {
    auto packet = plain;
    require(source.protect_rtcp(packet) && packet.size() == plain.size() + 14,
            "SRTCP protection failed");
    require(sink.unprotect_rtcp(packet) && packet == plain, "SRTCP roundtrip mismatch");
}
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: av12_probe video local_rtcp_port");
        rt::FFmpegVideoReader reader;
        reader.open(argv[1], false);
        const int width = reader.width(), height = reader.height();
        rt::D3d11Preprocessor gpu("d3d11");
        require(gpu.active(), "No hardware D3D11 compute adapter; not a GPU measurement");
        std::vector<float> reference(3 * side * side), result(reference.size());
        Bytes scratch(reference.size());
        rt::RtpUdpConfig config;
        config.destination = "127.0.0.1:35000";
        config.rtcp_port = static_cast<std::uint16_t>(std::stoi(argv[2]));
        std::random_device random;
        for (int i = 0; i < 30; ++i) config.srtp_key += std::format("{:02x}", random() & 255u);
        rt::SrtpCipher source(config.srtp_key), receiver(config.srtp_key);
        rt::RtpUdpStreamer transport(config);
        rt::RtpH264Packetizer packetizer(config.packetizer);
        rt::H264StreamEncoder encoder;
        encoder.open(width, height, reader.fps());
        const auto ssrc = config.packetizer.ssrc;
        Bytes rr(32), nack(16);
        rr[0] = nack[0] = 0x81;
        rr[1] = 201; rr[3] = 7;
        nack[1] = 205; nack[3] = 3;
        for (auto* packet : {&rr, &nack}) {
            put32(*packet, 4, 0x11223344);
            put32(*packet, 8, ssrc);
        }
        const int initial = transport.stats().abr_target_bitrate_kbps;
        int frames = 0, rejected = 0, sr_count = 0, nack_count = 0;
        std::uint32_t packets = 0, octets = 0;
        double cpu_ms = 0, gpu_ms = 0, upload = 0, compute = 0, readback = 0, error = 0;
        rt::MediaFrame frame;
        while (reader.read(frame)) {
            require(frame.bgr.isContinuous() && frame.bgr.type() == CV_8UC3, "Expected packed BGR24");
            auto cpu_pass = [&] {
                const auto start = Clock::now();
                rt::fused_preprocess_avx2(frame.bgr.data, width, height, side, scratch.data(), reference.data());
                cpu_ms += elapsed(start);
            };
            auto gpu_pass = [&] {
                const auto start = Clock::now();
                gpu.process(frame.bgr.data, width, height, side, result.data());
                gpu_ms += elapsed(start);
                require(gpu.active(), "D3D11 device fell back during measurement");
                upload += gpu.timings().upload_ms;
                compute += gpu.timings().compute_ms;
                readback += gpu.timings().readback_ms;
            };
            if (frames % 2) { gpu_pass(); cpu_pass(); }
            else { cpu_pass(); gpu_pass(); }
            for (std::size_t i = 0; i < result.size(); ++i) {
                const double difference = std::abs(double(reference[i]) - result[i]);
                require(std::isfinite(difference), "Nonfinite preprocessing result");
                error = std::max(error, difference);
            }
            const auto unit = encoder.encode(frame.bgr, frame.pts_us);
            const auto timestamp = static_cast<std::uint32_t>(frame.pts_us * 9 / 100);
            const auto datagrams = packetizer.packetize(unit.annexb, timestamp);
            require(!datagrams.empty(), "Empty media access unit");
            for (const auto& packet : datagrams) {
                ++packets;
                octets += static_cast<std::uint32_t>(packet.size() - 12);
            }
            const auto sr = rt::build_rtcp_sender_report(
                {ssrc, rt::rtcp_ntp_timestamp(frame.pts_us), timestamp, packets, octets}, "av12");
            roundtrip(source, receiver, sr);
            ++sr_count;
            nack[12] = datagrams.front()[2]; nack[13] = datagrams.front()[3];
            roundtrip(receiver, source, nack);
            ++nack_count;
            put32(rr, 16, packets - 1);
            rr[12] = 255;
            require(!transport.ingest_rtcp(rr), "Clear feedback reached ABR");
            ++rejected;
            rr[12] = 0;
            auto wire = rr;
            require(receiver.protect_rtcp(wire), "RR protection failed");
            wire.back() ^= 1;
            require(!transport.ingest_rtcp(wire), "Invalid tag reached ABR");
            ++rejected;
            wire.back() ^= 1;
            require(transport.ingest_rtcp(wire), "Authenticated RR not accepted");
            require(!transport.ingest_rtcp(wire), "Replay reached ABR");
            ++rejected;
            require(transport.stats().abr_target_bitrate_kbps == initial, "Invalid feedback changed ABR");
            ++frames;
        }
        require(frames > 0, "No input frames");
        const auto before = transport.stats();
        rr[12] = 64;
        for (int i = 0; i < 2; ++i) {
            auto wire = rr;
            require(receiver.protect_rtcp(wire) && transport.ingest_rtcp(wire), "Loss control RR rejected");
        }
        const auto after = transport.stats();
        require(after.abr_target_bitrate_kbps < initial, "Authenticated sustained loss did not change ABR");
        std::cout << std::format(
            R"({{"frames":{},"width":{},"height":{},"side":{},"cpu_ms":{},"gpu_ms":{},"upload_ms":{},"compute_ms":{},"readback_ms":{},"max_abs_error":{},)"
            R"("sr":{},"rr":{},"nack":{},"rejected":{},"srtcp_auth_failures":{},"abr_initial":{},"abr_after_invalid":{},"abr_after_valid_loss":{},"adapter":)",
            frames, width, height, side, cpu_ms / frames, gpu_ms / frames, upload / frames,
            compute / frames, readback / frames, error, sr_count, after.rtcp_rr_received, nack_count,
            rejected, after.srtcp_auth_failures, initial, before.abr_target_bitrate_kbps, after.abr_target_bitrate_kbps)
            << std::quoted(gpu.adapter_name()) << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
