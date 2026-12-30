#include "cmaf_hls_muxer.hpp"
#include "ffmpeg_media_io.hpp"
#include "rtp_h264_packetizer.hpp"
#include "srtp_cipher.hpp"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <format>
#include <iostream>
#include <map>
#include <numeric>
#include <regex>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
using Bytes = std::vector<std::uint8_t>;
void save(const std::filesystem::path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    if (!out) throw std::runtime_error("Cannot write experiment media");
}
struct Sample {
    double plain_us = 0, protect_us = 0, unprotect_us = 0;
    std::uint64_t packets = 0, bytes = 0, protected_bytes = 0;
};
}
int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("Usage: av11_probe video output_directory");
        const std::filesystem::path directory(argv[2]);
        for (const auto* variant : {"high", "low"}) std::filesystem::create_directories(directory / variant);
        rt::FFmpegVideoReader reader;
        reader.open(argv[1], false);
        const int width = reader.width(), height = reader.height();
        const double fps = reader.fps();
        const int lw = 2 * std::max(1, width / 4), lh = 2 * std::max(1, height / 4);
        rt::H264StreamEncoder high, low;
        high.open(width, height, fps);
        low.open(lw, lh, fps);
        low.set_bitrate_kbps(300);
        // Public RFC3711 Appendix B test material, not a deployment credential.
        constexpr auto key = "e1f97a0d3e018be0d64fa32c06de41390ec675ad498afeebb6960b3aabe6";
        rt::SrtpCipher sender(key), receiver(key);
        rt::RtpH264Packetizer packetizer;
        rt::CmafHlsMuxer muxer;
        rt::MediaFrame frame;
        cv::Mat resized;
        Sample samples;
        std::map<std::uint64_t, std::string> durations;
        std::uint64_t frames = 0, high_bytes = 0, low_bytes = 0;
        std::int64_t first_pts = -1, last_pts = -1;
        auto collect = [&] {
            const auto playlist_bytes = muxer.resource("high/stream.m3u8");
            const std::string playlist(playlist_bytes.begin(), playlist_bytes.end());
            const std::regex entry(R"(#EXTINF:([0-9.]+),\r?\nseg_([0-9]+)\.m4s)");
            for (auto it = std::sregex_iterator(playlist.begin(), playlist.end(), entry); it != std::sregex_iterator(); ++it) {
                const auto seq = std::stoull((*it)[2]);
                if (durations.contains(seq)) continue;
                durations.emplace(seq, (*it)[1]);
                for (const auto* variant : {"high", "low"}) {
                    const auto name = std::format("{}/seg_{}.m4s", variant, seq);
                    const auto bytes = muxer.resource(name);
                    if (bytes.empty()) throw std::runtime_error("Paired HLS segment unavailable");
                    save(directory / name, bytes);
                }
            }
        };
        while (reader.read(frame)) {
            auto h = high.encode(frame.bgr, frame.pts_us);
            if (h.keyframe) low.request_keyframe();
            cv::resize(frame.bgr, resized, cv::Size(lw, lh), 0, 0, cv::INTER_AREA);
            auto l = low.encode(resized, frame.pts_us);
            if (!frames) {
                first_pts = frame.pts_us;
                muxer.open_variants(width, height, fps, h, l, false);
            }
            last_pts = frame.pts_us;
            high_bytes += h.annexb.size();
            low_bytes += l.annexb.size();
            muxer.append_video(h, l);
            collect();
            const auto packets = packetizer.packetize(h.annexb, static_cast<std::uint32_t>(h.pts_us * 9 / 100));
            for (const auto& packet : packets) {
                auto plain = packet;
                const auto p0 = Clock::now();
                const auto timestamp = (std::uint32_t(plain[4]) << 24) | (std::uint32_t(plain[5]) << 16) |
                                       (std::uint32_t(plain[6]) << 8) | plain[7];
                if (timestamp != static_cast<std::uint32_t>(h.pts_us * 9 / 100)) throw std::runtime_error("Plain RTP timestamp mismatch");
                const auto p1 = Clock::now();
                auto wire = packet;
                wire.reserve(packet.size() + 10);
                const auto t0 = Clock::now();
                if (!sender.protect_rtp(wire)) throw std::runtime_error("SRTP protection rejected valid RTP");
                const auto t1 = Clock::now();
                samples.protected_bytes += wire.size();
                const auto t2 = Clock::now();
                if (!receiver.unprotect_rtp(wire)) throw std::runtime_error("SRTP receiver rejected packet");
                const auto t3 = Clock::now();
                if (wire != packet) throw std::runtime_error("SRTP roundtrip changed actual source payload");
                samples.plain_us += std::chrono::duration<double, std::micro>(p1-p0).count();
                samples.protect_us += std::chrono::duration<double, std::micro>(t1-t0).count();
                samples.unprotect_us += std::chrono::duration<double, std::micro>(t3-t2).count();
                ++samples.packets;
                samples.bytes += packet.size();
            }
            ++frames;
        }
        muxer.finish();
        collect();
        for (const auto* variant : {"high", "low"}) {
            const auto initialization = muxer.resource(std::string(variant) + "/init.mp4");
            if (initialization.empty()) throw std::runtime_error("Collected CMAF initialization missing");
            save(directory / variant / "init.mp4", initialization);
        }
        if (!frames || !samples.packets) throw std::runtime_error("Empty source experiment");
        double duration = (last_pts - first_pts) / 1e6 + 1.0 / fps;
        for (const auto* variant : {"high", "low"}) {
            std::ofstream manifest(directory / variant / "stream.m3u8", std::ios::binary);
            manifest << "#EXTM3U\n#EXT-X-VERSION:7\n#EXT-X-TARGETDURATION:2\n#EXT-X-MEDIA-SEQUENCE:"
                     << durations.begin()->first << "\n#EXT-X-MAP:URI=\"init.mp4\"\n";
            for (const auto& [seq, seconds] : durations) manifest << "#EXTINF:" << seconds << ",\nseg_" << seq << ".m4s\n";
            manifest << "#EXT-X-ENDLIST\n";
            if (!manifest) throw std::runtime_error("Cannot write collected experiment playlist");
        }
        save(directory / "master.m3u8", muxer.resource("master.m3u8"));
        const auto json = std::format(
            R"({{"frames":{},"width":{},"height":{},"low_width":{},"low_height":{},"duration_seconds":{},"segments":{},"high_annexb_kbps":{},"low_annexb_kbps":{},"packets":{},"plain_bytes":{},"protected_bytes":{},"plain_header_check_mean_us":{},"protect_mean_us":{},"unprotect_mean_us":{},"protect_payload_mbps":{},"unprotect_payload_mbps":{},"roundtrip_exact":true}})",
            frames,width,height,lw,lh,duration,durations.size(),high_bytes*8.0/duration/1000,low_bytes*8.0/duration/1000,
            samples.packets,samples.bytes,samples.protected_bytes,samples.plain_us/samples.packets,
            samples.protect_us/samples.packets,samples.unprotect_us/samples.packets,
            samples.bytes*8.0/samples.protect_us,samples.bytes*8.0/samples.unprotect_us);
        std::ofstream result(directory / "metrics.json");
        result << json;
        if (!result) throw std::runtime_error("Cannot write experiment metrics");
        std::cout << "AV11 native observations recorded\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
