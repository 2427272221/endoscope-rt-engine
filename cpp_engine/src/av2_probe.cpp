#include "rt_c_api.h"
#include "ffmpeg_media_io.hpp"
#include "h264_sei_codec.hpp"
#include "rtp_h264_packetizer.hpp"
#include "jpeg_encoder.hpp"
#include "frame_packet.hpp"

extern "C" {
#include <libavformat/avformat.h>
#include <libavutil/mathematics.h>
}

#include <opencv2/core.hpp>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double milliseconds(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
struct Options { std::string video, model, recording, json; int limit = 0; };
Options options(int argc, char** argv) {
    Options out;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (++i == argc) throw std::invalid_argument("missing option value");
        const std::string value = argv[i];
        if (key == "--video") out.video = value;
        else if (key == "--model") out.model = value;
        else if (key == "--record-mp4") out.recording = value;
        else if (key == "--json") out.json = value;
        else if (key == "--limit") {
            std::size_t used = 0;
            out.limit = std::stoi(value, &used);
            if (used != value.size() || out.limit < 0) throw std::invalid_argument("invalid frame limit");
        } else throw std::invalid_argument("unknown option");
    }
    if (out.video.empty() || out.model.empty() || out.recording.empty() || out.json.empty())
        throw std::invalid_argument("av2_probe --video PATH --model PATH --record-mp4 PATH --json PATH [--limit N]");
    std::vector<std::filesystem::path> paths;
    for (const auto& path : {out.video, out.model, out.recording, out.json}) {
        const auto canonical = std::filesystem::weakly_canonical(path);
        if (std::find(paths.begin(), paths.end(), canonical) != paths.end())
            throw std::invalid_argument("probe paths must be distinct");
        paths.push_back(canonical);
    }
    if (std::filesystem::exists(out.recording) || std::filesystem::exists(out.json))
        throw std::invalid_argument("probe refuses to overwrite artifacts");
    return out;
}
std::vector<std::uint8_t> normalize_annexb(std::span<const std::uint8_t> data) {
    std::vector<std::uint8_t> out;
    for (const auto nal : rt::split_h264_annexb(data)) {
        out.insert(out.end(), {0, 0, 0, 1});
        out.insert(out.end(), nal.begin(), nal.end());
    }
    return out;
}
std::size_t ws_bytes(std::size_t payload) { return payload + (payload < 126 ? 2 : payload <= 65535 ? 4 : 10); }
void require(int result, void* engine, const char* operation) {
    if (result < 0) throw std::runtime_error(std::string(operation) + ": " + rt_engine_last_error(engine));
}
struct Sample {
    int index = 0;
    std::int64_t pts_us = 0;
    std::size_t rtfr_bytes = 0, rtav_bytes = 0, au_bytes = 0, rtp_bytes = 0, rtp_packets = 0;
    double mjpeg_pack_ms = 0;
    bool keyframe = false;
    std::string header, metadata;
};
struct Demuxed { std::int64_t pts_us = 0; std::vector<std::string> metadata; };
std::vector<Demuxed> demux(const std::string& path) {
    AVFormatContext* raw = nullptr;
    if (avformat_open_input(&raw, path.c_str(), nullptr, nullptr) < 0)
        throw std::runtime_error("cannot reopen recorded MP4");
    const auto close = [](AVFormatContext* p) { avformat_close_input(&p); };
    std::unique_ptr<AVFormatContext, decltype(close)> input(raw, close);
    if (avformat_find_stream_info(raw, nullptr) < 0) throw std::runtime_error("cannot read MP4 streams");
    const int stream = av_find_best_stream(raw, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream < 0 || raw->streams[stream]->codecpar->codec_id != AV_CODEC_ID_H264)
        throw std::runtime_error("recording is not H.264");
    const auto* parameters = raw->streams[stream]->codecpar;
    const bool avcc = parameters->extradata_size >= 5 && parameters->extradata[0] == 1;
    const unsigned length_size = avcc ? (parameters->extradata[4] & 3) + 1 : 4;
    const auto release = [](AVPacket* p) { av_packet_free(&p); };
    std::unique_ptr<AVPacket, decltype(release)> packet(av_packet_alloc(), release);
    if (!packet) throw std::bad_alloc();
    std::vector<Demuxed> out;
    int result;
    while ((result = av_read_frame(raw, packet.get())) >= 0) {
        if (packet->stream_index == stream) {
            if (packet->pts == AV_NOPTS_VALUE) throw std::runtime_error("recorded packet lost PTS");
            const std::span<const std::uint8_t> bytes(packet->data, packet->size);
            auto sei = avcc ? rt::H264SeiCodec::extract_sei_from_avcc(bytes, length_size)
                            : rt::H264SeiCodec::extract_sei_from_annexb(bytes);
            out.push_back({av_rescale_q(packet->pts, raw->streams[stream]->time_base,
                                       AVRational{1, 1000000}), std::move(sei)});
        }
        av_packet_unref(packet.get());
    }
    if (result != AVERROR_EOF) throw std::runtime_error("recorded MP4 demux failure");
    return out;
}
}

int main(int argc, char** argv) try {
    const auto args = options(argc, argv);
    cv::setNumThreads(1);
    rt::FFmpegVideoReader source;
    source.open(args.video, false);
    const int width = source.width(), height = source.height();
    const double fps = source.fps();
    source.close();
    std::unique_ptr<void, decltype(&rt_engine_destroy)> engine(
        rt_engine_create_p6(args.model.c_str(), width, height, 4, 0, "cpu", 0, 1, 2, ""), rt_engine_destroy);
    if (!engine) throw std::runtime_error("cannot create native engine");
    auto* e = engine.get();
    require(rt_engine_configure_media(e, "ffmpeg", args.recording.c_str()), e, "configure media");
    require(rt_engine_set_stream_codec(e, "h264"), e, "configure stream");
    // This paired AV-2 benchmark measures video transport, not AV-4 cue audio.
    require(rt_engine_configure_audio(e, "off", 0), e, "disable probe audio");
    require(rt_engine_start(e, args.video.c_str()), e, "start");
    rt::FastJpegEncoder jpeg_encoder;
    std::vector<std::uint8_t> jpeg;
    rt::FramePacket baseline;
    rt::RtpH264Packetizer packetizer;
    rt::RtpH264Reassembler reassembler;
    std::vector<Sample> samples;
    RtTelemetryP9 p9{};
    const auto wall_begin = Clock::now();
    while (!args.limit || samples.size() < static_cast<std::size_t>(args.limit)) {
        const int step = rt_engine_step(e);
        require(step, e, "step");
        RtPacketView packet{};
        const int available = rt_engine_poll_latest_packet(e, &packet);
        require(available, e, "packet");
        if (available != RT_RC_NEW_FRAME) {
            if (available == RT_RC_ENDED) break;
            throw std::runtime_error("step published no packet");
        }
        std::vector<RtTrackInfo> tracks(RT_MAX_TRACKS);
        std::vector<RtFlowVec> flows(RT_MAX_FLOW_VECTORS);
        int track_count = 0, flow_count = 0;
        RtFrameView view{};
        const int polled = rt_engine_poll_latest_view_p9(e, &p9, tracks.data(), RT_MAX_TRACKS,
            &track_count, flows.data(), RT_MAX_FLOW_VECTORS, &flow_count, &view);
        require(polled, e, "view");
        if (polled != RT_RC_NEW_FRAME || packet.header_bytes < 2 || packet.size_bytes <= 8 + packet.header_bytes ||
            !std::equal(packet.data, packet.data + 4, "RTAV"))
            throw std::runtime_error("H.264 stream did not produce RTAV");
        tracks.resize(track_count);
        flows.resize(flow_count);
        auto& telemetry = p9.p8.p7.p6.p5.p4.p2.qc.base;
        Sample sample;
        sample.index = telemetry.frame_index;
        sample.pts_us = p9.p8.pts_us;
        sample.rtav_bytes = packet.size_bytes;
        sample.header.assign(reinterpret_cast<const char*>(packet.data + 8), packet.header_bytes);
        const std::span<const std::uint8_t> au(packet.data + 8 + packet.header_bytes,
            packet.size_bytes - 8 - packet.header_bytes);
        sample.au_bytes = au.size();
        const auto sei = rt::H264SeiCodec::extract_sei_from_annexb(au);
        if (sei.size() != 1) throw std::runtime_error("expected one project SEI per access unit");
        sample.metadata = sei.front();
        sample.keyframe = p9.stream_keyframe != 0;
        auto rtp = packetizer.packetize(au, static_cast<std::uint32_t>(sample.pts_us * 9 / 100));
        std::vector<std::uint8_t> assembled;
        bool complete = false;
        for (const auto& part : rtp) {
            if (part.size() > 1200) throw std::runtime_error("RTP MTU exceeded");
            sample.rtp_bytes += part.size();
            complete = reassembler.push(part, assembled);
        }
        if (!complete || normalize_annexb(au) != assembled) throw std::runtime_error("RTP loopback mismatch");
        sample.rtp_packets = rtp.size();
        const cv::Mat frame(height, width, CV_8UC3, const_cast<std::uint8_t*>(view.data), view.stride_bytes);
        const auto jpeg_begin = Clock::now();
        if (!jpeg_encoder.encode(frame, jpeg, 75)) throw std::runtime_error("baseline JPEG failed");
        const auto jpeg_ms = milliseconds(jpeg_begin);
        p9.p8.p7.p6.p5.p4.p2.qc.jpeg_encode_ms = jpeg_ms;
        baseline.pack(p9.p8, tracks, flows, rt_engine_active_ep(e), true, 0, jpeg, jpeg_ms);
        sample.mjpeg_pack_ms = milliseconds(jpeg_begin);
        sample.rtfr_bytes = baseline.data.size();
        samples.push_back(std::move(sample));
    }
    require(rt_engine_stop(e), e, "stop");
    const auto wall_ms = milliseconds(wall_begin);
    RtFrameView final_view{};
    require(rt_engine_poll_latest_view_p9(e, &p9, nullptr, 0, nullptr, nullptr, 0, nullptr, &final_view), e, "final stats");
    auto recorded = demux(args.recording);
    if (recorded.size() != samples.size() || p9.p8.video_record_dropped)
        throw std::runtime_error("recording lost frames");
    std::ofstream out(args.json);
    if (!out) throw std::runtime_error("cannot create probe JSON");
    out.imbue(std::locale::classic());
    out << std::setprecision(12) << "{\"schema_version\":1,\"fps\":" << fps
        << ",\"frames\":" << samples.size() << ",\"width\":" << width << ",\"height\":" << height
        << ",\"wall_ms\":" << wall_ms << ",\"stream_encoder\":" << std::quoted(p9.stream_codec_label)
        << ",\"record_encoder\":" << std::quoted(p9.p8.video_encoder_backend)
        << ",\"record_bytes\":" << std::filesystem::file_size(args.recording)
        << ",\"sei_packets_injected\":" << p9.sei_packets_injected
        << ",\"rtp_packets_sent\":" << p9.rtp_packets_sent << ",\"samples\":[";
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const auto& s = samples[i];
        if (i) out << ',';
        out << "{\"frame_index\":" << s.index << ",\"pts_us\":" << s.pts_us
            << ",\"rtfr_bytes\":" << s.rtfr_bytes << ",\"rtfr_ws_bytes\":" << ws_bytes(s.rtfr_bytes)
            << ",\"rtav_bytes\":" << s.rtav_bytes << ",\"rtav_ws_bytes\":" << ws_bytes(s.rtav_bytes)
            << ",\"au_bytes\":" << s.au_bytes << ",\"rtp_bytes\":" << s.rtp_bytes
            << ",\"rtp_packets\":" << s.rtp_packets << ",\"rtfr_pack_ms\":" << s.mjpeg_pack_ms
            << ",\"keyframe\":" << (s.keyframe ? "true" : "false")
            << ",\"header\":" << s.header << ",\"sei\":" << s.metadata << '}';
    }
    out << "],\"recorded\":[";
    for (std::size_t i = 0; i < recorded.size(); ++i) {
        if (i) out << ',';
        out << "{\"pts_us\":" << recorded[i].pts_us << ",\"sei\":[";
        for (std::size_t j = 0; j < recorded[i].metadata.size(); ++j) {
            if (j) out << ',';
            out << recorded[i].metadata[j];
        }
        out << "]}";
    }
    out << "]}\n";
    out.flush();
    if (!out) throw std::runtime_error("cannot write probe JSON");
    std::cout << "av2_probe: " << samples.size() << " paired frames, " << recorded.size() << " recorded packets\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "av2_probe: " << error.what() << '\n';
    return 1;
}
