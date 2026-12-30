#include "ffmpeg_media_io.hpp"
#include "osd_compositor.hpp"
#include "rtp_udp_streamer.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
struct Options {
    std::string video, json, destination;
    int frames = 242, rtcp_port = 0;
};
Options options(int argc, char** argv) {
    Options out;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (++i == argc) throw std::invalid_argument("missing option value");
        const std::string value = argv[i];
        if (key == "--video") out.video = value;
        else if (key == "--json") out.json = value;
        else if (key == "--rtp-dst") out.destination = value;
        else if (key == "--frames" || key == "--rtcp-port") {
            std::size_t used = 0;
            const int number = std::stoi(value, &used);
            if (used != value.size() || number < 1 || (key == "--rtcp-port" && number > 65535))
                throw std::invalid_argument("invalid positive integer");
            if (key == "--frames") out.frames = number;
            else out.rtcp_port = number;
        } else throw std::invalid_argument("unknown option");
    }
    if (out.video.empty() || out.json.empty())
        throw std::invalid_argument("av6_probe --video PATH --json PATH [--frames N] [--rtp-dst HOST:PORT --rtcp-port PORT]");
    if (std::filesystem::exists(out.json)) throw std::invalid_argument("refusing to overwrite JSON");
    if (!out.destination.empty() && !out.rtcp_port) throw std::invalid_argument("explicit local RTCP port required for loopback");
    return out;
}
double elapsed_ms(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}
double percentile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const double index = (values.size() - 1) * fraction;
    const auto low = static_cast<std::size_t>(index), high = static_cast<std::size_t>(std::ceil(index));
    return values[low] + (values[high] - values[low]) * (index - low);
}
void osd_probe(const Options& args, rt::FFmpegVideoReader& reader, std::ostream& out) {
    rt::OsdCompositor scalar(false), simd(true);
    rt::MediaFrame frame;
    std::vector<double> scalar_ms, simd_ms;
    std::uint64_t different_pixels = 0, different_channels = 0, abs_error = 0, channels = 0;
    int max_error = 0, visible = 0;
    out << "{\"mode\":\"paired_osd\",\"simd_supported\":" << rt::OsdCompositor::simd_supported()
        << ",\"simd_active\":" << simd.simd_active() << ",\"width\":" << reader.width()
        << ",\"height\":" << reader.height() << ",\"samples\":[";
    for (int i = 0; i < args.frames; ++i) {
        if (!reader.read(frame)) throw std::runtime_error("source ended before requested frame count");
        // Explicit diagnostic overlays guarantee full HUD, contour, radar and PiP
        // coverage on real source pixels. These are NOT detector predictions.
        RtTelemetryP10 telemetry{};
        auto& p6 = telemetry.p9.p8.p7.p6;
        auto& p4 = p6.p5.p4;
        auto& qc = p4.p2.qc;
        auto& refinement = p4.p2.refinement;
        qc.optical_modality = (i / 30) % 2;
        qc.withdrawal_status = (i / 20) % 3;
        p6.calibrated_sweep_speed = static_cast<float>((i * 7) % 480);
        std::memcpy(p6.ep_device_label, "CPU diagnostic", sizeof("CPU diagnostic"));
        p6.p5.physical.scale_calibrated = 1;
        p6.p5.physical.scale_mm_per_px = .1f;
        p6.p5.physical.physical_diameter_mm = 8.5f;
        for (int q = 0; q < 4; ++q) p4.radar.quadrant_coverage[q] = float(20 + (i * 3 + q * 19) % 80);
        p4.radar.blind_spot_mask = qc.withdrawal_status == 2 ? 3 : 0;
        refinement.nice_type = 2;
        refinement.contour_count = 12;
        for (int j = 0; j < refinement.contour_count; ++j) {
            const double angle = j * 6.283185307179586 / refinement.contour_count;
            refinement.contour_x[j] = float(.46 + .09 * std::cos(angle));
            refinement.contour_y[j] = float(.49 + .08 * std::sin(angle));
        }
        RtTrackInfo track{};
        track.id = 1 + i / 80;
        track.state = 1;
        track.observed = 1;
        track.x1 = float(frame.bgr.cols * (.32 + .025 * std::sin(i * .1)));
        track.y1 = float(frame.bgr.rows * .33);
        track.x2 = track.x1 + float(frame.bgr.cols * .24);
        track.y2 = track.y1 + float(frame.bgr.rows * .24);
        const std::span<const RtTrackInfo> tracks(&track, 1);
        cv::Mat a, b;
        double a_ms, b_ms;
        const auto render = [&](rt::OsdCompositor& compositor, cv::Mat& image, double& ms) {
            const auto start = Clock::now();
            image = compositor.render(frame.bgr, telemetry, tracks, true, true);
            ms = elapsed_ms(start);
        };
        if (i % 2) { render(simd, b, b_ms); render(scalar, a, a_ms); }
        else { render(scalar, a, a_ms); render(simd, b, b_ms); }
        scalar_ms.push_back(a_ms);
        simd_ms.push_back(b_ms);
        if (scalar.pip_diagnostics().visible != simd.pip_diagnostics().visible)
            throw std::runtime_error("paired PiP visibility differs");
        visible += simd.pip_diagnostics().visible;
        cv::Mat difference;
        cv::absdiff(a, b, difference);
        std::uint64_t frame_pixels = 0;
        for (int y = 0; y < difference.rows; ++y) {
            const auto* row = difference.ptr<cv::Vec3b>(y);
            for (int x = 0; x < difference.cols; ++x) {
                bool changed = false;
                for (int c = 0; c < 3; ++c) {
                    const int error = row[x][c];
                    changed |= error != 0;
                    different_channels += error != 0;
                    abs_error += error;
                    max_error = std::max(max_error, error);
                }
                frame_pixels += changed;
            }
        }
        different_pixels += frame_pixels;
        channels += a.total() * 3;
        if (i) out << ',';
        out << "{\"frame_index\":" << i << ",\"pts_us\":" << frame.pts_us
            << ",\"scalar_ms\":" << a_ms << ",\"simd_ms\":" << b_ms
            << ",\"different_pixels\":" << frame_pixels
            << ",\"pip_visible\":" << simd.pip_diagnostics().visible << '}';
    }
    const double a_mean = std::accumulate(scalar_ms.begin(), scalar_ms.end(), 0.) / scalar_ms.size();
    const double b_mean = std::accumulate(simd_ms.begin(), simd_ms.end(), 0.) / simd_ms.size();
    const double a_p95 = percentile(scalar_ms, .95), b_p95 = percentile(simd_ms, .95);
    out << "],\"frames\":" << scalar_ms.size() << ",\"pip_visible_frames\":" << visible
        << ",\"scalar_mean_ms\":" << a_mean << ",\"scalar_p95_ms\":" << a_p95
        << ",\"simd_mean_ms\":" << b_mean << ",\"simd_p95_ms\":" << b_p95
        << ",\"mean_speedup\":" << a_mean / b_mean << ",\"p95_speedup\":" << a_p95 / b_p95
        << ",\"different_pixels\":" << different_pixels << ",\"different_channels\":" << different_channels
        << ",\"max_channel_error\":" << max_error << ",\"mean_absolute_channel_error\":" << double(abs_error) / channels
        << ",\"compared_channels\":" << channels << '}';
}
void rtcp_probe(const Options& args, rt::FFmpegVideoReader& reader, std::ostream& out) {
    rt::RtpUdpConfig config;
    config.destination = args.destination;
    config.rtcp_port = static_cast<std::uint16_t>(args.rtcp_port);
    rt::RtpUdpStreamer streamer(config);
    rt::H264StreamEncoder encoder;
    encoder.open(reader.width(), reader.height(), reader.fps());
    rt::MediaFrame frame;
    const auto started = Clock::now();
    out << "{\"mode\":\"rtcp_loopback\",\"ssrc\":" << config.packetizer.ssrc
        << ",\"initial_bitrate_kbps\":1200,\"encoder_backend\":\"" << encoder.backend() << "\",\"timeline\":[";
    for (int i = 0; i < args.frames; ++i) {
        if (!reader.read(frame)) throw std::runtime_error("source ended before requested frame count");
        streamer.poll_rtcp();
        const auto before = streamer.stats();
        encoder.set_bitrate_kbps(before.abr_target_bitrate_kbps);
        const auto packet = encoder.encode(frame.bgr, frame.pts_us);
        streamer.send(packet.annexb, frame.pts_us);
        // Real loopback receiver replies during this bounded pacing interval.
        // This is not a network-capacity or source-rate throughput benchmark.
        const auto deadline = Clock::now() + std::chrono::milliseconds(25);
        do {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            streamer.poll_rtcp();
        } while (Clock::now() < deadline);
        const auto after = streamer.stats();
        if (i) out << ',';
        out << "{\"frame_index\":" << i << ",\"elapsed_ms\":" << elapsed_ms(started)
            << ",\"pts_us\":" << frame.pts_us << ",\"applied_bitrate_kbps\":" << before.abr_target_bitrate_kbps
            << ",\"abr_target_bitrate_kbps\":" << after.abr_target_bitrate_kbps
            << ",\"rtcp_fraction_lost\":" << after.rtcp_fraction_lost
            << ",\"rtcp_jitter_ms\":" << after.rtcp_jitter_ms
            << ",\"rtcp_rr_received\":" << after.rtcp_rr_received
            << ",\"rtp_packets_sent\":" << after.packets_sent
            << ",\"rtp_bytes_sent\":" << after.bytes_sent
            << ",\"rtp_send_errors\":" << after.send_errors
            << ",\"keyframe\":" << packet.keyframe << '}';
    }
    out << "],\"frames\":" << args.frames << ",\"wall_ms\":" << elapsed_ms(started) << '}';
}
} // namespace

int main(int argc, char** argv) try {
    const auto args = options(argc, argv);
    cv::setNumThreads(1);
    rt::FFmpegVideoReader reader;
    reader.open(args.video, false);
    std::ofstream out(args.json);
    if (!out) throw std::runtime_error("cannot create output JSON");
    out.imbue(std::locale::classic());
    out << std::setprecision(12);
    if (args.destination.empty()) osd_probe(args, reader, out);
    else rtcp_probe(args, reader, out);
    out << '\n';
    if (!out) throw std::runtime_error("cannot write output JSON");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
