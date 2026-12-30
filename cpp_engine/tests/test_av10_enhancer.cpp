#include "mucosal_enhancer.hpp"
#include "optical_modality.hpp"
#include "runtime_health.hpp"
#include "rt_c_api.h"
#include "../src/frame_packet.hpp"

#include <opencv2/imgproc.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
cv::Mat vascular_fixture() {
    cv::Mat frame(48, 64, CV_8UC3);
    for (int y = 0; y < frame.rows; ++y) {
        auto* row = frame.ptr<cv::Vec3b>(y);
        for (int x = 0; x < frame.cols; ++x) {
            const int stripe = (x / 4) % 2 ? 12 : -12;
            row[x] = cv::Vec3b(static_cast<uchar>(115 + stripe), static_cast<uchar>(145 + stripe),
                               static_cast<uchar>(47 + (x + y) % 32));
        }
    }
    return frame;
}
double edge_energy(const cv::Mat& frame) {
    double energy = 0;
    for (int y = 0; y < frame.rows; ++y) {
        const auto* row = frame.ptr<cv::Vec3b>(y);
        for (int x = 1; x < frame.cols; ++x)
            for (int c = 0; c < 2; ++c) energy += std::abs(int(row[x][c]) - int(row[x - 1][c]));
    }
    return energy;
}
void test_enhancement() {
    rt::MucosalEnhancer enhancer;
    auto source = vascular_fixture();
    const auto original = source.clone();
    auto output = enhancer.apply(source, 1);
    require(output.data != source.data && cv::norm(source, original, cv::NORM_INF) == 0,
            "enhancement must never alter diagnostic pixels");
    require(edge_energy(output) > edge_energy(source) * 1.15,
            "NBI vessel edges must become sharper");
    cv::Scalar mean_in, deviation_in, mean_out, deviation_out;
    cv::meanStdDev(source(cv::Rect(8, 8, 32, 24)), mean_in, deviation_in);
    cv::meanStdDev(output(cv::Rect(8, 8, 32, 24)), mean_out, deviation_out);
    require(deviation_out[0] > deviation_in[0] && deviation_out[1] > deviation_in[1],
            "blue and green local contrast must increase");
    for (int y = 0; y < source.rows; ++y)
        for (int x = 0; x < source.cols; ++x)
            require(source.at<cv::Vec3b>(y, x)[2] == output.at<cv::Vec3b>(y, x)[2],
                    "red channel must be bit exact");
    const auto wli = enhancer.apply(source, 0);
    const auto off = enhancer.apply(source, 1, rt::VascularEnhancementMode::Off);
    require(wli.data == source.data && wli.step == source.step && off.data == source.data,
            "WLI-auto and off must not copy or change pixels");
    require(cv::norm(wli, source, cv::NORM_INF) == 0 && cv::norm(off, source, cv::NORM_INF) == 0,
            "bypassed image must remain bit exact");
    require(cv::norm(enhancer.apply(source, 0, rt::VascularEnhancementMode::On), output,
                     cv::NORM_INF) == 0, "on must override WLI routing");
    rt::OpticalModalityDetector detector;
    detector.set_mode(rt::OpticalModalityMode::Nbi);
    require(rt::vascular_enhancement_active(rt::VascularEnhancementMode::Auto, detector.update(source)),
            "auto enhancement must follow actual NBI routing");
    detector.set_mode(rt::OpticalModalityMode::Wli);
    require(!rt::vascular_enhancement_active(rt::VascularEnhancementMode::Auto, detector.update(source)),
            "auto enhancement must bypass routed WLI");
}
void test_strides_and_edges() {
    rt::MucosalEnhancer enhancer;
    cv::Mat parent(53, 77, CV_8UC3, cv::Scalar(255, 0, 91));
    const cv::Rect rect(3, 2, 64, 48);
    const auto fixture = vascular_fixture();
    fixture.copyTo(parent(rect));
    const cv::Mat roi = parent(rect);
    const auto before = parent.clone();
    require(!roi.isContinuous(), "fixture must exercise a strided Mat");
    const auto strided = enhancer.apply(roi, 1);
    const auto contiguous = enhancer.apply(roi.clone(), 1);
    require(cv::norm(strided, contiguous, cv::NORM_INF) == 0,
            "ROI borders must not sample unrelated parent pixels");
    require(cv::norm(parent, before, cv::NORM_INF) == 0,
            "strided processing must not change source or neighboring storage");
    require(enhancer.apply(roi, 0).data == roi.data && enhancer.apply(roi, 0).step == roi.step,
            "strided WLI-auto must preserve original view without allocation");
    for (const auto size : {cv::Size(1, 1), cv::Size(1, 5), cv::Size(7, 1)}) {
        cv::Mat tiny(size, CV_8UC3, cv::Scalar(0, 255, 123));
        const auto result = enhancer.apply(tiny, 1);
        require(cv::norm(result, tiny, cv::NORM_INF) == 0,
                "black/saturated tiny borders must not wrap or acquire halos");
    }
    require(enhancer.apply(cv::Mat{}, 1).empty(), "empty images must stay empty");
    const int dimensions[]{2, 2, 2};
    for (const auto& invalid : {cv::Mat(3, dimensions, CV_8UC3), cv::Mat(2, 2, CV_32FC3), cv::Mat(2, 2, CV_8UC1)}) {
        bool rejected = false;
        try { (void)enhancer.apply(invalid, 1); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "active enhancement requires a two-dimensional 8-bit BGR frame");
    }
    for (const char* mode : {"", "AUTO", "yes", "on\n", static_cast<const char*>(nullptr)}) {
        bool rejected = false;
        try { (void)rt::parse_vascular_enhancement_mode(mode); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "invalid enhancement mode must be rejected");
    }
    require(rt::parse_vascular_enhancement_mode("auto") == rt::VascularEnhancementMode::Auto &&
        rt::parse_vascular_enhancement_mode("on") == rt::VascularEnhancementMode::On &&
        rt::parse_vascular_enhancement_mode("off") == rt::VascularEnhancementMode::Off,
        "all documented enhancement modes must parse");
}
void test_p17_serialization() {
    static_assert(sizeof(RtTelemetryP16) == 1768 && sizeof(RtTelemetryP17) == 1800);
    static_assert(offsetof(RtTelemetryP17, hls_active_segments) == 1768 &&
                  offsetof(RtTelemetryP17, hls_sequence) == 1776 &&
                  offsetof(RtTelemetryP17, vascular_enhance_active) == 1784 &&
                  offsetof(RtTelemetryP17, cold_start_first_frame_ms) == 1792);
    static_assert(sizeof(RtRuntimeConfig) == 24);
    RtTelemetryP17 telemetry;
    std::memset(&telemetry, 0, sizeof(telemetry));
    telemetry.hls_active_segments = 6;
    telemetry.hls_sequence = 4294967303ULL;
    telemetry.vascular_enhance_active = 1;
    telemetry.cold_start_first_frame_ms = 12.5;
    const auto health = rt::health_json(telemetry, "paused");
    require(health.find("\"hls_sequence\":4294967303") != std::string::npos &&
        health.find("\"vascular_enhance_active\":true") != std::string::npos &&
        health.find("\"cold_start_first_frame_ms\":12.5") != std::string::npos,
        "health must preserve measured P17 values and full-width HLS sequence");
    rt::FramePacket packet;
    const std::array<std::uint8_t, 5> au{0, 0, 0, 1, 0x65};
    packet.pack(telemetry, {}, {}, "CPU", false, 0, au, 1, 0, "avc1.42c01f", true);
    const auto json = packet.metadata_json();
    const auto first = json.find("\"hls_sequence\":4294967303");
    require(first != std::string_view::npos && json.find("\"hls_sequence\":4294967303", first + 1) != std::string_view::npos &&
        json.find("\"cold_start_first_frame_ms\":12.5") != std::string_view::npos,
        "P17 must propagate into both outer RTAV and same-frame SEI telemetry");
    RtFrameView view{};
    RtPacketView resource{};
    require(rt_engine_set_vascular_enhancement(nullptr, "on") == RT_RC_ERR_ARGUMENT &&
        rt_engine_get_hls_resource(nullptr, "stream.m3u8", &resource) == RT_RC_ERR_ARGUMENT &&
        rt_engine_poll_latest_view_p17(nullptr, &telemetry, nullptr, 0, nullptr, nullptr, 0, nullptr, &view) == RT_RC_ERR_ARGUMENT,
        "P17 C entry points must reject null handles");
}
} // namespace

void test_av10_enhancer() {
    test_enhancement();
    test_strides_and_edges();
    test_p17_serialization();
}
