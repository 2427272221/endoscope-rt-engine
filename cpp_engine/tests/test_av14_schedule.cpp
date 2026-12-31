#include "detection_schedule.hpp"
#include "latency_matrix.hpp"
#include "runtime_health.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

void test_av14_schedule() {
    static_assert(sizeof(RtTelemetryP8) == 768 && sizeof(RtTelemetryP9) == 832 &&
                  sizeof(RtTelemetryP10) == 936 && sizeof(RtTelemetryP11) == 952 &&
                  sizeof(RtTelemetryP12) == 1080 && sizeof(RtTelemetryP13) == 1136 &&
                  sizeof(RtTelemetryP14) == 1176 && sizeof(RtTelemetryP15) == 1720 &&
                  sizeof(RtTelemetryP16) == 1768 && sizeof(RtTelemetryP17) == 1800 &&
                  sizeof(RtTelemetryP18) == 1824 && sizeof(RtTelemetryP19) == 2032 &&
                  sizeof(RtTelemetryP20) == 2272 && sizeof(RtTelemetryP21) == 2296 &&
                  sizeof(RtTelemetryP22) == 2328 && sizeof(RtTelemetryP23) == 2360 &&
                  sizeof(RtTelemetryP24) == 2384 && sizeof(RtTelemetryP25) == 2400 &&
                  sizeof(RtTelemetryP26) == 2416 && sizeof(RtTelemetryP27) == 2456 &&
                  sizeof(RtTelemetryP28) == 2488);
    static_assert(offsetof(RtTelemetryP28, p27) == 0 && offsetof(RtTelemetryP28, sweep_depth_mm) == 2456 &&
                  offsetof(RtTelemetryP28, sweep_arc_length_px) == 2464 &&
                  offsetof(RtTelemetryP28, uncovered_quadrant_mask) == 2472 &&
                  offsetof(RtTelemetryP28, sweep_dx_px) == 2476 && offsetof(RtTelemetryP28, sweep_dy_px) == 2480);
    static_assert(offsetof(RtTelemetryP27, p26) == 0 && offsetof(RtTelemetryP27, kalman_cov_rx) == 2416 &&
                  offsetof(RtTelemetryP27, kalman_cov_ry) == 2424 && offsetof(RtTelemetryP27, last_frame_infer_ms) == 2432 &&
                  offsetof(RtTelemetryP27, last_frame_track_ms) == 2440 &&
                  offsetof(RtTelemetryP27, kalman_cov_angle_rad) == 2448 && offsetof(RtTelemetryP27, frame_infer_skipped) == 2452);
    auto p = rt::idle_p21("demo", 1, 0);
    const auto health = rt::health_json(p, "idle");
    if (health.find(R"("schema_version":21)") == std::string::npos ||
        health.find(R"("detect_interval":"auto")") == std::string::npos)
        throw std::runtime_error("missing adaptive configuration in idle P21");

    rt::OpticalFlowTracker tracker(560, 480);
    cv::Mat gray(480, 560, CV_8U);
    cv::RNG(47).fill(gray, cv::RNG::UNIFORM, 0, 255);
    rt::DetectionSchedule schedule;
    const auto skip = [&](int interval, int index) { return schedule.skip(interval, tracker, gray, index); };
    if (skip(1, 0) || skip(1, 1) || skip(2, 2) || !skip(2, 3) || skip(2, 4) ||
        skip(3, 5) || !skip(3, 6) || !skip(3, 7) || skip(3, 8) || skip(3, 10) || skip(0, 11))
        throw std::runtime_error("cadence, discontinuity or hot switch lost a required keyframe");

    rt::LatencyMatrix matrix;
    const std::vector<rt::TrackDetection> lesion{{{220, 180, 280, 240}, .95f}};
    for (int i = 12; i < 25; ++i) {
        const bool prediction = skip(0, i);
        if (schedule.aborted() || prediction != (i >= 16 && (i - 16) % 3 != 2))
            throw std::runtime_error("auto must wait for confirmation and cap predictions at two frames");
        const auto frame = tracker.update(prediction || i == 12 ? std::vector<rt::TrackDetection>{} : lesion,
                                          i, gray, 500, 0, i / 25.0, {}, {}, prediction);
        if (prediction && (frame.primary_track_measured || !frame.primary_track_id))
            throw std::runtime_error("predicted primary was lost or reported as a detection");
        if (i >= 16) matrix.add(2, prediction ? 0.0 : 85.0);
    }
    matrix.snapshot(p.p20.latency_ms);
    if (p.p20.latency_ms[2][0] != 0 || p.p20.latency_ms[2][1] != 85)
        throw std::runtime_error("zero-cost prediction missing from inference percentiles");
    cv::RNG(123).fill(gray, cv::RNG::UNIFORM, 0, 255);
    if (skip(0, 25) || !schedule.aborted())
        throw std::runtime_error("scene cut must abort an eligible prediction on the same frame");
    tracker.update(lesion, 25, gray, 500, 0, 1.0);
    if (skip(2, 26) || schedule.aborted() || !skip(2, 27) || schedule.aborted())
        throw std::runtime_error("fixed cadence must not inherit an auto rejection");
}
