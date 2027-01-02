#include "rt_c_api.h"
#include "utf8_path.hpp"
#include "mucosal_enhancer.hpp"
#include "cmaf_hls_muxer.hpp"
#include "srtp_cipher.hpp"
#include "clinical_audio.hpp"
#include "osd_compositor.hpp"
#include "spatial_hud.hpp"
#include "media_output_worker.hpp"
#include <deque>
#include "rtp_udp_streamer.hpp"
#include "rtsp_server.hpp"
#include "navigation_stream.hpp"
#include "shm_video_sink.hpp"
#include "runtime_diag.hpp"
#include "aux_video_source.hpp"
#include "runtime_health.hpp"
#include "frame_arena.hpp"
#include "native_fault_guard.hpp"
#include "dicom_writer.hpp"
#include "clinical_interop.hpp"
#include "clinical_bundle.hpp"
#include "audit_ledger.hpp"
#include "phi_masker.hpp"
#include "hard_example_miner.hpp"
#include "event_clip_recorder.hpp"
#include "runtime_config.hpp"

#include "async_roi_refiner.hpp"
#include "scale_calibrator.hpp"
#include "execution_profiler.hpp"
#include "jpeg_encoder.hpp"
#include "optical_modality.hpp"
#include "load_governor.hpp"
#include "detection_decoder.hpp"
#include "frame_packet.hpp"
#include "ffmpeg_media_io.hpp"
#include "h264_sei_codec.hpp"
#include "optical_flow_tracker.hpp"
#include "artifact_detector.hpp"
#include "ort_session.hpp"
#include "preprocessor.hpp"
#include "d3d11_preprocessor.hpp"
#include "quality_scorer.hpp"
#include "case_session_store.hpp"
#include "latency_matrix.hpp"
#include "detection_schedule.hpp"
#include "simd_color.hpp"
#include "dml_binding.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string_view>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using rt::ScopedTraceEvent;

static_assert(sizeof(RtTelemetry) == 216 && offsetof(RtTelemetry, norm_area_pct) == 88 &&
              offsetof(RtTelemetry, last_preprocess_ms) == 160 &&
              offsetof(RtTelemetryEx, cam_scale) == sizeof(RtTelemetry));

static_assert(sizeof(RtTelemetryEx) == 264 && sizeof(RtTelemetryP2) == 512 &&
              sizeof(RtTelemetryP4) == 536 && sizeof(RtTelemetryP5) == 560 &&
              offsetof(RtTelemetryP6, ep_device_label) == sizeof(RtTelemetryP5));

static_assert(sizeof(RtTelemetryP6) == 616 && sizeof(RtTelemetryP7) == 648 &&
              offsetof(RtTelemetryP7, phi_masked_regions) == 616);

static_assert(offsetof(RtTelemetryP8, p7) == 0 && offsetof(RtTelemetryP9, p8) == 0 &&
              offsetof(RtTelemetryP10, p9) == 0 && offsetof(RtTelemetryP11, p10) == 0 &&
              offsetof(RtTelemetryP12, p11) == 0 && offsetof(RtTelemetryP13, p12) == 0 &&
              offsetof(RtTelemetryP14, p13) == 0 && offsetof(RtTelemetryP15, p14) == 0 &&
              offsetof(RtTelemetryP16, p15) == 0 && offsetof(RtTelemetryP17, p16) == 0 &&
              offsetof(RtTelemetryP18, p17) == 0 && offsetof(RtTelemetryP19, p18) == 0);

static_assert(sizeof(RtTelemetryP8) == 768 && offsetof(RtTelemetryP8, p7) == 0 &&
              offsetof(RtTelemetryP8, demuxer_backend) == sizeof(RtTelemetryP7));

static_assert(sizeof(RtTelemetryP9) == 832 && offsetof(RtTelemetryP9, p8) == 0 &&
              offsetof(RtTelemetryP9, stream_codec_label) == sizeof(RtTelemetryP8));

static_assert(sizeof(RtTelemetryP10) == 936 && offsetof(RtTelemetryP10, p9) == 0 &&
              offsetof(RtTelemetryP10, audio_backend_label) == sizeof(RtTelemetryP9));

static_assert(sizeof(RtTelemetryP11) == 952 && offsetof(RtTelemetryP11, p10) == 0 &&
              offsetof(RtTelemetryP11, clock_domain) == sizeof(RtTelemetryP10));

static_assert(sizeof(RtTelemetryP12) == 1080 && offsetof(RtTelemetryP12, p11) == 0 &&
              offsetof(RtTelemetryP12, working_set_mb) == sizeof(RtTelemetryP11));
static_assert(sizeof(RtTelemetryP13) == 1136 && offsetof(RtTelemetryP13, p12) == 0 && offsetof(RtTelemetryP13, osd_simd_active) == 1080);
static_assert(sizeof(RtTelemetryP14) == 1176 && offsetof(RtTelemetryP14, p13) == 0 && offsetof(RtTelemetryP14, rtsp_active_sessions) == 1136);
static_assert(sizeof(RtTelemetryP15) == 1720 && offsetof(RtTelemetryP15, p14) == 0 &&
              offsetof(RtTelemetryP15, rtsp_tcp_sessions) == sizeof(RtTelemetryP14) &&
              offsetof(RtTelemetryP15, latest_clip_path) == 1204);
static_assert(sizeof(RtRuntimeConfig) == 24 && offsetof(RtRuntimeConfig, pip_enabled) == 20);
static_assert(sizeof(RtTelemetryP16) == 1768 && offsetof(RtTelemetryP16, p15) == 0 && offsetof(RtTelemetryP16, avc_codec_string) == 1720 &&
              offsetof(RtTelemetryP16, rtsp_sessions_reaped) == 1736);
static_assert(sizeof(RtTelemetryP17) == 1800 && offsetof(RtTelemetryP17, p16) == 0 &&
              offsetof(RtTelemetryP17, hls_active_segments) == sizeof(RtTelemetryP16) &&
              offsetof(RtTelemetryP17, cold_start_first_frame_ms) == 1792);

static_assert(sizeof(RtTelemetryP18) == 1824 && offsetof(RtTelemetryP18, p17) == 0 && offsetof(RtTelemetryP18, srtp_active) == 1800 &&
              offsetof(RtTelemetryP18, srtp_protected_packets) == 1808);

static_assert(sizeof(RtTelemetryP19) == 2032 && offsetof(RtTelemetryP19, p18) == 0 &&
              offsetof(RtTelemetryP19, srtcp_protected_packets) == 1824 &&
              offsetof(RtTelemetryP19, srtcp_auth_failures) == 1832 &&
              offsetof(RtTelemetryP19, gpu_preprocess_active) == 1840 &&
              offsetof(RtTelemetryP19, gpu_adapter_name) == 1844 &&
              offsetof(RtTelemetryP19, eqi_score) == 1976 &&
              offsetof(RtTelemetryP19, eqi_effective_seconds) == 2024);

static_assert(sizeof(RtTelemetryP20) == 2272 && offsetof(RtTelemetryP20, p19) == 0 &&
              offsetof(RtTelemetryP20, latency_ms) == 2032 && offsetof(RtTelemetryP20, active_case_id) == 2200 &&
              offsetof(RtTelemetryP20, total_cases_count) == 2232 && offsetof(RtTelemetryP20, gpu_transfer_mode) == 2240);

static_assert(sizeof(RtTelemetryP21) == 2296 && offsetof(RtTelemetryP21, p20) == 0 &&
              offsetof(RtTelemetryP21, infer_skipped_frames) == sizeof(RtTelemetryP20) &&
              offsetof(RtTelemetryP21, track_feature_reused_frames) == 2280 &&
              offsetof(RtTelemetryP21, yuv_direct_preprocess_active) == 2288 &&
              offsetof(RtTelemetryP21, detect_interval) == 2292);

static_assert(sizeof(RtTelemetryP22) == 2328 && offsetof(RtTelemetryP22, p21) == 0 &&
              offsetof(RtTelemetryP22, queue_wait_p50_ms) == sizeof(RtTelemetryP21) &&
              offsetof(RtTelemetryP22, queue_wait_p95_ms) == 2304 &&
              offsetof(RtTelemetryP22, extrapolation_aborted_frames) == 2312 &&
              offsetof(RtTelemetryP22, ort_spinning_enabled) == 2320);
static_assert(sizeof(RtTelemetryP23) == 2360 && offsetof(RtTelemetryP23, p22) == 0 &&
              offsetof(RtTelemetryP23, glare_ratio) == sizeof(RtTelemetryP22) &&
              offsetof(RtTelemetryP23, artifact_suppressed_frames) == 2336 &&
              offsetof(RtTelemetryP23, fec_recovered_packets) == 2344 &&
              offsetof(RtTelemetryP23, current_target_bitrate_kbps) == 2352);
static_assert(sizeof(RtTelemetryP24) == 2384 && offsetof(RtTelemetryP24, p23) == 0 &&
              offsetof(RtTelemetryP24, fused_frontend_active) == sizeof(RtTelemetryP23) &&
              offsetof(RtTelemetryP24, gray_plane_reused_frames) == 2368 &&
              offsetof(RtTelemetryP24, blur_suppressed_frames) == 2376);
static_assert(sizeof(RtTelemetryP25) == 2400 && offsetof(RtTelemetryP25, p24) == 0 &&
              offsetof(RtTelemetryP25, privacy_mask_mode) == sizeof(RtTelemetryP24) &&
              offsetof(RtTelemetryP25, hud_style_mode) == 2388 &&
              offsetof(RtTelemetryP25, privacy_masked_ratio) == 2392);
static_assert(sizeof(RtTelemetryP26) == 2416 && offsetof(RtTelemetryP26, p25) == 0 &&
              offsetof(RtTelemetryP26, hud_trail_active) == sizeof(RtTelemetryP25) &&
              offsetof(RtTelemetryP26, hud_radar_active) == 2404 &&
              offsetof(RtTelemetryP26, active_track_trail_len) == 2408);
static_assert(sizeof(RtTelemetryP27) == 2456 && offsetof(RtTelemetryP27, p26) == 0 &&
              offsetof(RtTelemetryP27, kalman_cov_rx) == sizeof(RtTelemetryP26) &&
              offsetof(RtTelemetryP27, kalman_cov_ry) == 2424 &&
              offsetof(RtTelemetryP27, last_frame_infer_ms) == 2432 &&
              offsetof(RtTelemetryP27, last_frame_track_ms) == 2440 &&
              offsetof(RtTelemetryP27, kalman_cov_angle_rad) == 2448 &&
              offsetof(RtTelemetryP27, frame_infer_skipped) == 2452);
static_assert(sizeof(RtTelemetryP28) == 2488 && offsetof(RtTelemetryP28, p27) == 0 &&
              offsetof(RtTelemetryP28, sweep_depth_mm) == sizeof(RtTelemetryP27) &&
              offsetof(RtTelemetryP28, sweep_arc_length_px) == 2464 &&
              offsetof(RtTelemetryP28, uncovered_quadrant_mask) == 2472 &&
              offsetof(RtTelemetryP28, sweep_dx_px) == 2476 && offsetof(RtTelemetryP28, sweep_dy_px) == 2480);

static_assert(sizeof(RtTelemetryP29) == 2528 && offsetof(RtTelemetryP29, p28) == 0 &&
              offsetof(RtTelemetryP29, hotpath_alloc_count) == sizeof(RtTelemetryP28) &&
              offsetof(RtTelemetryP29, peak_working_set_mb) == 2496 &&
              offsetof(RtTelemetryP29, watchdog_state) == 2504 && offsetof(RtTelemetryP29, bypass_active) == 2508 &&
              offsetof(RtTelemetryP29, watchdog_trip_count) == 2512 && offsetof(RtTelemetryP29, bypass_frames) == 2520);
static_assert(sizeof(RtTelemetryP30) == 2560 && offsetof(RtTelemetryP30, p29) == 0 &&
              offsetof(RtTelemetryP30, clinical_interlock_active) == 2528 &&
              offsetof(RtTelemetryP30, audit_chain_length) == 2532 &&
              offsetof(RtTelemetryP30, lesion_area_mm2) == 2536 &&
              offsetof(RtTelemetryP30, lesion_irregularity_index) == 2544 &&
              offsetof(RtTelemetryP30, lesion_diameter_mm) == 2552);
static_assert(sizeof(RtTelemetryP31) == 2576 && offsetof(RtTelemetryP31, p30) == 0 &&
              offsetof(RtTelemetryP31, vascular_density_index) == sizeof(RtTelemetryP30) &&
              offsetof(RtTelemetryP31, frangi_roi_ms) == 2568);
static_assert(sizeof(RtTelemetryP33) == 4056 && offsetof(RtTelemetryP33, p32) == 0 &&
              offsetof(RtTelemetryP33, igtl_connected_clients) == sizeof(RtTelemetryP32) &&
              offsetof(RtTelemetryP33, igtl_port) == 4036 &&
              offsetof(RtTelemetryP33, igtl_packets_sent) == 4040 &&
              offsetof(RtTelemetryP33, igtl_bytes_sent) == 4048);
static_assert(sizeof(RtTelemetryP34) == 4072 && offsetof(RtTelemetryP34, p33) == 0 &&
              offsetof(RtTelemetryP34, lumen_center_x) == sizeof(RtTelemetryP33) &&
              offsetof(RtTelemetryP34, lumen_center_y) == 4060 &&
              offsetof(RtTelemetryP34, lumen_confidence) == 4064 &&
              offsetof(RtTelemetryP34, optics_comp_ms) == 4068);
static_assert(sizeof(RtTelemetryP35) == 4088 && offsetof(RtTelemetryP35, p34) == 0 &&
              offsetof(RtTelemetryP35, workflow_phase) == sizeof(RtTelemetryP34) &&
              offsetof(RtTelemetryP35, autodoc_captured_count) == 4076 &&
              offsetof(RtTelemetryP35, effective_withdrawal_sec) == 4080);
static_assert(sizeof(RtTelemetryP36) == 4112 && offsetof(RtTelemetryP36, p35) == 0 &&
              offsetof(RtTelemetryP36, tool_present) == sizeof(RtTelemetryP35) &&
              offsetof(RtTelemetryP36, tool_interaction_active) == 4092 &&
              offsetof(RtTelemetryP36, tool_tip_x) == 4096 && offsetof(RtTelemetryP36, tool_tip_y) == 4100 &&
              offsetof(RtTelemetryP36, tool_lesion_distance_mm) == 4104);
static_assert(sizeof(RtTelemetryP37) == 4128 && offsetof(RtTelemetryP37, p36) == 0 &&
              offsetof(RtTelemetryP37, lumen_coverage_pct) == sizeof(RtTelemetryP36) &&
              offsetof(RtTelemetryP37, lumen_keyframes_count) == 4116 &&
              offsetof(RtTelemetryP37, paris_class_code) == 4120 &&
              offsetof(RtTelemetryP37, nice_class_code) == 4124);
static_assert(sizeof(RtTelemetryP38) == 4144 && offsetof(RtTelemetryP38, p37) == 0 &&
              offsetof(RtTelemetryP38, specular_restore_active) == sizeof(RtTelemetryP37) &&
              offsetof(RtTelemetryP38, specular_restored_pixels) == 4132 &&
              offsetof(RtTelemetryP38, specular_restore_ms) == 4136);
static_assert(sizeof(RtTelemetryP41) == 4192 && offsetof(RtTelemetryP41, p40) == 0 &&
              offsetof(RtTelemetryP41, safety_first_active) == sizeof(RtTelemetryP40) &&
              offsetof(RtTelemetryP41, active_lesion_count) == 4180 &&
              offsetof(RtTelemetryP41, small_lesion_rescued_count) == 4184 &&
              offsetof(RtTelemetryP41, tracker_reserved) == 4188);
static_assert(sizeof(RtTelemetryP40) == 4176 && offsetof(RtTelemetryP40, p39) == 0 &&
              offsetof(RtTelemetryP40, odom_lcc_gain) == sizeof(RtTelemetryP39) &&
              offsetof(RtTelemetryP40, odom_radial_offset_mm) == 4164 &&
              offsetof(RtTelemetryP40, odom_damped_steps) == 4168 &&
              offsetof(RtTelemetryP40, clinical_bundle_exports) == 4172);
static_assert(sizeof(RtTelemetryP39) == 4160 && offsetof(RtTelemetryP39, p38) == 0 &&
              offsetof(RtTelemetryP39, boundary_uncertainty_score) == sizeof(RtTelemetryP38) &&
              offsetof(RtTelemetryP39, contour_uncertainty_mm) == 4148 &&
              offsetof(RtTelemetryP39, size_risk_tier) == 4152 &&
              offsetof(RtTelemetryP39, boundary_reserved) == 4156);
static_assert(sizeof(RtGhostAnchor) == 56 && sizeof(RtLesionMemory) == 1416);
static_assert(sizeof(RtTelemetryP32) == 4032 && offsetof(RtTelemetryP32, p31) == 0 &&
              offsetof(RtTelemetryP32, unique_lesion_count) == sizeof(RtTelemetryP31) &&
              offsetof(RtTelemetryP32, reid_recall_count) == 2580 &&
              offsetof(RtTelemetryP32, bbps_score) == 2584 && offsetof(RtTelemetryP32, memory) == 2616);

constexpr int kModelSize = 416;
constexpr std::size_t kTensorElements =
    static_cast<std::size_t>(3) * kModelSize * kModelSize;
constexpr std::size_t kFramePoolCount = 3;

thread_local std::string tls_creation_error;

std::uint64_t steady_now_ns() {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

double ms_between(std::uint64_t start_ns, std::uint64_t end_ns) {
    return static_cast<double>(end_ns - start_ns) / 1e6;
}

cv::Rect clipped_rect(float x1, float y1, float x2, float y2,
                      int width, int height) {
    const int left = std::clamp(static_cast<int>(std::lround(x1)), 0, width - 1);
    const int top = std::clamp(static_cast<int>(std::lround(y1)), 0, height - 1);
    const int right =
        std::clamp(static_cast<int>(std::lround(x2)), left, width - 1);
    const int bottom =
        std::clamp(static_cast<int>(std::lround(y2)), top, height - 1);
    return cv::Rect(left, top, right - left + 1, bottom - top + 1);
}

void draw_dashed_rectangle(cv::Mat& canvas, const cv::Rect& rect,
                           const cv::Scalar& color, int thickness) {
    if (rect.width <= 0 || rect.height <= 0) {
        return;
    }
    const int dash = 8;
    const int gap = 5;
    const int left = rect.x;
    const int right = rect.x + rect.width - 1;
    const int top = rect.y;
    const int bottom = rect.y + rect.height - 1;
    for (int x = left; x <= right; x += dash + gap) {
        const int segment_end = std::min(x + dash, right);
        cv::line(canvas, cv::Point(x, top), cv::Point(segment_end, top),
                 color, thickness, cv::LINE_AA);
        cv::line(canvas, cv::Point(x, bottom), cv::Point(segment_end, bottom),
                 color, thickness, cv::LINE_AA);
    }
    for (int y = top; y <= bottom; y += dash + gap) {
        const int segment_end = std::min(y + dash, bottom);
        cv::line(canvas, cv::Point(left, y), cv::Point(left, segment_end),
                 color, thickness, cv::LINE_AA);
        cv::line(canvas, cv::Point(right, y), cv::Point(right, segment_end),
                 color, thickness, cv::LINE_AA);
    }
}

void draw_annotations(cv::Mat& canvas, const rt::TrackerFrame& frame,
                      int width, int height) {
    const cv::Scalar flow_color(0, 230, 255);
    for (const rt::FlowVector& vector : frame.flow_vectors) {
        if (!std::isfinite(vector.x) || !std::isfinite(vector.y) ||
            !std::isfinite(vector.dx) || !std::isfinite(vector.dy)) {
            continue;
        }
        const cv::Point from(
            std::clamp(static_cast<int>(std::lround(vector.x)), 0, width - 1),
            std::clamp(static_cast<int>(std::lround(vector.y)), 0, height - 1));
        const int to_x = std::clamp(
            static_cast<int>(std::lround(vector.x + vector.dx)), 0, width - 1);
        const int to_y = std::clamp(
            static_cast<int>(std::lround(vector.y + vector.dy)), 0, height - 1);
        cv::line(canvas, from, cv::Point(to_x, to_y), flow_color, 1, cv::LINE_AA);
    }

    if (frame.fov_rect.width > 0.0f && frame.fov_rect.height > 0.0f) {
        const cv::Rect fov =
            clipped_rect(frame.fov_rect.x, frame.fov_rect.y,
                         frame.fov_rect.x + frame.fov_rect.width - 1.0f,
                         frame.fov_rect.y + frame.fov_rect.height - 1.0f,
                         width, height);
        cv::rectangle(canvas, fov, cv::Scalar(255, 190, 40), 1, cv::LINE_AA);
    }

    for (const rt::TrackInfo& track : frame.tracks) {
        const cv::Scalar base =
            track.state == rt::TrackState::CoastingPredicted
                ? cv::Scalar(0, 150, 255)
                : (track.low_conf ? cv::Scalar(0, 190, 255)
                                  : cv::Scalar(60, 220, 60));
        const cv::Rect predicted =
            clipped_rect(track.predicted_box.x1, track.predicted_box.y1,
                         track.predicted_box.x2, track.predicted_box.y2,
                         width, height);
        cv::rectangle(canvas, predicted, cv::Scalar(255, 220, 80), 1,
                      cv::LINE_AA);

        const cv::Rect box =
            clipped_rect(track.box.x1, track.box.y1, track.box.x2,
                         track.box.y2, width, height);
        if (track.state == rt::TrackState::CoastingPredicted) {
            draw_dashed_rectangle(canvas, box, base, 2);
        } else {
            cv::rectangle(canvas, box, base, 2, cv::LINE_AA);
        }
        const std::string label = "ID " + std::to_string(track.id);
        const int text_x = std::clamp(box.x, 2, std::max(2, width - 72));
        const int text_y = std::clamp(box.y - 6, 14, std::max(14, height - 4));
        cv::putText(canvas, label, cv::Point(text_x, text_y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(20, 20, 20), 2,
                    cv::LINE_AA);
        cv::putText(canvas, label, cv::Point(text_x, text_y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.42, base, 1, cv::LINE_AA);
    }
}

struct Model {
    rt::SessionBundle runtime;
    rt::FrameArenaAllocator input_arena{sizeof(float) * kTensorElements};
    std::span<float> tensor;
    std::vector<float> output;
    rt::DetectionShape shape;
    std::string input_name;
    std::string output_name;
    Ort::Value input_value{nullptr};
    Ort::Value output_value{nullptr};
    std::unique_ptr<Ort::IoBinding> binding;

    Model(Ort::Env& env, const std::string& path, const rt::PipelineConfig& config)
        : tensor(input_arena.take<float>(kTensorElements), kTensorElements) {
        if (!std::filesystem::is_regular_file(path)) {
            throw std::invalid_argument("model file not found: " + path);
        }
        runtime = rt::create_session_bundle(env, path, config.threads, config.execution_provider,
                                            config.gpu_id, config.ort_spin);
        auto& session = *runtime.session;
        Ort::AllocatorWithDefaultOptions allocator;
        input_name = session.GetInputNameAllocated(0, allocator).get();
        output_name = session.GetOutputNameAllocated(0, allocator).get();
        const auto in = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        const auto out = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (in != std::vector<int64_t>{1, 3, kModelSize, kModelSize}) {
            throw std::invalid_argument("unexpected model tensor shapes");
        }
        shape = rt::detection_shape(out);
        output.resize(shape.elements());
        const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        input_value = Ort::Value::CreateTensor<float>(
            memory, tensor.data(), tensor.size(), in.data(), in.size());
        output_value = Ort::Value::CreateTensor<float>(
            memory, output.data(), output.size(), out.data(), out.size());
        if (!config.io_binding || !runtime.host_binding) return;
        try {
            binding = std::make_unique<Ort::IoBinding>(session);
            binding->BindInput(input_name.c_str(), input_value);
            binding->BindOutput(output_name.c_str(), output_value);
        } catch (const Ort::Exception&) {
            binding.reset();
        }
    }

    void run() {
        if (binding) {
            try {
                binding->SynchronizeInputs();
                runtime.session->Run(Ort::RunOptions{nullptr}, *binding);
                binding->SynchronizeOutputs();
                return;
            } catch (const Ort::Exception&) {
                binding.reset();
            }
        }
        const char* inputs[] = {input_name.c_str()};
        const char* outputs[] = {output_name.c_str()};
        runtime.session->Run(Ort::RunOptions{nullptr}, inputs, &input_value, 1,
                             outputs, &output_value, 1);
    }
};

class Engine {
public:
    Engine(rt::PipelineConfig config, int width, int height, int capacity,
           bool render_annotations)
        : width_(width), height_(height), capacity_(capacity),
          render_annotations_(render_annotations), config_(std::move(config)),
          env_(ORT_LOGGING_LEVEL_WARNING, "rt_core") {
        if (width_ <= 0 || height_ <= 0 || width_ > INT32_MAX / 3 / height_) {
            throw std::invalid_argument("invalid BGR frame size");
        }
        if (capacity_ < 1 || capacity_ > 256) {
            throw std::invalid_argument("ring capacity must be in [1, 256]");
        }
        model_ = std::make_unique<Model>(env_, config_.model, config_);
        const auto pixels = static_cast<std::size_t>(width_) * height_;
        photos_ = std::make_unique<rt::AutoPhotoDocManager>(width_, height_);
        scratch_ = std::make_unique<rt::FrameArenaAllocator>(pixels * 5 + 192);
        discard_tensor_.resize(kTensorElements);
        gpu_preprocess_mode_ = config_.gpu_preprocess;
        camera_intrinsics_ = {config_.camera_fx, config_.camera_fy, config_.camera_cx, config_.camera_cy,
                              config_.camera_dist_k1, config_.camera_dist_k2, config_.working_dist_mm};
        cases_ = rt::CaseSessionStore::open(config_.case_store);
        audit_.append("engine_created", "AV25");
    }

    ~Engine() { stop_worker(); }

    int32_t start(const std::string& video_path) {
        if (video_path.empty()) {
            return fail(RT_RC_ERR_ARGUMENT, "video path is empty");
        }
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (started_) {
            return fail(RT_RC_ERR_STATE, "engine is already started");
        }
        media_output_.reset();
        capture_.release();
        media_reader_.close();
        mp4_recorder_.reset();
        clip_control_.store(2u);
        {
            std::lock_guard producer(hls_mutex_);
            hls_muxer_.reset();
            hls_finished_ = false;
        }
        { std::lock_guard borrow(hls_borrow_mutex_); hls_borrowed_.reset(); }
        hls_active_segments_.store(0);
        hls_sequence_.store(0);
        hls_variant_count_.store(0);
        vascular_enhance_active_.store(false);
        cold_start_first_frame_ms_.store(0);
        active_conf_threshold_.store(runtime_snapshot().conf_threshold);
        set_error({});
        try {
            if (!rt::AvSyncController::is_live_input(video_path) &&
                !record_mp4_path_.empty() && std::filesystem::exists(record_mp4_path_) &&
                std::filesystem::equivalent(video_path, record_mp4_path_)) {
                return fail(RT_RC_ERR_ARGUMENT, "recording must not overwrite its source");
            }
            video_path_ = video_path;
            network_input_ = rt::AvSyncController::is_live_input(video_path);
            if (network_input_ && demuxer_ != "ffmpeg")
                throw std::invalid_argument("live network input requires the interruptible ffmpeg demuxer");
            int video_width = 0, video_height = 0;
            dml_.reset();
            const auto mode = model_->runtime.preprocess_mode(gpu_preprocess_mode_);
            gpu_preprocessor_ = std::make_unique<rt::D3d11Preprocessor>(mode);
            lookahead_ = {};
            dml_ = bind_dml(*model_);
            if (demuxer_ == "ffmpeg") {
                media_reader_.set_yuv_simd_enabled(yuv_simd_);
                media_reader_.set_retain_yuv(gpu_preprocessor_->active() || model_->runtime.host_binding);
                media_reader_.open(video_path, !model_->runtime.host_binding || mode == "d3d11", io_timeout_ms_);
                fps_ = media_reader_.fps();
                video_width = media_reader_.width();
                video_height = media_reader_.height();
            } else {
                if (!capture_.open(video_path)) {
                    return fail(RT_RC_ERR_ARGUMENT, "unable to open video: " + video_path);
                }
                fps_ = capture_.get(cv::CAP_PROP_FPS);
                video_width = static_cast<int>(std::lround(capture_.get(cv::CAP_PROP_FRAME_WIDTH)));
                video_height = static_cast<int>(std::lround(capture_.get(cv::CAP_PROP_FRAME_HEIGHT)));
            }
            if (!std::isfinite(fps_) || fps_ < 1.0) fps_ = 25.0;
            if (video_width != width_ || video_height != height_) {
                throw std::invalid_argument("video frame size does not match engine frame size");
            }
            rtp_streamer_.reset();
            rtp_encoder_.reset();
            if (!rtp_dst_.empty()) {
                rt::RtpUdpConfig network{rtp_dst_, sdp_out_};
                network.rtcp_port = static_cast<std::uint16_t>(rtcp_port_);
                network.srtp_key = srtp_key_;
                network.fec_group = fec_group_;
                rtp_streamer_ = std::make_unique<rt::RtpUdpStreamer>(network);
            }
            osd_.reset();
            osd_.set_simd_enabled(simd_enabled_);
            igtl_.close();
            rtsp_server_.reset();
            shm_sink_.reset();
            if (!shm_name_.empty()) shm_sink_ = std::make_unique<rt::SharedMemoryVideoSink>(shm_name_, width_, height_);
            clip_recorder_.reset();
            aac_encoder_.reset();
            confirmed_clip_pts_.store(-1);
            media_pts_us_ = -1;
            confirmed_track_ids_.clear();
            aux_source_.close();
            if (!aux_video_.empty()) aux_source_.open(aux_video_, yuv_simd_);
            logger_.reset();
            if (!log_file_.empty()) {
                logger_ = std::make_unique<rt::AsyncRingLogger>(log_file_);
                logger_->log("info", "engine_start");
            }
            yuv_simd_active_.store(false);
            aux_stream_active_.store(aux_source_.active());
            const auto domain = rt::AvSyncController::resolve(clock_domain_, network_input_ || live_loop_);
            audio_.start(audio_source_, audio_muted_.load(), fps_, domain);
            if (audio_.enabled() && (rtsp_port_ || !clip_dir_.empty() || !(stream_control_.load() & 1))) {
                aac_encoder_ = std::make_unique<rt::AACStreamEncoder>();
                aac_encoder_->open();
            }
            const auto audio_config = aac_encoder_ ? aac_encoder_->config_hex() : "1188";
            igtl_.start(igtl_port_);
            if (rtsp_port_) rtsp_server_ = std::make_unique<rt::RtspLiteServer>(
                static_cast<std::uint16_t>(rtsp_port_), width_, height_, fps_, rtsp_auth_,
                aac_encoder_ != nullptr, audio_config, rtsp_timeout_sec_, srtp_key_);
            if (!clip_dir_.empty()) {
                rt::EventClipRecorderConfig clips;
                clips.directory = clip_dir_;
                clips.width = width_;
                clips.height = height_;
                clips.fps = fps_;
                clips.audio_config = audio_config;
                clips.audio_enabled = aac_encoder_ != nullptr;
                clips.on_saved = [store = cases_](const std::string& id, const std::string& path) {
                    store->add_clip(id, path);
                };
                clip_recorder_ = std::make_unique<rt::EventClipRecorder>(clips);
            }
            rebase_requested_.store(true);
            reopen_requested_.store(false);
            if (!record_mp4_path_.empty()) {
                mp4_recorder_ = std::make_unique<rt::FMP4VideoRecorder>();
                mp4_recorder_->open(record_mp4_path_, width_, height_, fps_, 8, audio_.enabled());
            }
        } catch (const std::exception& error) {
            capture_.release();
            media_reader_.close();
            mp4_recorder_.reset();
            clip_recorder_.reset();
            aac_encoder_.reset();
            audio_.stop();
            rtp_streamer_.reset();
            igtl_.close();
            rtsp_server_.reset();
            shm_sink_.reset();
            aux_source_.close();
            if (logger_) logger_->close();
            errored_ = true;
            return fail(RT_RC_ERR_RUNTIME, std::string("media: ") + error.what());
        }
        media_finished_ = false;
        last_pts_us_ = -1;
        quality_scorer_.reset();
        optics_.reset();
        polyp_memory_.reset();
        navigation_.reset();
        interlock_ = {};
        completed_latency_ms_.store(0);
        audit_.append("session_started", "native pipeline");
        quality_case_.clear();
        latency_.reset();
        stream_encoder_.reset();
        hls_low_encoder_.reset();
        stream_generation_ = UINT64_MAX;
        stream_failed_ = false;
        stream_bitrate_kbps_ = 0;
        sei_packets_injected_ = 0;
        stream_rfc6381_.clear();
        stream_parameters_ = {};
        { std::lock_guard codec_lock(codec_mutex_); observed_codec_.clear(); }
        keyframe_requested_.store(true, std::memory_order_release);
        profiler_.reset();
        blackbox_.reset();
        watchdog_ = std::make_unique<rt::ClinicalWatchdog>(blackbox_, watchdog_timeout_ms_,
            watchdog_test_stall_frames_, [this](void*, bool direct) {
                if (!direct) return model_->run();
                try { dml_->run(); }
                catch (const Ort::Exception&) {
                    // The decoded frame may already have been released. Rebuild
                    // from the next probe's input, not this timed-out frame.
                    dml_.reset();
                    throw;
                }
            });
        modality_detector_.reset();
        rt::TrackerOptions tracker_options;
        tracker_options.arena_half = true;
        tracker_options.fps = static_cast<float>(fps_);
        tracker_options.depth_model = config_.depth_model;
        tracker_options.kalman_track = kalman_track_;
        try {
            multi_tracker_ = {};
        tracker_ = std::make_unique<rt::OpticalFlowTracker>(width_, height_, tracker_options);
        } catch (const std::exception& e) {
            finish_media();
            return fail(RT_RC_ERR_RUNTIME, std::string("tracker/depth: ") + e.what());
        }
        tracker_->set_profiler(&profiler_);
        governor_ = rt::LoadGovernor{latency_target_ms_};
        try {
            refiner_ = std::make_unique<rt::AsyncRoiRefiner>(seg_model_, true, &profiler_);
        } catch (const std::exception& e) {
            finish_media();
            return fail(RT_RC_ERR_RUNTIME, std::string("Stage 2: ") + e.what());
        }
        try {
            miner_ = std::make_unique<rt::HardExampleMiner>(mine_dir_);
        } catch (const std::exception& error) {
            refiner_.reset();
            finish_media();
            return fail(RT_RC_ERR_RUNTIME, std::string("miner: ") + error.what());
        }
        frame_index_ = 0;
        calibrator_ = rt::ScaleCalibrator(forceps_span_mm_);
        injected_span_px_ = 0;
        dropped_ = 0;
        {
            std::lock_guard<std::mutex> publish_lock(publish_mutex_);
            publish_version_ = 0;
            bundle_exports_ = 0;
            acceleration_ = {};
            workflow_.reset();
            instrument_.reset();
            boundary_.reset();
            tracker_->set_boundary_uncertainty(0, -1);
            mosaic_.reset();
            photos_->reset();
            workflow_case_.clear();
            timeline_.clear();
            acceleration_.scheduling.spinning = config_.ort_spin;
            acceleration_.frontend.fused_frontend_active = fused_frontend_;
            schedule_ = {};
            last_poll_version_ = 0;
            last_packet_version_ = 0;
            latest_telemetry_ = {};
            latest_p9_ = {};
            latest_p10_ = {};
            latest_p11_ = {};
            latest_p12_ = {};
            latest_p13_ = {};
            latest_p13_.abr_target_bitrate_kbps = 1200;
            latest_p13_.osd_simd_active = osd_.simd_active();
            latest_quality_ = quality_scorer_.score();
            latest_gpu_active_ = false;
            latest_gpu_adapter_ = "cpu";
            latest_mode_ = "CPU-AVX2";
            export_case_.clear();
            packet_publish_version_ = 0;
            latest_p12_.bandpass_rms_dbfs = -120;
            export_frame_.release();
            export_tracks_.clear();
            export_telemetry_ = {};
            export_clinical_ = {};
            export_has_lesion_ = false;
            current_ = {};
            latest_tracks_.clear();
            latest_flows_.clear();
            latest_slot_ = view_slot_ = kFramePoolCount;
        }

        stop_requested_ = false;
        running_ = false;
        ended_ = false;
        errored_ = false;
        step_requests_ = 0;
        step_started_ = 0;
        step_completed_ = 0;
        step_wait_media_.clear();
        worker_queue_high_water_ = 0;
        set_error({});
        started_ = true;
        clip_control_.store(0u, std::memory_order_release);
        try {
            media_output_ = std::make_unique<rt::MediaOutputWorker>([this] {
                process_clip_requests();
                if (rtsp_server_) {
                    rtsp_server_->poll();
                    if (rtsp_server_->take_keyframe_request()) keyframe_requested_.store(true);
                }
                if (rtp_streamer_) {
                    rtp_streamer_->poll_rtcp();
                    const auto network = rtp_streamer_->stats();
                    std::lock_guard lock(publish_mutex_);
                    latest_p13_.rtcp_fraction_lost = network.rtcp_fraction_lost;
                    latest_p13_.rtcp_jitter_ms = network.rtcp_jitter_ms;
                    latest_p13_.rtcp_rr_received = network.rtcp_rr_received;
                    latest_p13_.abr_target_bitrate_kbps = network.abr_target_bitrate_kbps;
                }
            });
            worker_ = std::thread([this] { rt::guard_native_faults([this] { worker_loop(); }); });
        } catch (const std::exception& error) {
            started_ = false;
            miner_.reset();
            refiner_.reset();
            finish_media();
            return fail(RT_RC_ERR_RUNTIME,
                        std::string("failed to launch worker: ") + error.what());
        }
        return RT_RC_OK;
    }

    int32_t pause() {
        std::unique_lock<std::mutex> lock(control_mutex_);
        if (!started_) {
            return fail(RT_RC_ERR_STATE, "engine is not started");
        }
        running_ = false;
        if (network_input_) {
            reopen_requested_.store(true);
            media_reader_.request_interrupt();
        }
        control_cv_.notify_all();
        control_cv_.wait(lock, [this] { return !processing_ || stop_requested_; });
        return RT_RC_OK;
    }

    int32_t resume() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (!started_) {
            return fail(RT_RC_ERR_STATE, "engine is not started");
        }
        if (errored_) {
            return fail(RT_RC_ERR_RUNTIME, error_copy());
        }
        if (ended_) {
            return RT_RC_ENDED;
        }
        rebase_requested_.store(true);
        running_ = true;
        control_cv_.notify_all();
        return RT_RC_OK;
    }

    int32_t step(bool wait_media = true) {
        std::unique_lock<std::mutex> lock(control_mutex_);
        if (!started_) {
            return fail(RT_RC_ERR_STATE, "engine is not started");
        }
        if (errored_) {
            return fail(RT_RC_ERR_RUNTIME, error_copy());
        }
        if (ended_) {
            return RT_RC_ENDED;
        }
        step_wait_media_.push_back(wait_media);
        const std::uint64_t target = ++step_requests_;
        worker_queue_high_water_ = std::max(worker_queue_high_water_, step_requests_ - step_started_);
        control_cv_.notify_all();
        control_cv_.wait(lock, [this, target] {
            return step_completed_ >= target || stop_requested_ || ended_ || errored_;
        });
        if (errored_) {
            return fail(RT_RC_ERR_RUNTIME, error_copy());
        }
        if (ended_) {
            return RT_RC_ENDED;
        }
        if (step_completed_ < target) {
            return fail(RT_RC_ERR_STATE, "step was interrupted");
        }
        return RT_RC_OK;
    }

    int32_t stop() {
        stop_worker();
        std::lock_guard lock(control_mutex_);
        return errored_ ? RT_RC_ERR_RUNTIME : RT_RC_OK;
    }

    int32_t configure_media(const char* demuxer, const char* record_path) {
        std::lock_guard lock(lifecycle_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring media");
        if (!demuxer || !record_path ||
            (std::strcmp(demuxer, "ffmpeg") != 0 && std::strcmp(demuxer, "opencv") != 0)) {
            return fail(RT_RC_ERR_ARGUMENT, "demuxer must be ffmpeg or opencv");
        }
        demuxer_ = demuxer;
        record_mp4_path_ = record_path;
        return RT_RC_OK;
    }

    int32_t configure_p11(const char* domain, int burn, int loop, int timeout) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard lock(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P11");
        if (!domain || (burn != 0 && burn != 1) || (loop != 0 && loop != 1) ||
            timeout < 1 || timeout > 60000)
            return fail(RT_RC_ERR_ARGUMENT, "invalid P11 flags or I/O timeout");
        try { rt::AvSyncController::resolve(domain, false); }
        catch (const std::invalid_argument& e) { return fail(RT_RC_ERR_ARGUMENT, e.what()); }
        clock_domain_ = domain;
        { std::lock_guard runtime(runtime_mutex_); runtime_config_.burn_osd = burn; }
        live_loop_ = loop != 0;
        io_timeout_ms_ = timeout;
        return RT_RC_OK;
    }

    int32_t configure_p12(int pip, const char* destination, const char* sdp) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard lock(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P12");
        if (pip < -1 || pip > 1 || !destination || !sdp || (!*destination && *sdp))
            return fail(RT_RC_ERR_ARGUMENT, "invalid PiP or RTP configuration");
        { std::lock_guard runtime(runtime_mutex_); runtime_config_.pip_enabled = pip; }
        rtp_dst_ = destination;
        sdp_out_ = *destination && !*sdp ? "stream.sdp" : sdp;
        return RT_RC_OK;
    }

    int32_t configure_p13(int simd, int async, int port) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P13");
        if ((simd != 0 && simd != 1) || (async != 0 && async != 1) || port < 0 || port > 65535)
            return fail(RT_RC_ERR_ARGUMENT, "invalid P13 configuration");
        simd_enabled_ = simd != 0;
        async_media_ = async != 0;
        rtcp_port_ = port;
        osd_.set_simd_enabled(simd_enabled_);
        return RT_RC_OK;
    }

    int32_t configure_p23(int kalman, int fec) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P23");
        if ((kalman != 0 && kalman != 1) || (fec != 0 && (fec < 2 || fec > 32)))
            return fail(RT_RC_ERR_ARGUMENT, "invalid Kalman flag or FEC group size");
        kalman_track_ = kalman != 0;
        fec_group_ = fec;
        return RT_RC_OK;
    }

    int32_t configure_p24(int fused_frontend) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P24");
        if (fused_frontend != 0 && fused_frontend != 1)
            return fail(RT_RC_ERR_ARGUMENT, "fused_frontend must be 0 or 1");
        fused_frontend_ = fused_frontend != 0;
        return RT_RC_OK;
    }

    int32_t configure_p25(int privacy, int hud) {
        if (privacy < -1 || privacy > RT_PRIVACY_OFF || hud < -1 || hud > RT_HUD_CLASSIC)
            return fail(RT_RC_ERR_ARGUMENT, "invalid privacy mode or HUD style");
        std::lock_guard lock(runtime_mutex_);
        if (privacy >= 0) visuals_.privacy_mask_mode = privacy;
        if (hud >= 0) visuals_.hud_style_mode = hud;
        return RT_RC_OK;
    }

    int32_t configure_p26(int trail, int radar) {
        if (trail < -1 || trail > 1 || radar < -1 || radar > 1)
            return fail(RT_RC_ERR_ARGUMENT, "invalid HUD layer state");
        std::lock_guard lock(runtime_mutex_);
        if (trail >= 0) visuals_.hud_trail_active = trail;
        if (radar >= 0) visuals_.hud_radar_active = radar;
        return RT_RC_OK;
    }

    int32_t configure_p14(int port, int simd, const char* aux, const char* log) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P14");
        if (port < 0 || port > 65535 || (simd != 0 && simd != 1) || !aux || !log)
            return fail(RT_RC_ERR_ARGUMENT, "invalid P14 configuration");
        rtsp_port_ = port;
        yuv_simd_ = simd != 0;
        aux_video_ = aux;
        log_file_ = log;
        return RT_RC_OK;
    }

    int32_t configure_p15(const char* auth, const char* directory) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P15");
        if (!auth || !directory) return fail(RT_RC_ERR_ARGUMENT, "missing P15 configuration");
        const std::string_view credentials(auth);
        const auto colon = credentials.find(':');
        if ((!credentials.empty() && (colon == 0 || colon == std::string_view::npos || colon + 1 == credentials.size())) ||
            credentials.find_first_of("\r\n") != std::string_view::npos)
            return fail(RT_RC_ERR_ARGUMENT, "RTSP authentication requires nonempty user and password");
        rtsp_auth_ = auth;
        clip_dir_ = directory;
        return RT_RC_OK;
    }

    int32_t configure_p16(int timeout, const char* mapping) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P16");
        if (timeout < 1 || timeout > 86400 || !mapping)
            return fail(RT_RC_ERR_ARGUMENT, "invalid P16 timeout or mapping name");
        rtsp_timeout_sec_ = timeout;
        shm_name_ = mapping;
        return RT_RC_OK;
    }

    RtTelemetryP16 p16_snapshot(const RtTelemetryP13& p13, float confidence = -1) const {
        RtTelemetryP16 p16;
        // MSVC C1054: aggregate zero-initialization exceeds its nesting limit.
        std::memset(&p16, 0, sizeof(p16));
        p16.p15 = p15_snapshot(p13, confidence);
        {
            std::lock_guard lock(codec_mutex_);
            std::copy_n(observed_codec_.c_str(), std::min(observed_codec_.size(), sizeof(p16.avc_codec_string) - 1),
                        p16.avc_codec_string);
        }
        if (rtsp_server_) {
            const auto stats = rtsp_server_->stats();
            p16.rtsp_sessions_reaped = stats.rtsp_sessions_reaped;
            p16.rtcp_nack_received = stats.rtcp_nack_received;
            p16.rtp_retransmitted_packets = stats.rtp_retransmitted_packets;
        }
        if (rtp_streamer_) {
            const auto stats = rtp_streamer_->stats();
            p16.rtcp_nack_received += stats.rtcp_nack_received;
            p16.rtp_retransmitted_packets += stats.rtp_retransmitted_packets;
        }
        if (shm_sink_) p16.shm_frames_published = shm_sink_->frames_published();
        return p16;
    }

    int32_t configure_srtp(const char* key) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring SRTP");
        if (!key) return fail(RT_RC_ERR_ARGUMENT, "missing SRTP configuration");
        try {
            if (*key) { rt::SrtpCipher validation(key); }
            srtp_key_ = key;
            return RT_RC_OK;
        } catch (const std::invalid_argument&) {
            return fail(RT_RC_ERR_ARGUMENT, "SRTP requires a 30-byte hex or base64 master key and salt");
        }
    }

    int32_t configure_p20(const char* path, int32_t gpu_async) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P20");
        if ((path && !*path) || (gpu_async != 0 && gpu_async != 1))
            return fail(RT_RC_ERR_ARGUMENT, "invalid case store or gpu_async");
        try {
            auto store = rt::CaseSessionStore::open(path ? path : "data/cases_catalog.jsonl");
            std::lock_guard publish(publish_mutex_);
            if (store != cases_) export_frame_.release();
            cases_ = std::move(store);
            gpu_async_ = gpu_async != 0;
            return RT_RC_OK;
        } catch (const std::exception& e) { return fail(RT_RC_ERR_RUNTIME, e.what()); }
    }

    int32_t set_detect_interval(int32_t interval) {
        if (interval < 0 || interval > 3) return fail(RT_RC_ERR_ARGUMENT, "invalid detection interval");
        detect_interval_.store(interval);
        return RT_RC_OK;
    }

    int32_t configure_gpu_preprocess(const char* mode) {
        std::lock_guard lifecycle(lifecycle_mutex_);
        std::lock_guard control(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring GPU preprocessing");
        if (!mode || (std::strcmp(mode, "auto") && std::strcmp(mode, "d3d11") && std::strcmp(mode, "cpu")))
            return fail(RT_RC_ERR_ARGUMENT, "GPU preprocessing mode must be auto, d3d11 or cpu");
        gpu_preprocess_mode_ = mode;
        return RT_RC_OK;
    }

    // With no explicit frame tail, callers hold publish_mutex_. Media jobs carry
    // their own immutable observations, never a newer inference frame's score.
    RtTelemetryP19 p19_snapshot(const RtTelemetryP13& p13, float confidence = -1,
        int enhancement = -1, const rt::QualityScore* quality = nullptr,
        int gpu_active = -1, const char* adapter = nullptr) const {
        RtTelemetryP19 p19;
        std::memset(&p19, 0, sizeof(p19));
        p19.p18 = p18_snapshot(p13, confidence, enhancement);
        if (rtp_streamer_) {
            const auto stats = rtp_streamer_->stats();
            p19.srtcp_protected_packets += stats.srtcp_protected_packets;
            p19.srtcp_auth_failures += stats.srtcp_auth_failures;
        }
        if (rtsp_server_) {
            const auto stats = rtsp_server_->stats();
            p19.srtcp_protected_packets += stats.srtcp_protected_packets;
            p19.srtcp_auth_failures += stats.srtcp_auth_failures;
        }
        p19.gpu_preprocess_active = gpu_active < 0 ? latest_gpu_active_ : gpu_active;
        const char* name = adapter ? adapter : latest_gpu_adapter_.c_str();
        std::copy_n(name, std::min(std::strlen(name), sizeof(p19.gpu_adapter_name) - 1), p19.gpu_adapter_name);
        rt::write_quality_score(p19, quality ? *quality : latest_quality_);
        return p19;
    }

    RtTelemetryP20 p20_snapshot(const RtTelemetryP13& p13) const {
        auto p = rt::empty_p20();
        p.p19 = p19_snapshot(p13);
        latency_.snapshot(p.latency_ms);
        rt::set_p20_labels(p, cases_->active_id(), cases_->count(), latest_mode_);
        return p;
    }

    RtTelemetryP21 p21_snapshot(const RtTelemetryP13& p13) const {
        return {p20_snapshot(p13), acceleration_.skipped, acceleration_.reused,
                acceleration_.yuv_direct ? 1 : 0, detect_interval_.load()};
    }

    RtTelemetryP22 p22_snapshot(const RtTelemetryP13& p13) const {
        RtTelemetryP22 snapshot{p21_snapshot(p13), 0, 0, acceleration_.scheduling.aborted, config_.ort_spin ? 1 : 0};
        latency_.queue_wait(snapshot.queue_wait_p50_ms, snapshot.queue_wait_p95_ms);
        return snapshot;
    }

    RtTelemetryP23 p23_snapshot(const RtTelemetryP13& p13) const {
        const auto& stats = acceleration_.robustness;
        RtTelemetryP23 snapshot{p22_snapshot(p13), stats.glare_ratio, stats.artifact_suppressed_frames, 0, 0};
        if (rtp_streamer_) {
            const auto network = rtp_streamer_->stats();
            snapshot.fec_recovered_packets = network.fec_recovered_packets;
            snapshot.current_target_bitrate_kbps = network.current_target_bitrate_kbps;
        }
        return snapshot;
    }

    RtTelemetryP24 p24_snapshot(const RtTelemetryP13& p13) const {
        const auto& stats = acceleration_.frontend;
        return {p23_snapshot(p13), fused_frontend_ ? 1 : 0,
                stats.gray_plane_reused_frames, stats.blur_suppressed_frames};
    }

    RtTelemetryP26 p26_snapshot(const RtTelemetryP13& p13, bool current = false) const {
        auto stats = acceleration_.visuals;
        // Health acknowledges a pending update immediately; poll/packets describe
        // the rendered frame, not a later control request.
        if (current || !publish_version_) {
            std::lock_guard lock(runtime_mutex_);
            if (stats.privacy_mask_mode != visuals_.privacy_mask_mode) stats.privacy_masked_ratio = 0;
            stats.privacy_mask_mode = visuals_.privacy_mask_mode;
            stats.hud_style_mode = visuals_.hud_style_mode;
            stats.hud_trail_active = visuals_.hud_trail_active;
            stats.hud_radar_active = visuals_.hud_radar_active;
            if (!stats.hud_trail_active) stats.active_track_trail_len = 0;
        }
        return {{p24_snapshot(p13), stats.privacy_mask_mode, stats.hud_style_mode, stats.privacy_masked_ratio},
                stats.hud_trail_active, stats.hud_radar_active, stats.active_track_trail_len};
    }

    RtTelemetryP27 p27_snapshot(const RtTelemetryP13& p13, bool current = false) const {
        const auto& timing = p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base;
        const auto& stats = acceleration_.frame_prediction;
        return {p26_snapshot(p13, current), stats.kalman_cov_rx, stats.kalman_cov_ry,
                timing.last_infer_ms, timing.last_tracker_ms,
                stats.kalman_cov_angle_rad, stats.frame_infer_skipped};
    }

    RtTelemetryP28 p28_snapshot(const RtTelemetryP13& p13, bool current = false) const {
        const auto& sweep = acceleration_.sweep;
        return {p27_snapshot(p13, current), sweep.sweep_depth_mm, sweep.sweep_arc_length_px,
                sweep.uncovered_quadrant_mask, sweep.sweep_dx_px, sweep.sweep_dy_px};
    }

    RtTelemetryP30 p30_snapshot(const RtTelemetryP13& p13, bool current = false) const {
        const auto p29 = rt::with_safety(p28_snapshot(p13, current), acceleration_.safety);
        auto clinical = acceleration_.clinical;
        clinical.audit_chain_length = audit_.size();
        return rt::with_clinical(p29, clinical);
    }

    RtTelemetryP31 p31_snapshot(const RtTelemetryP13& p13, bool current = false) const {
        return rt::with_vessels(p30_snapshot(p13, current), acceleration_.clinical.vessels);
    }

    rt::WorkflowStats workflow_snapshot() const {
        if (workflow_case_ != cases_->active_id()) return {};
        auto current = acceleration_.workflow;
        current.autodoc_captured_count = photos_->count();
        return current;
    }

    RtTelemetryP35 p35_snapshot(const RtTelemetryP13& p13) const {
        const auto s = workflow_snapshot();
        return {p34_snapshot(p13), static_cast<int32_t>(s.phase), s.autodoc_captured_count, s.effective_withdrawal_sec};
    }

    rt::InstrumentStats instrument_snapshot() const {
        return workflow_case_ == cases_->active_id() ? acceleration_.clinical.instrument : rt::InstrumentStats{};
    }

    RtTelemetryP36 p36_snapshot(const RtTelemetryP13& p13) const {
        const auto t = instrument_snapshot();
        return {p35_snapshot(p13), t.tool_present, t.tool_interaction_active,
                t.tool_tip_x, t.tool_tip_y, t.tool_lesion_distance_mm};
    }

    rt::LumenStats lumen_snapshot() const {
        if (workflow_case_ == cases_->active_id()) return acceleration_.clinical.lumen;
        rt::LumenStats idle;
        idle.lumen_mt_enabled = mt_enabled_;
        return idle;
    }

    rt::BoundaryStats boundary_snapshot() const {
        return workflow_case_ == cases_->active_id() ? acceleration_.clinical.boundary : rt::BoundaryStats{};
    }

    rt::OdometryStats odometry_snapshot() const {
        return workflow_case_ == cases_->active_id() ? acceleration_.clinical.odometry : rt::OdometryStats{};
    }

    rt::MultiLesionStats multi_snapshot() const {
        if (publish_version_ && workflow_case_ == cases_->active_id()) return acceleration_.clinical.multi;
        return {safety_first_.load()};
    }

    RtTelemetryP41 p41_snapshot(const RtTelemetryP13& p13) const {
        const auto s = multi_snapshot();
        return {p40_snapshot(p13), s.safety_first_active, s.active_lesion_count, s.small_lesion_rescued_count, 0};
    }

    int32_t configure_safety_first(int enabled) {
        if (enabled != 0 && enabled != 1) return RT_RC_ERR_ARGUMENT;
        safety_first_.store(enabled != 0);
        return RT_RC_OK;
    }

    RtTelemetryP40 p40_snapshot(const RtTelemetryP13& p13) const {
        const auto o = odometry_snapshot();
        return {p39_snapshot(p13), o.odom_lcc_gain, o.odom_radial_offset_mm, o.odom_damped_steps, bundle_exports_};
    }

    RtTelemetryP39 p39_snapshot(const RtTelemetryP13& p13) const {
        const auto s = boundary_snapshot();
        return {p38_snapshot(p13), s.boundary_uncertainty_score, s.contour_uncertainty_mm, s.size_risk_tier, 0};
    }

    int32_t configure_boundary_adaptation(int enabled) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if (enabled != 0 && enabled != 1) return RT_RC_ERR_ARGUMENT;
        boundary_adaptive_ = enabled != 0;
        return RT_RC_OK;
    }

    int32_t configure_odom_damping(int enabled) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if (enabled != 0 && enabled != 1) return RT_RC_ERR_ARGUMENT;
        odom_damping_ = enabled != 0;
        return RT_RC_OK;
    }

    RtTelemetryP38 p38_snapshot(const RtTelemetryP13& p13) const {
        const auto& stats = acceleration_.clinical.specular;
        return {p37_snapshot(p13), stats.active ? 1 : 0, stats.pixels, stats.ms};
    }

    int32_t configure_specular_restore(int enabled) {
        if (enabled != 0 && enabled != 1) return RT_RC_ERR_ARGUMENT;
        specular_enabled_.store(enabled != 0);
        return RT_RC_OK;
    }

    RtTelemetryP37 p37_snapshot(const RtTelemetryP13& p13) const {
        const auto s = lumen_snapshot();
        return {p36_snapshot(p13), s.lumen_coverage_pct, s.lumen_keyframes_count,
                s.phenotype.paris_class_code, s.phenotype.nice_class_code};
    }

    std::string photodoc_json() {
        rt::WorkflowStats stats;
        std::vector<rt::PhaseStart> timeline;
        rt::PhotoSnapshot gallery;
        {
            std::lock_guard publish(publish_mutex_);
            if (workflow_case_ == cases_->active_id()) {
                stats = acceleration_.workflow;
                timeline = timeline_;
                gallery = photos_->snapshot();
            }
        }
        return gallery.json(stats, timeline);
    }

    void reset_photodoc() {
        std::lock_guard publish(publish_mutex_);
        photos_->reset();
        acceleration_.workflow.autodoc_captured_count = 0;
    }

    RtTelemetryP34 p34_snapshot(const RtTelemetryP13& p13) const {
        const auto& s = acceleration_.optics;
        return {p33_snapshot(p13), s.lumen_center_x, s.lumen_center_y, s.lumen_confidence, s.optics_comp_ms};
    }

    RtTelemetryP33 p33_snapshot(const RtTelemetryP13& p13) const {
        const auto s = igtl_.stats();
        return {p32_snapshot(p13), s.clients, s.port, s.packets, s.bytes};
    }

    RtTelemetryP32 p32_snapshot(const RtTelemetryP13& p13, bool current = false) const {
        return rt::with_memory(p31_snapshot(p13, current), acceleration_.clinical.events, acceleration_.memory);
    }

    std::optional<rt::ClinicalReport> clinical_report_snapshot() {
        std::lock_guard lock(publish_mutex_);
        return clinical_report_locked();
    }

    std::optional<rt::ClinicalReport> clinical_report_locked() {
        if (export_frame_.empty() || cases_->active_id() != export_case_) return std::nullopt;
        // SC keeps the last lesion keyframe. Structured reports follow the current
        // published frame, including loss of a measurement or watchdog bypass.
        rt::ClinicalReport report;
        report.nominal_distance = export_nominal_;
        report.frame_index = latest_p10_.p9.p8.p7.p6.p5.p4.p2.qc.base.frame_index;
        report.frame_width = width_;
        report.frame_height = height_;
        report.pts_us = latest_p10_.p9.p8.pts_us;
        report.physical = latest_p10_.p9.p8.p7.p6.p5.physical;
        report.refinement = latest_p10_.p9.p8.p7.p6.p5.p4.p2.refinement;
        report.morphology = acceleration_.clinical.morphology;
        report.vessels = acceleration_.clinical.vessels;
        report.events = acceleration_.clinical.events;
        report.optics = acceleration_.optics;
        report.workflow = workflow_snapshot();
        if (instrument_enabled_ && !acceleration_.safety.bypass_active) report.instrument = instrument_snapshot();
        report.lumen = lumen_snapshot();
        report.specular = acceleration_.clinical.specular;
        report.boundary = boundary_snapshot();
        report.multi = multi_snapshot();
        report.timeline = timeline_;
        report.clinical_interlock_active = acceleration_.clinical.clinical_interlock_active;
        report.audit_chain_length = audit_.size();
        return report;
    }

    RtTelemetryP18 p18_snapshot(const RtTelemetryP13& p13, float confidence = -1,
                               int enhancement = -1) const {
        RtTelemetryP18 p18;
        std::memset(&p18, 0, sizeof(p18));
        p18.p17 = p17_snapshot(p13, confidence, enhancement);
        p18.hls_variant_count = hls_variant_count_.load();
        p18.srtp_active = !srtp_key_.empty() && (rtp_streamer_ || rtsp_server_);
        if (rtp_streamer_) {
            const auto stats = rtp_streamer_->stats();
            p18.srtp_protected_packets += stats.srtp_protected_packets;
            p18.srtp_auth_failures += stats.srtp_auth_failures;
        }
        if (rtsp_server_) {
            const auto stats = rtsp_server_->stats();
            p18.srtp_protected_packets += stats.srtp_protected_packets;
            p18.srtp_auth_failures += stats.srtp_auth_failures;
        }
        return p18;
    }

    int32_t set_vascular_enhancement(const char* mode) {
        try {
            vascular_mode_.store(static_cast<int>(rt::parse_vascular_enhancement_mode(mode)),
                                 std::memory_order_release);
            return RT_RC_OK;
        } catch (const std::invalid_argument& error) {
            return fail(RT_RC_ERR_ARGUMENT, error.what());
        }
    }

    RtTelemetryP17 p17_snapshot(const RtTelemetryP13& p13, float confidence = -1,
                               int enhancement = -1) const {
        RtTelemetryP17 p17;
        std::memset(&p17, 0, sizeof(p17));
        p17.p16 = p16_snapshot(p13, confidence);
        p17.hls_active_segments = hls_active_segments_.load();
        p17.hls_sequence = hls_sequence_.load();
        p17.vascular_enhance_active = enhancement < 0 ? vascular_enhance_active_.load() : enhancement;
        p17.cold_start_first_frame_ms = cold_start_first_frame_ms_.load();
        return p17;
    }

    int32_t get_hls_resource(const char* name, RtPacketView* view) {
        if (!name || !view) return fail(RT_RC_ERR_ARGUMENT, "missing HLS resource name or view");
        *view = {};
        std::lock_guard borrow(hls_borrow_mutex_);
        hls_borrowed_.reset();
        const std::string_view resource(name);
        auto leaf = resource;
        if (leaf.starts_with("high/")) leaf.remove_prefix(5);
        else if (leaf.starts_with("low/")) leaf.remove_prefix(4);
        const bool manifest = resource == "master.m3u8" || leaf == "stream.m3u8" || leaf == "init.mp4";
        bool segment = leaf.size() > 8 && leaf.starts_with("seg_") && leaf.ends_with(".m4s");
        if (segment) {
            const auto digits = leaf.substr(4, leaf.size() - 8);
            segment = digits.size() <= 20 && std::all_of(digits.begin(), digits.end(),
                [](char c) { return c >= '0' && c <= '9'; });
        }
        if (!manifest && !segment) return fail(RT_RC_ERR_ARGUMENT, "invalid HLS resource name");
        std::shared_ptr<const std::vector<std::uint8_t>> bytes;
        {
            // Only retain an immutable resource under the producer lock. HTTP
            // copies happen after this call, never while the muxer is locked.
            std::lock_guard producer(hls_mutex_);
            if (hls_muxer_) bytes = hls_muxer_->shared_resource(resource);
        }
        if (!bytes || bytes->empty()) return fail(manifest ? RT_RC_ERR_STATE : RT_RC_ERR_ARGUMENT,
            manifest ? "HLS output is not ready" : "HLS segment is unavailable");
        if (bytes->size() > INT32_MAX) return fail(RT_RC_ERR_RUNTIME, "HLS resource exceeds ABI size limit");
        hls_borrowed_ = std::move(bytes);
        *view = {hls_borrowed_->data(), static_cast<int32_t>(hls_borrowed_->size()), 0, 0};
        return RT_RC_OK;
    }

    int32_t update_runtime_config(const RtRuntimeConfig* patch) {
        if (!patch) return fail(RT_RC_ERR_ARGUMENT, "runtime configuration is null");
        std::lock_guard runtime(runtime_mutex_);
        if (!rt::merge_runtime_config(runtime_config_, *patch))
            return fail(RT_RC_ERR_ARGUMENT, "invalid runtime confidence, ABR bounds or flags");
        audit_.append("runtime_config_changed", "validated runtime patch");
        return RT_RC_OK;
    }

    int32_t trigger_event_clip() {
        std::lock_guard control(control_mutex_);
        if (!started_ || ended_ || errored_ || stop_requested_ || clip_dir_.empty())
            return fail(RT_RC_ERR_STATE, "event clips require an active engine and clip directory");
        std::lock_guard pending(clip_mutex_);
        manual_case_ = cases_->active_id();
        auto request = clip_control_.load(std::memory_order_acquire);
        while (!(request & 2u)) {
            if (clip_control_.compare_exchange_weak(request, request | 1u,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                audit_.append("event_clip_triggered", "manual request");
                return RT_RC_OK;
            }
        }
        return fail(RT_RC_ERR_STATE, "event clip output is closing");
    }

    RtRuntimeConfig runtime_snapshot(rt::VisualStats* visuals = nullptr) const {
        std::lock_guard runtime(runtime_mutex_);
        if (visuals) *visuals = visuals_;
        return runtime_config_;
    }

    RtTelemetryP15 p15_snapshot(const RtTelemetryP13& p13, float confidence = -1) const {
        RtTelemetryP15 p15{};
        p15.p14 = p14_snapshot(p13);
        p15.active_conf_threshold = confidence >= 0 ? confidence : active_conf_threshold_.load();
        if (rtsp_server_) {
            const auto stats = rtsp_server_->stats();
            p15.rtsp_tcp_sessions = stats.tcp_sessions;
            p15.rtsp_udp_sessions = stats.udp_sessions;
            p15.rtsp_audio_packets_sent = stats.audio_packets_sent;
        }
        if (clip_recorder_) {
            const auto stats = clip_recorder_->stats();
            p15.clips_saved_count = stats.clips_saved_count;
            std::copy_n(stats.latest_path.c_str(), std::min(stats.latest_path.size(), sizeof(p15.latest_clip_path) - 1),
                        p15.latest_clip_path);
        }
        return p15;
    }

    RtTelemetryP14 p14_snapshot(const RtTelemetryP13& p13) const {
        RtTelemetryP14 p14{};
        p14.p13 = p13;
        if (rtsp_server_) {
            const auto stats = rtsp_server_->stats();
            p14.rtsp_port = stats.port;
            p14.rtsp_active_sessions = stats.active_sessions;
        }
        p14.yuv_simd_active = yuv_simd_active_.load();
        p14.aux_stream_active = aux_stream_active_.load();
        if (logger_) {
            const auto stats = logger_->stats();
            p14.log_dropped_entries = stats.dropped_entries;
            p14.log_queue_depth = stats.queue_depth;
            p14.log_queue_high_water = stats.queue_high_water;
        }
        return p14;
    }

    const char* health() {
        thread_local std::string result;
        std::lock_guard control(control_mutex_);
        std::lock_guard publish(publish_mutex_);
        auto p13 = latest_p13_;
        auto& snapshot = p13.p12;
        if (media_output_) {
            const auto queue = media_output_->stats();
            p13.encode_queue_depth = queue.queue_depth;
            p13.encode_dropped_frames = queue.dropped_frames;
            p13.async_encode_ms = queue.async_encode_ms;
        }
        snapshot.working_set_mb = rt::process_working_set_mb();
        snapshot.worker_busy = processing_;
        snapshot.worker_queue_depth = step_requests_ - step_started_;
        snapshot.worker_queue_high_water = worker_queue_high_water_;
        snapshot.pip_enabled = rt::runtime_pip_enabled(runtime_snapshot());
        const auto a = audio_.stats();
        fill_audio_health(snapshot, a);
        const char* state = errored_ ? "error" : !started_ ? (stop_requested_ ? "stopped" : "idle") :
            ended_ ? "ended" : running_ ? "running" : "paused";
        auto optics = acceleration_.optics;
        const auto requested = optics_config_.load();
        optics.enabled = requested.enabled;
        optics.strength = requested.strength;
        result = rt::navigation_health(p32_snapshot(p13, true), state, igtl_.stats(), publish_version_, optics, workflow_snapshot(), instrument_snapshot(), lumen_snapshot(),
                                       acceleration_.clinical.specular, specular_enabled_.load(), boundary_snapshot(),
                                       odometry_snapshot(), bundle_exports_, multi_snapshot(), safety_first_.load());
        return result.c_str();
    }

    int32_t export_dicom_sc(const char* path) {
        if (!path || !*path) return fail(RT_RC_ERR_ARGUMENT, "DICOM output path is empty");
        cv::Mat source;
        std::shared_ptr<rt::CaseSessionStore> store;
        std::string owner;
        auto telemetry = rt::empty_p20();
        auto& p10 = telemetry.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10;
        std::vector<RtTrackInfo> tracks;
        rt::SpatialHud spatial;
        bool limited = false;
        {
            std::lock_guard lock(publish_mutex_);
            if (export_frame_.empty()) return fail(RT_RC_ERR_STATE, "DICOM export requires a frame");
            // Published export frames are immutable, so retaining the Mat ref is
            // sufficient to survive the producer replacing its cache.
            source = export_frame_;
            owner = export_case_;
            store = cases_;
            p10 = export_telemetry_;
            rt::write_quality_score(telemetry.p19, latest_quality_);
            latency_.snapshot(telemetry.latency_ms);
            rt::set_p20_labels(telemetry, owner, store->count(), latest_mode_);
            tracks = export_tracks_;
            spatial = export_spatial_;
            limited = export_clinical_.clinical_interlock_active;
        }
        try {
            rt::VisualStats visuals;
            runtime_snapshot(&visuals);
            rt::OsdCompositor compositor;
            compositor.set_visual_modes(visuals.privacy_mask_mode, visuals.hud_style_mode);
            cv::Mat annotated;
            compositor.render_into(source, annotated, p10, tracks, true, true, &spatial);
            if (limited) rt::OsdCompositor::draw_interlock(annotated);
            const auto bytes = rt::DicomWriter::encode(annotated, telemetry);
            std::ofstream output(rt::utf8_path(path), std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot open DICOM output");
            output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            output.close();
            if (!output) throw std::runtime_error("cannot write DICOM output");
            store->add_dicom(owner, path);
            audit_.append("dicom_sc_exported", "Secondary Capture");
            return RT_RC_OK;
        } catch (const std::exception& e) { return fail(RT_RC_ERR_RUNTIME, e.what()); }
    }

    std::vector<std::uint8_t> clinical_bundle() {
        std::optional<rt::ClinicalReport> report;
        rt::PhotoSnapshot photos;
        rt::OdometryStats odom;
        std::vector<rt::AuditEntry> audit;
        {
            std::lock_guard lock(publish_mutex_);
            report = clinical_report_locked();
            if (!report || workflow_case_ != export_case_) return {};
            odom = acceleration_.clinical.odometry;
            photos = photos_->snapshot();
            audit = audit_.snapshot();
            report->audit_chain_length = audit.size();
        }
        // Encode the immutable snapshot outside the publisher lock. The export
        // event belongs to the next snapshot so there is no circular digest.
        auto bytes = rt::encode_clinical_bundle(*report, photos, audit, odom);
        audit_.append("clinical_bundle_exported", {reinterpret_cast<const char*>(bytes.data()), bytes.size()});
        {
            std::lock_guard lock(publish_mutex_);
            if (bundle_exports_ < UINT32_MAX) ++bundle_exports_;
            acceleration_.clinical.clinical_bundle_exports = bundle_exports_;
        }
        return bytes;
    }

    std::vector<std::uint8_t> dicom_sr() {
        const auto report = clinical_report_snapshot();
        return report ? rt::encode_dicom_sr(*report) : std::vector<std::uint8_t>{};
    }

    void record_sr(const std::vector<std::uint8_t>& bytes) {
        audit_.append("dicom_sr_exported", {reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    }

    int32_t export_dicom_sr(const char* path) {
        if (!path || !*path) return fail(RT_RC_ERR_ARGUMENT, "DICOM SR output path is empty");
        try {
            const auto bytes = dicom_sr();
            if (bytes.empty()) return fail(RT_RC_ERR_STATE, "DICOM SR export requires a frame");
            std::ofstream output(rt::utf8_path(path), std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot open DICOM SR output");
            output.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            output.close();
            if (!output) throw std::runtime_error("cannot write DICOM SR output");
            record_sr(bytes);
            return RT_RC_OK;
        } catch (const std::exception& e) { return fail(RT_RC_ERR_RUNTIME, e.what()); }
    }

    const char* fhir_bundle_json() {
        thread_local std::string result;
        try {
            const auto report = clinical_report_snapshot();
            if (!report) return nullptr;
            result = rt::encode_fhir_bundle(*report);
            audit_.append("fhir_exported", result);
            return result.c_str();
        } catch (...) { return nullptr; }
    }

    const char* audit_verify_json() const {
        thread_local std::string result;
        result = audit_.verify_json();
        return result.c_str();
    }

    int32_t configure_audio(const char* source, int muted) {
        std::lock_guard lock(lifecycle_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring audio");
        if (!source || (std::strcmp(source, "auto") && std::strcmp(source, "wasapi") &&
                        std::strcmp(source, "synthetic") && std::strcmp(source, "off")) ||
            (muted != 0 && muted != 1)) {
            return fail(RT_RC_ERR_ARGUMENT, "invalid audio source or mute flag");
        }
        audio_source_ = source;
        return set_audio_muted(muted);
    }

    int32_t set_audio_muted(int muted) {
        if (muted != 0 && muted != 1) return fail(RT_RC_ERR_ARGUMENT, "mute must be 0 or 1");
        audio_muted_.store(muted != 0);
        audio_.set_muted(muted != 0);
        return RT_RC_OK;
    }

    int32_t configure_p7(const char* mode, const char* directory) {
        std::lock_guard lock(lifecycle_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before configuring P7");
        if (!mode || !directory) return fail(RT_RC_ERR_ARGUMENT, "missing P7 configuration");
        try {
            phi_mode_ = rt::parse_phi_mode(mode);
            mine_dir_ = directory;
            return RT_RC_OK;
        } catch (const std::invalid_argument& e) { return fail(RT_RC_ERR_ARGUMENT, e.what()); }
    }

    rt::MiningStats mining_stats() {
        std::lock_guard lock(lifecycle_mutex_);
        return miner_ ? miner_->stats() : rt::MiningStats{};
    }

    int32_t configure_stage2(const char* path, double target_ms) {
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (started_ && (running_ || processing_ || step_requests_ != step_completed_)) {
            return fail(RT_RC_ERR_STATE, "pause before configuring Stage 2");
        }
        if (!path || !std::isfinite(target_ms) || target_ms <= 0) {
            return fail(RT_RC_ERR_ARGUMENT, "invalid Stage 2 path or latency target");
        }
        if (started_) {
            try {
                refiner_ = std::make_unique<rt::AsyncRoiRefiner>(path, true, &profiler_);
            } catch (const std::exception& error) {
                return fail(RT_RC_ERR_RUNTIME, error.what());
            }
            governor_ = rt::LoadGovernor{target_ms};
        }
        seg_model_ = path;
        latency_target_ms_ = target_ms;
        return RT_RC_OK;
    }

    int32_t set_forceps_span(float mm) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before changing forceps span");
        if (!std::isfinite(mm) || mm <= 0) return fail(RT_RC_ERR_ARGUMENT, "invalid forceps span");
        forceps_span_mm_ = mm;
        return RT_RC_OK;
    }

    int32_t configure_camera_intrinsics(double fx, double fy, double cx, double cy,
                                        double k1, double k2, double working_distance_mm) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (started_) return fail(RT_RC_ERR_STATE, "stop before changing camera intrinsics");
        if ((fx < 0 || fy < 0 || working_distance_mm < 0) ||
            !std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy) ||
            !std::isfinite(k1) || !std::isfinite(k2) || !std::isfinite(working_distance_mm) ||
            ((fx == 0 || fy == 0 || working_distance_mm == 0) &&
             (fx != 0 || fy != 0 || cx != 0 || cy != 0 || k1 != 0 || k2 != 0 || working_distance_mm != 0))) {
            return fail(RT_RC_ERR_ARGUMENT, "invalid camera intrinsics");
        }
        camera_intrinsics_ = {fx, fy, cx, cy, k1, k2, working_distance_mm};
        return RT_RC_OK;
    }

    int32_t inject_span(float px) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (!started_ || running_ || processing_ || step_requests_ != step_completed_ || ended_) {
            return fail(RT_RC_ERR_STATE, "inject before a paused step");
        }
        if (!std::isfinite(px) || px <= 0) return fail(RT_RC_ERR_ARGUMENT, "invalid span in pixels");
        injected_span_px_ = px;
        return RT_RC_OK;
    }

    std::unique_ptr<rt::DmlBinding> bind_dml(Model& model) {
        if (!config_.io_binding || !gpu_async_ || !model.runtime.dml || !gpu_preprocessor_ ||
            !gpu_preprocessor_->active()) return {};
        auto binding = std::make_unique<rt::DmlBinding>();
        if (!binding->init(model.runtime, *gpu_preprocessor_, kModelSize, model.input_name.c_str(),
                           model.output_name.c_str(), model.output_value)) return {};
        return binding;
    }

    int32_t set_model(const char* path) {
        std::lock_guard<std::mutex> lock(control_mutex_);
        if (!path || !*path) {
            return fail(RT_RC_ERR_ARGUMENT, "model path is empty");
        }
        if (started_ && (running_ || processing_ || step_requests_ != step_completed_)) {
            return fail(RT_RC_ERR_STATE, "pause before switching models");
        }
        try {
            if (watchdog_) watchdog_->drain();
            auto replacement = std::make_unique<Model>(env_, path, config_);
            // IoBinding borrows this model's session and output. Release it
            // before replacing either; a failed model load keeps both intact.
            dml_ = started_ ? bind_dml(*replacement) : nullptr;
            model_ = std::move(replacement);
            schedule_ = {};
        } catch (const std::exception& error) {
            return fail(RT_RC_ERR_RUNTIME, error.what());
        }
        std::lock_guard<std::mutex> publish_lock(publish_mutex_);
        last_packet_version_ = packet_publish_version_;
        keyframe_requested_.store(true, std::memory_order_release);
        return RT_RC_OK;
    }

    const char* active_ep() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        return model_->runtime.active_ep;
    }

    const char* ep_device_label() {
        std::lock_guard<std::mutex> lock(control_mutex_);
        thread_local std::string label;
        label = model_->runtime.device_label;
        return label.c_str();
    }

    int32_t set_stream_codec(const char* codec) {
        if (!codec || (std::strcmp(codec, "h264") != 0 && std::strcmp(codec, "mjpeg") != 0)) {
            return fail(RT_RC_ERR_ARGUMENT, "stream codec must be h264 or mjpeg");
        }
        const std::uint64_t mode = std::strcmp(codec, "mjpeg") == 0 ? 1 : 0;
        auto old = stream_control_.load(std::memory_order_relaxed);
        while (!stream_control_.compare_exchange_weak(old, ((old + 2) & ~std::uint64_t{1}) | mode,
                std::memory_order_release, std::memory_order_relaxed)) {}
        return RT_RC_OK;
    }

    int32_t request_keyframe() {
        keyframe_requested_.store(true, std::memory_order_release);
        return RT_RC_OK;
    }

    int32_t set_jpeg_quality(int quality) {
        if (quality < 1 || quality > 100) {
            return fail(RT_RC_ERR_ARGUMENT, "JPEG quality must be in [1, 100]");
        }
        jpeg_quality_.store(quality);
        return RT_RC_OK;
    }

    int32_t set_optical_modality_mode(const char* mode) {
        try {
            const auto parsed = rt::parse_optical_modality_mode(mode);
            modality_mode_.store(static_cast<int>(parsed), std::memory_order_release);
            return RT_RC_OK;
        } catch (const std::exception& error) {
            return fail(RT_RC_ERR_ARGUMENT, error.what());
        }
    }

    int32_t export_perfetto_trace(const char* path) {
        if (path == nullptr || !*path) {
            return fail(RT_RC_ERR_ARGUMENT, "Perfetto trace path is empty");
        }
        try {
            profiler_.export_chrome_trace_json(path);
            return RT_RC_OK;
        } catch (const std::exception& error) {
            return fail(RT_RC_ERR_RUNTIME, error.what());
        }
    }

    int32_t configure_optics(int enabled, float strength) {
        if ((enabled != 0 && enabled != 1) || !(strength >= 0 && strength <= 1))
            return RT_RC_ERR_ARGUMENT;
        optics_config_.store({enabled != 0, strength});
        return RT_RC_OK;
    }

    int32_t configure_lumen_mt(int enabled) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if (enabled != 0 && enabled != 1) return RT_RC_ERR_ARGUMENT;
        mt_enabled_ = enabled != 0;
        return RT_RC_OK;
    }

    int32_t configure_instrument_guard(int enabled) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if (enabled != 0 && enabled != 1) return RT_RC_ERR_ARGUMENT;
        instrument_enabled_ = enabled != 0;
        return RT_RC_OK;
    }

    int32_t configure_igtl(int port) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if (port < -1 || port > 65535) return RT_RC_ERR_ARGUMENT;
        igtl_port_ = port;
        return RT_RC_OK;
    }

    int32_t configure_polyp_memory(int enabled, int lost_frames) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if ((enabled != 0 && enabled != 1) || lost_frames < 1) return RT_RC_ERR_ARGUMENT;
        polyp_memory_ = rt::PolypMemoryTracker(enabled != 0, lost_frames);
        return RT_RC_OK;
    }

    int32_t configure_watchdog(int timeout_ms, int stall_frames) {
        std::lock_guard lock(control_mutex_);
        if (started_) return RT_RC_ERR_STATE;
        if (timeout_ms < 1 || timeout_ms > 60000 || stall_frames < 0) return RT_RC_ERR_ARGUMENT;
        watchdog_timeout_ms_ = timeout_ms;
        watchdog_test_stall_frames_ = stall_frames;
        return RT_RC_OK;
    }

    const char* chrome_trace_json() const {
        thread_local std::string json;
        json = blackbox_.chrome_json();
        return json.c_str();
    }

    const char* perfetto_trace_json() const {
        thread_local std::string json;
        json = profiler_.export_chrome_trace_json();
        return json.c_str();
    }

    int32_t poll_latest_packet(RtPacketView* packet) {
        if (!packet) {
            return fail(RT_RC_ERR_ARGUMENT, "packet pointer is null");
        }
        std::lock_guard<std::mutex> lock(control_mutex_);
        std::lock_guard<std::mutex> publish_lock(publish_mutex_);
        if (last_packet_version_ == packet_publish_version_) {
            if (errored_) return RT_RC_ERR_RUNTIME;
            return ended_ ? RT_RC_ENDED : RT_RC_OK;
        }
        std::swap(latest_packet_, borrowed_packet_);
        *packet = borrowed_packet_.view();
        last_packet_version_ = packet_publish_version_;
        return RT_RC_NEW_FRAME;
    }

    int32_t poll_latest(RtTelemetry* telemetry, RtTrackInfo* tracks,
                        int32_t track_capacity, int32_t* track_count,
                        RtFlowVec* flow_vectors, int32_t flow_capacity,
                        int32_t* flow_count, uint8_t* bgr_frame,
                        int32_t bgr_bytes, RtFrameView* view = nullptr,
                        RtTelemetryEx* extended = nullptr,
                        RtRefinement* refinement = nullptr, RtRadar* radar = nullptr,
                        RtPhysicalSize* physical = nullptr, RtTelemetryP6* p6 = nullptr,
                        RtTelemetryP7* p7 = nullptr, RtTelemetryP8* p8 = nullptr,
                        RtTelemetryP9* p9 = nullptr, RtTelemetryP10* p10 = nullptr,
                        RtTelemetryP11* p11 = nullptr, RtTelemetryP12* p12 = nullptr,
                        RtTelemetryP13* p13 = nullptr, RtTelemetryP14* p14 = nullptr,
                        RtTelemetryP15* p15 = nullptr, RtTelemetryP16* p16 = nullptr,
                        RtTelemetryP17* p17 = nullptr, RtTelemetryP18* p18 = nullptr,
                        RtTelemetryP19* p19 = nullptr, RtTelemetryP20* p20 = nullptr,
                        RtTelemetryP21* p21 = nullptr, RtTelemetryP22* p22 = nullptr,
                        RtTelemetryP23* p23 = nullptr, RtTelemetryP24* p24 = nullptr,
                        RtTelemetryP25* p25 = nullptr, RtTelemetryP26* p26 = nullptr,
                        RtTelemetryP27* p27 = nullptr, RtTelemetryP28* p28 = nullptr, RtTelemetryP29* p29 = nullptr,
                        RtTelemetryP30* p30 = nullptr, RtTelemetryP31* p31 = nullptr,
                        RtTelemetryP32* p32 = nullptr, RtTelemetryP33* p33 = nullptr,
                        RtTelemetryP34* p34 = nullptr, RtTelemetryP35* p35 = nullptr,
                        RtTelemetryP36* p36 = nullptr, RtTelemetryP37* p37 = nullptr,
                        RtTelemetryP38* p38 = nullptr, RtTelemetryP39* p39 = nullptr,
                        RtTelemetryP40* p40 = nullptr, RtTelemetryP41* p41 = nullptr) {
        if (telemetry == nullptr) {
            return fail(RT_RC_ERR_ARGUMENT, "telemetry pointer is null");
        }
        if (track_capacity < 0 || flow_capacity < 0 || bgr_bytes < 0) {
            return fail(RT_RC_ERR_ARGUMENT, "buffer capacity is negative");
        }
        if ((track_capacity && !tracks) || (flow_capacity && !flow_vectors) ||
            (bgr_bytes && !bgr_frame)) {
            return fail(RT_RC_ERR_ARGUMENT, "non-zero capacity requires a buffer");
        }
        std::lock_guard<std::mutex> control_lock(control_mutex_);
        std::lock_guard<std::mutex> lock(publish_mutex_);
        if (publish_version_ == last_poll_version_) {
            if (p41) *p41 = p41_snapshot(latest_p13_);
            else if (p40) *p40 = p40_snapshot(latest_p13_);
            else if (p39) *p39 = p39_snapshot(latest_p13_);
            else if (p38) *p38 = p38_snapshot(latest_p13_);
            else if (p37) *p37 = p37_snapshot(latest_p13_);
            else if (p36) *p36 = p36_snapshot(latest_p13_);
            else if (p35) *p35 = p35_snapshot(latest_p13_);
            else if (p34) *p34 = p34_snapshot(latest_p13_);
            else if (p33) *p33 = p33_snapshot(latest_p13_);
            else if (p32) *p32 = p32_snapshot(latest_p13_);
            else if (p31) *p31 = p31_snapshot(latest_p13_);
            else if (p30) *p30 = p30_snapshot(latest_p13_);
            else if (p29) *p29 = rt::with_safety(p28_snapshot(latest_p13_), acceleration_.safety);
            else if (p28) *p28 = p28_snapshot(latest_p13_);
            else if (p27) *p27 = p27_snapshot(latest_p13_);
            else if (p26) *p26 = p26_snapshot(latest_p13_);
            else if (p25) *p25 = p26_snapshot(latest_p13_).p25;
            else if (p24) *p24 = p24_snapshot(latest_p13_);
            else if (p23) *p23 = p23_snapshot(latest_p13_);
            else if (p22) *p22 = p22_snapshot(latest_p13_);
            else if (p21) *p21 = p21_snapshot(latest_p13_);
            else if (p20) *p20 = p20_snapshot(latest_p13_);
            else if (p19) *p19 = p19_snapshot(latest_p13_);
            else if (p18) *p18 = p18_snapshot(latest_p13_);
            else if (p17) *p17 = p17_snapshot(latest_p13_);
            else if (p16) *p16 = p16_snapshot(latest_p13_);
            else if (p15) *p15 = p15_snapshot(latest_p13_);
            else if ((ended_ || errored_) && p14) *p14 = p14_snapshot(latest_p13_);
            else if ((ended_ || errored_) && p13) *p13 = latest_p13_;
            else if ((ended_ || errored_) && p12) *p12 = latest_p12_;
            else if ((ended_ || errored_) && p11) *p11 = latest_p11_;
            else if ((ended_ || errored_) && p10) *p10 = latest_p10_;
            else if ((ended_ || errored_) && p9) *p9 = latest_p9_;
            else if ((ended_ || errored_) && p8) *p8 = latest_telemetry_;
            if (p8 || p9 || p10 || p11 || p12 || p13 || p14 || p15 || p16 || p17 || p18 ||
                p19 || p20 || p21 || p22 || p23 || p24 || p25 || p26 || p27 || p28 || p29 || p30 || p31 || p32 || p33 || p34 || p35 || p36 || p37 || p38 || p39 || p40 || p41)
                return errored_ ? RT_RC_ERR_RUNTIME : (ended_ ? RT_RC_ENDED : RT_RC_OK);
            return RT_RC_OK;
        }
        const cv::Mat& frame = frame_pool_[latest_slot_];
        const int32_t required_frame_bytes = width_ * height_ * 3;
        if (bgr_frame && bgr_bytes < required_frame_bytes) {
            return fail(RT_RC_ERR_ARGUMENT,
                        "bgr frame buffer is smaller than frame size");
        }
        const auto& p5 = latest_telemetry_.p7.p6.p5;
        if (p41) *p41 = p41_snapshot(latest_p13_);
        else if (p40) *p40 = p40_snapshot(latest_p13_);
        else if (p39) *p39 = p39_snapshot(latest_p13_);
        else if (p38) *p38 = p38_snapshot(latest_p13_);
        else if (p37) *p37 = p37_snapshot(latest_p13_);
        else if (p36) *p36 = p36_snapshot(latest_p13_);
        else if (p35) *p35 = p35_snapshot(latest_p13_);
        else if (p34) *p34 = p34_snapshot(latest_p13_);
        else if (p33) *p33 = p33_snapshot(latest_p13_);
        else if (p32) *p32 = p32_snapshot(latest_p13_);
        else if (p31) *p31 = p31_snapshot(latest_p13_);
        else if (p30) *p30 = p30_snapshot(latest_p13_);
        else if (p29) *p29 = rt::with_safety(p28_snapshot(latest_p13_), acceleration_.safety);
        else if (p28) *p28 = p28_snapshot(latest_p13_);
        else if (p27) *p27 = p27_snapshot(latest_p13_);
        else if (p26) *p26 = p26_snapshot(latest_p13_);
        else if (p25) *p25 = p26_snapshot(latest_p13_).p25;
        else if (p24) *p24 = p24_snapshot(latest_p13_);
        else if (p23) *p23 = p23_snapshot(latest_p13_);
        else if (p22) *p22 = p22_snapshot(latest_p13_);
        else if (p21) *p21 = p21_snapshot(latest_p13_);
        else if (p20) *p20 = p20_snapshot(latest_p13_);
        else if (p19) *p19 = p19_snapshot(latest_p13_);
        else if (p18) *p18 = p18_snapshot(latest_p13_);
        else if (p17) *p17 = p17_snapshot(latest_p13_);
        else if (p16) *p16 = p16_snapshot(latest_p13_);
        else if (p15) *p15 = p15_snapshot(latest_p13_);
        else if (p14) *p14 = p14_snapshot(latest_p13_);
        else if (p13) *p13 = latest_p13_;
        else if (p12) *p12 = latest_p12_;
        else if (p11) *p11 = latest_p11_;
        else if (p10) *p10 = latest_p10_;
        else if (p9) *p9 = latest_p9_;
        else if (p8) *p8 = latest_telemetry_;
        else if (p7) *p7 = latest_telemetry_.p7;
        else if (p6) *p6 = latest_telemetry_.p7.p6;
        else if (extended) *extended = p5.p4.p2.qc;
        else *telemetry = p5.p4.p2.qc.base;
        if (refinement) *refinement = p5.p4.p2.refinement;
        if (radar) *radar = p5.p4.radar;
        if (physical) *physical = p5.physical;
        const auto written_tracks = std::min(track_capacity, telemetry->track_count);
        const auto written_flows = std::min(flow_capacity, telemetry->flow_count);
        if (written_tracks) {
            std::copy_n(latest_tracks_.begin(), written_tracks, tracks);
        }
        if (written_flows) {
            std::copy_n(latest_flows_.begin(), written_flows, flow_vectors);
        }
        if (track_count != nullptr) {
            *track_count = written_tracks;
        }
        if (flow_count != nullptr) {
            *flow_count = written_flows;
        }
        if (view) {
            view_slot_ = latest_slot_;
            *view = {frame.data, width_ * 3, required_frame_bytes};
        } else if (bgr_frame) {
            std::memcpy(bgr_frame, frame.data, required_frame_bytes);
        }
        last_poll_version_ = publish_version_;
        return RT_RC_NEW_FRAME;
    }

    const char* last_error() const {
        thread_local std::string copy;
        copy = error_copy();
        return copy.c_str();
    }

private:
    enum class ProcessResult { Ok, End, Error, Interrupted };

    void process_clip_requests() {
        if (!clip_recorder_ || media_pts_us_ < 0) return;
        std::lock_guard pending(clip_mutex_);
        auto confirmed = confirmed_clip_pts_.load(std::memory_order_acquire);
        if (confirmed >= 0 && confirmed <= media_pts_us_ &&
            confirmed_clip_pts_.compare_exchange_strong(confirmed, -1))
            clip_recorder_->trigger(confirmed, false, confirmed_case_);
        // No IDR or a full writer queue is a counted rejection, not a media failure.
        if (clip_control_.fetch_and(~1u, std::memory_order_acq_rel) & 1u)
            clip_recorder_->trigger(media_pts_us_, true, manual_case_);
        const auto error = clip_recorder_->stats().error;
        if (!error.empty()) throw std::runtime_error("event clip: " + error);
    }

    void send_audio_packets(const std::vector<rt::EncodedAudioPacket>& packets) {
        for (const auto& packet : packets) {
            if (rtsp_server_) rtsp_server_->send_audio(packet.data, packet.pts_us);
            if (clip_recorder_) clip_recorder_->append_audio(packet);
            std::lock_guard lock(hls_mutex_);
            if (hls_muxer_ && !hls_finished_) {
                hls_muxer_->append_audio(packet);
                hls_active_segments_.store(hls_muxer_->active_segments());
                hls_sequence_.store(hls_muxer_->sequence());
            }
        }
    }

    void finalize_stream_outputs() {
        std::exception_ptr failure;
        try {
            if (aac_encoder_) send_audio_packets(aac_encoder_->flush());
            process_clip_requests();
        } catch (...) { failure = std::current_exception(); }
        if (clip_recorder_) {
            clip_recorder_->close();
            const auto error = clip_recorder_->stats().error;
            if (!error.empty()) throw std::runtime_error("event clip: " + error);
        }
        {
            std::lock_guard lock(hls_mutex_);
            if (hls_muxer_ && !hls_finished_) {
                hls_muxer_->finish();
                hls_finished_ = true;
                hls_active_segments_.store(hls_muxer_->active_segments());
                hls_sequence_.store(hls_muxer_->sequence());
            }
        }
        if (failure) std::rethrow_exception(failure);
    }

    static void fill_audio_health(RtTelemetryP12& p, const rt::AudioStats& a) {
        p.bandpass_rms_dbfs = a.bandpass_rms_dbfs;
        p.zero_crossing_rate = a.zero_crossing_rate;
        p.vad_noise_suppressed = a.vad_noise_suppressed;
        p.audio_capture_depth = a.capture_queue_size;
        p.audio_capture_high_water = a.capture_queue_high_watermark;
        p.audio_cue_depth = a.cue_queue_size;
        p.audio_cue_high_water = a.cue_queue_high_watermark;
        p.audio_marker_depth = a.marker_queue_size;
        p.audio_marker_high_water = a.marker_queue_high_watermark;
    }

    int32_t fail(int32_t code, std::string message) {
        set_error(std::move(message));
        return code;
    }

    void set_error(std::string message) {
        std::lock_guard<std::mutex> lock(error_mutex_);
        last_error_ = std::move(message);
    }

    std::string error_copy() const {
        std::lock_guard<std::mutex> lock(error_mutex_);
        return last_error_;
    }

    std::size_t reserve_frame_slot() {
        std::lock_guard<std::mutex> lock(publish_mutex_);
        // A single producer writes only the third slot. A poll can pin only
        // the published slot until this producer publishes a new snapshot.
        for (std::size_t index = 0; index < frame_pool_.size(); ++index) {
            if (index != latest_slot_ && index != view_slot_) {
                return index;
            }
        }
        throw std::logic_error("no free frame buffer slot");
    }

    void finish_case() {
        if (!quality_case_.empty()) cases_->update_quality(quality_case_, quality_scorer_.score().score);
        quality_case_.clear();
    }

    bool finish_media() {
        if (media_finished_) return !mp4_recorder_ || mp4_recorder_->error().empty();
        media_finished_ = true;
        photos_->drain();
        clip_control_.fetch_or(2u, std::memory_order_acq_rel);
        bool output_ok = true;
        try { finish_case(); }
        catch (const std::exception& e) { set_error(e.what()); output_ok = false; }
        bool streams_finalized = false;
        if (media_output_) {
            try {
                media_output_->drain();
                if (!streams_finalized && !media_output_->submit([this, &streams_finalized] {
                        streams_finalized = true;
                        finalize_stream_outputs();
                    })) throw std::runtime_error("media output is closed");
            } catch (const std::exception& e) { set_error(std::string("media output: ") + e.what()); output_ok = false; }
            media_output_->close();
            try { media_output_->rethrow_if_failed(); }
            catch (const std::exception& e) { set_error(std::string("media output: ") + e.what()); output_ok = false; }
            const auto queue = media_output_->stats();
            std::lock_guard lock(publish_mutex_);
            latest_p13_.encode_queue_depth = queue.queue_depth;
            latest_p13_.encode_dropped_frames = queue.dropped_frames;
            latest_p13_.async_encode_ms = queue.async_encode_ms;
        }
        // A failed worker cannot admit a finalizer. Joining above restores
        // exclusive ownership so error cleanup still drains partial clips.
        if (!streams_finalized) {
            try { finalize_stream_outputs(); }
            catch (const std::exception& e) { set_error(e.what()); output_ok = false; }
        }
        audio_.stop();
        media_reader_.close();
        aux_source_.close();
        aux_stream_active_.store(false);
        if (rtp_streamer_) rtp_streamer_->close();
        igtl_.close();
        if (rtsp_server_) rtsp_server_->close();
        if (shm_sink_) shm_sink_->close();
        if (logger_) { logger_->log("info", "engine_stop"); logger_->close(); }
        capture_.release();
        if (!mp4_recorder_) return output_ok;
        mp4_recorder_->close();
        {
            std::lock_guard lock(publish_mutex_);
            latest_telemetry_.video_record_dropped = mp4_recorder_->dropped();
            latest_telemetry_.video_record_encoded = mp4_recorder_->encoded();
            latest_telemetry_.video_encode_ms = mp4_recorder_->encode_ms();
            latest_p9_.p8 = latest_telemetry_;
            latest_p10_.p9 = latest_p9_;
            latest_p11_.p10 = latest_p10_;
            latest_p12_.p11 = latest_p11_;
            latest_p13_.p12 = latest_p12_;
        }
        const auto error = mp4_recorder_->error();
        if (!error.empty()) {
            const auto previous = error_copy();
            set_error(previous.empty() ? "MP4 recorder: " + error : previous + "; MP4 recorder: " + error);
            return false;
        }
        return output_ok;
    }

    void stop_worker() {
        // Cancellation cannot wait behind start()'s lifecycle lock: it may be
        // inside a network open/probe until its configured deadline expires.
        media_reader_.request_interrupt();
        std::lock_guard<std::mutex> lifecycle(lifecycle_mutex_);
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lock(control_mutex_);
            stop_requested_ = true;
            running_ = false;
            control_cv_.notify_all();
            to_join = std::move(worker_);
        }
        if (to_join.joinable()) {
            to_join.join();
        }
        if (watchdog_) watchdog_->drain();
        if (miner_) miner_->finish();
        refiner_.reset();
        const bool media_ok = finish_media();
        std::lock_guard<std::mutex> lock(control_mutex_);
        watchdog_.reset();
        if (!media_ok) errored_ = true;
        started_ = false;
        ended_ = !errored_;
    }

    void worker_loop() {
        using Clock = std::chrono::steady_clock;
        Clock::time_point next_deadline = Clock::now();
        std::unique_lock<std::mutex> lock(control_mutex_);
        while (true) {
            control_cv_.wait(lock, [this] {
                return stop_requested_ || (!ended_ && !errored_ &&
                       (step_requests_ > step_started_ || running_));
            });
            if (stop_requested_) {
                break;
            }
            bool single_step = false;
            if (step_requests_ > step_started_) {
                ++step_started_;
                processing_wait_media_ = step_wait_media_.front();
                step_wait_media_.pop_front();
                single_step = true;
            } else {
                if (!(running_ && !ended_ && !errored_)) {
                    continue;
                }
                const Clock::time_point now = Clock::now();
                if (next_deadline < now || audio_.domain() == rt::ClockDomain::LIVE_MASTER) {
                    next_deadline = now;
                }
                const bool woken = control_cv_.wait_until(
                    lock, next_deadline, [this] {
                        return stop_requested_ ||
                               step_requests_ > step_started_ || !running_ ||
                               ended_ || errored_;
                    });
                if (woken) {
                    continue;
                }
            }

            processing_ = true;
            processing_step_ = single_step;
            lock.unlock();
            ProcessResult result = ProcessResult::Ok;
            try {
                result = process_one();
            } catch (const std::exception& error) {
                set_error(std::string("worker: ") + error.what());
                result = ProcessResult::Error;
            } catch (...) {
                set_error("worker: unknown exception");
                result = ProcessResult::Error;
            }
            if (result == ProcessResult::End || result == ProcessResult::Error) {
                miner_->finish();
                if (!finish_media()) result = ProcessResult::Error;
            }
            lock.lock();
            processing_ = false;
            if (result == ProcessResult::End) {
                ended_ = true;
                running_ = false;
            } else if (result == ProcessResult::Error) {
                errored_ = true;
                running_ = false;
            }
            if (single_step) {
                ++step_completed_;
                next_deadline = Clock::now();
            } else if (result == ProcessResult::Ok) {
                const auto period =
                    std::chrono::duration_cast<Clock::duration>(
                        std::chrono::duration<double>(1.0 / fps_));
                next_deadline += period;
            }
            control_cv_.notify_all();
        }
        control_cv_.notify_all();
    }

    bool interrupted() {
        std::lock_guard lock(control_mutex_);
        return stop_requested_ || (!running_ && !processing_step_);
    }

    bool retry_wait() {
        std::unique_lock lock(control_mutex_);
        return !control_cv_.wait_for(lock, std::chrono::milliseconds(100), [this] {
            return stop_requested_ || (!running_ && !processing_step_);
        });
    }

    struct MediaJob {
        RtTelemetryP13 telemetry{};
        RtRuntimeConfig runtime{};
        cv::Mat output, recording;
        std::vector<RtTrackInfo> tracks;
        std::vector<RtFlowVec> flows;
        std::vector<std::int64_t> markers;
        std::vector<std::int16_t> cues;
        std::vector<float> pcm;
        std::string active_ep;
        bool io_binding = false;
        int dropped = 0;
        std::uint64_t capture_ns = 0;
        std::uint64_t submitted_ns = 0;
        bool vascular_enhance_active = false;
        rt::QualityScore quality;
        std::optional<rt::SpatialHud> shm_spatial;
        bool gpu_active = false;
        std::array<char, 128> gpu_adapter{};
        const char* transfer_mode = "CPU-AVX2";
        rt::AccelerationStats acceleration;
        std::string case_id;
    };

    void encode_output(MediaJob job) {
        // The DLL runs detection and tracking inline; only media crosses a post-capture queue.
        latency_.add_queue_wait(ms_between(job.submitted_ns, steady_now_ns()));
        auto& scheduling = job.acceleration.scheduling;
        latency_.queue_wait(scheduling.queue_p50, scheduling.queue_p95);
        auto& p13 = job.telemetry;
        auto& p12 = p13.p12;
        auto& p11 = p12.p11;
        auto& p10 = p11.p10;
        auto& p9 = p10.p9;
        auto& output_frame = job.output;
        auto& record_frame = job.recording;
        const auto& track_snapshot = job.tracks;
        const auto& flow_snapshot = job.flows;
        const auto total_start_ns = job.capture_ns;
        const auto stream_start = steady_now_ns();
        if (rtp_streamer_) rtp_streamer_->set_bitrate_bounds(job.runtime.abr_min_kbps, job.runtime.abr_max_kbps);
        p13.abr_target_bitrate_kbps = std::clamp(p13.abr_target_bitrate_kbps,
            job.runtime.abr_min_kbps, job.runtime.abr_max_kbps);
        const auto generation = stream_control_.load(std::memory_order_acquire);
        if (stream_generation_ != generation) {
            stream_encoder_.reset();
            hls_low_encoder_.reset();
            stream_failed_ = false;
            stream_generation_ = generation;
            stream_rfc6381_.clear();
            stream_parameters_ = {};
            std::lock_guard lock(hls_mutex_);
            if (hls_muxer_ && !hls_finished_) hls_muxer_->finish();
            hls_muxer_.reset();
            hls_finished_ = false;
            hls_active_segments_.store(0);
            hls_sequence_.store(0);
            hls_variant_count_.store(0);
        }
        if (rtsp_server_) {
            rtsp_server_->poll();
            if (rtsp_server_->take_keyframe_request()) keyframe_requested_.store(true);
        }
        bool force_idr = keyframe_requested_.exchange(false, std::memory_order_acq_rel);
        {
            std::lock_guard lock(publish_mutex_);
            // Publish-latest may discard an unconsumed AU. Its successor must
            // not reference that discarded picture, including for BGR-only callers.
            force_idr = force_idr || last_packet_version_ != packet_publish_version_;
        }
        bool h264 = !(generation & 1) && !stream_failed_;
        rt::EncodedAccessUnit unit;
        double codec_ms = 0;
        if (rtp_streamer_) {
            rtp_streamer_->poll_rtcp();
            const auto network = rtp_streamer_->stats();
            p13.abr_target_bitrate_kbps = network.abr_target_bitrate_kbps;
            job.acceleration.robustness.current_target_bitrate_kbps = network.current_target_bitrate_kbps;
            job.acceleration.robustness.fec_recovered_packets = network.fec_recovered_packets;
        }
        const int encoder_target = rtp_streamer_ ? job.acceleration.robustness.current_target_bitrate_kbps
                                                 : p13.abr_target_bitrate_kbps;
        if (h264) {
            try {
                if (!stream_encoder_) {
                    stream_encoder_ = std::make_unique<rt::H264StreamEncoder>();
                    stream_encoder_->open(width_, height_, fps_);
                }
                stream_encoder_->set_bitrate_kbps(encoder_target, false);
                if (force_idr) stream_encoder_->request_keyframe();
                const auto video_start = steady_now_ns();
                unit = stream_encoder_->encode(output_frame, p9.p8.pts_us);
                if (force_idr && !unit.keyframe) {
                    // Some hardware ignores an intra request. Reopening makes
                    // the first picture independent rather than sending corrupt P frames.
                    stream_encoder_ = std::make_unique<rt::H264StreamEncoder>();
                    stream_encoder_->open(width_, height_, fps_);
                    stream_encoder_->set_bitrate_kbps(encoder_target, false);
                    unit = stream_encoder_->encode(output_frame, p9.p8.pts_us);
                    if (!unit.keyframe) throw std::runtime_error("encoder did not emit an IDR");
                }
                if (unit.pts_us != p9.p8.pts_us || unit.annexb.empty()) {
                    throw std::runtime_error("stream encoder returned a delayed access unit");
                }
                codec_ms = ms_between(video_start, steady_now_ns());
                stream_parameters_.prepare(unit.annexb);
                stream_rfc6381_ = stream_parameters_.codec();
                if (stream_rfc6381_.empty()) throw std::runtime_error("stream is missing SPS");
                { std::lock_guard lock(codec_mutex_); observed_codec_ = stream_rfc6381_; }
            } catch (const std::exception&) {
                // Real encoder unavailability is a controlled RTFR fallback,
                // never an H264 label on JPEG bytes or a synthetic media stream.
                stream_encoder_.reset();
                hls_low_encoder_.reset();
                stream_failed_ = true;
                h264 = false;
            }
        }
        if (shm_sink_) {
            if (!job.acceleration.safety.bypass_active && !job.runtime.burn_osd) {
                shm_osd_.set_visual_modes(RT_PRIVACY_OFF, job.acceleration.visuals.hud_style_mode);
                shm_osd_.render_into(output_frame, shm_frame_, p10, track_snapshot, true, false,
                                     job.shm_spatial ? &*job.shm_spatial : nullptr);
                if (job.acceleration.clinical.clinical_interlock_active) rt::OsdCompositor::draw_interlock(shm_frame_);
            }
            shm_sink_->publish(job.acceleration.safety.bypass_active || job.runtime.burn_osd ? output_frame : shm_frame_, p9.p8.pts_us,
                               p9.p8.p7.p6.p5.p4.p2.qc.base.frame_index);
        }
        p9.stream_bitrate_kbps = stream_bitrate_kbps_;
        p9.stream_keyframe = h264 ? unit.keyframe : 1;
        const std::string stream_label = h264 ? stream_encoder_->backend() : "mjpeg";
        std::copy_n(stream_label.c_str(), std::min(stream_label.size(), sizeof(p9.stream_codec_label) - 1),
                    p9.stream_codec_label);
        p9.sei_packets_injected = sei_packets_injected_ + (h264 ? 1 : 0);
        double encode_ms = ms_between(stream_start, steady_now_ns());
        if (!h264) {
            const auto jpeg_start = steady_now_ns();
            ScopedTraceEvent jpeg_trace(&profiler_, "jpeg_encode", "pipeline", p9.p8.p7.p6.p5.p4.p2.qc.base.frame_index);
            if (!jpeg_encoder_.encode(output_frame, jpeg_, jpeg_quality_.load(std::memory_order_relaxed))) {
                throw std::runtime_error("JPEG encoding failed");
            }
            const auto jpeg_ms = ms_between(jpeg_start, steady_now_ns());

            p9.p8.p7.p6.p5.p4.p2.qc.jpeg_encode_ms = jpeg_ms;
            codec_ms = jpeg_ms;
            encode_ms = ms_between(stream_start, steady_now_ns());
        }
        double unset_cold_start = 0;
        cold_start_first_frame_ms_.compare_exchange_strong(unset_cold_start,
            ms_between(job.submitted_ns, steady_now_ns()));
        if (!h264) {
            std::lock_guard lock(hls_mutex_);
            if (hls_muxer_ && !hls_finished_) {
                hls_muxer_->finish();
                hls_finished_ = true;
                hls_active_segments_.store(hls_muxer_->active_segments());
                hls_sequence_.store(hls_muxer_->sequence());
            }
        }
        if (h264 && audio_.enabled() && !aac_encoder_) {
            aac_encoder_ = std::make_unique<rt::AACStreamEncoder>();
            aac_encoder_->open();
        }
        // One immutable same-frame schema for the live SEI and recorder. The
        // embedded rate is the preceding completed envelope, avoiding a recursive
        // byte-size dependency; the outer rate and P9 are updated below.
        if (rtp_streamer_) {
            const auto network = rtp_streamer_->stats();
            p13.rtcp_fraction_lost = network.rtcp_fraction_lost;
            p13.rtcp_jitter_ms = network.rtcp_jitter_ms;
            p13.rtcp_rr_received = network.rtcp_rr_received;
            p13.abr_target_bitrate_kbps = network.abr_target_bitrate_kbps;
            p9.rtp_packets_sent = network.packets_sent;
            p12.rtp_bytes_sent = network.bytes_sent;
            p12.rtp_packets_dropped = network.packets_dropped;
            p12.rtp_send_errors = network.send_errors;
        }
        p12.stream_encode_ms = encode_ms;
        p13.async_encode_ms = encode_ms;
        if (media_output_) {
            const auto queue = media_output_->stats();
            p13.encode_queue_depth = queue.queue_depth;
            p13.encode_dropped_frames = queue.dropped_frames;
        }
        const auto codec = h264 ? std::string_view(stream_rfc6381_) : std::string_view{};
        std::string_view metadata;
        auto packet = rt::empty_p20();
        packet.p19 = p19_snapshot(p13, job.runtime.conf_threshold, job.vascular_enhance_active,
                                  &job.quality, job.gpu_active, job.gpu_adapter.data());
        rt::set_p20_labels(packet, job.case_id, cases_->count(), job.transfer_mode);
        latency_.snapshot(packet.latency_ms);
        if (h264 || mp4_recorder_ || rtp_streamer_ || rtsp_server_ || clip_recorder_) {
            metadata_packet_.pack(packet, track_snapshot, flow_snapshot, job.active_ep.c_str(),
                job.io_binding, job.dropped, {}, encode_ms, total_start_ns, codec, h264,
                job.markers, {}, &job.acceleration);
            metadata = metadata_packet_.metadata_json();
        }
        if (h264) {
            const auto sei = rt::H264SeiCodec::encode(metadata);
            bool inserted = false;
            for (const auto nal : rt::split_h264_annexb(unit.annexb)) {
                const auto type = nal[0] & 31;
                if (type >= 1 && type <= 5) {
                    auto offset = static_cast<std::size_t>(nal.data() - unit.annexb.data());
                    offset -= offset >= 4 && unit.annexb[offset - 4] == 0 ? 4 : 3;
                    unit.annexb.insert(unit.annexb.begin() + offset, sei.begin(), sei.end());
                    inserted = true;
                    break;
                }
            }
            if (!inserted) throw std::runtime_error("H264 stream is missing a picture");
            ++sei_packets_injected_;
        }
        if (h264) {
            if (!hls_low_encoder_) {
                hls_low_encoder_ = std::make_unique<rt::H264StreamEncoder>();
                hls_low_encoder_->open(2 * std::max(1, width_ / 4), 2 * std::max(1, height_ / 4), fps_);
                hls_low_encoder_->set_bitrate_kbps(300);
            }
            cv::resize(output_frame, hls_low_frame_,
                cv::Size(2 * std::max(1, width_ / 4), 2 * std::max(1, height_ / 4)), 0, 0, cv::INTER_AREA);
            if (unit.keyframe) hls_low_encoder_->request_keyframe();
            auto low = hls_low_encoder_->encode(hls_low_frame_, unit.pts_us);
            std::lock_guard lock(hls_mutex_);
            if (!hls_muxer_ && unit.keyframe) {
                hls_muxer_ = std::make_unique<rt::CmafHlsMuxer>();
                hls_muxer_->open_variants(width_, height_, fps_, unit, low, aac_encoder_ != nullptr,
                    aac_encoder_ ? aac_encoder_->config_hex() : "1188");
            }
            if (hls_muxer_) {
                hls_muxer_->append_video(unit, low);
                hls_active_segments_.store(hls_muxer_->active_segments());
                hls_sequence_.store(hls_muxer_->sequence());
                hls_variant_count_.store(static_cast<int>(hls_muxer_->variant_count()));
            }
        }
        if (rtp_streamer_ || rtsp_server_ || clip_recorder_) {
            if (h264) {
                if (rtp_streamer_) rtp_streamer_->send(unit.annexb, p9.p8.pts_us);
                if (rtsp_server_) rtsp_server_->send(unit.annexb, p9.p8.pts_us);
                if (clip_recorder_) clip_recorder_->append_video(unit);
            } else {
                // RTP remains H264 even if the independent WebSocket consumer selects JPEG.
                if (!rtp_encoder_) {
                    rtp_encoder_ = std::make_unique<rt::H264StreamEncoder>();
                    rtp_encoder_->open(width_, height_, fps_);
                }
                rtp_encoder_->set_bitrate_kbps(encoder_target, false);
                if (force_idr) rtp_encoder_->request_keyframe();
                const auto video_start = steady_now_ns();
                auto network_unit = rtp_encoder_->encode(output_frame, p9.p8.pts_us);
                codec_ms = ms_between(video_start, steady_now_ns());
                if (network_unit.pts_us != p9.p8.pts_us || network_unit.annexb.empty())
                    throw std::runtime_error("RTP encoder returned a delayed access unit");
                const auto sei = rt::H264SeiCodec::encode(metadata);
                network_unit.annexb.insert(network_unit.annexb.begin(), sei.begin(), sei.end());
                if (rtp_streamer_) rtp_streamer_->send(network_unit.annexb, p9.p8.pts_us);
                if (rtsp_server_) rtsp_server_->send(network_unit.annexb, p9.p8.pts_us);
                if (clip_recorder_) clip_recorder_->append_video(network_unit);
            }
        }
        media_pts_us_ = p9.p8.pts_us;
        if (aac_encoder_ && !job.cues.empty()) {
            cue_float_.resize(job.cues.size());
            std::transform(job.cues.begin(), job.cues.end(), cue_float_.begin(),
                [](std::int16_t sample) { return sample / 32768.0f; });
            const auto audio_start = steady_now_ns();
            const auto packets = aac_encoder_->encode(cue_float_, p9.p8.pts_us);
            codec_ms += ms_between(audio_start, steady_now_ns());
            send_audio_packets(packets);
        }
        process_clip_requests();
        if (rtp_streamer_) {
            const auto network = rtp_streamer_->stats();
            p13.rtcp_fraction_lost = network.rtcp_fraction_lost;
            p13.rtcp_jitter_ms = network.rtcp_jitter_ms;
            p13.rtcp_rr_received = network.rtcp_rr_received;
            p13.abr_target_bitrate_kbps = network.abr_target_bitrate_kbps;
            p9.rtp_packets_sent = network.packets_sent;
            p12.rtp_bytes_sent = network.bytes_sent;
            p12.rtp_packets_dropped = network.packets_dropped;
            p12.rtp_send_errors = network.send_errors;
        }
        encode_ms = ms_between(stream_start, steady_now_ns());
        p12.stream_encode_ms = encode_ms;
        p13.async_encode_ms = encode_ms;
        if (media_output_) {
            const auto queue = media_output_->stats();
            p13.encode_queue_depth = queue.queue_depth;
            p13.encode_dropped_frames = queue.dropped_frames;
        }
        packet.p19 = p19_snapshot(p13, job.runtime.conf_threshold, job.vascular_enhance_active,
                                  &job.quality, job.gpu_active, job.gpu_adapter.data());
        pending_packet_.pack(packet, track_snapshot, flow_snapshot, job.active_ep.c_str(),
            job.io_binding, job.dropped, h264 ? std::span<const uint8_t>(unit.annexb) :
            std::span<const uint8_t>(jpeg_), encode_ms, total_start_ns,
            codec, h264, job.markers, job.cues, &job.acceleration);
        stream_bitrate_kbps_ = pending_packet_.data.size() * fps_ * 8.0 / 1000.0;
        p9.stream_bitrate_kbps = stream_bitrate_kbps_;
        pending_packet_.set_stream_bitrate(stream_bitrate_kbps_);
        if (mp4_recorder_) {
            mp4_recorder_->append(record_frame, p9.p8.pts_us, metadata, job.pcm, p10.audio_pts_us);
            const auto error = mp4_recorder_->error();
            if (!error.empty()) throw std::runtime_error("MP4 recorder: " + error);
        }
        const auto encoded_ns = steady_now_ns();
        blackbox_.record(static_cast<std::uint64_t>(p9.p8.p7.p6.p5.p4.p2.qc.base.frame_index),
                         rt::Stage::Encode, stream_start, encoded_ns);
        watchdog_->observe_pipeline(encoded_ns - total_start_ns);
        p13.async_encode_ms = ms_between(stream_start, encoded_ns);
        latency_.add(5, codec_ms);
        completed_latency_ms_.store(ms_between(total_start_ns, encoded_ns));
        latency_.add(6, ms_between(total_start_ns, steady_now_ns()));
        if (media_output_) {
            const auto queue = media_output_->stats();
            p13.encode_queue_depth = queue.queue_depth;
            p13.encode_dropped_frames = queue.dropped_frames;
        }
        std::lock_guard lock(publish_mutex_);
        std::swap(pending_packet_, latest_packet_);
        ++packet_publish_version_;
        // Inference may already have published a newer frame. Merge only media
        // fields, never roll back its frame index, track snapshot or raw view.
        copy_media_fields(latest_p13_, p13);
        latest_p12_ = latest_p13_.p12;
        latest_p11_ = latest_p12_.p11;
        latest_p10_ = latest_p11_.p10;
        latest_p9_ = latest_p10_.p9;
        latest_telemetry_ = latest_p9_.p8;
    }

    static void copy_media_fields(RtTelemetryP13& dst, const RtTelemetryP13& src) {
        dst.abr_target_bitrate_kbps = src.abr_target_bitrate_kbps;
        dst.rtcp_fraction_lost = src.rtcp_fraction_lost;
        dst.rtcp_jitter_ms = src.rtcp_jitter_ms;
        dst.rtcp_rr_received = src.rtcp_rr_received;
        dst.encode_queue_depth = src.encode_queue_depth;
        dst.encode_dropped_frames = src.encode_dropped_frames;
        dst.async_encode_ms = src.async_encode_ms;
        auto& d = dst.p12;
        const auto& s = src.p12;
        d.stream_encode_ms = s.stream_encode_ms;
        d.rtp_bytes_sent = s.rtp_bytes_sent;
        d.rtp_packets_dropped = s.rtp_packets_dropped;
        d.rtp_send_errors = s.rtp_send_errors;
        auto& dp = d.p11.p10.p9;
        const auto& sp = s.p11.p10.p9;
        std::copy_n(sp.stream_codec_label, 32, dp.stream_codec_label);
        dp.stream_bitrate_kbps = sp.stream_bitrate_kbps;
        dp.sei_packets_injected = sp.sei_packets_injected;
        dp.rtp_packets_sent = sp.rtp_packets_sent;
        dp.stream_keyframe = sp.stream_keyframe;
        std::copy_n(sp.p8.video_encoder_backend, 32, dp.p8.video_encoder_backend);
        dp.p8.video_record_dropped = sp.p8.video_record_dropped;
        dp.p8.video_record_encoded = sp.p8.video_record_encoded;
        dp.p8.video_encode_ms = sp.p8.video_encode_ms;
        dp.p8.p7.p6.p5.p4.p2.qc.jpeg_encode_ms = sp.p8.p7.p6.p5.p4.p2.qc.jpeg_encode_ms;
    }

    struct PreparedFrame {
        rt::MediaFrame media;
        int masked = 0;
        double phi_ms = 0;
        double submit_ms = 0;
        bool submitted = false;
    } lookahead_;

    // Never block waiting for a future frame. PHI handling precedes GPU upload;
    // an altered image must use its masked BGR bytes, not the original planes.
    void prefetch_yuv() {
        if (!media_reader_.try_read(lookahead_.media)) return;
        auto& next = lookahead_.media;
        const auto start = steady_now_ns();
        lookahead_.masked = rt::mask_phi(next.bgr, phi_mode_);
        const auto masked_at = steady_now_ns();
        lookahead_.phi_ms = ms_between(start, masked_at);
        if (next.yuv && !lookahead_.masked) {
            gpu_preprocessor_->submit_yuv(next.yuv, kModelSize);
            lookahead_.submitted = true;
            lookahead_.submit_ms = ms_between(masked_at, steady_now_ns());
        }
    }

    ProcessResult process_one() {
        rt::VisualStats visuals;
        const auto frame_config = runtime_snapshot(&visuals);
        const bool restore = specular_enabled_.load();
        const bool safety_first = safety_first_.load();
        const auto enhance_mode = static_cast<rt::VascularEnhancementMode>(
            vascular_mode_.load(std::memory_order_acquire));
        active_conf_threshold_.store(frame_config.conf_threshold);
        const bool burn_osd = frame_config.burn_osd != 0;
        const bool pip = rt::runtime_pip_enabled(frame_config);
        const std::uint64_t total_start_ns = steady_now_ns();
        const std::uint64_t decode_start_ns = steady_now_ns();
        ScopedTraceEvent decode_trace(&profiler_, "decode", "pipeline", frame_index_);
        const auto render_slot = reserve_frame_slot();
        cv::Mat& frame = frame_pool_[render_slot];
        PreparedFrame prepared;
        auto& media = prepared.media;
        bool prefetched = false;
        const auto discard = [&] {
            if (prepared.submitted) gpu_preprocessor_->receive(discard_tensor_.data());
            prepared = {};
            prefetched = false;
        };
        std::int64_t source_pts_us = -1;
        bool read_ok = false;
        int reconnects = 0;
        bool looped = false;
        for (;;) {
            if (interrupted()) return ProcessResult::Interrupted;
            try {
                if (demuxer_ == "ffmpeg") {
                    if (reopen_requested_.exchange(false)) {
                        media_reader_.open(video_path_, !model_->runtime.host_binding || gpu_preprocess_mode_ == "d3d11", io_timeout_ms_);
                        rebase_requested_.store(true);
                    }
                    if (!lookahead_.media.bgr.empty()) {
                        prepared = std::exchange(lookahead_, PreparedFrame{});
                        prefetched = true;
                        read_ok = true;
                    } else {
                        read_ok = media_reader_.read(media);
                    }
                    if (read_ok) {
                        source_pts_us = media.pts_us;
                        frame = std::move(media.bgr);
                    }
                } else {
                    read_ok = capture_.read(frame);
                    media.decode_ms = ms_between(decode_start_ns, steady_now_ns());
                    const double timestamp = capture_.get(cv::CAP_PROP_POS_MSEC) * 1000.0;
                    const auto fallback = static_cast<std::int64_t>(std::llround(frame_index_ * 1e6 / fps_));
                    media.pts_us = std::isfinite(timestamp) && timestamp >= 0 && timestamp < static_cast<double>(INT64_MAX)
                        ? static_cast<std::int64_t>(std::llround(timestamp)) : fallback;
                    source_pts_us = media.pts_us;
                    if (!rebase_requested_.load() && media.pts_us <= last_pts_us_)
                        media.pts_us = std::max(fallback, last_pts_us_ +
                            std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(1e6 / fps_))));
                }
            } catch (const rt::MediaInputError& e) {
                if (interrupted()) return ProcessResult::Interrupted;
                if (!network_input_ || reconnects >= 2 ||
                    (e.kind() != rt::MediaInputErrorKind::Timeout &&
                     e.kind() != rt::MediaInputErrorKind::Disconnected)) throw;
                ++reconnects;
                if (!retry_wait()) return ProcessResult::Interrupted;
                reopen_requested_.store(true);
                continue;
            }
            if (!read_ok || frame.empty()) {
                if (interrupted() || reopen_requested_.load()) return ProcessResult::Interrupted;
                if (!live_loop_) return ProcessResult::End;
                if (looped) throw std::runtime_error("live-loop source has no decodable frames");
                looped = true;
                if (!retry_wait()) return ProcessResult::Interrupted;
                if (demuxer_ == "ffmpeg") reopen_requested_.store(true);
                else if (!capture_.open(video_path_)) throw std::runtime_error("cannot reopen live-loop source");
                rebase_requested_.store(true);
                continue;
            }
            looped = false;
            reconnects = 0;
            const auto schedule = audio_.schedule(media.pts_us, rebase_requested_.exchange(false));
            last_pts_us_ = media.pts_us;
            if (schedule.drop && !processing_step_) { discard(); ++frame_index_; continue; }
            if (schedule.wait_us > 0 && !processing_step_) {
                std::unique_lock lock(control_mutex_);
                if (control_cv_.wait_for(lock, std::chrono::microseconds(schedule.wait_us), [this] {
                    return stop_requested_ || !running_;
                })) {
                    lock.unlock();
                    discard();
                    return ProcessResult::Interrupted;
                }
            }
            media.pts_us = schedule.pts_us;
            break;
        }
        decode_trace.end();
        blackbox_.record(frame_index_, rt::Stage::Decode, decode_start_ns, steady_now_ns());
        if (frame.cols != width_ || frame.rows != height_) {
            throw std::runtime_error("decoded frame size does not match engine");
        }
        if (frame.type() != CV_8UC3) {
            throw std::runtime_error("decoded frame is not CV_8UC3 BGR");
        }
        if (!frame.isContinuous() || !frame.u) {
            frame = frame.clone();
        }

        const auto case_id = cases_->active_id();
        if (case_id != quality_case_) {
            finish_case();
            quality_case_ = case_id;
            multi_tracker_ = {};
            workflow_.reset();
            instrument_.reset();
            boundary_.reset();
            tracker_->set_boundary_uncertainty(0, -1);
            mosaic_.reset();
            quality_scorer_.reset();
            optics_.reset();
            polyp_memory_.reset();
            navigation_.reset();
            tracker_->reset_photometry();
            spatial_ = {};
            schedule_ = {};
            confirmed_track_ids_.clear();
            export_has_lesion_ = false;
        }
        const auto phi_start = steady_now_ns();
        const int masked = prefetched ? prepared.masked : rt::mask_phi(frame, phi_mode_);
        const double phi_ms = prefetched ? prepared.phi_ms : ms_between(phi_start, steady_now_ns());
        const auto config = optics_config_.load();
        if (looped) {
            multi_tracker_.clear_tracks();
            navigation_.reset();
            tracker_->reset_photometry();
            optics_.reset();
            instrument_.reset();
            boundary_.reset();
            tracker_->set_boundary_uncertainty(0, -1);
            mosaic_.reset();
        }
        const auto optics = optics_.process(frame, config.enabled, config.strength);
        if (optics.enabled && optics.strength > 0) {
            // Drain an upload made before a live toggle. Only corrected BGR is valid now.
            if (prepared.submitted) gpu_preprocessor_->receive(discard_tensor_.data());
            prepared.submitted = false;
            media.yuv = {};
        }
        tracker_->set_lumen_center(optics.enabled, optics.lumen_center_x, optics.lumen_center_y);
        const auto quality_start_ns = steady_now_ns();
        scratch_->reset();
        const auto pixels = static_cast<std::size_t>(width_) * height_;
        std::span<std::uint8_t> gray_(scratch_->take<std::uint8_t>(pixels), pixels);
        const cv::Size half_size(cvRound(width_ * 0.5), cvRound(height_ * 0.5));
        cv::Mat half_plane(half_size, CV_8UC1, scratch_->allocate(static_cast<std::size_t>(half_size.area())));
        cv::Mat* const gray_half = fused_frontend_ ? &half_plane : nullptr;
        bool bypass = !watchdog_->begin(frame_index_, total_start_ns);
        const auto quality = gray_half ? rt::FrameFrontEndFuser::analyze(frame, gray_.data(), *gray_half)
                                       : rt::ArtifactDetector::analyze(frame, gray_.data());
        const auto quality_done_ns = steady_now_ns();
        restorer_.apply(frame, specular_, restore && !bypass, simd_enabled_, gray_.data(), gray_half);
        const cv::Mat gray_view(height_, width_, CV_8UC1, gray_.data());
        const int interval = detect_interval_.load();
        tracker_->set_flow_limit(governor_.flow_limit(RT_MAX_FLOW_VECTORS));
        const bool probing = watchdog_->stats().watchdog_state == static_cast<int>(rt::WatchdogState::HALF_OPEN);
        bool skipped = bypass || (!probing && schedule_.skip(interval, *tracker_, gray_view,
                                                             static_cast<int>(frame_index_), gray_half));
        const auto flow_done_ns = steady_now_ns();
        const auto preprocess_start_ns = steady_now_ns();
        ScopedTraceEvent preprocess_trace(&profiler_, "tensor_preprocess", "pipeline", frame_index_);
        auto& gpu = *gpu_preprocessor_;
        const bool yuv_direct = model_->runtime.host_binding && gpu_preprocess_mode_ != "d3d11" &&
            media.yuv && !media.yuv.nv12 && !masked && !prepared.submitted;
        const bool planar = prepared.submitted || (gpu.active() && media.yuv && !masked && !yuv_direct);
        bool direct = !skipped && planar && !prepared.submitted && dml_ != nullptr;
        bool simd = false;
        const bool host_bgr = !planar && model_->runtime.preprocess_mode(gpu_preprocess_mode_) == "cpu";
        float* tensor = model_->tensor.data();
        if (direct) {
            try { gpu.dispatch_bound(media.yuv, kModelSize); }
            catch (const std::exception&) { dml_.reset(); direct = false; }
        }
        if (skipped) {
            // A hot switch can leave one pre-submitted ticket from interval 1.
            if (prepared.submitted) gpu.receive(discard_tensor_.data());
        } else if (yuv_direct) {
            simd = rt::preprocess_yuv420p(media.yuv, kModelSize, tensor, yuv_simd_);
        } else if (!direct) {
            if (!planar) {
                (host_bgr ? cpu_preprocessor_ : gpu).process(frame.data, width_, height_, kModelSize, tensor);
            } else if (!gpu_async_) {
                gpu.process_yuv(media.yuv, kModelSize, tensor);
            } else {
                if (!prepared.submitted) gpu.submit_yuv(media.yuv, kModelSize);
                gpu.receive(tensor);
            }
        }
        const auto preprocess_done_ns = steady_now_ns();
        preprocess_trace.end();
        if (!skipped) blackbox_.record(frame_index_, rt::Stage::Preprocess, preprocess_start_ns, preprocess_done_ns);
        bool gpu_active = !host_bgr && gpu.active();
        const bool used_async = planar && gpu_async_ && !direct;
        if (!optics.enabled && !bypass && interval == 1 && gpu_async_ && gpu.active() && !dml_ && demuxer_ == "ffmpeg") prefetch_yuv();

        const std::uint64_t infer_start_ns = steady_now_ns();
        ScopedTraceEvent infer_trace(&profiler_, "ort_infer", "pipeline", frame_index_);
        if (!skipped && !watchdog_->infer(nullptr, direct)) {
            bypass = true;
            skipped = true;
        }
        const std::uint64_t infer_done_ns = steady_now_ns();
        infer_trace.end();

        const std::uint64_t postprocess_start_ns = steady_now_ns();
        ScopedTraceEvent postprocess_trace(&profiler_, "postprocess", "pipeline", frame_index_);
        auto& detection_scratch = detection_scratch_;
        if (skipped) {
            detection_scratch.kept.clear();
            detection_scratch.forceps.clear();
        } else {
            rt::decode_detections(model_->output.data(), model_->shape.channels, model_->shape.boxes,
                                  width_, height_, kModelSize, detection_scratch, frame_config.conf_threshold);
        }
        const bool suppressed = detection_scratch.attenuate_polyps(quality.confidence_scale, frame_config.conf_threshold);
        std::vector<rt::TrackDetection> track_detections;
        track_detections.reserve(detection_scratch.kept.size());
        for (const rt::Detection& kept : detection_scratch.kept) {
            rt::TrackDetection converted;
            converted.box = {kept.x1, kept.y1, kept.x2, kept.y2};
            converted.score = kept.score;
            track_detections.push_back(converted);
        }
        const std::uint64_t postprocess_done_ns = steady_now_ns();
        postprocess_trace.end();

        const std::uint64_t tracker_start_ns = steady_now_ns();
        const auto& diffuse = bypass ? frame : specular_.view(frame);
        rt::TrackerFrame tracked;
        if (bypass) tracked.frame_index = static_cast<int>(frame_index_);
        else tracked = tracker_->update(
            track_detections, static_cast<int>(frame_index_), gray_view,
            quality.sharpness_score, quality.glare_ratio,
            static_cast<double>(frame_index_) / fps_, {}, diffuse, skipped, gray_half);
        const auto multi = rt::associate_lesions(multi_tracker_, detection_scratch.kept, tracked,
                                                  safety_first, quality.blur_dominant);
        const std::uint64_t tracker_done_ns = steady_now_ns();
        if (!bypass) blackbox_.record(frame_index_, rt::Stage::Track, tracker_start_ns, tracker_done_ns);

        const int requested_modality = modality_mode_.load(std::memory_order_acquire);
        const auto requested_mode = static_cast<rt::OpticalModalityMode>(requested_modality);
        if (modality_detector_.mode() != requested_mode) {
            modality_detector_.set_mode(requested_mode);
        }
        const int optical_modality = bypass ? 0 : modality_detector_.update(frame, tracked.fov_rect);
        auto tool = bypass || !instrument_enabled_ ? rt::InstrumentStats{} : instrument_.detect(frame, tracked);
        const auto refinement = bypass ? rt::RefinedMask{} : refiner_->update(
            frame, tracked, governor_.level(), optical_modality, !tool.tool_interaction_active);
        const auto physical = bypass ? RtPhysicalSize{} : calibrator_.update(frame, tracked, detection_scratch.forceps,
            refiner_->backend(), refinement.pixels, injected_span_px_);
        auto morphology = bypass ? rt::PhysicalMorphology{} : rt::quantify_morphology(
            physical, refinement, width_, height_, camera_intrinsics_);
        auto vessels = bypass || tool.tool_interaction_active ? rt::VesselnessStats{} :
            vesselness_.analyze(diffuse, refinement, simd_enabled_);
        if (instrument_enabled_)
            instrument_.apply(tool, tracked, refinement, frame.size(), camera_intrinsics_, morphology, vessels);
        const auto boundary = boundary_.update(diffuse, tracked, refinement, morphology, tool);
        // Refinement follows association. Consume this observation only on the same track next frame.
        tracker_->set_boundary_uncertainty(tracked.primary_track_id,
            boundary_adaptive_ ? boundary.boundary_uncertainty_score : -1.f);
        injected_span_px_ = 0;
        auto events = polyp_memory_.update(tracked, frame, source_pts_us,
            morphology.lesion_diameter_mm, vessels.vascular_density_index);
        if (!bypass) events.cleanliness = rt::QualityScorer::cleanliness(frame);
        const auto quality_score = quality_scorer_.observe_frame(
            tracked, refinement, optical_modality, source_pts_us, fps_, quality.artifact_flagged);
        auto workflow = workflow_.observe(tracked, quality, vessels.vascular_density_index,
            tool.tool_present || !detection_scratch.forceps.empty(), bypass, source_pts_us, fps_);
        const auto lumen = mosaic_.observe(frame, tracked, quality_score.sweep, workflow, refinement,
                                           vessels, tool, bypass, mt_enabled_);
        if (!bypass) miner_->observe(frame, tracked, masked);
        // Inference, quality, tracker, Stage2 and mining have all finished with
        // the source. Annotation is confined to a separate output image below.
        const cv::Mat clean_frame = frame;
        const bool enhanced = !bypass && rt::vascular_enhancement_active(enhance_mode, optical_modality);
        const cv::Mat display_frame = bypass ? clean_frame : mucosal_enhancer_.apply(diffuse, optical_modality, enhance_mode);
        const std::uint64_t render_done_ns = steady_now_ns();

        audio_.process(tracked, media.pts_us);
        bool first_lock = false;
        if (!clip_dir_.empty()) {
            for (const auto& track : tracked.tracks)
                if (track.state == rt::TrackState::Confirmed && confirmed_track_ids_.insert(track.id).second)
                    first_lock = true;
            if (first_lock) {
                std::lock_guard pending(clip_mutex_);
                confirmed_case_ = case_id;
                confirmed_clip_pts_.store(media.pts_us, std::memory_order_release);
            }
        }

        current_.cam_scale = tracked.cam_scale;
        current_.camera_sweep_px_s = tracked.camera_sweep_px_s;
        current_.reid_recoveries = tracked.reid_recoveries;
        current_.caution_frames += tracked.withdrawal_status == 1;
        current_.rapid_frames += tracked.withdrawal_status == 2;
        current_.rapid_events += tracked.withdrawal_status == 2 && current_.withdrawal_status != 2;
        current_.withdrawal_status = tracked.withdrawal_status;
        RtTelemetry& telemetry = current_.base;
        telemetry = {};
        telemetry.api_version = RT_CORE_API_VERSION;
        telemetry.frame_index = static_cast<int32_t>(frame_index_);
        telemetry.frame_gap = tracked.frame_gap;
        telemetry.frame_width = width_;
        telemetry.frame_height = height_;
        telemetry.frame_channels = 3;
        telemetry.has_frame = 1;
        telemetry.is_degraded = tracked.is_degraded ? 1 : 0;
        telemetry.tentative_tracks = tracked.tentative_tracks;
        telemetry.active_tracks = tracked.active_tracks;
        telemetry.confirmed_tracks = tracked.confirmed_tracks;
        telemetry.coasting_tracks = tracked.coasting_tracks;
        telemetry.id_switches = tracked.id_switches;
        telemetry.filtered_noise = tracked.filtered_noise;
        telemetry.primary_track_id = tracked.primary_track_id;
        telemetry.primary_track_measured = tracked.primary_track_measured ? 1 : 0;
        telemetry.primary_low_conf = tracked.primary_low_conf ? 1 : 0;
        telemetry.capacity = capacity_;
        telemetry.render_annotations = render_annotations_ ? 1 : 0;
        telemetry.norm_area_pct = tracked.norm_area_pct;
        telemetry.eq_diameter_pct = tracked.eq_diameter_pct;
        telemetry.aspect_ratio = tracked.aspect_ratio;
        telemetry.velocity_px_s = tracked.velocity_px_s;
        telemetry.blur_score = static_cast<float>(quality.sharpness_score);
        telemetry.glare_ratio = static_cast<float>(quality.glare_ratio);
        telemetry.fov_x = tracked.fov_rect.x;
        telemetry.fov_y = tracked.fov_rect.y;
        telemetry.fov_width = tracked.fov_rect.width;
        telemetry.fov_height = tracked.fov_rect.height;
        telemetry.fov_area = tracked.fov_area;
        telemetry.cam_dx = tracked.cam_dx;
        telemetry.cam_dy = tracked.cam_dy;
        telemetry.last_preprocess_ms = skipped && !prepared.submitted ? 0.0 :
            prepared.submit_ms + ms_between(preprocess_start_ns, preprocess_done_ns);
        telemetry.last_quality_ms = ms_between(quality_start_ns, quality_done_ns);
        telemetry.last_infer_ms = skipped ? 0.0 : ms_between(infer_start_ns, infer_done_ns);
        telemetry.last_decode_ms = media.decode_ms;
        telemetry.last_postprocess_ms =
            ms_between(postprocess_start_ns, postprocess_done_ns);
        telemetry.last_tracker_ms = ms_between(quality_done_ns, flow_done_ns) + ms_between(tracker_start_ns, tracker_done_ns);
        telemetry.last_total_ms = ms_between(total_start_ns, render_done_ns);
        const bool interlock = interlock_.observe(bypass,
            std::max(telemetry.last_total_ms, completed_latency_ms_.load()), latency_target_ms_,
            quality.confidence_scale, audit_);
        RtRadar radar{};
        std::copy_n(tracked.quadrant_coverage.begin(), 4, radar.quadrant_coverage);
        radar.blind_spot_mask = tracked.blind_spot_mask;
        current_.optical_modality = optical_modality;
        current_.nice_type = refinement.nice_type;
        current_.nice_confidence = refinement.nice_confidence;

        auto track_snapshot = rt::snapshot_tracks(tracked);
        if (tracked.frame_gap > 1) spatial_ = {};
        spatial_.observe(track_snapshot, tracked.primary_track_id, quality_score,
                         visuals.hud_trail_active != 0, visuals.hud_radar_active != 0);
        visuals.active_track_trail_len = spatial_.trail_length();
        auto flow_snapshot = rt::snapshot_flows(tracked);
        telemetry.track_count = static_cast<int32_t>(track_snapshot.size());
        telemetry.flow_count = static_cast<int32_t>(flow_snapshot.size());

        current_.jpeg_encode_ms = 0;
        dropped_ += std::max(0, telemetry.frame_gap - 1);
        governor_.observe(telemetry.last_total_ms, telemetry.frame_gap - 1);
        const auto stats = miner_->stats();
        RtTelemetryP7 p7{{}, masked, stats.mined, stats.dropped, stats.errors,
                         tracked.gallery_recoveries, static_cast<int>(phi_mode_), phi_ms};
        auto& snapshot = p7.p6;
        snapshot.p5 = {{{current_, refinement}, radar}, physical};
        const auto& runtime = model_->runtime;
        std::copy_n(runtime.device_label.c_str(),
                    std::min(runtime.device_label.size(), sizeof(snapshot.ep_device_label) - 1),
                    snapshot.ep_device_label);
        snapshot.relative_depth = tracked.relative_depth;
        snapshot.calibrated_sweep_speed = tracked.calibrated_sweep_speed;
        snapshot.axial_motion_score = tracked.axial_motion_score;
        snapshot.depth_model_active = !config_.depth_model.empty();
        snapshot.ep_fallback = runtime.fallback;
        snapshot.io_binding_fallback = !bypass && config_.io_binding && !model_->binding && !direct;
        RtTelemetryP8 p8{};
        p8.p7 = p7;
        const char* decoder = demuxer_ == "opencv" ? "OpenCV" :
            (media.hw_decode_active ? "D3D11VA" : "FFmpeg-CPU");
        std::copy_n(decoder, std::strlen(decoder), p8.demuxer_backend);
        p8.hw_decode_active = media.hw_decode_active;
        p8.pts_us = media.pts_us;
        p8.demux_ms = media.demux_ms;
        p8.media_decode_ms = media.decode_ms;
        p8.sws_ms = media.sws_ms;
        if (mp4_recorder_) {
            const auto backend = mp4_recorder_->backend();
            std::copy_n(backend.c_str(), std::min(backend.size(), sizeof(p8.video_encoder_backend) - 1),
                        p8.video_encoder_backend);
            p8.video_record_dropped = mp4_recorder_->dropped();
            p8.video_record_encoded = mp4_recorder_->encoded();
            p8.video_encode_ms = mp4_recorder_->encode_ms();
        }
        RtTelemetryP13 p13{};
        p13.abr_target_bitrate_kbps = 1200;
        p13.osd_simd_active = osd_.simd_active();
        { std::lock_guard lock(publish_mutex_); copy_media_fields(p13, latest_p13_); }
        auto& p12 = p13.p12;
        auto& p11 = p12.p11;
        auto& p10 = p11.p10;
        p12.working_set_mb = rt::process_working_set_mb();
        p12.pip_enabled = !bypass && pip;
        fill_audio_health(p12, audio_.stats());
        {
            std::lock_guard lock(control_mutex_);
            p12.worker_busy = processing_;
            p12.worker_queue_depth = step_requests_ - step_started_;
            p12.worker_queue_high_water = worker_queue_high_water_;
        }
        audio_.fill(p10);
        p10.p9.p8 = p8;
        p11.clock_domain = audio_.domain() == rt::ClockDomain::LIVE_MASTER ? 1 : 0;
        p11.osd_enabled = !bypass && burn_osd;
        cv::Mat export_candidate;
        if (tracked.primary_track_id > 0 || !export_has_lesion_) {
            export_candidate = clean_frame.clone();
            // Exports are always PHI masked, even when the display mask is off.
            rt::mask_phi(export_candidate, rt::PhiMode::Auto);
        }
        yuv_simd_active_.store(media.yuv_simd_active);
        const auto aux_frame = aux_source_.sample(media.pts_us);
        osd_.set_aux_frame(aux_frame);
        aux_stream_active_.store(!aux_frame.empty());
        cv::Mat output_frame = display_frame;
        const bool compose = !bypass && (burn_osd || pip || !aux_frame.empty() || visuals.privacy_mask_mode != RT_PRIVACY_OFF);
        if (compose) {
            const auto osd_start = steady_now_ns();
            osd_.set_visual_modes(visuals.privacy_mask_mode, visuals.hud_style_mode);
            cv::Mat osd_output_(height_, width_, CV_8UC3, scratch_->allocate(pixels * 3));
            osd_.render_into(display_frame, osd_output_, p10, track_snapshot, burn_osd, pip, &spatial_);
            visuals.privacy_masked_ratio = osd_.privacy_masked_ratio();
            output_frame = osd_output_;
            blackbox_.record(frame_index_, rt::Stage::OSD, osd_start, steady_now_ns());
            p11.osd_compose_ms = ms_between(osd_start, steady_now_ns());
        } else if (!bypass && render_annotations_) {
            output_frame = display_frame.clone();
        }
        if (!bypass && render_annotations_) {
            if (!burn_osd) spatial_.draw(output_frame);
            draw_annotations(output_frame, tracked, width_, height_);
        }
        // The bypass warning belongs on the display copy, never on the raw poll buffer.
        if (interlock && (burn_osd || (render_annotations_ && !bypass))) {
            if (bypass) output_frame = clean_frame.clone();
            rt::OsdCompositor::draw_interlock(output_frame);
        }
        const auto odometry = navigation_.advance(output_frame.size(), tracked, quality_score.sweep, physical,
                                                   optics, source_pts_us, bypass, odom_damping_);
        if (igtl_port_) navigation_.publish(igtl_, output_frame, tracked, quality_score.sweep,
            physical, polyp_memory_.memory(), source_pts_us, bypass, true, tool, lumen, boundary);
        const cv::Mat& record_frame = compose ? output_frame : display_frame;
        if (logger_) logger_->log("info", "frame_published");

        latency_.add(0, media.decode_ms);
        latency_.add(1, telemetry.last_preprocess_ms);
        latency_.add(2, telemetry.last_infer_ms);
        latency_.add(3, telemetry.last_tracker_ms);
        if (compose) latency_.add(4, p11.osd_compose_ms);
        MediaJob media_job;
        media_job.telemetry = p13;
        media_job.runtime = frame_config;
        media_job.output = output_frame.clone();
        media_job.recording = record_frame.data == output_frame.data ? media_job.output : record_frame.clone();
        media_job.tracks = track_snapshot;
        media_job.flows = flow_snapshot;
        media_job.markers.assign(audio_.markers().begin(), audio_.markers().end());
        media_job.cues.assign(audio_.cue_pcm().begin(), audio_.cue_pcm().end());
        if (mp4_recorder_) media_job.pcm.assign(audio_.pcm().begin(), audio_.pcm().end());
        media_job.active_ep = runtime.active_ep;
        media_job.io_binding = !bypass && (direct || model_->binding != nullptr);
        media_job.case_id = case_id;
        media_job.dropped = dropped_;
        media_job.capture_ns = total_start_ns;
        media_job.vascular_enhance_active = enhanced;
        media_job.quality = quality_score;
        if (shm_sink_ && !burn_osd && !render_annotations_) media_job.shm_spatial = spatial_;
        media_job.gpu_active = gpu_active;
        media_job.transfer_mode = yuv_direct ? (simd ? "CPU-YUV-AVX2" : "CPU-YUV-Scalar") :
            !gpu_active ? "CPU-AVX2" : direct ? "D3D11-DirectML-IoBinding" :
            used_async ? "D3D11-AsyncPingPong" : "D3D11-Sync";
        const auto& adapter_name = (gpu_active ? gpu : cpu_preprocessor_).adapter_name();
        std::copy_n(adapter_name.data(), std::min(adapter_name.size(), media_job.gpu_adapter.size() - 1),
                    media_job.gpu_adapter.data());
        {
            std::lock_guard<std::mutex> lock(publish_mutex_);
            // Legacy annotation views remain opt-in; burn-osd affects encoded
            // output only, never the raw BGR view used by inference consumers.
            if (!bypass && render_annotations_) frame = output_frame.clone();
            copy_media_fields(p13, latest_p13_);
            auto& p9 = p10.p9;
            latest_p13_ = p13;
            latest_quality_ = quality_score;
            acceleration_.clinical = {interlock, audit_.size(), morphology, vessels, events, tool, lumen,
                                      bypass ? rt::SpecularStats{} : specular_.stats, boundary};
            acceleration_.clinical.odometry = odometry;
            acceleration_.clinical.multi = multi;
            acceleration_.clinical.clinical_bundle_exports = bundle_exports_;
            acceleration_.memory = polyp_memory_.memory();
            acceleration_.igtl = igtl_.stats();
            acceleration_.optics = optics;
            if (workflow_case_ != case_id) {
                workflow_case_ = case_id;
                timeline_.clear();
                photos_->reset();
            }
            if (timeline_.empty() || timeline_.back().phase != workflow.phase)
                timeline_.push_back({workflow.phase, tracked.frame_index, source_pts_us});
            if (!bypass) photos_->submit(clean_frame, tracked, quality, acceleration_.memory, workflow.phase, source_pts_us);
            workflow.autodoc_captured_count = photos_->count();
            acceleration_.workflow = workflow;
            acceleration_.robustness.glare_ratio = quality.glare_ratio;
            acceleration_.robustness.artifact_suppressed_frames += suppressed;
            acceleration_.frontend.gray_plane_reused_frames += tracked.gray_plane_reused;
            acceleration_.frontend.blur_suppressed_frames += suppressed && quality.blur_dominant;
            ++acceleration_.processed;
            acceleration_.skipped += skipped;
            acceleration_.scheduling.aborted += schedule_.aborted();
            acceleration_.reused += tracked.features_reused;
            acceleration_.interval = interval;
            if (skipped) media_job.transfer_mode = latest_mode_;
            else acceleration_.yuv_direct = yuv_direct;
            acceleration_.visuals = visuals;
            const auto& covariance = tracked.primary_prediction_covariance;
            acceleration_.frame_prediction = {covariance.rx, covariance.ry, covariance.angle_rad, skipped};
            acceleration_.sweep = quality_score.sweep;
            acceleration_.safety = watchdog_->stats();
            acceleration_.safety.hotpath_alloc_count = scratch_->allocations() + model_->input_arena.allocations() +
                tracker_->scratch_allocations();
            acceleration_.safety.peak_working_set_mb = rt::process_working_set_mb(true);
            media_job.acceleration = acceleration_;
            media_job.acceleration.clip_triggered = first_lock;
            latest_gpu_active_ = media_job.gpu_active;
            latest_mode_ = media_job.transfer_mode;
            latest_gpu_adapter_ = media_job.gpu_adapter.data();
            vascular_enhance_active_.store(enhanced);
            latest_telemetry_ = p9.p8;
            latest_p9_ = p9;
            latest_p10_ = p10;
            latest_p11_ = p11;
            latest_p12_ = p12;
            if (!export_candidate.empty()) {
                export_frame_ = std::move(export_candidate);
                export_case_ = case_id;
                export_telemetry_ = p10;
                export_tracks_ = track_snapshot;
                export_spatial_ = spatial_;
                export_clinical_ = acceleration_.clinical;
                export_nominal_ = camera_intrinsics_.enabled();
                export_has_lesion_ = tracked.primary_track_id > 0;
            }
            latest_tracks_ = std::move(track_snapshot);
            latest_flows_ = std::move(flow_snapshot);
            latest_slot_ = render_slot;
            ++publish_version_;
        }
        media_job.submitted_ns = steady_now_ns();
        if (!media_output_->submit([this, job = std::move(media_job)]() mutable { encode_output(std::move(job)); }))
            throw std::runtime_error("media output is closed");
        if (!async_media_ || (processing_step_ && processing_wait_media_)) media_output_->drain();
        ++frame_index_;
        return ProcessResult::Ok;
    }

    int width_ = 0;
    int height_ = 0;
    int capacity_ = 4;
    bool render_annotations_ = false;
    const rt::PipelineConfig config_;
    int watchdog_timeout_ms_ = config_.watchdog_timeout_ms;
    int watchdog_test_stall_frames_ = config_.watchdog_test_stall_frames;
    Ort::Env env_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<rt::FrameArenaAllocator> scratch_;
    std::vector<float> discard_tensor_;
    rt::FlightBlackbox blackbox_;
    std::unique_ptr<rt::ClinicalWatchdog> watchdog_;
    bool fused_frontend_ = true;
    std::unique_ptr<rt::D3d11Preprocessor> gpu_preprocessor_;
    rt::D3d11Preprocessor cpu_preprocessor_{"cpu"};
    std::string gpu_preprocess_mode_ = "auto";
    std::unique_ptr<rt::DmlBinding> dml_;
    bool gpu_async_ = true;
    const char* latest_mode_ = "CPU-AVX2";
    rt::LatencyMatrix latency_;
    std::atomic<int> detect_interval_{1};
    rt::DetectionSchedule schedule_;
    rt::DetectionScratch detection_scratch_;
    rt::AccelerationStats acceleration_;
    std::shared_ptr<rt::CaseSessionStore> cases_;
    std::string quality_case_, export_case_;
    std::mutex clip_mutex_;
    std::string confirmed_case_, manual_case_;
    rt::InstrumentGuard instrument_;
    rt::BoundaryUncertaintyEstimator boundary_;
    bool boundary_adaptive_ = true;
    bool odom_damping_ = true;
    std::uint32_t bundle_exports_ = 0; // publish_mutex_
    rt::LumenMosaicMapper mosaic_;
    bool mt_enabled_ = true;
    bool instrument_enabled_ = true;
    rt::WorkflowPhaseEngine workflow_;
    std::unique_ptr<rt::AutoPhotoDocManager> photos_;
    std::vector<rt::PhaseStart> timeline_; // published transitions only
    std::string workflow_case_;
    rt::QualityScorer quality_scorer_;
    rt::PolypMemoryTracker polyp_memory_;
    std::atomic<rt::OpticsConfig> optics_config_{rt::OpticsConfig{}};
    rt::LumenOpticsEstimator optics_;
    rt::AuditLedger audit_;
    rt::CameraIntrinsics camera_intrinsics_;
    rt::ClinicalInterlock interlock_;
    rt::VesselnessAnalyzer vesselness_;
    rt::SpecularRestorer restorer_;
    rt::SpecularFrame specular_;
    rt::SafetyFirstMultiTracker multi_tracker_;
    std::atomic<bool> safety_first_{true};
    std::atomic<bool> specular_enabled_{true};
    std::atomic<double> completed_latency_ms_{0};
    rt::ClinicalStats export_clinical_{};
    bool export_nominal_ = false;
    rt::QualityScore latest_quality_; // guarded by publish_mutex_
    bool latest_gpu_active_ = false;
    std::string latest_gpu_adapter_ = "cpu";
    std::atomic<int> jpeg_quality_{75};
    rt::FastJpegEncoder jpeg_encoder_;
    std::vector<uint8_t> jpeg_;
    int dropped_ = 0;
    rt::FramePacket pending_packet_;
    rt::FramePacket metadata_packet_;
    std::unique_ptr<rt::H264StreamEncoder> stream_encoder_;
    std::unique_ptr<rt::H264StreamEncoder> hls_low_encoder_;
    cv::Mat hls_low_frame_;
    std::atomic<int> hls_variant_count_{0};
    std::string srtp_key_;
    std::unique_ptr<rt::H264StreamEncoder> rtp_encoder_;
    std::unique_ptr<rt::RtpUdpStreamer> rtp_streamer_;
    rt::OsdCompositor osd_;
    rt::SpatialHud spatial_, export_spatial_;
    rt::OsdCompositor shm_osd_;
    cv::Mat shm_frame_;
    rt::MucosalEnhancer mucosal_enhancer_;
    std::atomic<int> vascular_mode_{static_cast<int>(rt::VascularEnhancementMode::Auto)};
    std::atomic<bool> vascular_enhance_active_{false};
    std::atomic<double> cold_start_first_frame_ms_{0};
    mutable std::mutex hls_mutex_;
    std::mutex hls_borrow_mutex_;
    std::unique_ptr<rt::CmafHlsMuxer> hls_muxer_;
    bool hls_finished_ = false; // guarded by hls_mutex_
    std::shared_ptr<const std::vector<std::uint8_t>> hls_borrowed_;
    std::atomic<std::uint64_t> hls_active_segments_{0}, hls_sequence_{0};
    std::unique_ptr<rt::RtspLiteServer> rtsp_server_;
    std::unique_ptr<rt::SharedMemoryVideoSink> shm_sink_;
    std::string shm_name_;
    int rtsp_timeout_sec_ = 15;
    rt::H264ParameterSets stream_parameters_;
    mutable std::mutex codec_mutex_;
    std::string observed_codec_;
    rt::AuxiliaryVideoSource aux_source_;
    std::unique_ptr<rt::AsyncRingLogger> logger_;
    int igtl_port_ = 0;
    rt::OpenIgtlServer igtl_;
    rt::NavigationStream navigation_;
    int rtsp_port_ = 0;
    bool yuv_simd_ = true;
    std::string aux_video_, log_file_;
    std::atomic<bool> yuv_simd_active_{false}, aux_stream_active_{false};
    mutable std::mutex runtime_mutex_;
    RtRuntimeConfig runtime_config_{31u, 0.15f, 450, 1200, 0, -1};
    rt::VisualStats visuals_;
    std::string rtsp_auth_, clip_dir_;
    std::unique_ptr<rt::AACStreamEncoder> aac_encoder_;
    std::unique_ptr<rt::EventClipRecorder> clip_recorder_;
    std::vector<float> cue_float_;
    std::atomic<unsigned> clip_control_{2u}; // bit 0: pending manual trigger; bit 1: closed admission.
    std::atomic<float> active_conf_threshold_{0.15f};
    std::atomic<std::int64_t> confirmed_clip_pts_{-1};
    std::int64_t media_pts_us_ = -1;
    std::set<int> confirmed_track_ids_;
    bool simd_enabled_ = true, async_media_ = true;
    int rtcp_port_ = 0;
    int fec_group_ = 0;
    bool kalman_track_ = true;
    std::unique_ptr<rt::MediaOutputWorker> media_output_;
    std::uint64_t packet_publish_version_ = 0;
    std::string rtp_dst_, sdp_out_;
    std::atomic<std::uint64_t> stream_control_{0};  // bit zero: MJPEG; upper bits: generation.
    std::atomic<bool> keyframe_requested_{true};
    std::uint64_t stream_generation_ = UINT64_MAX;
    std::uint64_t sei_packets_injected_ = 0;
    double stream_bitrate_kbps_ = 0;
    bool stream_failed_ = false;
    std::string stream_rfc6381_;
    rt::FramePacket latest_packet_;
    rt::FramePacket borrowed_packet_;
    std::uint64_t last_packet_version_ = 0;
    std::array<cv::Mat, kFramePoolCount> frame_pool_;
    rt::ExecutionProfiler profiler_;
    rt::OpticalModalityDetector modality_detector_;
    std::atomic<int> modality_mode_{static_cast<int>(rt::OpticalModalityMode::Auto)};
    std::unique_ptr<rt::OpticalFlowTracker> tracker_;
    cv::VideoCapture capture_;
    rt::FFmpegVideoReader media_reader_;
    std::unique_ptr<rt::FMP4VideoRecorder> mp4_recorder_;
    std::string demuxer_ = "ffmpeg";
    std::string record_mp4_path_;
    rt::ClinicalAudio audio_;
    std::string audio_source_ = "auto";
    std::atomic<bool> audio_muted_{false};
    std::string clock_domain_ = "auto", video_path_;
    bool live_loop_ = false, network_input_ = false;
    int io_timeout_ms_ = 2000;
    std::atomic<bool> rebase_requested_{true}, reopen_requested_{false};
    std::int64_t last_pts_us_ = -1;
    bool media_finished_ = true;
    double fps_ = 25.0;
    std::uint64_t frame_index_ = 0;

    std::mutex lifecycle_mutex_;
    std::mutex control_mutex_;
    std::condition_variable control_cv_;
    std::thread worker_;
    bool started_ = false;
    bool running_ = false;
    bool processing_ = false;
    bool processing_step_ = false;
    bool processing_wait_media_ = true;
    std::deque<bool> step_wait_media_;
    bool stop_requested_ = false;
    bool ended_ = false;
    bool errored_ = false;
    std::uint64_t step_requests_ = 0;
    std::uint64_t step_started_ = 0;
    std::uint64_t step_completed_ = 0;
    std::uint64_t worker_queue_high_water_ = 0;

    mutable std::mutex error_mutex_;
    std::string last_error_;

    std::mutex publish_mutex_;
    RtTelemetryEx current_{};  // Worker-owned, includes cumulative QC counters.
    rt::LoadGovernor governor_;
    double latency_target_ms_ = 120.0;
    std::string seg_model_;
    std::unique_ptr<rt::AsyncRoiRefiner> refiner_;
    RtTelemetryP8 latest_telemetry_{};
    RtTelemetryP9 latest_p9_{};
    RtTelemetryP10 latest_p10_{};
    RtTelemetryP11 latest_p11_{};
    RtTelemetryP12 latest_p12_{};
    RtTelemetryP13 latest_p13_{};
    cv::Mat export_frame_;
    RtTelemetryP10 export_telemetry_{};
    std::vector<RtTrackInfo> export_tracks_;
    bool export_has_lesion_ = false;
    rt::PhiMode phi_mode_ = rt::PhiMode::Auto;
    std::string mine_dir_;
    std::unique_ptr<rt::HardExampleMiner> miner_;
    float forceps_span_mm_ = 7.0f;
    float injected_span_px_ = 0;
    rt::ScaleCalibrator calibrator_;
    std::vector<RtTrackInfo> latest_tracks_;
    std::vector<RtFlowVec> latest_flows_;
    std::uint64_t publish_version_ = 0;
    std::uint64_t last_poll_version_ = 0;
    std::size_t latest_slot_ = kFramePoolCount;
    std::size_t view_slot_ = kFramePoolCount;
};

Engine* as_engine(void* handle, int32_t& code) {
    if (handle == nullptr) {
        tls_creation_error = "engine handle is null";
        code = RT_RC_ERR_ARGUMENT;
        return nullptr;
    }
    return static_cast<Engine*>(handle);
}

}  // namespace

extern "C" {

RT_CORE_API void* RT_CORE_CALL rt_engine_create(const char* model_path,
                                                int32_t width,
                                                int32_t height,
                                                int32_t capacity,
                                                int32_t render_annotations) {
    return rt_engine_create_p6(model_path, width, height, capacity, render_annotations,
                               "auto", 0, 1, 0, "");
}

RT_CORE_API void* RT_CORE_CALL rt_engine_create_p6(
    const char* model_path, int32_t width, int32_t height, int32_t capacity,
    int32_t render_annotations, const char* ep, int32_t gpu_id, int32_t io_binding,
    int32_t threads, const char* depth_model) {
    return rt_engine_create_p22(model_path, width, height, capacity, render_annotations,
                                ep, gpu_id, io_binding, threads, depth_model, 0);
}

RT_CORE_API void* RT_CORE_CALL rt_engine_create_p22(
    const char* model_path, int32_t width, int32_t height, int32_t capacity,
    int32_t render_annotations, const char* ep, int32_t gpu_id, int32_t io_binding,
    int32_t threads, const char* depth_model, int32_t ort_spin) {
    try {
        if (!model_path) throw std::invalid_argument("model path is null");
        if (ort_spin != 0 && ort_spin != 1) throw std::invalid_argument("ort_spin must be 0 or 1");
        if ((render_annotations != 0 && render_annotations != 1) || (io_binding != 0 && io_binding != 1))
            throw std::invalid_argument("render_annotations and io_binding must be 0 or 1");
        if (!ep || gpu_id < 0 || threads < 0) throw std::invalid_argument("invalid EP configuration");
        rt::PipelineConfig config;
        config.model = model_path;
        config.execution_provider = rt::parse_execution_provider_preference(ep);
        config.gpu_id = gpu_id;
        config.threads = threads;
        config.ort_spin = ort_spin != 0;
        config.io_binding = io_binding != 0;
        config.depth_model = depth_model ? depth_model : "";
        return new Engine(std::move(config), width, height, capacity, render_annotations != 0);
    } catch (const std::exception& error) {
        tls_creation_error = error.what();
        return nullptr;
    } catch (...) {
        tls_creation_error = "unknown exception during engine creation";
        return nullptr;
    }
}

RT_CORE_API void RT_CORE_CALL rt_engine_destroy(void* engine) {
    delete static_cast<Engine*>(engine);
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_last_error(void* engine) {
    if (engine == nullptr) {
        return tls_creation_error.c_str();
    }
    return static_cast<Engine*>(engine)->last_error();
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_start(void* engine,
                                                 const char* video_path) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        if (video_path == nullptr) {
            return handle->start(std::string());
        }
        return handle->start(video_path);
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_pause(void* engine) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        return handle->pause();
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_resume(void* engine) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        return handle->resume();
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_step(void* engine) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        return handle->step();
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_stop(void* engine) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        return handle->stop();
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_model(void* engine, const char* path) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_model(path) : RT_RC_ERR_ARGUMENT;
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_active_ep(void* engine) {
    try {
        return engine ? static_cast<Engine*>(engine)->active_ep() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_jpeg_quality(void* engine, int32_t quality) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_jpeg_quality(quality) : RT_RC_ERR_ARGUMENT;
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_optical_modality_mode(
    void* engine, const char* mode) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_optical_modality_mode(mode)
                      : RT_RC_ERR_ARGUMENT;
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_export_perfetto_trace(
    void* engine, const char* path) {
    try {
        return engine ? static_cast<Engine*>(engine)->export_perfetto_trace(path)
                      : RT_RC_ERR_ARGUMENT;
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_perfetto_trace_json(void* engine) {
    try {
        return engine ? static_cast<Engine*>(engine)->perfetto_trace_json() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_packet(void* engine, RtPacketView* packet) {
    try {
        return engine ? static_cast<Engine*>(engine)->poll_latest_packet(packet) : RT_RC_ERR_ARGUMENT;
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest(
    void* engine, RtTelemetry* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, uint8_t* bgr_frame,
    int32_t bgr_bytes) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        return handle->poll_latest(telemetry, tracks, track_capacity, track_count,
                                   flow_vectors, flow_capacity, flow_count,
                                   bgr_frame, bgr_bytes);
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view(
    void* engine, RtTelemetry* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    int32_t code = RT_RC_OK;
    Engine* handle = as_engine(engine, code);
    if (handle == nullptr) {
        return code;
    }
    try {
        if (!view) {
            return RT_RC_ERR_ARGUMENT;
        }
        return handle->poll_latest(
            telemetry, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view);
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_ex(
    void* engine, RtTelemetryEx* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, telemetry);
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_stage2(
    void* engine, const char* path, double target_ms) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_stage2(path, target_ms) : RT_RC_ERR_ARGUMENT;
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p2(
    void* engine, RtTelemetryP2* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, &telemetry->qc, &telemetry->refinement);
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p4(
    void* engine, RtTelemetryP4* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        auto& p2 = telemetry->p2;
        return static_cast<Engine*>(engine)->poll_latest(
            &p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, &p2.qc, &p2.refinement, &telemetry->radar);
    } catch (...) {
        return RT_RC_ERR_RUNTIME;
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_forceps_span_mm(void* engine, float mm) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_forceps_span(mm) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_camera_intrinsics(
    void* engine, double fx, double fy, double cx, double cy, double k1, double k2,
    double nominal_working_distance_mm) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_camera_intrinsics(
            fx, fy, cx, cy, k1, k2, nominal_working_distance_mm) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_inject_forceps_span_px(void* engine, float px) {
    try {
        return engine ? static_cast<Engine*>(engine)->inject_span(px) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p5(
    void* engine, RtTelemetryP5* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        auto& p2 = telemetry->p4.p2;
        return static_cast<Engine*>(engine)->poll_latest(
            &p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, &p2.qc, &p2.refinement,
            &telemetry->p4.radar, &telemetry->physical);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_ep_device_label(void* engine) {
    try {
        return engine ? static_cast<Engine*>(engine)->ep_device_label() : nullptr;
    } catch (...) { return nullptr; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p6(
    void* engine, RtTelemetryP6* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p5.p4.p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p7(
    void* engine, const char* mode, const char* directory) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_p7(mode, directory) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_mining_stats(
    void* engine, int32_t* mined, int32_t* dropped, int32_t* errors) {
    if (!engine || !mined || !dropped || !errors) return RT_RC_ERR_ARGUMENT;
    try {
        const auto stats = static_cast<Engine*>(engine)->mining_stats();
        *mined = stats.mined;
        *dropped = stats.dropped;
        *errors = stats.errors;
        return RT_RC_OK;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p7(
    void* engine, RtTelemetryP7* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p6.p5.p4.p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_media(
    void* engine, const char* demuxer, const char* record_path) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_media(demuxer, record_path)
                      : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p8(
    void* engine, RtTelemetryP8* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p7.p6.p5.p4.p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_stream_codec(void* engine, const char* codec) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_stream_codec(codec) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_request_keyframe(void* engine) {
    return engine ? static_cast<Engine*>(engine)->request_keyframe() : RT_RC_ERR_ARGUMENT;
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p9(
    void* engine, RtTelemetryP9* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p8.p7.p6.p5.p4.p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_audio(
    void* engine, const char* source, int32_t muted) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_audio(source, muted) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_audio_muted(void* engine, int32_t muted) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_audio_muted(muted) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p10(
    void* engine, RtTelemetryP10* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p9.p8.p7.p6.p5.p4.p2.qc.base, tracks, track_capacity, track_count, flow_vectors,
            flow_capacity, flow_count, nullptr, 0, view, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p11(
    void* engine, const char* domain, int32_t burn, int32_t loop, int32_t timeout) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_p11(domain, burn, loop, timeout)
                      : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_export_dicom_sc(void* engine, const char* path) {
    try {
        return engine ? static_cast<Engine*>(engine)->export_dicom_sc(path) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_export_dicom_sr(void* engine, const char* path) {
    try {
        return engine ? static_cast<Engine*>(engine)->export_dicom_sr(path) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API const uint8_t* RT_CORE_CALL rt_engine_get_dicom_sr(void* engine, uint32_t* length) {
    if (!length) return nullptr;
    *length = 0;
    if (!engine) return nullptr;
    try {
        thread_local std::vector<std::uint8_t> bytes;
        auto* core = static_cast<Engine*>(engine);
        bytes = core->dicom_sr();
        if (bytes.empty() || bytes.size() > UINT32_MAX) return nullptr;
        core->record_sr(bytes);
        *length = static_cast<uint32_t>(bytes.size());
        return bytes.data();
    } catch (...) { return nullptr; }
}

RT_CORE_API const uint8_t* RT_CORE_CALL rt_engine_get_clinical_bundle(void* engine, uint32_t* length) {
    if (!length) return nullptr;
    *length = 0;
    if (!engine) return nullptr;
    try {
        thread_local std::vector<std::uint8_t> bytes;
        auto* core = static_cast<Engine*>(engine);
        bytes = core->clinical_bundle();
        if (bytes.empty() || bytes.size() > UINT32_MAX) return nullptr;
        *length = static_cast<uint32_t>(bytes.size());
        return bytes.data();
    } catch (...) { return nullptr; }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_fhir_bundle_json(void* engine) {
    try { return engine ? static_cast<Engine*>(engine)->fhir_bundle_json() : nullptr; }
    catch (...) { return nullptr; }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_audit_verify_json(void* engine) {
    try { return engine ? static_cast<Engine*>(engine)->audit_verify_json() : nullptr; }
    catch (...) { return nullptr; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p11(
    void* engine, RtTelemetryP11* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p10.p9.p8.p7.p6.p5.p4.p2.qc.base, tracks, track_capacity, track_count,
            flow_vectors, flow_capacity, flow_count, nullptr, 0, view,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p12(
    void* engine, int32_t pip, const char* destination, const char* sdp) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_p12(pip, destination, sdp)
                      : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_health_json(void* engine) {
    try {
        if (engine) return static_cast<Engine*>(engine)->health();
        const auto store = rt::CaseSessionStore::open("data/cases_catalog.jsonl");
        thread_local std::string json;
        json = rt::navigation_health(rt::with_memory(rt::with_vessels(rt::with_clinical(
            rt::with_safety(rt::idle_p28(store->active_id(), store->count()))))), "idle");
        return json.c_str();
    } catch (...) {
        return R"({"schema_version":41,"safety_first":true,"safety_first_active":true,"active_lesion_count":0,"small_lesion_rescued_count":0,"active_lesions":[],"multi_tracker_mean_iou":0,"multi_tracker_matches":0,"multi_tracker_ns":0,"odom_lcc_gain":1,"odom_radial_offset_mm":0,"odom_damped_steps":0,"clinical_bundle_exports":0,"odom_x_mm":0,"odom_y_mm":0,"odom_compute_ns":0,"boundary_uncertainty_score":-1,"contour_uncertainty_mm":-1,"size_risk_tier":0,"boundary_estimator_ns":0,"specular_restore":true,"specular_restore_active":false,)"
               R"("specular_restored_pixels":0,"specular_restore_ms":0,"lumen_coverage_pct":0,"lumen_keyframes_count":0,"paris_class_code":null,)"
               R"("nice_class_code":null,"lumen_grid":null,"lumen_mt_enabled":null,"lumen_mosaic_ns":0,"tool_present":0,"tool_interaction_active":0,"tool_tip_x":null,"tool_tip_y":null,)"
               R"("tool_lesion_distance_mm":null,"tool_boundary_x":null,"tool_boundary_y":null,"instrument_guard_ns":0,"workflow_phase":0,"effective_withdrawal_sec":0,"autodoc_captured_count":0,"workflow_phase_ns":0,"lumen_center_x":0.5,"lumen_center_y":0.5,"lumen_confidence":0,)"
               R"("optics_comp_ms":0,"optics_enabled":false,"optics_strength":0.7,"igtl_connected_clients":0,"igtl_port":0,"igtl_packets_sent":0,"igtl_bytes_sent":0,"igtl_frames_serialized":0,"igtl_serialization_ns":0,"state":"error","healthy":false,"sweep_depth_mm":0,"sweep_arc_length_px":0,)"
               R"("uncovered_quadrant_mask":15,"sweep_dx_px":0,"sweep_dy_px":0,"clinical_interlock_active":false,"audit_chain_length":0,"lesion_diameter_mm":0,"lesion_area_mm2":0,"lesion_irregularity_index":0,"vascular_density_index":null,"frangi_roi_ms":null,)"
               R"("unique_lesion_count":0,"reid_recall_count":0,"unique_lesion_id":0,"bbps_score":null,"low_cleanliness":null,)"
               R"("mucosa_visible_ratio":null,"obscured_ratio":null,"lesion_links":[],"ghost_anchors":[]})";
    }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p12(
    void* engine, RtTelemetryP12* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base, tracks, track_capacity, track_count,
            flow_vectors, flow_capacity, flow_count, nullptr, 0, view,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_step_async(void* engine) {
    try { return engine ? static_cast<Engine*>(engine)->step(false) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p13(
    void* engine, int32_t simd, int32_t async_media, int32_t rtcp_port) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p13(simd, async_media, rtcp_port) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p13(
    void* engine, RtTelemetryP13* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p14(
    void* engine, int32_t port, int32_t simd, const char* aux, const char* log) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p14(port, simd, aux, log) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p14(
    void* engine, RtTelemetryP14* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p15(void* engine, const char* auth, const char* directory) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p15(auth, directory) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_update_runtime_config(void* engine, const RtRuntimeConfig* config) {
    try { return engine ? static_cast<Engine*>(engine)->update_runtime_config(config) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_trigger_event_clip(void* engine) {
    try { return engine ? static_cast<Engine*>(engine)->trigger_event_clip() : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p15(
    void* engine, RtTelemetryP15* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p16(void* engine, int32_t timeout, const char* mapping) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p16(timeout, mapping) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p16(
    void* engine, RtTelemetryP16* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_vascular_enhancement(void* engine, const char* mode) {
    try { return engine ? static_cast<Engine*>(engine)->set_vascular_enhancement(mode) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_get_hls_resource(void* engine, const char* name, RtPacketView* view) {
    try { return engine ? static_cast<Engine*>(engine)->get_hls_resource(name, view) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p17(
    void* engine, RtTelemetryP17* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_srtp(void* engine, const char* key) {
    try { return engine ? static_cast<Engine*>(engine)->configure_srtp(key) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}
RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p18(
    void* engine, RtTelemetryP18* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_gpu_preprocess(void* engine, const char* mode) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_gpu_preprocess(mode) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p19(
    void* engine, RtTelemetryP19* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p20(void* engine, const char* path, int32_t gpu_async) {
    try {
        return engine ? static_cast<Engine*>(engine)->configure_p20(path, gpu_async) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p20(
    void* engine, RtTelemetryP20* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_set_detect_interval(void* engine, int32_t interval) {
    try {
        return engine ? static_cast<Engine*>(engine)->set_detect_interval(interval) : RT_RC_ERR_ARGUMENT;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p21(
    void* engine, RtTelemetryP21* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p22(
    void* engine, RtTelemetryP22* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p23(void* engine, int32_t kalman, int32_t fec) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p23(kalman, fec) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p23(
    void* engine, RtTelemetryP23* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p26(void* engine, int32_t trail, int32_t radar) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p26(trail, radar) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p26(
    void* engine, RtTelemetryP26* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p27(
    void* engine, RtTelemetryP27* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p28(
    void* engine, RtTelemetryP28* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p29(
    void* engine, RtTelemetryP29* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_watchdog(void* engine, int32_t timeout_ms, int32_t stall_frames) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_watchdog(timeout_ms, stall_frames); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p30(
    void* engine, RtTelemetryP30* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p31(
    void* engine, RtTelemetryP31* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p32(
    void* engine, RtTelemetryP32* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p33(
    void* engine, RtTelemetryP33* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p34(
    void* engine, RtTelemetryP34* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p35(
    void* engine, RtTelemetryP35* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p36(
    void* engine, RtTelemetryP36* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p35.p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p37(
    void* engine, RtTelemetryP37* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p36.p35.p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p38(
    void* engine, RtTelemetryP38* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p37.p36.p35.p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p39(
    void* engine, RtTelemetryP39* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p38.p37.p36.p35.p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p40(
    void* engine, RtTelemetryP40* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p39.p38.p37.p36.p35.p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p41(
    void* engine, RtTelemetryP41* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p40.p39.p38.p37.p36.p35.p34.p33.p32.p31.p30.p29.p28.p27.p26.p25.p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_safety_first(void* engine, int32_t enabled) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_safety_first(enabled); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_boundary_adaptation(void* engine, int32_t enabled) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_boundary_adaptation(enabled); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_odom_damping(void* engine, int32_t enabled) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_odom_damping(enabled); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_specular_restore(void* engine, int32_t enabled) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    return static_cast<Engine*>(engine)->configure_specular_restore(enabled);
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_lumen_mt(void* engine, int32_t enabled) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_lumen_mt(enabled); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_instrument_guard(void* engine, int32_t enabled) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_instrument_guard(enabled); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_photodoc_json(void* engine) {
    try {
        thread_local std::string json;
        json = engine ? static_cast<Engine*>(engine)->photodoc_json() : rt::PhotoSnapshot{}.json({}, {});
        return json.c_str();
    } catch (...) { return nullptr; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_reset_photodoc(void* engine) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try {
        static_cast<Engine*>(engine)->reset_photodoc();
        return RT_RC_OK;
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_optics(void* engine, int32_t enabled, float strength) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    return static_cast<Engine*>(engine)->configure_optics(enabled, strength);
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_igtl(void* engine, int32_t port) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_igtl(port); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_polyp_memory(
    void* engine, int32_t enabled, int32_t lost_frames) {
    if (!engine) return RT_RC_ERR_ARGUMENT;
    try { return static_cast<Engine*>(engine)->configure_polyp_memory(enabled, lost_frames); }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API const char* RT_CORE_CALL rt_engine_get_chrome_trace_json(void* engine) {
    try { return engine ? static_cast<Engine*>(engine)->chrome_trace_json() : nullptr; }
    catch (...) { return nullptr; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p25(void* engine, int32_t privacy, int32_t hud) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p25(privacy, hud) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p25(
    void* engine, RtTelemetryP25* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p24.p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_configure_p24(void* engine, int32_t fused_frontend) {
    try { return engine ? static_cast<Engine*>(engine)->configure_p24(fused_frontend) : RT_RC_ERR_ARGUMENT; }
    catch (...) { return RT_RC_ERR_RUNTIME; }
}

RT_CORE_API int32_t RT_CORE_CALL rt_engine_poll_latest_view_p24(
    void* engine, RtTelemetryP24* telemetry, RtTrackInfo* tracks,
    int32_t track_capacity, int32_t* track_count, RtFlowVec* flow_vectors,
    int32_t flow_capacity, int32_t* flow_count, RtFrameView* view) {
    if (!engine || !telemetry || !view) return RT_RC_ERR_ARGUMENT;
    try {
        return static_cast<Engine*>(engine)->poll_latest(
            &telemetry->p23.p22.p21.p20.p19.p18.p17.p16.p15.p14.p13.p12.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base,
            tracks, track_capacity, track_count, flow_vectors, flow_capacity, flow_count,
            nullptr, 0, view, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, telemetry);
    } catch (...) { return RT_RC_ERR_RUNTIME; }
}
}  // extern "C"
