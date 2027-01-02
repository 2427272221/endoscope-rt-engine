#include "pipeline_engine.hpp"
#include "clinical_interop.hpp"
#include "mucosal_enhancer.hpp"
#include "optical_modality.hpp"
#include "clinical_audio.hpp"
#include "osd_compositor.hpp"
#include "spatial_hud.hpp"
#include "rtp_udp_streamer.hpp"
#include "rtsp_server.hpp"
#include "navigation_stream.hpp"
#include "runtime_diag.hpp"
#include "aux_video_source.hpp"
#include "runtime_health.hpp"
#include "latency_matrix.hpp"
#include "case_session_store.hpp"
#include "dml_binding.hpp"
#include "h264_sei_codec.hpp"
#include "media_output_worker.hpp"
#include "event_clip_recorder.hpp"
#include "shm_video_sink.hpp"

#include "aligned_arena.hpp"
#include "async_roi_refiner.hpp"
#include "scale_calibrator.hpp"
#include "load_governor.hpp"
#include "bounded_queue.hpp"
#include "detection_decoder.hpp"
#include "detection_schedule.hpp"
#include "simd_color.hpp"
#include "flight_recorder.hpp"
#include "ffmpeg_media_io.hpp"
#include "frame_packet.hpp"
#include "phi_masker.hpp"
#include "hard_example_miner.hpp"
#include "lockfree_ring.hpp"
#include "optical_flow_tracker.hpp"
#include "artifact_detector.hpp"
#include "preprocessor.hpp"
#include "d3d11_preprocessor.hpp"
#include "quality_scorer.hpp"
#include "trace_recorder.hpp"

#include "ort_session.hpp"

#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <span>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace rt {

namespace {

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> pipeline_stop{false};
void request_pipeline_stop(int) { pipeline_stop.store(true, std::memory_order_relaxed); }
struct PipelineSignals {
    using Handler = void (*)(int);
    Handler old_int, old_term;
#ifdef SIGBREAK
    Handler old_break;
#endif
    PipelineSignals() {
        pipeline_stop = 0;
        old_int = std::signal(SIGINT, request_pipeline_stop);
        old_term = std::signal(SIGTERM, request_pipeline_stop);
#ifdef SIGBREAK
        old_break = std::signal(SIGBREAK, request_pipeline_stop);
#endif
    }
    ~PipelineSignals() {
        std::signal(SIGINT, old_int);
        std::signal(SIGTERM, old_term);
#ifdef SIGBREAK
        std::signal(SIGBREAK, old_break);
#endif
    }
};

constexpr int kRingCapacity = 4;
constexpr int kCores = 8;

std::string model_variant(const std::string& model_path) {
    std::string normalized = model_path;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char character) {
                       return static_cast<char>(std::tolower(character));
                   });
    if (normalized.find("int8") != std::string::npos &&
        normalized.find("qdq") != std::string::npos) {
        return "Static QDQ INT8";
    }
    if (normalized.find("int8") != std::string::npos) {
        return "Dynamic INT8";
    }
    return "FP32";
}

struct SlotIoBinding {
    Ort::IoBinding binding;
    Ort::Value input;
    Ort::Value output;

    SlotIoBinding(Ort::Session& session, const Ort::MemoryInfo& memory_info,
                  FrameSlot& slot, const char* input_name,
                  const char* output_name, const std::vector<int64_t>& input_shape,
                  const std::vector<int64_t>& output_shape)
        : binding(session),
          input(Ort::Value::CreateTensor<float>(
              memory_info, slot.tensor, kTensorElements, input_shape.data(),
              input_shape.size())),
          output(Ort::Value::CreateTensor<float>(
              memory_info, slot.output, slot.output_elements,
              output_shape.data(), output_shape.size())) {
        binding.BindInput(input_name, input);
        binding.BindOutput(output_name, output);
    }
};

struct SharedState {
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::exception_ptr error;

    void fail(std::exception_ptr value) noexcept {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) {
                error = value;
            }
        }
        failed.store(true, std::memory_order_release);
    }

    std::exception_ptr take_error() {
        std::lock_guard<std::mutex> lock(mutex);
        return error;
    }
};

struct FrameRow {
    QualityScore quality_index;
    double artifact_ms = 0;
    float confidence_scale = 1, top_polyp_score = 0;
    bool artifact_flagged = false, artifact_suppressed = false;
    bool gray_plane_reused = false, blur_suppressed = false, glare_suppressed = false;
    std::string_view transfer_mode;
    bool binding = false;
    bool gpu_preprocess_active = false;
    bool infer_skipped = false, features_reused = false, yuv_direct = false;
    bool extrapolation_aborted = false, ort_spinning_enabled = false;
    std::uint64_t input_ready_ns = 0, input_taken_ns = 0, output_ready_ns = 0, output_taken_ns = 0;
    std::uint64_t media_wait_ns = 0;
    BBox primary_box;
    std::int64_t pts_us = 0;
    RtTelemetryP10 audio{};
    int clock_domain = 0;
    bool osd_enabled = false;
    double osd_compose_ms = 0;
    RtTelemetryP13 health{};
    double demux_ms = 0, media_decode_ms = 0, sws_ms = 0;
    bool hw_decode_active = false;
    int phi_masked_regions = 0, gallery_recoveries = 0;
    double phi_mask_ms = 0;
    MiningStats mining;
    std::uint64_t frame_index = 0;
    std::uint64_t capture_ns = 0;
    std::uint64_t infer_start_ns = 0;
    std::uint64_t preprocess_done_ns = 0;
    std::uint64_t infer_done_ns = 0;
    std::uint64_t postprocess_start_ns = 0;
    std::uint64_t postprocess_done_ns = 0;
    double queue_wait_ms = 0.0;
    double preprocess_ms = 0.0;
    double infer_ms = 0.0;
    double e2e_freshness_ms = 0.0;
    double e2e_result_ms = 0.0;
    double decode_ms = 0.0;
    double quality_ms = 0.0;
    double postprocess_ms = 0.0;
    double blur_score = 0.0;
    double glare_ratio = 0.0;
    std::size_t detections = 0;
    int confirmed_tracks = 0;
    int tentative_tracks = 0;
    int coasting_tracks = 0;
    int id_switches = 0;
    int filtered_noise = 0;
    int primary_track_id = 0;
    bool is_degraded = false;
    bool primary_measured = false;
    bool primary_low_conf = false;
    int primary_missed = 0;
    int frame_gap = 1;
    double norm_area_pct = 0.0;
    double eq_diameter_pct = 0.0;
    double aspect_ratio = 0.0;
    double velocity_px_s = 0.0;
    double tracker_ms = 0.0;
    double cam_dx = 0.0;
    double cam_dy = 0.0;
    float cam_dtheta = 0.0f;
    float cam_scale = 1.0f;
    float camera_sweep_px_s = 0.0f;
    float relative_depth = 1.0f;
    float calibrated_sweep_speed = 0;
    float axial_motion_score = 0;
    double depth_ms = 0;
    int raw_withdrawal_status = 0;  // Paired pixel-only control, same flow/blur gates.
    std::array<float, 4> quadrant_coverage{};
    int blind_spot_mask = 0;
    int withdrawal_status = 0;
    int reid_recoveries = 0;
    RtRefinement refinement{};
    RtPhysicalSize physical{};
    ClinicalStats clinical{};
    WorkflowStats workflow{};
    double stage2_dispatch_ms = 0;
    double window_ms = 0;
    double drop_rate = 0;
};

double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    if (values.size() == 1) {
        return values.front();
    }
    const double rank = static_cast<double>(values.size() - 1) * p / 100.0;
    const std::size_t lower = static_cast<std::size_t>(std::floor(rank));
    const std::size_t upper = static_cast<std::size_t>(std::ceil(rank));
    const double weight = rank - static_cast<double>(lower);
    return values[lower] * (1.0 - weight) + values[upper] * weight;
}

double average(const std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    double total = 0.0;
    for (const double value : values) {
        total += value;
    }
    return total / static_cast<double>(values.size());
}

void sleep_until_ns(std::uint64_t deadline_ns) {
    std::this_thread::sleep_until(
        std::chrono::steady_clock::time_point(
            std::chrono::nanoseconds(deadline_ns)));
}

void pin_current_thread(int core) {
    if (core < 0 || core >= kCores) {
        throw std::runtime_error("thread core id is out of range");
    }
#ifdef _WIN32
    const DWORD_PTR mask = static_cast<DWORD_PTR>(1) << core;
    if (SetThreadAffinityMask(GetCurrentThread(), mask) == 0) {
        throw std::runtime_error("SetThreadAffinityMask failed");
    }
#else
    (void)core;
#endif
}

void write_metrics(const std::string& path, const std::deque<FrameRow>& rows,
                   const PipelineSummary& summary, bool depth_model) {
    const std::filesystem::path output_path(path);
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }
    std::ofstream output(output_path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Unable to open metrics output: " + path);
    }

    output << "active_ep,model_variant,io_binding,io_binding_fallback,"
              "frame_index,capture_ns,infer_start_ns,preprocess_done_ns,"
              "infer_done_ns,postprocess_start_ns,postprocess_done_ns,"
              "queue_wait_ms,preprocess_ms,infer_ms,e2e_freshness_ms,"
              "e2e_result_ms,decode_ms,quality_ms,postprocess_ms,blur_score,"
              "glare_ratio,detections,confirmed_tracks,tentative_tracks,"
              "coasting_tracks,id_switches,filtered_noise,primary_track_id,"
              "is_degraded,norm_area_pct,eq_diameter_pct,aspect_ratio,"
              "velocity_px_s,tracker_ms,cam_dx,cam_dy,frame_gap,primary_track_measured,"
              "primary_low_conf,primary_missed,cam_dtheta,cam_scale,camera_sweep_px_s,"
              "withdrawal_status,reid_recoveries,governor_level,stage2_runs,stage2_dispatch_ms,window_ms,drop_rate,"
              "mask_track_id,mask_frame_index,mask_bbox_area_pct,mask_raw_area_pct,mask_area_pct,"
              "mask_eq_diameter_pct,circularity,bbox_overestimation_pct,"
              "coverage_superior,coverage_inferior,coverage_left,coverage_right,blind_spot_mask,"
              "seg_backend,forceps_span_mm,scale_calibrated,scale_mm_per_px,physical_diameter_mm,physical_area_mm2,"
              "ep_device_label,ep_fallback,depth_backend,relative_depth,calibrated_sweep_speed,"
              "axial_motion_score,depth_ms,raw_withdrawal_status,phi_masked_regions,phi_mask_ms,"
              "hard_cases_mined,hard_cases_dropped,hard_case_errors,gallery_recoveries,"
              "demuxer_backend,hw_decode_active,pts_us,demux_ms,media_decode_ms,sws_ms,"
              "video_encoder_backend,video_record_dropped,video_record_encoded,video_encode_ms,"
              "audio_backend_label,av_sync_offset_ms,av_sync_state,audio_rms_dbfs,"
              "acoustic_alerts_played,voice_markers_count,audio_sample_rate,audio_muted,"
              "voice_activity_active,audio_pts_us,av_sync_corrections,cue_response_latency_ms,"
              "clock_domain,osd_enabled,osd_compose_ms,osd_simd_active,"
              "abr_target_bitrate_kbps,rtcp_fraction_lost,rtcp_jitter_ms,rtcp_rr_received,"
              "encode_queue_depth,encode_dropped_frames,async_encode_ms,gpu_preprocess_active,"
              "eqi_score,eqi_stability_score,eqi_coverage_score,eqi_duration_score,"
              "eqi_modality_score,eqi_measurement_score,eqi_effective_seconds,"
              "infer_skipped,features_reused,yuv_direct_preprocess_active,primary_x1,primary_y1,primary_x2,primary_y2,"
              "extrapolation_aborted,ort_spinning_enabled,input_ready_ns,input_taken_ns,output_ready_ns,output_taken_ns,media_wait_ns,"
              "artifact_ms,sharpness_score,artifact_flagged,confidence_scale,artifact_suppressed,top_polyp_score,clear_frame_ratio,"
              "gray_plane_reused,blur_suppressed,glare_suppressed,"
              "sweep_depth_mm,sweep_arc_length_px,uncovered_quadrant_mask,sweep_dx_px,sweep_dy_px,"
              "clinical_interlock_active,audit_chain_length,lesion_diameter_mm,lesion_area_mm2,lesion_irregularity_index,vascular_density_index,frangi_roi_ms,"
              "unique_lesion_id,unique_lesion_count,reid_recall_count,bbps_score,low_cleanliness,mucosa_visible_ratio,obscured_ratio,"
              "workflow_phase,effective_withdrawal_sec,autodoc_captured_count,workflow_phase_ns,"
              "tool_present,tool_interaction_active,tool_tip_x,tool_tip_y,tool_lesion_distance_mm,instrument_guard_ns,"
              "lumen_coverage_pct,lumen_keyframes_count,paris_class_code,nice_class_code,lumen_mosaic_ns,specular_restore_active,specular_restored_pixels,specular_restore_ms,boundary_uncertainty_score,contour_uncertainty_mm,size_risk_tier,boundary_estimator_ns,"
              "odom_lcc_gain,odom_radial_offset_mm,odom_damped_steps,clinical_bundle_exports,odom_x_mm,odom_y_mm,odom_compute_ns,"
              "safety_first_active,active_lesion_count,small_lesion_rescued_count,multi_tracker_mean_iou,multi_tracker_matches,multi_tracker_ns\n";
    for (const FrameRow& row : rows) {
        output << summary.active_ep << ',' << summary.model_variant << ','
               << summary.io_binding_enabled << ','
               << summary.io_binding_fallback << ','
               << row.frame_index << ',' << row.capture_ns << ','
               << row.infer_start_ns << ',' << row.preprocess_done_ns << ','
               << row.infer_done_ns << ',' << row.postprocess_start_ns << ','
               << row.postprocess_done_ns << ','
               << std::fixed << std::setprecision(3)
               << row.queue_wait_ms << ',' << row.preprocess_ms << ','
               << row.infer_ms << ',' << row.e2e_freshness_ms << ','
               << row.e2e_result_ms << ',' << row.decode_ms << ','
               << row.quality_ms << ',' << row.postprocess_ms << ','
               << std::setprecision(6) << row.blur_score << ','
               << row.glare_ratio << ',' << row.detections << ','
               << row.confirmed_tracks << ',' << row.tentative_tracks << ','
               << row.coasting_tracks << ',' << row.id_switches << ','
               << row.filtered_noise << ',' << row.primary_track_id << ','
               << (row.is_degraded ? 1 : 0) << ',';
        if (row.primary_measured) {
            output << row.norm_area_pct << ',' << row.eq_diameter_pct << ','
                   << row.aspect_ratio << ',' << row.velocity_px_s;
        } else {
            output << ",,,";
        }
        output << ',' << std::setprecision(3) << row.tracker_ms << ','
               << row.cam_dx << ',' << row.cam_dy << ',' << row.frame_gap << ','
               << row.primary_measured << ',' << row.primary_low_conf << ','
               << row.primary_missed << ',' << std::setprecision(6) << row.cam_dtheta << ','
               << row.cam_scale << ',' << row.camera_sweep_px_s << ','
               << row.withdrawal_status << ',' << row.reid_recoveries << ',';
        const auto& m = row.refinement;
        output << m.governor_level << ',' << m.stage2_runs << ',' << row.stage2_dispatch_ms
               << ',' << row.window_ms << ',' << row.drop_rate;
        if (m.contour_count) {
            output << ',' << m.mask_track_id << ',' << m.mask_frame_index << ','
                   << m.mask_bbox_area_pct << ',' << m.mask_raw_area_pct << ',' << m.mask_area_pct
                   << ',' << m.mask_eq_diameter_pct << ',' << m.circularity << ',' << m.bbox_overestimation_pct;
        } else {
            output << ",,,,,,,,";
        }
        for (const auto value : row.quadrant_coverage) output << ',' << value;
        const auto& p = row.physical;
        output << ',' << row.blind_spot_mask << ',' << seg_backend_name(p.seg_backend)
               << ',' << p.forceps_span_mm << ',' << p.scale_calibrated << ',' << p.scale_mm_per_px;
        if (p.physical_area_mm2 > 0) output << ',' << p.physical_diameter_mm << ',' << p.physical_area_mm2;
        else output << ",,";
        output << ',' << summary.ep_device_label << ',' << summary.ep_fallback
               << ',' << (depth_model ? "ONNX" : "PROXY") << ',' << row.relative_depth
               << ',' << row.calibrated_sweep_speed << ',' << row.axial_motion_score
               << ',' << row.depth_ms << ',' << row.raw_withdrawal_status
               << ',' << row.phi_masked_regions << ',' << row.phi_mask_ms
               << ',' << row.mining.mined << ',' << row.mining.dropped << ',' << row.mining.errors
               << ',' << row.gallery_recoveries
               << ',' << (summary.demuxer_backend == "RTRC" ? "RTRC" :
                   (summary.demuxer_backend == "OpenCV" ? "OpenCV" :
                    (row.hw_decode_active ? "D3D11VA" : "FFmpeg-CPU")))
               << ',' << row.hw_decode_active << ',' << row.pts_us
               << ',' << row.demux_ms << ',' << row.media_decode_ms << ',' << row.sws_ms
               << ',' << summary.video_encoder_backend << ',' << summary.video_record_dropped
               << ',' << summary.video_record_encoded << ',' << summary.video_encode_ms
               << ',' << row.audio.audio_backend_label << ',' << row.audio.av_sync_offset_ms
               << ',' << row.audio.av_sync_state << ',' << row.audio.audio_rms_dbfs
               << ',' << row.audio.acoustic_alerts_played << ',' << row.audio.voice_markers_count
               << ',' << row.audio.audio_sample_rate << ',' << row.audio.audio_muted
               << ',' << row.audio.voice_activity_active << ',' << row.audio.audio_pts_us
               << ',' << row.audio.av_sync_corrections << ',' << row.audio.cue_response_latency_ms
               << ',' << (row.clock_domain ? "LIVE_MASTER" : "FILE_PTS")
               << ',' << row.osd_enabled << ',' << row.osd_compose_ms
               << ',' << row.health.osd_simd_active << ',' << row.health.abr_target_bitrate_kbps
               << ',' << row.health.rtcp_fraction_lost << ',' << row.health.rtcp_jitter_ms
               << ',' << row.health.rtcp_rr_received << ',' << row.health.encode_queue_depth
               << ',' << row.health.encode_dropped_frames << ',' << row.health.async_encode_ms
               << ',' << row.gpu_preprocess_active << ',' << row.quality_index.score
               << ',' << row.quality_index.stability_score << ',' << row.quality_index.coverage_score
               << ',' << row.quality_index.duration_score << ',' << row.quality_index.modality_score
               << ',' << row.quality_index.measurement_score << ',' << row.quality_index.effective_seconds
               << ',' << row.infer_skipped << ',' << row.features_reused << ',' << row.yuv_direct
               << ',' << row.primary_box.x1 << ',' << row.primary_box.y1
               << ',' << row.primary_box.x2 << ',' << row.primary_box.y2
               << ',' << row.extrapolation_aborted << ',' << row.ort_spinning_enabled
               << ',' << row.input_ready_ns << ',' << row.input_taken_ns
               << ',' << row.output_ready_ns << ',' << row.output_taken_ns << ',' << row.media_wait_ns
               << std::setprecision(6) << ',' << row.artifact_ms << ',' << row.blur_score << ',' << row.artifact_flagged
               << ',' << row.confidence_scale << ',' << row.artifact_suppressed << ',' << row.top_polyp_score
               << ',' << row.quality_index.clear_frame_ratio << ',' << row.gray_plane_reused
               << ',' << row.blur_suppressed << ',' << row.glare_suppressed
               << ',' << row.quality_index.sweep.sweep_depth_mm << ',' << row.quality_index.sweep.sweep_arc_length_px
               << ',' << row.quality_index.sweep.uncovered_quadrant_mask
               << ',' << row.quality_index.sweep.sweep_dx_px << ',' << row.quality_index.sweep.sweep_dy_px
               << ',' << row.clinical.clinical_interlock_active << ',' << row.clinical.audit_chain_length
               << ',' << row.clinical.morphology.lesion_diameter_mm << ',' << row.clinical.morphology.lesion_area_mm2
               << ',' << row.clinical.morphology.lesion_irregularity_index << ',';
        if (row.clinical.vessels.valid()) {
            output << row.clinical.vessels.vascular_density_index << ',' << row.clinical.vessels.frangi_roi_ms;
        } else {
            output << ',';
        }
        const auto& events = row.clinical.events;
        output << ',' << events.unique_lesion_id << ',' << events.unique_lesion_count
               << ',' << events.reid_recall_count << ',';
        const auto& clean = events.cleanliness;
        if (clean.bbps_score >= 0) {
            output << clean.bbps_score << ',' << clean.low() << ','
                   << clean.mucosa_visible_ratio << ',' << clean.obscured_ratio;
        } else {
            output << ",,,";
        }
        output << ',' << static_cast<int>(row.workflow.phase) << ',' << row.workflow.effective_withdrawal_sec
               << ',' << row.workflow.autodoc_captured_count << ',' << row.workflow.workflow_phase_ns;
        const auto& tool = row.clinical.instrument;
        output << ',' << tool.tool_present << ',' << tool.tool_interaction_active << ',';
        if (tool.tool_present) output << tool.tool_tip_x << ',' << tool.tool_tip_y;
        else output << ',';
        output << ',';
        if (tool.tool_lesion_distance_mm >= 0) output << tool.tool_lesion_distance_mm;
        const auto& lumen = row.clinical.lumen;
        output << ',' << tool.instrument_guard_ns << ',' << lumen.lumen_coverage_pct
               << ',' << lumen.lumen_keyframes_count << ',';
        if (lumen.phenotype.paris_class_code) output << lumen.phenotype.paris_class_code;
        output << ',';
        if (lumen.phenotype.nice_class_code) output << lumen.phenotype.nice_class_code;
        const auto& specular = row.clinical.specular;
        output << ',' << lumen.lumen_mosaic_ns << ',' << specular.active << ','
               << specular.pixels << ',' << specular.ms << ',' << row.clinical.boundary.boundary_uncertainty_score
               << ',' << row.clinical.boundary.contour_uncertainty_mm << ',' << row.clinical.boundary.size_risk_tier
               << ',' << row.clinical.boundary.boundary_estimator_ns;
        const auto& odom = row.clinical.odometry;
        output << ',' << odom.odom_lcc_gain << ',' << odom.odom_radial_offset_mm << ',' << odom.odom_damped_steps
               << ',' << row.clinical.clinical_bundle_exports << ',' << odom.x_mm << ',' << odom.y_mm
               << ',' << odom.odom_compute_ns;
        const auto& multi = row.clinical.multi;
        output << ',' << multi.safety_first_active << ',' << multi.active_lesion_count
               << ',' << multi.small_lesion_rescued_count << ',' << multi.mean_iou
               << ',' << multi.matches << ',' << multi.compute_ns << '\n';
    }
    if (!output) {
        throw std::runtime_error("Unable to write metrics output: " + path);
    }
}

}  // namespace

PipelineSummary run_pipeline(const PipelineConfig& config) {
    const bool is_ring = config.mode == "ring";
    if (config.detect_interval < 0 || config.detect_interval > 3)
        throw std::invalid_argument("invalid detection interval");
    const bool scheduled = config.detect_interval != 1;
    if (!is_ring && config.mode != "fifo") {
        throw std::invalid_argument("pipeline mode must be ring or fifo");
    }
    if (config.capacity <= 0) {
        throw std::invalid_argument("pipeline capacity must be positive");
    }
    if (!config.replay_path.empty() &&
        (!std::isfinite(config.replay_speed) || config.replay_speed <= 0.0)) {
        throw std::invalid_argument("replay speed must be positive");
    }
    if (config.demuxer != "ffmpeg" && config.demuxer != "opencv") {
        throw std::invalid_argument("demuxer must be ffmpeg or opencv");
    }
    if (config.stream_codec != "h264" && config.stream_codec != "mjpeg") {
        throw std::invalid_argument("stream codec must be h264 or mjpeg");
    }
    if (config.rtcp_port < 0 || config.rtcp_port > 65535) {
        throw std::invalid_argument("RTCP port must be in [0, 65535]");
    }
    const auto& source = config.replay_path.empty() ? config.video : config.replay_path;
    for (const auto& output : {config.record_path, config.record_mp4_path}) {
        if (!AvSyncController::is_live_input(source) && !output.empty() && std::filesystem::exists(output) &&
            std::filesystem::equivalent(source, output)) {
            throw std::invalid_argument("recording must not overwrite its source");
        }
    }
    if (!config.record_path.empty() && !config.record_mp4_path.empty() &&
        (std::filesystem::weakly_canonical(config.record_path) ==
         std::filesystem::weakly_canonical(config.record_mp4_path) ||
         (std::filesystem::exists(config.record_path) && std::filesystem::exists(config.record_mp4_path) &&
          std::filesystem::equivalent(config.record_path, config.record_mp4_path)))) {
        throw std::invalid_argument("recording outputs must be distinct");
    }
    const std::string metrics_path = config.metrics_path.empty()
        ? "experiments/cpp_" + config.mode + "_metrics.csv"
        : config.metrics_path;
    const std::string trace_path = config.trace_path.empty()
        ? (is_ring ? "experiments/cpp_trace.json"
                   : "experiments/cpp_fifo_trace.json")
        : config.trace_path;

    Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "rt_engine_cli");
    const std::filesystem::path model_path(config.model);
    SessionBundle session_bundle = create_session_bundle(
        environment, model_path, config.threads, config.execution_provider, config.gpu_id, config.ort_spin);
    Ort::Session& session = *session_bundle.session;
    Ort::AllocatorWithDefaultOptions allocator;
    const Ort::AllocatedStringPtr input_name_owned =
        session.GetInputNameAllocated(0, allocator);
    const Ort::AllocatedStringPtr output_name_owned =
        session.GetOutputNameAllocated(0, allocator);
    const char* const input_name = input_name_owned.get();
    const char* const output_name = output_name_owned.get();

    const std::vector<int64_t> input_shape =
        session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape != std::vector<int64_t>{1, 3, kImageSize, kImageSize}) {
        throw std::runtime_error("model input shape is not 1x3x416x416");
    }
    const std::vector<int64_t> output_shape =
        session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const DetectionShape detector = detection_shape(output_shape);

    const auto memory_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<const char*, 1> input_names{input_name};
    const std::array<const char*, 1> output_names{output_name};

    FlightBlackbox blackbox;
    AlignedArena arena(kDefaultArenaSlots, detector.elements(), config.frame_arena);
    std::vector<std::unique_ptr<SlotIoBinding>> slot_bindings;
    std::atomic<bool> io_binding_enabled{config.io_binding && session_bundle.host_binding};
    if (io_binding_enabled) {
        try {
            slot_bindings.reserve(arena.slot_count());
            for (std::size_t index = 0; index < arena.slot_count(); ++index) {
                slot_bindings.push_back(std::make_unique<SlotIoBinding>(
                    session, memory_info, *arena.slot(index), input_name,
                    output_name, input_shape, output_shape));
            }
        } catch (const std::exception&) {
            slot_bindings.clear();
            io_binding_enabled = false;
        }
    }
    auto run_slot = [&](FrameSlot* slot) {
        if (io_binding_enabled) {
            try {
                SlotIoBinding& binding =
                    *slot_bindings[static_cast<std::size_t>(slot->id)];
                binding.binding.SynchronizeInputs();
                session.Run(Ort::RunOptions{nullptr}, binding.binding);
                binding.binding.SynchronizeOutputs();
                return;
            } catch (const std::exception&) {
                io_binding_enabled = false;
            }
        }

        Ort::Value input = Ort::Value::CreateTensor<float>(
            memory_info, slot->tensor, kTensorElements,
            input_shape.data(), input_shape.size());
        Ort::Value output = Ort::Value::CreateTensor<float>(
            memory_info, slot->output, slot->output_elements,
            output_shape.data(), output_shape.size());
        session.Run(Ort::RunOptions{nullptr}, input_names.data(), &input, 1,
                    output_names.data(), &output, 1);
    };

    {
        FrameSlot* warmup_slot = arena.acquire();
        std::fill_n(warmup_slot->tensor, kTensorElements, 0.0f);
        for (int iteration = 0; iteration < std::max(0, config.warmup); ++iteration) {
            run_slot(warmup_slot);
        }
        arena.release(warmup_slot);
    }

    const auto initial_allocations = arena.allocations();
    LockFreeSpscRing<FrameSlot*, kRingCapacity> input_ring;
    LockFreeSpscRing<FrameSlot*, kRingCapacity> output_ring;
    // Auto depends on the previous association. Keep one successor ready, not a
    // burst of stale frames behind the next CNN call. Ring still takes latest.
    const bool pace_fifo = !is_ring && config.detect_interval == 0;
    BoundedBlockingQueue<FrameSlot*> input_queue(pace_fifo ? 1u : static_cast<std::size_t>(config.capacity));
    BoundedBlockingQueue<FrameSlot*> output_queue(
        static_cast<std::size_t>(config.capacity));

    TraceRecorder trace(32768);
    ExecutionProfiler profiler;
    SharedState state;
    // Stable references let the media worker finish its own queue sample before export.
    std::deque<FrameRow> rows;
    std::uint64_t first_capture_ns = 0;
    const auto phi_mode = parse_phi_mode(config.phi_mask);
    std::vector<double> phi_times;
    HardExampleMiner miner(config.mine_dir);
    std::size_t captured_frames = 0;
    LoadGovernor governor(config.latency_target_ms);
    AsyncRoiRefiner refiner(config.seg_model, config.stage2, &profiler);
    ScaleCalibrator calibrator(config.forceps_span_mm);
    const CameraIntrinsics camera{config.camera_fx, config.camera_fy, config.camera_cx, config.camera_cy,
                                  config.camera_dist_k1, config.camera_dist_k2, config.working_dist_mm};
    AuditLedger audit;
    audit.append("session_started", "offline pipeline");
    ClinicalInterlock interlock;
    VesselnessAnalyzer vesselness;
    InstrumentGuard instrument;
    BoundaryUncertaintyEstimator estimator;
    LumenMosaicMapper mosaic;
    WorkflowPhaseEngine workflow;
    AutoPhotoDocManager photos(kFrameWidth, kFrameHeight);
    std::atomic<double> completed_latency_ms{0};
    // Optional frame-indexed sidecar keeps the P4 .rtrec bytes unchanged.
    std::map<int, float> references;
    if (!config.forceps_replay.empty()) {
        std::ifstream input(config.forceps_replay);
        if (!input) throw std::invalid_argument("cannot open forceps replay CSV");
        std::string line;
        while (std::getline(input, line)) {
            if (line.empty() || line == "frame_index,span_px") continue;
            std::istringstream row(line);
            int index;
            char comma;
            float px;
            if (!(row >> index >> comma >> px) || comma != ',' || index < 0 || !std::isfinite(px) ||
                px <= 0 || !(row >> std::ws).eof() || !references.emplace(index, px).second) {
                throw std::invalid_argument("expected unique frame_index,span_px rows");
            }
        }
    }
    const std::uint64_t pipeline_start_ns = steady_now_ns();

    PipelineSignals signals;
    if (config.io_timeout_ms < 1 || config.io_timeout_ms > 60000)
        throw std::invalid_argument("I/O timeout must be in [1, 60000]");
    const bool network_input = AvSyncController::is_live_input(config.video);
    const auto clock_domain = AvSyncController::resolve(config.clock_domain, network_input || config.live_loop);
    if (network_input && config.demuxer != "ffmpeg")
        throw std::invalid_argument("live network input requires the interruptible ffmpeg demuxer");
    double video_fps = 25.0;
    std::unique_ptr<FlightReplay> replay;
    const bool yuv_source = config.replay_path.empty() && config.demuxer == "ffmpeg" && phi_mode != PhiMode::Corners;
    const bool prefer_host_bgr = config.gpu_preprocess == "auto" && session_bundle.host_binding;
    D3d11Preprocessor gpu_preprocessor(session_bundle.preprocess_mode(config.gpu_preprocess));
    const std::string adapter_name = gpu_preprocessor.adapter_name();
    const bool cpu_yuv = session_bundle.host_binding && config.gpu_preprocess != "d3d11";
    const bool retain_yuv = !(config.optics_enabled && config.optics_strength > 0) && yuv_source && (cpu_yuv || gpu_preprocessor.active());
    const bool async_yuv = retain_yuv && gpu_preprocessor.active() && config.gpu_async && !scheduled;
    std::vector<Ort::Value> bound_outputs;
    DmlBinding dml;
    bool direct = false;
    if (async_yuv && config.io_binding && session_bundle.dml) {
        bound_outputs.reserve(arena.slot_count());
        for (std::size_t i = 0; i < arena.slot_count(); ++i) {
            FrameSlot* target = arena.slot(i);
            bound_outputs.push_back(Ort::Value::CreateTensor<float>(memory_info, target->output,
                target->output_elements, output_shape.data(), output_shape.size()));
        }
        direct = dml.init(session_bundle, gpu_preprocessor, kImageSize, input_name, output_name,
                          bound_outputs.front());
        if (!direct) bound_outputs.clear();
    }
    std::mutex gpu_mutex;
    ClinicalWatchdog watchdog(blackbox, config.watchdog_timeout_ms, config.watchdog_test_stall_frames,
        [&](void* context, bool bound) {
            auto* target = static_cast<FrameSlot*>(context);
            struct Lease {
                AlignedArena& pool;
                FrameSlot* slot;
                ~Lease() { pool.release(slot); }
            } lease{arena, target};
            if (bound) {
                try {
                    dml.run(bound_outputs[static_cast<std::size_t>(target->id)]);
                    return;
                } catch (const std::exception&) {
                    std::lock_guard lock(gpu_mutex);
                    dml = DmlBinding{};
                    direct = false;
                    fused_preprocess_avx2(target->bgr, kFrameWidth, kFrameHeight, kImageSize,
                                          target->resized, target->tensor);
                }
            }
            run_slot(target);
        });
    FFmpegVideoReader media_reader;
    media_reader.set_yuv_simd_enabled(config.yuv_simd);
    media_reader.set_retain_yuv(retain_yuv);
    cv::VideoCapture capture;
    // Observe console cancellation even while a reader blocks in demux/open.
    // request_interrupt only signals cancellation; reader ownership stays here.
    std::jthread io_cancel([&](std::stop_token stop) {
        std::mutex mutex;
        std::condition_variable_any wake;
        std::unique_lock lock(mutex);
        while (!stop.stop_requested()) {
            if (wake.wait_for(lock, stop, std::chrono::milliseconds(20), [&] {
                return pipeline_stop || state.failed.load(std::memory_order_acquire);
            })) {
                media_reader.request_interrupt();
                return;
            }
        }
    });
    if (!config.replay_path.empty()) {
        replay = std::make_unique<FlightReplay>();
        replay->open(config.replay_path);
        if (replay->encoding() != FlightPayloadEncoding::Bgr ||
            replay->width() != kFrameWidth || replay->height() != kFrameHeight) {
            throw std::runtime_error(".rtrec replay must contain 560x480 BGR frames");
        }
        video_fps = replay->fps();
        if (!(video_fps > 0.0)) video_fps = 25.0;
    } else if (config.demuxer == "ffmpeg") {
        media_reader.open(config.video, !cpu_yuv, config.io_timeout_ms);
        video_fps = media_reader.fps();
    } else {
        if (!capture.open(config.video)) {
            throw std::runtime_error("Unable to open video: " + config.video);
        }
        video_fps = capture.get(cv::CAP_PROP_FPS);
    }
    if (!std::isfinite(video_fps) || video_fps < 1.0) video_fps = 25.0;
    TrackerOptions tracker_options;
    tracker_options.arena_half = true;
    tracker_options.fps = static_cast<float>(video_fps);
    tracker_options.depth_model = config.depth_model;
    tracker_options.flow_scale = config.flow_scale;
    tracker_options.kalman_track = config.kalman_track;
    tracker_options.reuse_features = config.reuse_features;
    tracker_options.hsv_stride = config.hsv_stride;
    if (!config.optical_flow) {
        tracker_options.max_flow_points = 0;
    }
    SafetyFirstMultiTracker multi_tracker;
    OpticalFlowTracker tracker(kFrameWidth, kFrameHeight, tracker_options);
    tracker.set_profiler(&profiler);

    std::unique_ptr<FlightRecorder> recorder;
    if (!config.record_path.empty()) {
        recorder = std::make_unique<FlightRecorder>();
        recorder->open(config.record_path, kFrameWidth, kFrameHeight, video_fps,
                       FlightPayloadEncoding::Bgr);
    }

    // An offline run is one examination. Pin the owner through clip flush and
    // final quality persistence, even if another store handle changes selection.
    const auto cases = CaseSessionStore::open(config.case_store);
    const auto case_id = cases->active_id();
    LatencyMatrix latency;
    OpenIgtlServer igtl;
    NavigationStream navigation;
    igtl.start(config.igtl_port);
    if (config.igtl_port) std::cout << "igtl_port=" << igtl.stats().port << std::endl;
    AccelerationStats acceleration;
    acceleration.frontend.fused_frontend_active = config.fused_frontend;
    acceleration.interval = config.detect_interval;
    acceleration.scheduling.spinning = config.ort_spin;
    const auto fill_p20 = [&](RtTelemetryP20& p20, std::string_view mode) {
        latency.snapshot(p20.latency_ms);
        set_p20_labels(p20, case_id, cases->count(), mode);
    };
    const auto finish_frame = [&](std::uint64_t capture_ns) {
        const auto elapsed = steady_now_ns() - capture_ns;
        latency.add(6, static_cast<double>(elapsed) / 1e6);
        completed_latency_ms.store(static_cast<double>(elapsed) / 1e6);
        watchdog.observe_pipeline(elapsed);
    };
    const bool stream_output = !config.rtp_dst.empty() || config.rtsp_port || !config.clip_dir.empty();
    ClinicalAudio audio;
    audio.start(config.audio_source, config.audio_mute, video_fps, clock_domain);
    std::unique_ptr<FMP4VideoRecorder> mp4_recorder;
    if (!config.record_mp4_path.empty()) {
        mp4_recorder = std::make_unique<FMP4VideoRecorder>();
        if (!stream_output) {
            // append() only admits a job. Sample on the recorder worker, not
            // at enqueue; a dropped frame has no encode or completion sample.
            mp4_recorder->set_on_encoded([&](std::uint64_t capture_ns, double encode_ms) {
                latency.add(5, encode_ms);
                finish_frame(capture_ns);
            });
        }
        mp4_recorder->open(config.record_mp4_path, kFrameWidth, kFrameHeight, video_fps, 8, audio.enabled());
    }

    OsdCompositor compositor;
    compositor.set_simd_enabled(config.osd_simd);
    compositor.set_visual_modes(config.privacy_mode, config.hud_style);
    SpatialHud spatial;
    acceleration.visuals = {config.privacy_mode, config.hud_style, 0, config.hud_trail, config.hud_radar, 0};
    OsdCompositor shm_osd(config.osd_simd);
    shm_osd.set_visual_modes(RT_PRIVACY_OFF, config.hud_style);
    cv::Mat shm_frame;
    FrameArenaAllocator osd_arena(config.frame_arena ? kRgbBytes : 0);
    MucosalEnhancer mucosal_enhancer;
    OpticalModalityDetector modality_detector;
    const auto enhance_mode = parse_vascular_enhancement_mode(config.enhance_vascular.c_str());
    AuxiliaryVideoSource auxiliary;
    if (!config.aux_video.empty()) auxiliary.open(config.aux_video, config.yuv_simd);
    std::unique_ptr<AsyncRingLogger> logger;
    if (!config.log_file.empty()) {
        logger = std::make_unique<AsyncRingLogger>(config.log_file);
        logger->log("info", "pipeline_start");
    }
    std::unique_ptr<AACStreamEncoder> aac;
    if (audio.enabled() && (config.rtsp_port || !config.clip_dir.empty())) {
        aac = std::make_unique<AACStreamEncoder>();
        aac->open();
    }
    const auto audio_config = aac ? aac->config_hex() : "1188";
    std::unique_ptr<EventClipRecorder> clips;
    if (!config.clip_dir.empty()) {
        EventClipRecorderConfig options;
        options.directory = config.clip_dir;
        options.width = kFrameWidth;
        options.height = kFrameHeight;
        options.fps = video_fps;
        options.audio_config = audio_config;
        options.audio_enabled = aac != nullptr;
        options.on_saved = [cases](const std::string& owner, const std::string& path) {
            cases->add_clip(owner, path);
        };
        clips = std::make_unique<EventClipRecorder>(options);
    }
    std::unique_ptr<RtspLiteServer> rtsp;
    if (config.rtsp_port) rtsp = std::make_unique<RtspLiteServer>(
        static_cast<std::uint16_t>(config.rtsp_port), kFrameWidth, kFrameHeight, video_fps,
        config.rtsp_auth, aac != nullptr, audio_config, config.rtsp_timeout_sec, config.srtp_key);
    std::unique_ptr<SharedMemoryVideoSink> shm;
    if (!config.shm_sink.empty()) shm = std::make_unique<SharedMemoryVideoSink>(
        config.shm_sink, kFrameWidth, kFrameHeight);
    const bool pip_enabled = config.pip_zoom < 0 ? config.burn_osd : config.pip_zoom != 0;
    if (config.rtp_dst.empty() && !config.sdp_out.empty())
        throw std::invalid_argument("--sdp-out requires --rtp-dst");
    std::unique_ptr<RtpUdpStreamer> rtp;
    H264StreamEncoder rtp_encoder;
    H264ParameterSets network_parameters;
    if (!config.rtp_dst.empty()) {
        RtpUdpConfig rtp_config;
        rtp_config.destination = config.rtp_dst;
        rtp_config.sdp_path = config.sdp_out.empty() ? "stream.sdp" : config.sdp_out;
        rtp_config.rtcp_port = static_cast<std::uint16_t>(config.rtcp_port);
        rtp_config.srtp_key = config.srtp_key;
        rtp_config.fec_group = config.fec_group;
        rtp = std::make_unique<RtpUdpStreamer>(std::move(rtp_config));
    }
    if (rtp || rtsp || clips) rtp_encoder.open(kFrameWidth, kFrameHeight, video_fps);
    FramePacket recording_metadata;
    std::atomic<double> stream_encode_ms{0};
    std::atomic<double> cold_start_first_frame_ms{0};
    std::atomic<std::int64_t> clip_trigger_pts{-1};
    std::int64_t encoded_pts = -1;
    std::set<int> confirmed_track_ids;
    std::vector<float> cue_float;
    const auto append_audio_packets = [&](const std::vector<EncodedAudioPacket>& packets) {
        for (const auto& packet : packets) {
            if (rtsp) rtsp->send_audio(packet.data, packet.pts_us);
            if (clips) clips->append_audio(packet);
        }
    };
    const auto process_clip_request = [&] {
        auto pts = clip_trigger_pts.load(std::memory_order_acquire);
        if (clips && pts >= 0 && pts <= encoded_pts && clip_trigger_pts.compare_exchange_strong(pts, -1))
            clips->trigger(pts, false, case_id);
        if (clips && !clips->stats().error.empty()) throw std::runtime_error("event clip: " + clips->stats().error);
    };
    const auto poll_rtcp = [&] {
        process_clip_request();
        if (rtsp) {
            rtsp->poll();
            if (rtsp->take_keyframe_request()) rtp_encoder.request_keyframe();
        }
        if (!rtp) return;
        rtp->poll_rtcp();
        rtp_encoder.set_bitrate_kbps(rtp->stats().current_target_bitrate_kbps, false);
    };
    // Declared after every resource used by a job so exceptional unwinding also
    // joins the worker before the encoder, recorder or metadata buffer dies.
    std::unique_ptr<MediaOutputWorker> media_worker;
    if ((config.async_media && (rtp || mp4_recorder)) || rtsp || clips || shm) {
        media_worker = std::make_unique<MediaOutputWorker>(poll_rtcp);
    }
    const auto fill_media_stats = [&](RtTelemetryP13& p13) {
        auto& p12 = p13.p12;
        auto& p9 = p12.p11.p10.p9;
        auto& p8 = p9.p8;
        p13.osd_simd_active = (config.burn_osd || pip_enabled || config.privacy_mode == RT_PRIVACY_VIGNETTE ||
                               config.privacy_mode == RT_PRIVACY_FROSTED)
                              && compositor.simd_active();
        if (mp4_recorder) {
            const auto backend = mp4_recorder->backend();
            std::copy_n(backend.c_str(), std::min(backend.size(), sizeof(p8.video_encoder_backend) - 1),
                        p8.video_encoder_backend);
            p8.video_record_dropped = mp4_recorder->dropped();
            p8.video_record_encoded = mp4_recorder->encoded();
            p8.video_encode_ms = mp4_recorder->encode_ms();
        }
        if (rtp) {
            const auto net = rtp->stats();
            p9.rtp_packets_sent = net.packets_sent;
            p12.rtp_bytes_sent = net.bytes_sent;
            p12.rtp_packets_dropped = net.packets_dropped;
            p12.rtp_send_errors = net.send_errors;
            p12.stream_encode_ms = stream_encode_ms.load(std::memory_order_relaxed);
            p13.abr_target_bitrate_kbps = net.abr_target_bitrate_kbps;
            p13.rtcp_fraction_lost = net.rtcp_fraction_lost;
            p13.rtcp_jitter_ms = net.rtcp_jitter_ms;
            p13.rtcp_rr_received = net.rtcp_rr_received;
        }
        if (media_worker) {
            const auto stats = media_worker->stats();
            p13.encode_queue_depth = stats.queue_depth;
            p13.encode_dropped_frames = stats.dropped_frames;
            p13.async_encode_ms = stats.async_encode_ms;
        }
    };

    // The decoder submits before quality evaluation, overlapping GPU work with
    // both that CPU pass and the preceding ORT run. Only the immediate context
    // and its two FIFO tickets need serialization; ORT never holds this lock.
    LumenOpticsEstimator optics;
    struct Transfer {
        LumenOptics optics;
        SafetyStats safety;
        ArtifactMetrics artifact;
        double artifact_ms = 0;
        Yuv420View yuv;
        std::uint64_t work_ns = 0;
        bool submitted = false;
        bool binding = false;
        bool yuv_direct = false;
        bool skipped = false, aborted = false;
        std::uint64_t flow_ns = 0, infer_ns = 0;
        std::uint64_t input_ready_ns = 0, input_taken_ns = 0, output_ready_ns = 0;
        std::string_view mode = "CPU-AVX2";
    };
    std::array<Transfer, kDefaultArenaSlots> transfers{};
    std::array<cv::Mat, kDefaultArenaSlots> half_planes;
    SpecularRestorer restorer;
    std::array<SpecularFrame, kDefaultArenaSlots> specular_frames;
    const auto restored_for = [&](const FrameSlot* slot) -> SpecularFrame& {
        return specular_frames[static_cast<std::size_t>(slot->id)];
    };
    const auto transfer_for = [&](const FrameSlot* slot) -> Transfer& {
        return transfers[static_cast<std::size_t>(slot->id)];
    };
    const auto half_for = [&](const FrameSlot* slot) {
        return config.fused_frontend ? &half_planes[static_cast<std::size_t>(slot->id)] : nullptr;
    };
    std::array<FrameSlot*, 2> pending{};
    const auto receive_oldest = [&] {
        FrameSlot* target = pending[0];
        const auto start = steady_now_ns();
        gpu_preprocessor.receive(target->tensor);
        transfer_for(target).work_ns += steady_now_ns() - start;
        target->gpu_preprocess_active = gpu_preprocessor.active();
        pending[0] = pending[1];
        pending[1] = nullptr;
    };
    const auto receive_through = [&](FrameSlot* target) {
        if (pending[1] == target) receive_oldest();
        if (pending[0] == target) receive_oldest();
    };
    const auto release_input = [&](FrameSlot* target) {
        // Ring skips/overwrites must retire the ticket before arena reuse.
        if (transfer_for(target).submitted) {
            std::lock_guard lock(gpu_mutex);
            receive_through(target);
        }
        transfer_for(target).yuv = {};
        arena.release(target);
    };
    const auto prepare_input = [&](FrameSlot* target, MediaFrame& media, int masked) {
        auto& transfer = transfer_for(target);
        transfer = {};
        target->gpu_preprocess_active = false;
        if (masked || !media.yuv) return;
        // Never submit the retained original when the BGR image was redacted.
        std::lock_guard lock(gpu_mutex);
        if (!async_yuv || direct) {
            transfer.yuv = std::move(media.yuv);
            return;
        }
        if (pending[1]) receive_oldest();
        if (!gpu_preprocessor.active()) return;
        const auto start = steady_now_ns();
        gpu_preprocessor.submit_yuv(media.yuv, kImageSize);
        const auto end = steady_now_ns();
        transfer.work_ns = end - start;
        transfer.submitted = true;
        pending[pending[0] ? 1 : 0] = target;
        profiler.record("d3d11_submit", "pipeline", start / 1000, end / 1000, target->frame_index);
    };
    int infer_count = 0;
    auto process_slot = [&](FrameSlot* slot) {
        auto& transfer = transfer_for(slot);
        slot->infer_start_ns = steady_now_ns();
        std::unique_lock lock(gpu_mutex, std::defer_lock);
        if (async_yuv) lock.lock();
        const bool use_gpu = gpu_preprocessor.active() && (transfer.yuv || !prefer_host_bgr);
        if (lock.owns_lock() && !transfer.submitted && !use_gpu) lock.unlock();
        const auto preprocess_start_ns = steady_now_ns();
        ScopedTraceEvent preprocess_trace(&profiler, transfer.submitted || use_gpu ? "d3d11_prep" : "avx2_prep",
                                           "pipeline", slot->frame_index);
        bool bound = use_gpu && transfer.yuv && direct;
        const auto disable_binding = [&] {
            dml = DmlBinding{};
            direct = bound = false;
        };
        if (bound) {
            try {
                gpu_preprocessor.dispatch_bound(transfer.yuv, kImageSize);
            } catch (const std::exception&) {
                disable_binding();
            }
        }
        if (transfer.submitted) {
            receive_through(slot);
        } else {
            if (!bound) {
                if (cpu_yuv && transfer.yuv && !transfer.yuv.nv12) {
                    const bool simd = preprocess_yuv420p(transfer.yuv, kImageSize, slot->tensor, config.yuv_simd);
                    transfer.yuv_direct = true;
                    transfer.mode = simd ? "CPU-YUV-AVX2" : "CPU-YUV-Scalar";
                } else if (use_gpu && transfer.yuv && gpu_preprocessor.active() && !pending[0]) {
                    gpu_preprocessor.process_yuv(transfer.yuv, kImageSize, slot->tensor);
                } else if (use_gpu && gpu_preprocessor.active()) {
                    gpu_preprocessor.process(slot->bgr, kFrameWidth, kFrameHeight, kImageSize, slot->tensor);
                } else {
                    fused_preprocess_avx2(slot->bgr, kFrameWidth, kFrameHeight, kImageSize,
                                          slot->resized, slot->tensor);
                }
            }
            slot->gpu_preprocess_active = use_gpu && gpu_preprocessor.active();
            transfer.work_ns = steady_now_ns() - preprocess_start_ns;
        }
        if (lock.owns_lock()) lock.unlock();
        transfer.yuv = {};
        slot->preprocess_done_ns = steady_now_ns();
        preprocess_trace.end();
        trace.record(slot->gpu_preprocess_active ? "D3D11_Preprocess" : "AVX2_Preprocess",
                     1, preprocess_start_ns, slot->preprocess_done_ns);
        latency.add(1, static_cast<double>(transfer.work_ns) / 1e6);

        ScopedTraceEvent infer_trace(&profiler, "ort_infer", "pipeline", slot->frame_index);
        const auto run_start_ns = steady_now_ns();
        blackbox.record(slot->frame_index, Stage::Preprocess, preprocess_start_ns, slot->preprocess_done_ns);
        slot->owners.fetch_add(1, std::memory_order_relaxed);
        if (!watchdog.infer(slot, bound)) transfer.skipped = true;
        else if (bound && !direct) {
            bound = false;
            slot->gpu_preprocess_active = false;
        }
        const auto run_end_ns = steady_now_ns();
        transfer.infer_ns = run_end_ns - run_start_ns;
        infer_trace.end();
        transfer.binding = bound || io_binding_enabled;
        if (slot->gpu_preprocess_active) {
            transfer.mode = bound ? "D3D11-DirectML-IoBinding" :
                transfer.submitted ? "D3D11-AsyncPingPong" : "D3D11-Sync";
        }
        ++infer_count;
        if (config.inject_infer_ms > 0 && infer_count >= 4 && infer_count <= 8) {
            std::this_thread::sleep_for(std::chrono::milliseconds(config.inject_infer_ms));
        }
        slot->infer_done_ns = steady_now_ns();
        trace.record("ORT_Infer", 1, run_start_ns, run_end_ns);
        latency.add(2, static_cast<double>(transfer.infer_ns) / 1e6);
    };

    // Keep the recorded clock independent of the much smaller inference arena.
    struct ReplaySample {
        FlightFrame frame;
        std::uint64_t read_start_ns, read_end_ns, capture_ns;
    };
    BoundedBlockingQueue<ReplaySample> playback(replay ? (160u << 20) / kRgbBytes : 1);
    // T2 hands the tracker back immediately after association, before OSD and
    // encoding. A single token also prevents a prepared flow being overwritten.
    BoundedBlockingQueue<int> flow_budget(1);
    if (scheduled) flow_budget.push(tracker_options.max_flow_points);
    // A failed thread constructor leaves earlier producers without consumers.
    // Wake blocked queue operations before the jthreads join during unwinding.
    const auto launch = [&](auto task) {
        try {
            return std::jthread(std::move(task));
        } catch (...) {
            state.fail(std::current_exception());
            playback.close();
            flow_budget.close();
            input_queue.close();
            output_queue.close();
            input_ring.close();
            output_ring.close();
            throw;
        }
    };
    std::jthread replay_thread;
    if (replay) {
        replay_thread = launch([&] {
            try {
                std::uint64_t first_us = 0, start_ns = 0;
                while (!pipeline_stop && !state.failed.load()) {
                    ReplaySample sample{};
                    sample.read_start_ns = steady_now_ns();
                    if (!replay->next(sample.frame)) break;
                    sample.read_end_ns = steady_now_ns();
                    if (!start_ns) {
                        first_us = sample.frame.capture_ts_us;
                        start_ns = sample.read_end_ns;
                    }
                    const double offset_ns = (sample.frame.capture_ts_us - first_us) * 1000.0 / config.replay_speed;
                    if (offset_ns >= static_cast<double>(INT64_MAX - start_ns)) {
                        throw std::runtime_error(".rtrec replay timestamp out of range");
                    }
                    const auto deadline = start_ns + static_cast<std::uint64_t>(offset_ns);
                    while (!pipeline_stop && !state.failed.load() && steady_now_ns() < deadline) {
                        sleep_until_ns(std::min(deadline, steady_now_ns() + 100'000'000));
                    }
                    sample.capture_ns = steady_now_ns();
                    if (!playback.push(std::move(sample))) break;
                }
            } catch (...) {
                state.fail(std::current_exception());
            }
            playback.close();
        });
    }

    auto decode_thread = launch([&] {
        try {
            trace.register_thread(0, "T0_Decode_Quality");
            if (config.pin_cores) {
                pin_current_thread(0);
            }
            const double fps = video_fps;
            const std::uint64_t period_ns =
                static_cast<std::uint64_t>(1'000'000'000.0 / fps);
            std::uint64_t next_deadline_ns = steady_now_ns();
            std::uint64_t frame_index = 0;
            cv::Mat frame;
            ReplaySample sample{};
            bool rebase = true, reopen = false, looped_without_frame = false;
            std::int64_t last_opencv_pts = -1;
            int reconnects = 0;
            while (!pipeline_stop && !state.failed.load(std::memory_order_acquire)) {
                if (pace_fifo && !input_queue.wait_for_space()) break;
                MediaFrame media;
                std::uint64_t source_ts_us, capture_ns, read_start_ns, read_end_ns;
                std::int64_t source_pts_us = -1;
                if (replay) {
                    if (!playback.pop(sample)) break;
                    source_ts_us = sample.frame.capture_ts_us;
                    source_pts_us = static_cast<std::int64_t>(source_ts_us);
                    frame = cv::Mat(kFrameHeight, kFrameWidth, CV_8UC3, sample.frame.payload.data());
                    read_start_ns = sample.read_start_ns;
                    read_end_ns = sample.read_end_ns;
                    capture_ns = sample.capture_ns;
                    if (clock_domain == ClockDomain::LIVE_MASTER) {
                        const auto schedule = audio.schedule(static_cast<std::int64_t>(source_ts_us), rebase);
                        rebase = false;
                        if (schedule.drop) { ++frame_index; continue; }
                        const auto deadline = steady_now_ns() + static_cast<std::uint64_t>(schedule.wait_us) * 1000;
                        while (!pipeline_stop && !state.failed.load() && steady_now_ns() < deadline)
                            sleep_until_ns(std::min(deadline, steady_now_ns() + 10'000'000));
                        if (pipeline_stop || state.failed.load()) break;
                        source_ts_us = static_cast<std::uint64_t>(schedule.pts_us);
                    }
                } else {
                    const auto wait_until = [&](std::uint64_t deadline) {
                        while (!pipeline_stop && !state.failed.load(std::memory_order_acquire) && steady_now_ns() < deadline)
                            sleep_until_ns(std::min(deadline, steady_now_ns() + 10'000'000));
                        return !pipeline_stop && !state.failed.load(std::memory_order_acquire);
                    };
                    if (clock_domain == ClockDomain::FILE_PTS && !wait_until(next_deadline_ns)) break;
                    read_start_ns = steady_now_ns();
                    bool ok = false;
                    try {
                        if (config.demuxer == "ffmpeg") {
                            if (reopen) {
                                media_reader.open(config.video, !cpu_yuv, config.io_timeout_ms);
                                reopen = false;
                                rebase = true;
                            }
                            ok = media_reader.read(media);
                            if (ok) {
                                source_pts_us = media.pts_us;
                                frame = std::move(media.bgr);
                            }
                        } else {
                            if (reopen) {
                                if (!capture.open(config.video)) throw std::runtime_error("cannot reopen live-loop source");
                                reopen = false;
                            }
                            ok = capture.read(frame);
                            media.decode_ms = static_cast<double>(steady_now_ns() - read_start_ns) / 1e6;
                            const double timestamp = capture.get(cv::CAP_PROP_POS_MSEC) * 1000.0;
                            const auto fallback = static_cast<std::int64_t>(std::llround(frame_index * 1e6 / fps));
                            media.pts_us = std::isfinite(timestamp) && timestamp >= 0 && timestamp < static_cast<double>(INT64_MAX)
                                ? static_cast<std::int64_t>(std::llround(timestamp)) : fallback;
                            source_pts_us = media.pts_us;
                            if (!rebase && media.pts_us <= last_opencv_pts)
                                media.pts_us = std::max(fallback, last_opencv_pts +
                                    std::max<std::int64_t>(1, static_cast<std::int64_t>(std::llround(1e6 / fps))));
                            last_opencv_pts = media.pts_us;
                        }
                    } catch (const MediaInputError& error) {
                        if (pipeline_stop || state.failed.load()) break;
                        if (!network_input || reconnects >= 2 ||
                            (error.kind() != MediaInputErrorKind::Timeout && error.kind() != MediaInputErrorKind::Disconnected)) throw;
                        ++reconnects;
                        if (!wait_until(steady_now_ns() + 100'000'000)) break;
                        reopen = rebase = true;
                        continue;
                    }
                    if (!ok || frame.empty()) {
                        if (pipeline_stop || state.failed.load() || !config.live_loop) break;
                        if (looped_without_frame) throw std::runtime_error("live-loop source has no decodable frames");
                        looped_without_frame = true;
                        if (!wait_until(steady_now_ns() + 100'000'000)) break;
                        reopen = rebase = true;
                        continue;
                    }
                    reconnects = 0;
                    looped_without_frame = false;
                    read_end_ns = steady_now_ns();
                    const auto schedule = audio.schedule(media.pts_us, rebase);
                    rebase = false;
                    if (schedule.drop) { ++frame_index; continue; }
                    if (!wait_until(steady_now_ns() + static_cast<std::uint64_t>(schedule.wait_us) * 1000)) break;
                    media.pts_us = schedule.pts_us;
                    capture_ns = steady_now_ns();
                    source_ts_us = static_cast<std::uint64_t>(media.pts_us);
                }
                blackbox.record(frame_index, Stage::Decode, read_start_ns, read_end_ns);
                trace.record("Decode", 0, read_start_ns, read_end_ns);
                const double decode_ms = replay ? static_cast<double>(read_end_ns - read_start_ns) / 1e6 : media.decode_ms;
                latency.add(0, decode_ms);
                profiler.record("decode", "pipeline", read_start_ns / 1000, read_end_ns / 1000, frame_index);
                if (frame.empty() || frame.cols != kFrameWidth ||
                    frame.rows != kFrameHeight || frame.type() != CV_8UC3 ||
                    !frame.isContinuous()) {
                    throw std::runtime_error(
                        "decoded frame does not match the preallocated 560x480 BGR slot");
                }
                const auto phi_start = steady_now_ns();
                const int masked = mask_phi(frame, phi_mode);
                phi_times.push_back(static_cast<double>(steady_now_ns() - phi_start) / 1e6);
                if (recorder && !recorder->append(source_ts_us, frame.data, kRgbBytes)) {
                    throw std::runtime_error(".rtrec recorder: " + recorder->error());
                }

                FrameSlot* slot = nullptr;
                while (!pipeline_stop && !state.failed.load(std::memory_order_acquire)) {
                    slot = arena.try_acquire();
                    if (slot != nullptr) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                if (slot == nullptr) {
                    break;
                }

                slot->frame_index = frame_index;
                const auto optical = optics.process(frame, config.optics_enabled, config.optics_strength);
                prepare_input(slot, media, masked || (optical.enabled && optical.strength > 0));
                transfer_for(slot).optics = optical;
                const std::uint64_t quality_start_ns = steady_now_ns();
                std::memcpy(slot->bgr, frame.data, kRgbBytes);
                auto& input = transfer_for(slot);
                const auto artifact_start = steady_now_ns();
                if (auto* half = half_for(slot)) {
                    *half = cv::Mat(kFrameHeight / 2, kFrameWidth / 2, CV_8UC1, slot->half);
                    input.artifact = FrameFrontEndFuser::analyze(frame, slot->gray, *half);
                }
                else input.artifact = ArtifactDetector::analyze(frame, slot->gray);
                const std::uint64_t quality_done_ns = steady_now_ns();
                input.artifact_ms = static_cast<double>(quality_done_ns - artifact_start) / 1e6;
                trace.record("Quality_Eval", 0, quality_start_ns, quality_done_ns);

                slot->phi_masked_regions = masked;
                slot->phi_mask_ms = phi_times.back();
                slot->capture_ns = capture_ns;
                slot->video_decode_ms = decode_ms;
                slot->pts_us = static_cast<std::int64_t>(source_ts_us);
                slot->source_pts_us = source_pts_us;
                slot->demux_ms = media.demux_ms;
                slot->media_decode_ms = media.decode_ms;
                slot->sws_ms = media.sws_ms;
                slot->hw_decode_active = media.hw_decode_active;
                slot->yuv_simd_active = media.yuv_simd_active;
                slot->quality_ms =
                    static_cast<double>(quality_done_ns - quality_start_ns) / 1e6;
                slot->blur_score = input.artifact.sharpness_score;
                slot->glare_ratio = input.artifact.glare_ratio;

                transfer_for(slot).input_ready_ns = steady_now_ns();
                bool published = true;
                if (is_ring) {
                    const auto overwritten = input_ring.publish(slot);
                    if (overwritten.has_value()) {
                        release_input(overwritten.value());
                    }
                } else {
                    published = input_queue.push(slot);
                    if (!published) {
                        release_input(slot);
                    }
                }
                if (!published) {
                    break;
                }
                if (first_capture_ns == 0) {
                    first_capture_ns = capture_ns;
                }
                ++captured_frames;
                ++frame_index;

                if (!replay) {
                    next_deadline_ns += period_ns;
                    const std::uint64_t after_publish_ns = steady_now_ns();
                    if (next_deadline_ns < after_publish_ns) {
                        next_deadline_ns = after_publish_ns;
                    }
                }
            }
        } catch (...) {
            state.fail(std::current_exception());
        }
        if (is_ring) {
            input_ring.close();
        } else {
            input_queue.close();
        }
    });

    auto infer_thread = launch([&] {
        DetectionSchedule schedule;
        FrameSlot* slot = nullptr;
        try {
            trace.register_thread(1, "T1_Preprocess_ORT");
            if (config.pin_cores) {
                pin_current_thread(1);
            }
            while (!state.failed.load(std::memory_order_acquire)) {
                int budget = 0;
                if (scheduled && !flow_budget.pop(budget)) break;
                const std::uint64_t ring_pop_start_us = profiler_now_us();
                FrameSlot* incoming = nullptr;
                if (is_ring) {
                    const auto acquired = input_ring.wait_acquire_latest();
                    for (std::size_t i = 0; i < acquired.skipped_count; ++i) {
                        release_input(acquired.skipped[i]);
                    }
                    if (!acquired.value.has_value()) {
                        if (input_ring.closed()) {
                            break;
                        }
                        continue;
                    }
                    incoming = acquired.value.value();
                    input_ring.release();
                } else {
                    FrameSlot* popped = nullptr;
                    if (!input_queue.pop(popped)) {
                        break;
                    }
                    incoming = popped;
                }
                if (incoming == nullptr) {
                    continue;
                }
                transfer_for(incoming).input_taken_ns = steady_now_ns();
                profiler.record("ring_pop", "pipeline", ring_pop_start_us,
                                profiler_now_us(), incoming->frame_index);
                if (state.failed.load(std::memory_order_acquire)) {
                    release_input(incoming);
                    break;
                }

                slot = incoming;
                auto& input = transfer_for(slot);
                const bool available = watchdog.begin(slot->frame_index, slot->capture_ns);
                const cv::Mat source(kFrameHeight, kFrameWidth, CV_8UC3, slot->bgr);
                restorer.apply(source, restored_for(slot), available && config.specular_restore,
                               true, slot->gray, half_for(slot));
                if (!available) {
                    input.skipped = true;
                    if (input.submitted) {
                        std::lock_guard lock(gpu_mutex);
                        receive_through(slot);
                    }
                } else if (scheduled && watchdog.stats().watchdog_state != static_cast<int>(WatchdogState::HALF_OPEN)) {
                    const auto start = steady_now_ns();
                    tracker.set_flow_limit(budget);
                    const cv::Mat gray(kFrameHeight, kFrameWidth, CV_8UC1, slot->gray);
                    input.skipped = schedule.skip(config.detect_interval, tracker, gray,
                                                  static_cast<int>(slot->frame_index), half_for(slot));
                    input.aborted = schedule.aborted();
                    input.flow_ns = steady_now_ns() - start;
                }
                if (input.skipped) {
                    input.yuv = {};
                    slot->infer_start_ns = slot->preprocess_done_ns = slot->infer_done_ns = steady_now_ns();
                    latency.add(1, 0);
                    latency.add(2, 0);
                } else {
                    process_slot(slot);
                }
                input.safety = watchdog.stats();

                const std::uint64_t ring_push_start_us = profiler_now_us();
                const std::uint64_t published_frame = slot->frame_index;
                input.output_ready_ns = steady_now_ns();
                if (is_ring) {
                    const auto overwritten = output_ring.publish(slot);
                    slot = nullptr;
                    if (overwritten.has_value()) {
                        arena.release(overwritten.value());
                    }
                } else {
                    const bool pushed = output_queue.push(slot);
                    if (!pushed) {
                        arena.release(slot);
                        slot = nullptr;
                        break;
                    }
                    slot = nullptr;
                }
                profiler.record("ring_push", "pipeline", ring_push_start_us,
                                profiler_now_us(), published_frame);
            }
        } catch (...) {
            state.fail(std::current_exception());
        }
        if (slot != nullptr) {
            arena.release(slot);
        }
        if (is_ring) {
            input_ring.close();
            output_ring.close();
        } else {
            input_queue.close();
            output_queue.close();
        }
    });

    auto postprocess_thread = launch([&] {
        FrameSlot* slot = nullptr;
        try {
            trace.register_thread(2, "T2_Postprocess");
            QualityScorer scorer;
            PolypMemoryTracker polyp_memory(config.polyp_memory, config.memory_lost_frames);
            DetectionScratch scratch;
            int caution_frames = 0, rapid_frames = 0, rapid_events = 0, previous_withdrawal = 0;
            if (config.pin_cores) {
                pin_current_thread(2);
            }
            for (;;) {
                FrameSlot* incoming = nullptr;
                if (is_ring) {
                    const auto acquired = output_ring.wait_acquire_latest();
                    for (std::size_t i = 0; i < acquired.skipped_count; ++i) {
                        arena.release(acquired.skipped[i]);
                    }
                    if (!acquired.value.has_value()) {
                        if (output_ring.closed()) {
                            break;
                        }
                        continue;
                    }
                    incoming = acquired.value.value();
                    output_ring.release();
                } else {
                    FrameSlot* popped = nullptr;
                    if (!output_queue.pop(popped)) {
                        break;
                    }
                    incoming = popped;
                }
                if (incoming == nullptr) {
                    continue;
                }
                const auto output_taken_ns = steady_now_ns();
                slot = incoming;
                if (state.failed.load(std::memory_order_acquire)) {
                    flow_budget.close();
                    arena.release(slot);
                    slot = nullptr;
                    continue;
                }

                try {
                    if (media_worker) media_worker->rethrow_if_failed();
                    const cv::Mat gray_view(kFrameHeight, kFrameWidth, CV_8UC1, slot->gray);
                    if (!scheduled && config.governor) tracker.set_flow_limit(governor.flow_limit(tracker_options.max_flow_points));
                    const auto& transfer = transfer_for(slot);
                    const bool skipped = transfer.skipped;
                    const bool bypass = transfer.safety.bypass_active;
                    acceleration.optics = transfer.optics;
                    tracker.set_lumen_center(transfer.optics.enabled, transfer.optics.lumen_center_x,
                                             transfer.optics.lumen_center_y);
                    acceleration.safety = transfer.safety;
                    acceleration.safety.hotpath_alloc_count = arena.allocations() - initial_allocations +
                        tracker.scratch_allocations() + osd_arena.allocations();
                    acceleration.safety.peak_working_set_mb = process_working_set_mb(true);
                    if (skipped) {
                        scratch.kept.clear();
                        scratch.forceps.clear();
                    }
                    const std::uint64_t postprocess_start_ns = steady_now_ns();
                    if (!skipped) decode_detections(
                        slot->output,
                        detector.channels,
                        detector.boxes,
                        kFrameWidth,
                        kFrameHeight,
                        kImageSize,
                        scratch);
                    const auto& artifact = transfer.artifact;
                    const bool suppressed = scratch.attenuate_polyps(artifact.confidence_scale);
                    const auto detections = scratch.kept.size();
                    std::vector<TrackDetection> track_detections;
                    track_detections.reserve(scratch.kept.size());
                    for (const Detection& kept : scratch.kept) {
                        TrackDetection converted;
                        converted.box = {kept.x1, kept.y1, kept.x2, kept.y2};
                        converted.score = kept.score;
                        track_detections.push_back(converted);
                    }
                    const cv::Mat bgr(kFrameHeight, kFrameWidth, CV_8UC3, slot->bgr);
                    const auto& specular = restored_for(slot);
                    const auto& diffuse = bypass ? bgr : specular.view(bgr);
                    const std::uint64_t tracker_start_ns = steady_now_ns();
                    TrackerFrame tracked;
                    if (bypass) tracked.frame_index = static_cast<int>(slot->frame_index);
                    else tracked = tracker.update(
                        track_detections,
                        static_cast<int>(slot->frame_index),
                        gray_view,
                        slot->blur_score,
                        slot->glare_ratio,
                        static_cast<double>(slot->frame_index) / video_fps,
                        [&](const char* name, std::uint64_t start_ns,
                            std::uint64_t end_ns) {
                            trace.record(name, 2, start_ns, end_ns);
                        }, diffuse, skipped, half_for(slot));
                    const auto multi = associate_lesions(multi_tracker, scratch.kept, tracked,
                                                         config.safety_first, artifact.blur_dominant);
                    const std::uint64_t tracker_done_ns = steady_now_ns();
                    if (!bypass) blackbox.record(slot->frame_index, Stage::Track, tracker_start_ns, tracker_done_ns);
                    if (scheduled) flow_budget.push(config.governor ? governor.flow_limit(tracker_options.max_flow_points)
                                                                   : tracker_options.max_flow_points);
                    trace.record(
                        "Postprocess", 2, postprocess_start_ns, tracker_start_ns);
                    slot->postprocess_start_ns = postprocess_start_ns;
                    slot->postprocess_done_ns = tracker_start_ns;
                    slot->detections = detections;

                    if (!bypass) miner.observe(bgr, tracked, slot->phi_masked_regions);
                    const auto* previous = rows.empty() ? nullptr : &rows.back();
                    auto& row = rows.emplace_back();
                    row.mining = miner.stats();
                    row.phi_mask_ms = slot->phi_mask_ms;
                    row.phi_masked_regions = slot->phi_masked_regions;
                    row.gallery_recoveries = tracked.gallery_recoveries;
                    row.frame_index = slot->frame_index;
                    row.pts_us = slot->pts_us;
                    row.demux_ms = slot->demux_ms;
                    row.media_decode_ms = slot->media_decode_ms;
                    row.sws_ms = slot->sws_ms;
                    row.hw_decode_active = slot->hw_decode_active;
                    row.capture_ns = slot->capture_ns;
                    row.infer_start_ns = slot->infer_start_ns;
                    row.preprocess_done_ns = slot->preprocess_done_ns;
                    row.infer_done_ns = slot->infer_done_ns;
                    row.postprocess_start_ns = slot->postprocess_start_ns;
                    row.postprocess_done_ns = slot->postprocess_done_ns;
                    row.input_ready_ns = transfer.input_ready_ns;
                    row.input_taken_ns = transfer.input_taken_ns;
                    row.output_ready_ns = transfer.output_ready_ns;
                    row.output_taken_ns = output_taken_ns;
                    row.queue_wait_ms = static_cast<double>((row.input_taken_ns - row.input_ready_ns) +
                                                           (row.output_taken_ns - row.output_ready_ns)) / 1e6;
                    if (!media_worker) latency.add_queue_wait(row.queue_wait_ms);
                    row.preprocess_ms = static_cast<double>(transfer.work_ns) / 1e6;
                    row.transfer_mode = skipped && previous ? previous->transfer_mode : transfer.mode;
                    row.binding = skipped && previous ? previous->binding : transfer.binding;
                    row.infer_skipped = skipped;
                    row.extrapolation_aborted = transfer.aborted;
                    row.ort_spinning_enabled = config.ort_spin;
                    row.artifact_ms = transfer.artifact_ms;
                    row.artifact_flagged = artifact.artifact_flagged;
                    row.artifact_suppressed = suppressed;
                    row.blur_suppressed = suppressed && artifact.blur_dominant;
                    row.glare_suppressed = suppressed && !artifact.blur_dominant;
                    row.gray_plane_reused = tracked.gray_plane_reused;
                    row.confidence_scale = artifact.confidence_scale;
                    row.top_polyp_score = scratch.kept.empty() ? 0.0f : scratch.kept.front().score;
                    acceleration.robustness.glare_ratio = artifact.glare_ratio;
                    acceleration.robustness.artifact_suppressed_frames += suppressed;
                    acceleration.frontend.blur_suppressed_frames += row.blur_suppressed;
                    acceleration.frontend.gray_plane_reused_frames += row.gray_plane_reused;
                    acceleration.scheduling.aborted += transfer.aborted;
                    row.features_reused = tracked.features_reused;
                    row.yuv_direct = skipped && previous ? previous->yuv_direct : transfer.yuv_direct;
                    ++acceleration.processed;
                    acceleration.skipped += skipped;
                    acceleration.reused += tracked.features_reused;
                    acceleration.yuv_direct = row.yuv_direct;
                    for (const auto& track : tracked.tracks) {
                        if (track.id != tracked.primary_track_id) continue;
                        row.primary_box = track.box;
                        break;
                    }
                    row.infer_ms = static_cast<double>(transfer.infer_ns) / 1e6;
                    row.e2e_freshness_ms =
                        static_cast<double>(slot->infer_done_ns - slot->capture_ns) / 1e6;
                    const auto dispatch_start = steady_now_ns();
                    const int optical_modality = bypass ? 0 : modality_detector.update(bgr, tracked.fov_rect);
                    auto tool = bypass ? InstrumentStats{} : instrument.detect(bgr, tracked);
                    const auto mask = bypass ? RefinedMask{} : refiner.update(bgr, tracked, config.governor ? governor.level() : 0,
                                                     optical_modality, !tool.tool_interaction_active);
                    row.refinement = mask;
                    const auto dispatch_end = steady_now_ns();
                    row.gpu_preprocess_active = skipped && previous ? previous->gpu_preprocess_active : slot->gpu_preprocess_active;
                    row.quality_index = scorer.observe_frame(tracked, mask, optical_modality, slot->source_pts_us,
                                                            video_fps, artifact.artifact_flagged);
                    acceleration.sweep = row.quality_index.sweep;
                    const auto ref = references.find(tracked.frame_index);
                    row.physical = bypass ? RtPhysicalSize{} : calibrator.update(bgr, tracked, scratch.forceps, refiner.backend(),
                        mask.pixels, ref == references.end() ? 0 : ref->second);
                    auto morphology = quantify_morphology(row.physical, mask, bgr.cols, bgr.rows, camera);
                    auto vessels = bypass || tool.tool_interaction_active ? VesselnessStats{} :
                        vesselness.analyze(diffuse, mask);
                    instrument.apply(tool, tracked, mask, bgr.size(), camera, morphology, vessels);
                    const auto boundary = estimator.update(diffuse, tracked, mask, morphology, tool);
                    tracker.set_boundary_uncertainty(tracked.primary_track_id, boundary.boundary_uncertainty_score);
                    auto events = polyp_memory.update(tracked, bgr, slot->source_pts_us,
                        morphology.lesion_diameter_mm, vessels.vascular_density_index);
                    if (!bypass) events.cleanliness = QualityScorer::cleanliness(bgr);
                    acceleration.memory = polyp_memory.memory();
                    row.workflow = workflow.observe(tracked, artifact, vessels.vascular_density_index,
                        tool.tool_present || !scratch.forceps.empty(), bypass, slot->source_pts_us, video_fps);
                    if (!bypass) photos.submit(bgr, tracked, artifact, acceleration.memory,
                                               row.workflow.phase, slot->source_pts_us);
                    row.workflow.autodoc_captured_count = photos.count();
                    acceleration.workflow = row.workflow;
                    const auto lumen = mosaic.observe(bgr, tracked, acceleration.sweep, row.workflow, mask,
                                                      vessels, tool, bypass);
                    const auto result_ns = steady_now_ns();
                    row.stage2_dispatch_ms = static_cast<double>(dispatch_end - dispatch_start) / 1e6;
                    row.e2e_result_ms = static_cast<double>(result_ns - slot->capture_ns) / 1e6;
                    const bool limited = interlock.observe(bypass,
                        std::max(row.e2e_result_ms, completed_latency_ms.load()), config.latency_target_ms,
                        artifact.confidence_scale, audit);
                    acceleration.clinical = {limited, audit.size(), morphology, vessels, events, tool, lumen,
                                             bypass ? SpecularStats{} : specular.stats, boundary};
                    acceleration.clinical.multi = multi;
                    acceleration.clinical.odometry = navigation.advance(bgr.size(), tracked, acceleration.sweep,
                        row.physical, transfer.optics, slot->source_pts_us, bypass);
                    row.clinical = acceleration.clinical;
                    governor.observe(row.e2e_result_ms, previous ? tracked.frame_gap - 1 : tracked.frame_index);
                    row.window_ms = governor.mean_ms();
                    row.drop_rate = governor.drop_rate();
                    row.decode_ms = slot->video_decode_ms;
                    row.quality_ms = slot->quality_ms;
                    row.postprocess_ms =
                        static_cast<double>(slot->postprocess_done_ns - slot->postprocess_start_ns) / 1e6;
                    row.blur_score = slot->blur_score;
                    row.glare_ratio = slot->glare_ratio;
                    row.detections = slot->detections;
                    row.confirmed_tracks = tracked.confirmed_tracks;
                    row.tentative_tracks = tracked.tentative_tracks;
                    row.coasting_tracks = tracked.coasting_tracks;
                    row.id_switches = tracked.id_switches;
                    row.filtered_noise = tracked.filtered_noise;
                    row.primary_track_id = tracked.primary_track_id;
                    row.is_degraded = tracked.is_degraded;
                    row.primary_measured = tracked.primary_track_measured;
                    row.primary_low_conf = tracked.primary_low_conf;
                    row.primary_missed = tracked.primary_missed;
                    row.frame_gap = tracked.frame_gap;
                    row.norm_area_pct = tracked.norm_area_pct;
                    row.eq_diameter_pct = tracked.eq_diameter_pct;
                    row.aspect_ratio = tracked.aspect_ratio;
                    row.velocity_px_s = tracked.velocity_px_s;
                    row.tracker_ms =
                        static_cast<double>(tracker_done_ns - tracker_start_ns + transfer.flow_ns) / 1e6;
                    latency.add(3, row.tracker_ms);
                    row.cam_dx = tracked.cam_dx;
                    row.cam_dy = tracked.cam_dy;
                    row.cam_dtheta = tracked.cam_dtheta;
                    row.cam_scale = tracked.cam_scale;
                    row.camera_sweep_px_s = tracked.camera_sweep_px_s;
                    row.relative_depth = tracked.relative_depth;
                    row.calibrated_sweep_speed = tracked.calibrated_sweep_speed;
                    row.axial_motion_score = tracked.axial_motion_score;
                    row.depth_ms = tracked.depth_ms;
                    row.raw_withdrawal_status = tracked.raw_withdrawal_status;
                    row.quadrant_coverage = tracked.quadrant_coverage;
                    row.blind_spot_mask = tracked.blind_spot_mask;
                    row.withdrawal_status = tracked.withdrawal_status;
                    row.reid_recoveries = tracked.reid_recoveries;
                    audio.process(tracked, slot->pts_us);
                    if (clips) {
                        bool first_lock = false;
                        for (const auto& track : tracked.tracks)
                            if (track.state == TrackState::Confirmed && confirmed_track_ids.insert(track.id).second)
                                first_lock = true;
                        acceleration.clip_triggered = first_lock;
                        if (first_lock) clip_trigger_pts.store(slot->pts_us, std::memory_order_release);
                    }
                    audio.fill(row.audio);
                    row.clock_domain = clock_domain == ClockDomain::LIVE_MASTER ? 1 : 0;
                    row.osd_enabled = !bypass && config.burn_osd;
                    if (logger) logger->log("info", "frame_published");
                    const bool navigation_view = igtl.stats().clients != 0;
                    if (config.igtl_port && !navigation_view)
                        navigation.publish(igtl, bgr, tracked, acceleration.sweep, row.physical,
                                           acceleration.memory, slot->source_pts_us, bypass, false, tool, lumen, boundary);
                    if (mp4_recorder || config.burn_osd || pip_enabled || rtp || rtsp || clips || shm ||
                        navigation_view || !config.aux_video.empty()) {
                        auto& p12 = row.health.p12;
                        auto& p11 = p12.p11;
                        p12.working_set_mb = process_working_set_mb();
                        p12.pip_enabled = !bypass && pip_enabled;
                        const auto a = audio.stats();
                        p12.bandpass_rms_dbfs = a.bandpass_rms_dbfs;
                        p12.zero_crossing_rate = a.zero_crossing_rate;
                        p12.vad_noise_suppressed = a.vad_noise_suppressed;
                        p12.audio_capture_depth = a.capture_queue_size;
                        p12.audio_capture_high_water = a.capture_queue_high_watermark;
                        p12.audio_cue_depth = a.cue_queue_size;
                        p12.audio_cue_high_water = a.cue_queue_high_watermark;
                        p12.audio_marker_depth = a.marker_queue_size;
                        p12.audio_marker_high_water = a.marker_queue_high_watermark;
                        p11.p10 = row.audio;
                        p11.clock_domain = row.clock_domain;
                        p11.osd_enabled = row.osd_enabled;
                        auto& p10 = p11.p10;
                        auto& p9 = p10.p9;
                        auto& p8 = p9.p8;
                        auto& p7 = p8.p7;
                        auto& p6 = p7.p6;
                        auto& qc = p6.p5.p4.p2.qc;
                        auto& t = qc.base;
                        t.api_version = RT_CORE_API_VERSION;
                        t.frame_index = tracked.frame_index;
                        t.frame_gap = tracked.frame_gap;
                        t.frame_width = kFrameWidth;
                        t.frame_height = kFrameHeight;
                        t.frame_channels = 3;
                        t.has_frame = 1;
                        t.is_degraded = tracked.is_degraded;
                        t.tentative_tracks = tracked.tentative_tracks;
                        t.active_tracks = tracked.active_tracks;
                        t.confirmed_tracks = tracked.confirmed_tracks;
                        t.coasting_tracks = tracked.coasting_tracks;
                        t.id_switches = tracked.id_switches;
                        t.filtered_noise = tracked.filtered_noise;
                        t.primary_track_id = tracked.primary_track_id;
                        t.primary_track_measured = tracked.primary_track_measured;
                        t.primary_low_conf = tracked.primary_low_conf;
                        t.capacity = config.capacity;
                        t.norm_area_pct = tracked.norm_area_pct;
                        t.eq_diameter_pct = tracked.eq_diameter_pct;
                        t.aspect_ratio = tracked.aspect_ratio;
                        t.velocity_px_s = tracked.velocity_px_s;
                        t.blur_score = static_cast<float>(row.blur_score);
                        t.glare_ratio = static_cast<float>(row.glare_ratio);
                        t.fov_x = tracked.fov_rect.x;
                        t.fov_y = tracked.fov_rect.y;
                        t.fov_width = tracked.fov_rect.width;
                        t.fov_height = tracked.fov_rect.height;
                        t.fov_area = tracked.fov_area;
                        t.cam_dx = tracked.cam_dx;
                        t.cam_dy = tracked.cam_dy;
                        t.last_decode_ms = row.decode_ms;
                        t.last_preprocess_ms = row.preprocess_ms;
                        t.last_quality_ms = row.quality_ms;
                        t.last_infer_ms = row.infer_ms;
                        t.last_postprocess_ms = row.postprocess_ms;
                        t.last_tracker_ms = row.tracker_ms;
                        t.last_total_ms = row.e2e_result_ms;
                        const auto& covariance = tracked.primary_prediction_covariance;
                        acceleration.frame_prediction = {covariance.rx, covariance.ry, covariance.angle_rad, skipped};
                        qc.cam_scale = tracked.cam_scale;
                        qc.camera_sweep_px_s = tracked.camera_sweep_px_s;
                        qc.withdrawal_status = tracked.withdrawal_status;
                        qc.reid_recoveries = tracked.reid_recoveries;
                        qc.caution_frames = caution_frames += tracked.withdrawal_status == 1;
                        qc.rapid_frames = rapid_frames += tracked.withdrawal_status == 2;
                        qc.rapid_events = rapid_events += tracked.withdrawal_status == 2 && previous_withdrawal != 2;
                        previous_withdrawal = tracked.withdrawal_status;
                        qc.optical_modality = optical_modality;
                        qc.nice_type = mask.nice_type;
                        qc.nice_confidence = mask.nice_confidence;
                        p6.p5.p4.p2.refinement = mask;
                        p6.p5.physical = row.physical;
                        std::copy_n(tracked.quadrant_coverage.begin(), 4,
                                    p6.p5.p4.radar.quadrant_coverage);
                        p6.p5.p4.radar.blind_spot_mask = tracked.blind_spot_mask;
                        std::copy_n(session_bundle.device_label.c_str(),
                            std::min(session_bundle.device_label.size(), sizeof(p6.ep_device_label) - 1),
                            p6.ep_device_label);
                        p6.relative_depth = tracked.relative_depth;
                        p6.calibrated_sweep_speed = tracked.calibrated_sweep_speed;
                        p6.axial_motion_score = tracked.axial_motion_score;
                        p6.depth_model_active = !config.depth_model.empty();
                        p6.ep_fallback = session_bundle.fallback;
                        p6.io_binding_fallback = config.io_binding && !row.binding;
                        p7.phi_masked_regions = slot->phi_masked_regions;
                        p7.hard_cases_mined = row.mining.mined;
                        p7.hard_cases_dropped = row.mining.dropped;
                        p7.hard_case_errors = row.mining.errors;
                        p7.gallery_recoveries = tracked.gallery_recoveries;
                        p7.phi_mode = static_cast<int>(phi_mode);
                        p7.phi_mask_ms = slot->phi_mask_ms;
                        const char* decoder = replay ? "RTRC" : config.demuxer == "opencv" ? "OpenCV" :
                            slot->hw_decode_active ? "D3D11VA" : "FFmpeg-CPU";
                        std::copy_n(decoder, std::strlen(decoder), p8.demuxer_backend);
                        p8.pts_us = slot->pts_us;
                        p8.hw_decode_active = slot->hw_decode_active;
                        p8.demux_ms = slot->demux_ms;
                        p8.media_decode_ms = slot->media_decode_ms;
                        p8.sws_ms = slot->sws_ms;
                        auto tracks = snapshot_tracks(tracked);
                        if (tracked.frame_gap > 1) spatial = {};
                        spatial.observe(tracks, tracked.primary_track_id, row.quality_index, config.hud_trail, config.hud_radar);
                        acceleration.visuals.active_track_trail_len = spatial.trail_length();
                        auto flows = snapshot_flows(tracked);
                        t.track_count = static_cast<int32_t>(tracks.size());
                        t.flow_count = static_cast<int32_t>(flows.size());
                        const auto aux_frame = auxiliary.sample(slot->pts_us);
                        compositor.set_aux_frame(aux_frame);
                        // Keep the arena image unchanged for diagnostics, mining
                        // and inference. Disabled/WLI-auto aliases it without a copy.
                        const cv::Mat display = bypass ? bgr : mucosal_enhancer.apply(diffuse, optical_modality, enhance_mode);
                        cv::Mat rendered;
                        if (!bypass && (config.burn_osd || pip_enabled || !aux_frame.empty() || config.privacy_mode != RT_PRIVACY_OFF)) {
                            osd_arena.reset();
                            cv::Mat osd_output(kFrameHeight, kFrameWidth, CV_8UC3, osd_arena.allocate(kRgbBytes));
                            const auto compose_start = steady_now_ns();
                            compositor.render_into(display, osd_output, p10, tracks, config.burn_osd, pip_enabled, &spatial);
                            blackbox.record(slot->frame_index, Stage::OSD, compose_start, steady_now_ns());
                            rendered = osd_output;
                            acceleration.visuals.privacy_masked_ratio = compositor.privacy_masked_ratio();
                            p11.osd_compose_ms = row.osd_compose_ms =
                                static_cast<double>(steady_now_ns() - compose_start) / 1e6;
                            if (!shm || config.burn_osd) latency.add(4, row.osd_compose_ms);
                        }
                        if (limited && config.burn_osd) {
                            if (bypass) rendered = bgr.clone();
                            OsdCompositor::draw_interlock(rendered);
                        }
                        if (navigation_view) navigation.publish(igtl, rendered.empty() ? display : rendered,
                            tracked, acceleration.sweep, row.physical, acceleration.memory, slot->source_pts_us, bypass, true, tool, lumen, boundary);
                        acceleration.igtl = igtl.stats();
                        fill_media_stats(row.health);
                        if (rtp || rtsp || clips || mp4_recorder || shm) {
                            // Worker jobs cannot borrow either the arena or reusable OSD output.
                            cv::Mat output = media_worker ?
                                (!rendered.empty() ? rendered.clone() : display.clone()) :
                                (!rendered.empty() ? rendered : display);
                            auto frame_health = empty_p20();
                            auto& p19 = frame_health.p19;
                            write_quality_score(p19, row.quality_index);
                            p19.gpu_preprocess_active = row.gpu_preprocess_active;
                            const std::string_view adapter = row.gpu_preprocess_active ? std::string_view(adapter_name) : "cpu";
                            std::copy_n(adapter.data(), std::min(adapter.size(), sizeof(p19.gpu_adapter_name) - 1),
                                        p19.gpu_adapter_name);
                            auto& p18 = p19.p18;
                            auto& p17 = p18.p17;
                            p18.srtp_active = !config.srtp_key.empty() && (rtp || rtsp);
                            p17.vascular_enhance_active = !bypass && vascular_enhancement_active(enhance_mode, optical_modality);
                            p17.cold_start_first_frame_ms = cold_start_first_frame_ms.load();
                            auto& p15 = p17.p16.p15;
                            auto& p14 = p15.p14;
                            p15.active_conf_threshold = 0.15f;
                            p14.p13 = row.health;
                            p14.yuv_simd_active = slot->yuv_simd_active;
                            p14.aux_stream_active = !aux_frame.empty();
                            if (rtsp) {
                                const auto net = rtsp->stats();
                                p14.rtsp_port = net.port;
                                p14.rtsp_active_sessions = net.active_sessions;
                            }
                            if (logger) {
                                const auto log = logger->stats();
                                p14.log_dropped_entries = log.dropped_entries;
                                p14.log_queue_depth = log.queue_depth;
                                p14.log_queue_high_water = log.queue_high_water;
                            }
                            const auto pcm = audio.pcm();
                            const auto markers = audio.markers();
                            const auto cues = audio.cue_pcm();
                            auto output_media = [&, bypass, index = slot->frame_index, output = std::move(output), packet = frame_health,
                                mode = row.transfer_mode, stats_snapshot = acceleration,
                                shm_spatial = shm && !config.burn_osd ? std::optional{spatial} : std::nullopt,
                                tracks = std::move(tracks), flows = std::move(flows),
                                pcm_view = pcm, markers_view = markers, cues_view = cues,
                                cues = media_worker && aac ? std::vector<std::int16_t>(cues.begin(), cues.end()) : std::vector<std::int16_t>{},
                                pcm = media_worker && mp4_recorder ? std::vector<float>(pcm.begin(), pcm.end()) : std::vector<float>{},
                                markers = media_worker ? std::vector<std::int64_t>(markers.begin(), markers.end()) : std::vector<std::int64_t>{},
                                pts_us = slot->pts_us, capture_ns = slot->capture_ns,
                                dropped = static_cast<int>(slot->frame_index + 1 - rows.size()),
                                binding = row.binding, submitted_ns = steady_now_ns()]() mutable {
                                const auto encode_start_ns = steady_now_ns();
                                if (media_worker) {
                                    row.media_wait_ns = steady_now_ns() - submitted_ns;
                                    row.queue_wait_ms += static_cast<double>(row.media_wait_ns) / 1e6;
                                    latency.add_queue_wait(row.queue_wait_ms);
                                }
                                auto& scheduling = stats_snapshot.scheduling;
                                latency.queue_wait(scheduling.queue_p50, scheduling.queue_p95);
                                auto& telemetry = packet.p19;
                                double encode_ms = 0;
                                poll_rtcp();
                                const auto frame_pcm = media_worker ? std::span<const float>(pcm) : pcm_view;
                                const auto frame_markers = media_worker ? std::span<const std::int64_t>(markers) : markers_view;
                                auto& p16 = telemetry.p18.p17.p16;
                                if (rtp) {
                                    const auto stats = rtp->stats();
                                    stats_snapshot.robustness.current_target_bitrate_kbps = stats.current_target_bitrate_kbps;
                                    stats_snapshot.robustness.fec_recovered_packets = stats.fec_recovered_packets;
                                    p16.rtcp_nack_received = stats.rtcp_nack_received;
                                    p16.rtp_retransmitted_packets = stats.rtp_retransmitted_packets;
                                    telemetry.p18.srtp_protected_packets += stats.srtp_protected_packets;
                                    telemetry.p18.srtp_auth_failures += stats.srtp_auth_failures;
                                    telemetry.srtcp_protected_packets += stats.srtcp_protected_packets;
                                    telemetry.srtcp_auth_failures += stats.srtcp_auth_failures;
                                }
                                if (rtsp) {
                                    const auto stats = rtsp->stats();
                                    telemetry.p18.srtp_protected_packets += stats.srtp_protected_packets;
                                    telemetry.p18.srtp_auth_failures += stats.srtp_auth_failures;
                                    telemetry.srtcp_protected_packets += stats.srtcp_protected_packets;
                                    telemetry.srtcp_auth_failures += stats.srtcp_auth_failures;
                                }
                                auto& p15 = p16.p15;
                                auto& health = p15.p14.p13.p12;
                                if (shm) {
                                    const auto start = steady_now_ns();
                                    if (!bypass && !config.burn_osd)
                                        shm_osd.render_into(output, shm_frame, health.p11.p10, tracks, true, false, &*shm_spatial);
                                    if (!bypass && !config.burn_osd && stats_snapshot.clinical.clinical_interlock_active)
                                        OsdCompositor::draw_interlock(shm_frame);
                                    if (!bypass && !config.burn_osd) latency.add(4, health.p11.osd_compose_ms +
                                        static_cast<double>(steady_now_ns() - start) / 1e6);
                                    shm->publish(bypass || config.burn_osd ? output : shm_frame, pts_us,
                                                 health.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base.frame_index);
                                    p16.shm_frames_published = shm->frames_published();
                                }
                                if (rtsp) {
                                    const auto stats = rtsp->stats();
                                    p15.rtsp_tcp_sessions = stats.tcp_sessions;
                                    p15.rtsp_udp_sessions = stats.udp_sessions;
                                    p15.rtsp_audio_packets_sent = stats.audio_packets_sent;
                                    p16.rtsp_sessions_reaped = stats.rtsp_sessions_reaped;
                                    p16.rtcp_nack_received += stats.rtcp_nack_received;
                                    p16.rtp_retransmitted_packets += stats.rtp_retransmitted_packets;
                                }
                                if (clips) {
                                    const auto stats = clips->stats();
                                    p15.clips_saved_count = stats.clips_saved_count;
                                    std::copy_n(stats.latest_path.c_str(), std::min(stats.latest_path.size(), sizeof(p15.latest_clip_path) - 1),
                                        p15.latest_clip_path);
                                }
                                if (rtp || rtsp || clips) {
                                    const auto encode_start = steady_now_ns();
                                    auto unit = rtp_encoder.encode(output, pts_us);
                                    encode_ms = static_cast<double>(steady_now_ns() - encode_start) / 1e6;
                                    if (unit.pts_us != pts_us || unit.annexb.empty())
                                        throw std::runtime_error("RTP encoder returned a delayed access unit");
                                    network_parameters.prepare(unit.annexb);
                                    std::copy_n(network_parameters.codec().c_str(), network_parameters.codec().size(), p16.avc_codec_string);
                                    double unset = 0;
                                    cold_start_first_frame_ms.compare_exchange_strong(unset,
                                        static_cast<double>(steady_now_ns() - submitted_ns) / 1e6);
                                    telemetry.p18.p17.cold_start_first_frame_ms = cold_start_first_frame_ms.load();
                                    fill_p20(packet, mode);
                                    recording_metadata.pack(packet, tracks, flows, session_bundle.active_ep,
                                        binding, dropped, {}, encode_ms, capture_ns, network_parameters.codec(), true,
                                        frame_markers, {}, &stats_snapshot);
                                    const auto sei = H264SeiCodec::encode(recording_metadata.metadata_json());
                                    unit.annexb.insert(unit.annexb.begin(), sei.begin(), sei.end());
                                    if (rtsp) rtsp->send(unit.annexb, pts_us);
                                    if (clips) clips->append_video(unit);
                                    if (rtp) {
                                        rtp->send(unit.annexb, pts_us);
                                        const auto net = rtp->stats();
                                        health.p11.p10.p9.rtp_packets_sent = net.packets_sent;
                                        health.rtp_bytes_sent = net.bytes_sent;
                                        health.rtp_packets_dropped = net.packets_dropped;
                                        health.rtp_send_errors = net.send_errors;
                                    }
                                    health.stream_encode_ms = static_cast<double>(steady_now_ns() - encode_start) / 1e6;
                                    stream_encode_ms.store(health.stream_encode_ms, std::memory_order_relaxed);
                                }
                                encoded_pts = pts_us;
                                if (aac) {
                                    const auto frame_cues = media_worker ? std::span<const std::int16_t>(cues) : cues_view;
                                    cue_float.resize(frame_cues.size());
                                    std::transform(frame_cues.begin(), frame_cues.end(), cue_float.begin(),
                                        [](std::int16_t sample) { return sample / 32768.0f; });
                                    const auto start = steady_now_ns();
                                    const auto packets = aac->encode(cue_float, pts_us);
                                    encode_ms += static_cast<double>(steady_now_ns() - start) / 1e6;
                                    append_audio_packets(packets);
                                }
                                process_clip_request();
                                if (stream_output) latency.add(5, encode_ms);
                                if (mp4_recorder) {
                                    if (!stream_output) fill_p20(packet, mode);
                                    recording_metadata.pack(packet, tracks, flows, session_bundle.active_ep,
                                        binding, dropped, {}, health.stream_encode_ms, capture_ns, {}, false,
                                        frame_markers, {}, &stats_snapshot);
                                    mp4_recorder->append(output, pts_us, recording_metadata.metadata_json(),
                                        frame_pcm, health.p11.p10.audio_pts_us, capture_ns);
                                    const auto error = mp4_recorder->error();
                                    if (!error.empty()) throw std::runtime_error("MP4 recorder: " + error);
                                }
                                blackbox.record(index, Stage::Encode, encode_start_ns, steady_now_ns());
                                if (stream_output || !mp4_recorder) finish_frame(capture_ns);
                            };
                            if (media_worker) {
                                if (!media_worker->submit(std::move(output_media))) {
                                    media_worker->rethrow_if_failed();
                                    throw std::runtime_error("media output worker is closed");
                                }
                                if (!config.async_media) media_worker->drain();
                            } else {
                                output_media();
                            }
                            // Only the media wait fields are written by the worker.
                            fill_media_stats(row.health);
                        }
                    }
                    if (!stream_output && !mp4_recorder && !shm) finish_frame(slot->capture_ns);
                } catch (...) {
                    state.fail(std::current_exception());
                    flow_budget.close();
                }
                arena.release(slot);
                slot = nullptr;
            }
        } catch (...) {
            state.fail(std::current_exception());
            if (slot != nullptr) {
                arena.release(slot);
            }
            flow_budget.close();
            if (is_ring) {
                output_ring.close();
            } else {
                output_queue.close();
            }
        }
    });

    decode_thread.join();
    playback.close();
    if (replay_thread.joinable()) replay_thread.join();
    infer_thread.join();
    postprocess_thread.join();
    photos.drain();
    watchdog.drain();
    bool outputs_finalized = !aac && !clips;
    const auto finalize_outputs = [&] {
        outputs_finalized = true;
        std::exception_ptr error;
        try {
            if (aac) append_audio_packets(aac->flush());
            process_clip_request();
        } catch (...) { error = std::current_exception(); }
        if (clips) {
            clips->close();
            const auto message = clips->stats().error;
            if (!message.empty()) throw std::runtime_error("event clip: " + message);
        }
        if (error) std::rethrow_exception(error);
    };
    if (media_worker) {
        try {
            media_worker->drain();
            if (!outputs_finalized && !media_worker->submit(finalize_outputs))
                throw std::runtime_error("media output worker is closed");
        } catch (...) {
            state.fail(std::current_exception());
        }
        media_worker->close();
        try {
            media_worker->rethrow_if_failed();
        } catch (...) {
            state.fail(std::current_exception());
        }
    }
    if (!outputs_finalized) {
        try { finalize_outputs(); }
        catch (...) { state.fail(std::current_exception()); }
    }
    if (rtsp) rtsp->close();
    miner.finish();
    if (recorder) {
        recorder->close();
        if (!recorder->error().empty()) {
            state.fail(std::make_exception_ptr(
                std::runtime_error(".rtrec recorder: " + recorder->error())));
        }
    }
    media_reader.close();
    capture.release();
    if (mp4_recorder) {
        mp4_recorder->close();
        if (!mp4_recorder->error().empty()) {
            state.fail(std::make_exception_ptr(
                std::runtime_error("MP4 recorder: " + mp4_recorder->error())));
        }
    }
    const std::uint64_t pipeline_end_ns = steady_now_ns();

    std::exception_ptr error = state.take_error();
    try {
        profiler.export_chrome_trace_json(trace_path);
        if (!config.chrome_path.empty()) {
            std::ofstream chrome(config.chrome_path, std::ios::binary);
            chrome << blackbox.chrome_json();
            chrome.close();
            if (!chrome) throw std::runtime_error("cannot export Chrome trace");
        }
    } catch (...) {
        if (!error) {
            error = std::current_exception();
        }
    }
    if (error) {
        std::rethrow_exception(error);
    }

    if (rows.empty() || first_capture_ns == 0) {
        throw std::runtime_error("pipeline finished without inference results");
    }

    PipelineSummary summary;
    audio.stop();
    summary.clock_domain = clock_domain == ClockDomain::LIVE_MASTER ? "LIVE_MASTER" : "FILE_PTS";
    summary.osd_enabled = config.burn_osd;
    summary.rtp_packets_sent = rtp ? rtp->stats().packets_sent : 0;
    summary.rtp_bytes_sent = rtp ? rtp->stats().bytes_sent : 0;
    summary.rtp_packets_dropped = rtp ? rtp->stats().packets_dropped : 0;
    summary.rtp_send_errors = rtp ? rtp->stats().send_errors : 0;
    summary.gpu_preprocess_active = rows.back().gpu_preprocess_active;
    summary.gpu_adapter_name = summary.gpu_preprocess_active ? adapter_name : "cpu";
    summary.eqi_score = rows.back().quality_index.score;
    cases->update_quality(case_id, summary.eqi_score);
    auto final_health = empty_p20();
    fill_p20(final_health, rows.back().transfer_mode);
    summary.av13_json = R"({"schema_version":20)";
    append_p20_json(std::back_inserter(summary.av13_json), final_health);
    summary.av13_json += '}';
    summary.av14_json = R"({"schema_version":21)";
    append_p20_json(std::back_inserter(summary.av14_json), final_health);
    append_p21_json(std::back_inserter(summary.av14_json), acceleration);
    summary.av14_json += '}';
    latency.queue_wait(acceleration.scheduling.queue_p50, acceleration.scheduling.queue_p95);
    summary.av15_json = R"({"schema_version":22)";
    append_p20_json(std::back_inserter(summary.av15_json), final_health);
    append_p21_json(std::back_inserter(summary.av15_json), acceleration);
    append_p22_json(std::back_inserter(summary.av15_json), acceleration.scheduling);
    summary.av15_json += '}';
    if (rtp) {
        const auto stats = rtp->stats();
        acceleration.robustness.current_target_bitrate_kbps = stats.current_target_bitrate_kbps;
        acceleration.robustness.fec_recovered_packets = stats.fec_recovered_packets;
    }
    summary.av16_json = config.kalman_track ? R"({"schema_version":23,"kalman_track":true)"
                                            : R"({"schema_version":23,"kalman_track":false)";
    append_p23_json(std::back_inserter(summary.av16_json), acceleration.robustness);
    summary.av16_json += '}';
    summary.av17_json = R"({"schema_version":24)";
    append_p24_json(std::back_inserter(summary.av17_json), acceleration.frontend);
    summary.av17_json += '}';
    summary.av18_json = R"({"schema_version":25)";
    append_p25_json(std::back_inserter(summary.av18_json), acceleration.visuals);
    summary.av18_json += '}';
    summary.av19_json = R"({"schema_version":26)";
    append_p26_json(std::back_inserter(summary.av19_json), acceleration.visuals);
    summary.av19_json += '}';
    summary.av21_json = R"({"schema_version":28)";
    append_p28_json(std::back_inserter(summary.av21_json), acceleration.sweep);
    summary.av21_json += '}';
    auto safety = watchdog.stats();
    safety.hotpath_alloc_count = arena.allocations() - initial_allocations +
        tracker.scratch_allocations() + osd_arena.allocations();
    safety.peak_working_set_mb = process_working_set_mb(true);
    summary.av22_json = std::format(R"({{"schema_version":29,"blackbox_write_ns":{})", blackbox.overhead_ns());
    append_p29_json(std::back_inserter(summary.av22_json), safety);
    summary.av22_json += '}';
    const auto listener = igtl.stats().port;
    igtl.close();
    auto navigation_stats = igtl.stats();
    navigation_stats.port = listener;
    acceleration.workflow.autodoc_captured_count = photos.count();
    summary.av30_json = R"({"schema_version":37)";
    append_p37_json(std::back_inserter(summary.av30_json), acceleration.clinical.lumen);
    summary.av30_json += '}';
    summary.av31_json = R"({"schema_version":38)";
    append_p38_json(std::back_inserter(summary.av31_json), acceleration.clinical.specular);
    summary.av31_json += '}';
    summary.av32_json = R"({"schema_version":39)";
    append_p39_json(std::back_inserter(summary.av32_json), acceleration.clinical.boundary);
    summary.av32_json += '}';
    summary.av34_json = R"({"schema_version":41)";
    append_p41_json(std::back_inserter(summary.av34_json), acceleration.clinical.multi);
    summary.av34_json += '}';
    summary.av33_json = R"({"schema_version":40)";
    append_p40_json(std::back_inserter(summary.av33_json), acceleration.clinical.odometry, 0);
    summary.av33_json += '}';
    summary.av29_json = R"({"schema_version":36)";
    append_p36_json(std::back_inserter(summary.av29_json), acceleration.clinical.instrument);
    summary.av29_json += '}';
    summary.av28_json = R"({"schema_version":35)";
    append_p35_json(std::back_inserter(summary.av28_json), acceleration.workflow);
    summary.av28_json += '}';
    summary.av27_json = R"({"schema_version":34)";
    append_p34_json(std::back_inserter(summary.av27_json), acceleration.optics);
    summary.av27_json += '}';
    summary.av26_json = R"({"schema_version":33)";
    append_p33_json(std::back_inserter(summary.av26_json), navigation_stats);
    summary.av26_json += '}';
    summary.av25_json = R"({"schema_version":32)";
    append_p32_json(std::back_inserter(summary.av25_json), rows.back().clinical.events, acceleration.memory);
    summary.av25_json += '}';
    summary.av24_json = R"({"schema_version":31)";
    append_p31_json(std::back_inserter(summary.av24_json), rows.back().clinical.vessels);
    summary.av24_json += '}';
    summary.av23_json = R"({"schema_version":30)";
    append_p30_json(std::back_inserter(summary.av23_json), rows.back().clinical);
    summary.av23_json += std::format(R"(,"audit_valid":{}}})", audit.verify());
    const auto add_control = [&](const auto& stats) {
        summary.srtcp_protected_packets += stats.srtcp_protected_packets;
        summary.srtcp_auth_failures += stats.srtcp_auth_failures;
    };
    if (rtp) add_control(rtp->stats());
    if (rtsp) add_control(rtsp->stats());
    RtTelemetryP13 final_media{};
    fill_media_stats(final_media);
    summary.osd_simd_active = final_media.osd_simd_active;
    summary.abr_target_bitrate_kbps = final_media.abr_target_bitrate_kbps;
    summary.rtcp_fraction_lost = final_media.rtcp_fraction_lost;
    summary.rtcp_jitter_ms = final_media.rtcp_jitter_ms;
    summary.rtcp_rr_received = final_media.rtcp_rr_received;
    summary.encode_queue_depth = final_media.encode_queue_depth;
    summary.encode_dropped_frames = final_media.encode_dropped_frames;
    summary.async_encode_ms = final_media.async_encode_ms;
    for (const auto& row : rows) summary.osd_compose_ms += row.osd_compose_ms;
    summary.osd_compose_ms /= rows.size();
    summary.audio_backend_label = rows.back().audio.audio_backend_label;
    summary.av_sync_offset_ms = rows.back().audio.av_sync_offset_ms;
    summary.av_sync_state = rows.back().audio.av_sync_state;
    summary.audio_rms_dbfs = rows.back().audio.audio_rms_dbfs;
    summary.acoustic_alerts_played = rows.back().audio.acoustic_alerts_played;
    summary.voice_markers_count = rows.back().audio.voice_markers_count;
    summary.hw_decode_active = rows.back().hw_decode_active;
    summary.pts_us = rows.back().pts_us;
    summary.demuxer_backend = replay ? "RTRC" : (config.demuxer == "opencv" ? "OpenCV" :
        (summary.hw_decode_active ? "D3D11VA" : "FFmpeg-CPU"));
    if (mp4_recorder) {
        summary.video_encoder_backend = mp4_recorder->backend();
        summary.video_record_dropped = mp4_recorder->dropped();
        summary.video_record_encoded = mp4_recorder->encoded();
        summary.video_encode_ms = mp4_recorder->encode_ms();
    }
    summary.hard_cases_mined = miner.stats().mined;
    summary.hard_cases_dropped = miner.stats().dropped;
    summary.hard_case_errors = miner.stats().errors;
    summary.phi_p50_ms = percentile(phi_times, 50);
    summary.phi_p95_ms = percentile(phi_times, 95);
    summary.phi_p99_ms = percentile(phi_times, 99);
    summary.phi_max_ms = phi_times.empty() ? 0 : *std::max_element(phi_times.begin(), phi_times.end());
    summary.phi_over_budget = std::count_if(phi_times.begin(), phi_times.end(), [](double t){ return t >= 0.15; });
    summary.captured = captured_frames;
    summary.inferred = rows.size();
    if (is_ring) {
        summary.overwritten = input_ring.overwritten_count();
        summary.skipped = input_ring.skipped_count();
        summary.result_overwritten = output_ring.overwritten_count();
        summary.result_skipped = output_ring.skipped_count();
    }
    summary.pipeline_wall_s =
        static_cast<double>(pipeline_end_ns - pipeline_start_ns) / 1e9;

    std::vector<double> e2e_values;
    e2e_values.reserve(rows.size());
    std::vector<double> preprocess_values;
    preprocess_values.reserve(rows.size());
    std::vector<double> infer_values;
    infer_values.reserve(rows.size());
    std::vector<double> decode_values;
    decode_values.reserve(rows.size());
    std::vector<double> quality_values;
    quality_values.reserve(rows.size());
    std::vector<double> postprocess_values;
    postprocess_values.reserve(rows.size());
    std::vector<double> norm_area_values;
    norm_area_values.reserve(rows.size());
    std::vector<double> eq_diameter_values;
    eq_diameter_values.reserve(rows.size());
    std::uint64_t last_infer_done_ns = 0;

    for (const FrameRow& row : rows) {
        e2e_values.push_back(row.e2e_freshness_ms);
        preprocess_values.push_back(row.preprocess_ms);
        infer_values.push_back(row.infer_ms);
        decode_values.push_back(row.decode_ms);
        quality_values.push_back(row.quality_ms);
        postprocess_values.push_back(row.postprocess_ms);
        summary.avg_tracker_ms += row.tracker_ms;
        summary.avg_e2e_result_ms += row.e2e_result_ms;
        if (row.coasting_tracks > 0) {
            ++summary.coasting_frames;
        }
        if (row.primary_measured) {
            norm_area_values.push_back(row.norm_area_pct);
            eq_diameter_values.push_back(row.eq_diameter_pct);
        }
        summary.max_e2e_ms = std::max(summary.max_e2e_ms, row.e2e_freshness_ms);
        summary.max_confirmed_tracks =
            std::max(summary.max_confirmed_tracks, row.confirmed_tracks);
        if (row.is_degraded) {
            ++summary.degraded_frames;
        }
        summary.last_is_degraded = row.is_degraded ? 1 : 0;
        last_infer_done_ns = std::max(last_infer_done_ns, row.infer_done_ns);
    }
    if (!rows.empty()) {
        summary.governor_level = rows.back().refinement.governor_level;
        summary.stage2_runs = rows.back().refinement.stage2_runs;
        summary.confirmed_tracks = rows.back().confirmed_tracks;
        summary.id_switches = rows.back().id_switches;
        summary.filtered_noise = rows.back().filtered_noise;
    }

    summary.avg_e2e_ms = average(e2e_values);
    summary.p95_e2e_ms = percentile(e2e_values, 95.0);
    summary.p99_e2e_ms = percentile(e2e_values, 99.0);
    summary.avg_preprocess_ms = average(preprocess_values);
    summary.avg_infer_ms = average(infer_values);
    summary.avg_decode_ms = average(decode_values);
    summary.avg_quality_ms = average(quality_values);
    summary.avg_postprocess_ms = average(postprocess_values);
    summary.avg_tracker_ms /= static_cast<double>(rows.size());
    summary.avg_e2e_result_ms /= static_cast<double>(rows.size());
    summary.avg_norm_area_pct = average(norm_area_values);
    summary.avg_eq_diameter_pct = average(eq_diameter_values);
    summary.active_ep = session_bundle.active_ep;
    summary.ep_device_label = session_bundle.device_label;
    summary.ep_fallback = session_bundle.fallback;
    summary.model_variant = model_variant(config.model);
    summary.io_binding_enabled = rows.back().binding;
    summary.io_binding_fallback = config.io_binding && !summary.io_binding_enabled;
    const double span_s =
        static_cast<double>(last_infer_done_ns - first_capture_ns) / 1e9;
    summary.effective_fps = span_s > 0.0
        ? static_cast<double>(rows.size()) / span_s
        : 0.0;

    write_metrics(metrics_path, rows, summary, !config.depth_model.empty());
    return summary;
}

}  // namespace rt
