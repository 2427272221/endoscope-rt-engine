#pragma once

#include "rt_c_api.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace rt {

enum class ExecutionProviderPreference {
    Auto,
    Cpu,
    OpenVINO,
    Dml,
};

const char* execution_provider_preference_name(
    ExecutionProviderPreference preference) noexcept;
ExecutionProviderPreference parse_execution_provider_preference(
    const std::string& value);
std::vector<ExecutionProviderPreference> execution_provider_candidates(
    ExecutionProviderPreference requested,
    const std::vector<std::string>& available_providers);

struct PipelineConfig {
    std::string model = "models/polyp_best.onnx";
    std::string video = "data/test_videos/102.mp4";
    std::string demuxer = "ffmpeg";
    std::string stream_codec = "h264";
    std::string enhance_vascular = "auto";
    bool specular_restore = true;
    bool safety_first = true;
    std::string gpu_preprocess = "auto";
    std::string audio_source = "auto";
    bool audio_mute = false;
    std::string clock_domain = "auto";
    bool burn_osd = false;
    bool osd_simd = true;
    bool async_media = true;
    int pip_zoom = -1;
    int rtcp_port = 0;
    int rtsp_port = 0;
    bool optics_enabled = false;
    float optics_strength = 0.7f;
    int igtl_port = 18944;
    int rtsp_timeout_sec = 15;
    std::string shm_sink;
    std::string rtsp_auth;
    std::string clip_dir;
    bool yuv_simd = true;
    std::string aux_video;
    std::string log_file;
    std::string rtp_dst;
    std::string sdp_out;
    std::string srtp_key;
    bool live_loop = false;
    int io_timeout_ms = 2000;
    std::string record_mp4_path;
    std::string mode = "ring";
    std::string metrics_path;
    std::string trace_path;
    std::string chrome_path;
    bool frame_arena = true;
    int threads = 0;
    bool ort_spin = false;
    bool kalman_track = true;
    bool fused_frontend = true;
    int privacy_mode = RT_PRIVACY_VIGNETTE;
    int hud_style = RT_HUD_PRECISION;
    bool hud_trail = true;
    bool hud_radar = true;
    bool polyp_memory = true;
    int memory_lost_frames = 8;
    int fec_group = 0;
    int warmup = 3;
    int capacity = 4;
    bool pin_cores = false;
    bool optical_flow = true;
    int detect_interval = 1;
    float flow_scale = 0.5f;
    bool reuse_features = true;
    int hsv_stride = 2;
    ExecutionProviderPreference execution_provider =
        ExecutionProviderPreference::Auto;
    int gpu_id = 0;  // DirectML DXGI adapter index.
    std::string depth_model;
    std::string phi_mask = "auto";
    std::string mine_dir;
    bool io_binding = true;
    bool stage2 = true;
    bool governor = true;
    std::string seg_model;
    float forceps_span_mm = 7.0f;
    double camera_fx = 0;
    double camera_fy = 0;
    double camera_cx = 0;
    double camera_cy = 0;
    double camera_dist_k1 = 0;
    double camera_dist_k2 = 0;
    double working_dist_mm = 0;
    std::string forceps_replay;
    int watchdog_timeout_ms = 150;
    int watchdog_test_stall_frames = 0;
    double latency_target_ms = 120.0;
    int inject_infer_ms = 0;
    std::string record_path;
    std::string replay_path;
    double replay_speed = 1.0;
    bool serve = false;
    int serve_port = 2002;
    std::string web_dir = "web";
    std::string case_store = "data/cases_catalog.jsonl";
    bool gpu_async = true;
};

struct PipelineSummary {
    std::size_t captured = 0;
    std::size_t inferred = 0;
    std::size_t overwritten = 0;
    std::size_t skipped = 0;
    std::size_t result_overwritten = 0;
    std::size_t result_skipped = 0;
    double avg_e2e_ms = 0.0;
    double p95_e2e_ms = 0.0;
    double p99_e2e_ms = 0.0;
    double max_e2e_ms = 0.0;
    double effective_fps = 0.0;
    double avg_preprocess_ms = 0.0;
    double avg_infer_ms = 0.0;
    double avg_decode_ms = 0.0;
    double avg_quality_ms = 0.0;
    double avg_postprocess_ms = 0.0;
    double avg_tracker_ms = 0.0;
    double avg_e2e_result_ms = 0.0;
    int governor_level = 0;
    int stage2_runs = 0;
    int coasting_frames = 0;
    double pipeline_wall_s = 0.0;
    int confirmed_tracks = 0;
    int max_confirmed_tracks = 0;
    int id_switches = 0;
    int filtered_noise = 0;
    int hard_cases_mined = 0, hard_cases_dropped = 0, hard_case_errors = 0;
    std::size_t phi_over_budget = 0;
    double phi_p50_ms = 0, phi_p95_ms = 0, phi_p99_ms = 0, phi_max_ms = 0;
    int degraded_frames = 0;
    double avg_norm_area_pct = 0.0;
    double avg_eq_diameter_pct = 0.0;
    int last_is_degraded = 0;
    std::string demuxer_backend;
    bool hw_decode_active = false;
    std::int64_t pts_us = 0;
    std::string video_encoder_backend;
    std::uint64_t video_record_dropped = 0;
    std::uint64_t video_record_encoded = 0;
    double video_encode_ms = 0;
    std::string audio_backend_label;
    std::string clock_domain;
    bool osd_enabled = false;
    double osd_compose_ms = 0;
    double av_sync_offset_ms = 0;
    int av_sync_state = 0;
    float audio_rms_dbfs = -120;
    std::uint64_t acoustic_alerts_played = 0, voice_markers_count = 0;
    std::uint64_t rtp_packets_sent = 0, rtp_bytes_sent = 0;
    std::uint64_t rtp_packets_dropped = 0, rtp_send_errors = 0;
    bool osd_simd_active = false;
    int abr_target_bitrate_kbps = 0;
    double rtcp_fraction_lost = 0, rtcp_jitter_ms = 0;
    std::uint64_t rtcp_rr_received = 0;
    std::uint64_t srtcp_protected_packets = 0, srtcp_auth_failures = 0;
    bool gpu_preprocess_active = false;
    std::string gpu_adapter_name;
    double eqi_score = 0;
    std::uint64_t encode_queue_depth = 0, encode_dropped_frames = 0;
    double async_encode_ms = 0;
    std::string active_ep = "unknown";
    std::string ep_device_label;
    bool ep_fallback = false;
    std::string model_variant = "FP32";
    bool io_binding_enabled = false;
    bool io_binding_fallback = false;
    std::string av13_json;
    std::string av14_json;
    std::string av15_json;
    std::string av16_json;
    std::string av17_json;
    std::string av18_json;
    std::string av19_json;
    std::string av21_json;
    std::string av22_json;
    std::string av23_json;
    std::string av24_json;
    std::string av25_json;
    std::string av26_json, av27_json, av28_json, av29_json, av30_json, av31_json, av32_json, av33_json, av34_json;
};

PipelineSummary run_pipeline(const PipelineConfig& config);

}  // namespace rt
