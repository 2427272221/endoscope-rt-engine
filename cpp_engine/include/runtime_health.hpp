#pragma once
#include "openigtl_server.hpp"

#include "quality_scorer.hpp"
#include "clinical_watchdog.hpp"
#include "clinical_interop.hpp"
#include "rt_c_api.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <format>
#include <iterator>
#include <string>
#include <string_view>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace rt {
inline double process_working_set_mb(bool peak = false) noexcept {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return (peak ? counters.PeakWorkingSetSize : counters.WorkingSetSize) / (1024.0 * 1024.0);
#endif
    return -1; // Unavailable, never a fabricated zero working set.
}

inline std::string health_json_base(const RtTelemetryP12& p, std::string_view state, int schema) {
    const auto& t = p.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base;
    const auto& m = p.p11.p10.p9.p8;
    return std::format(
        R"({{"schema_version":{},"state":"{}","healthy":{},"working_set_mb":{},)"
        R"("queues":{{"worker":{{"current":{},"high_water":{}}},)"
        R"("audio_capture":{{"current":{},"high_water":{}}},)"
        R"("audio_cue":{{"current":{},"high_water":{}}},)"
        R"("audio_marker":{{"current":{},"high_water":{}}}}},)"
        R"("stages_ms":{{"demux":{},"decode":{},"sws":{},"quality":{},"preprocess":{},)"
        R"("infer":{},"postprocess":{},"tracker":{},"osd":{},"stream_encode":{},"total":{}}},)"
        R"("rtp":{{"packets_sent":{},"bytes_sent":{},"packets_dropped":{},"send_errors":{}}},)"
        R"("vad":{{"bandpass_rms_dbfs":{},"zero_crossing_rate":{},"noise_suppressed":{}}},"pip_enabled":{}}})",
        schema, state, state != "error", p.working_set_mb,
        p.worker_queue_depth, p.worker_queue_high_water,
        p.audio_capture_depth, p.audio_capture_high_water,
        p.audio_cue_depth, p.audio_cue_high_water,
        p.audio_marker_depth, p.audio_marker_high_water,
        m.demux_ms, m.media_decode_ms, m.sws_ms, t.last_quality_ms, t.last_preprocess_ms,
        t.last_infer_ms, t.last_postprocess_ms, t.last_tracker_ms, p.p11.osd_compose_ms,
        p.stream_encode_ms, t.last_total_ms,
        p.p11.p10.p9.rtp_packets_sent, p.rtp_bytes_sent, p.rtp_packets_dropped, p.rtp_send_errors,
        p.bandpass_rms_dbfs, p.zero_crossing_rate, p.vad_noise_suppressed, p.pip_enabled != 0);
}
inline std::string health_json(const RtTelemetryP12& p, std::string_view state) {
    return health_json_base(p, state, 12);
}

inline std::string health_json(const RtTelemetryP13& p, std::string_view state) {
    auto json = health_json_base(p.p12, state, 13);
    json.pop_back();
    std::format_to(std::back_inserter(json),
        R"(,"osd_simd_active":{},"abr_target_bitrate_kbps":{},)"
        R"("rtcp_fraction_lost":{},"rtcp_jitter_ms":{},"rtcp_rr_received":{},)"
        R"("encode_queue_depth":{},"encode_dropped_frames":{},"async_encode_ms":{},)"
        R"("rtcp":{{"fraction_lost":{},"jitter_ms":{},"rr_received":{}}},)"
        R"("async_encode":{{"queue_depth":{},"dropped_frames":{},"encode_ms":{}}}}})",
        p.osd_simd_active != 0, p.abr_target_bitrate_kbps,
        p.rtcp_fraction_lost, p.rtcp_jitter_ms, p.rtcp_rr_received,
        p.encode_queue_depth, p.encode_dropped_frames, p.async_encode_ms,
        p.rtcp_fraction_lost, p.rtcp_jitter_ms, p.rtcp_rr_received,
        p.encode_queue_depth, p.encode_dropped_frames, p.async_encode_ms);
    return json;
}
inline std::string health_json(const RtTelemetryP14& p, std::string_view state) {
    auto json = health_json(p.p13, state);
    json.replace(json.find("\"schema_version\":13"), 19, "\"schema_version\":14");
    json.pop_back();
    std::format_to(std::back_inserter(json),
        R"(,"rtsp_port":{},"rtsp_active_sessions":{},"yuv_simd_active":{},)"
        R"("aux_stream_active":{},"log_dropped_entries":{},"log_queue_depth":{},)"
        R"("log_queue_high_water":{},"async_log":{{"current":{},"high_water":{},"dropped":{}}}}})",
        p.rtsp_port, p.rtsp_active_sessions, p.yuv_simd_active != 0,
        p.aux_stream_active != 0, p.log_dropped_entries, p.log_queue_depth,
        p.log_queue_high_water, p.log_queue_depth, p.log_queue_high_water, p.log_dropped_entries);
    return json;
}
inline std::string health_json(const RtTelemetryP15& p, std::string_view state) {
    auto json = health_json(p.p14, state);
    json.replace(json.find("\"schema_version\":14"), 19, "\"schema_version\":15");
    json.pop_back();
    std::format_to(std::back_inserter(json),
        R"(,"rtsp_tcp_sessions":{},"rtsp_udp_sessions":{},"rtsp_audio_packets_sent":{},)"
        R"("clips_saved_count":{},"active_conf_threshold":{},"latest_clip_path":")",
        p.rtsp_tcp_sessions, p.rtsp_udp_sessions, p.rtsp_audio_packets_sent,
        p.clips_saved_count, p.active_conf_threshold);
    for (const char c : p.latest_clip_path) {
        if (!c) break;
        if (c == '"' || c == '\\') { json += '\\'; json += c; }
        else if (static_cast<unsigned char>(c) < 32)
            std::format_to(std::back_inserter(json), "\\u{:04x}", static_cast<unsigned char>(c));
        else json += c;
    }
    json += "\"}";
    return json;
}
inline std::string health_json(const RtTelemetryP16& p, std::string_view state) {
    auto json = health_json(p.p15, state);
    json.replace(json.find("\"schema_version\":15"), 19, "\"schema_version\":16");
    json.pop_back();
    std::format_to(std::back_inserter(json),
        R"(,"avc_codec_string":"{}","rtsp_sessions_reaped":{},"rtcp_nack_received":{},)"
        R"("rtp_retransmitted_packets":{},"shm_frames_published":{}}})",
        p.avc_codec_string, p.rtsp_sessions_reaped, p.rtcp_nack_received,
        p.rtp_retransmitted_packets, p.shm_frames_published);
    return json;
}
inline std::string health_json(const RtTelemetryP17& p, std::string_view state) {
    auto json = health_json(p.p16, state);
    json.replace(json.find("\"schema_version\":16"), 19, "\"schema_version\":17");
    json.pop_back();
    std::format_to(std::back_inserter(json),
        R"(,"hls_active_segments":{},"hls_sequence":{},"vascular_enhance_active":{},"cold_start_first_frame_ms":{}}})",
        p.hls_active_segments, p.hls_sequence, p.vascular_enhance_active != 0,
        p.cold_start_first_frame_ms);
    return json;
}
inline std::string health_json(const RtTelemetryP18& p, std::string_view state) {
    auto json = health_json(p.p17, state);
    json.replace(json.find("\"schema_version\":17"), 19, "\"schema_version\":18");
    json.pop_back();
    std::format_to(std::back_inserter(json),
        R"(,"srtp_active":{},"srtp_protected_packets":{},"srtp_auth_failures":{},"hls_variant_count":{}}})",
        p.srtp_active != 0, p.srtp_protected_packets, p.srtp_auth_failures, p.hls_variant_count);
    return json;
}
// Shared by packet metadata and health, so Python sees identical P19 keys.
template<class Output>
inline void append_p19_json(Output out, const RtTelemetryP19& p) {
    const auto adapter = [&] {
        *out++ = '"';
        for (const char c : p.gpu_adapter_name) {
            if (!c) break;
            if (c == '"' || c == '\\') { *out++ = '\\'; *out++ = c; }
            else if (static_cast<unsigned char>(c) < 32)
                std::format_to(out, "\\u{:04x}", static_cast<unsigned char>(c));
            else *out++ = c;
        }
        *out++ = '"';
    };
    std::format_to(out,
        R"("srtcp_protected_packets":{},"srtcp_auth_failures":{},"gpu_preprocess_active":{},"gpu_adapter_name":)",
        p.srtcp_protected_packets, p.srtcp_auth_failures, p.gpu_preprocess_active != 0);
    adapter();
    std::format_to(out,
        R"(,"eqi_score":{},"eqi_stability_score":{},"eqi_coverage_score":{},"eqi_duration_score":{},)"
        R"("eqi_modality_score":{},"eqi_measurement_score":{},"eqi_effective_seconds":{},)"
        R"("srtcp":{{"active":{},"protected_packets":{},"auth_failures":{}}},)"
        R"("gpu_preprocess":{{"active":{},"adapter_name":)",
        p.eqi_score, p.eqi_stability_score, p.eqi_coverage_score, p.eqi_duration_score,
        p.eqi_modality_score, p.eqi_measurement_score, p.eqi_effective_seconds,
        p.p18.srtp_active != 0, p.srtcp_protected_packets, p.srtcp_auth_failures,
        p.gpu_preprocess_active != 0);
    adapter();
    std::format_to(out,
        R"(}},"eqi":{{"score":{},"stability_score":{},"coverage_score":{},"duration_score":{},)"
        R"("modality_score":{},"measurement_score":{},"effective_seconds":{},)"
        R"("heuristic":true,"validated_clinical_index":false,)"
        R"("measurement_note":"Neutral and excluded from total without confirmed lesions; not lesion evidence"}})",
        p.eqi_score, p.eqi_stability_score, p.eqi_coverage_score, p.eqi_duration_score,
        p.eqi_modality_score, p.eqi_measurement_score, p.eqi_effective_seconds);
}

inline std::string health_json(const RtTelemetryP19& p, std::string_view state) {
    auto json = health_json(p.p18, state);
    json.replace(json.find("\"schema_version\":18"), 19, "\"schema_version\":19");
    json.back() = ',';
    append_p19_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

inline void set_p20_labels(RtTelemetryP20& p, std::string_view id, std::uint64_t count,
                           std::string_view mode) {
    const auto copy = [](auto& dst, std::string_view text) {
        const auto n = std::min(text.size(), sizeof(dst) - 1);
        std::copy_n(text.begin(), n, dst);
        dst[n] = '\0';
    };
    copy(p.active_case_id, id);
    p.total_cases_count = count;
    copy(p.gpu_transfer_mode, mode);
}

// MSVC C1054: the full aggregate exceeds its initializer nesting limit.
inline RtTelemetryP20 empty_p20() noexcept {
    RtTelemetryP20 value;
    std::memset(&value, 0, sizeof(value));
    return value;
}

inline RtTelemetryP20 idle_p20(std::string_view id, std::uint64_t count) {
    auto idle = empty_p20();
    auto& p15 = idle.p19.p18.p17.p16.p15;
    p15.p14.p13.p12.working_set_mb = process_working_set_mb();
    p15.p14.p13.p12.bandpass_rms_dbfs = -120;
    p15.p14.p13.abr_target_bitrate_kbps = 1200;
    p15.active_conf_threshold = 0.15f;
    idle.p19.eqi_measurement_score = 100;
    std::copy_n("cpu", 3, idle.p19.gpu_adapter_name);
    set_p20_labels(idle, id, count, "CPU-AVX2");
    return idle;
}

template<class Output>
inline void append_p20_json(Output out, const RtTelemetryP20& p) {
    constexpr std::string_view names[] = {"decode", "preprocess", "infer", "track", "osd", "encode", "e2e"};
    std::format_to(out, R"(,"active_case_id":"{}","total_cases_count":{},"gpu_transfer_mode":"{}","latency_ms":{{)",
                   p.active_case_id, p.total_cases_count, p.gpu_transfer_mode);
    for (std::size_t i = 0; i < 7; ++i) {
        const auto& row = p.latency_ms[i];
        std::format_to(out, R"({}"{}":{{"p50":{},"p95":{},"p99":{}}})",
                       i ? "," : "", names[i], row[0], row[1], row[2]);
    }
    *out++ = '}';
}

inline std::string health_json(const RtTelemetryP20& p, std::string_view state) {
    auto json = health_json(p.p19, state);
    json.replace(json.find("\"schema_version\":19"), 19, "\"schema_version\":20");
    json.pop_back();
    append_p20_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

struct SchedulingStats {
    double queue_p50 = 0, queue_p95 = 0;
    std::uint64_t aborted = 0;
    bool spinning = false;
};

struct RobustnessStats {
    double glare_ratio = 0;
    std::uint64_t artifact_suppressed_frames = 0;
    std::uint64_t fec_recovered_packets = 0;
    int current_target_bitrate_kbps = 0;
};

struct FrontEndStats {
    bool fused_frontend_active = true;
    std::uint64_t gray_plane_reused_frames = 0;
    std::uint64_t blur_suppressed_frames = 0;
};

struct VisualStats {
    int privacy_mask_mode = RT_PRIVACY_VIGNETTE;
    int hud_style_mode = RT_HUD_PRECISION;
    double privacy_masked_ratio = 0;
    int hud_trail_active = 1;
    int hud_radar_active = 1;
    int active_track_trail_len = 0;
};

struct FramePredictionStats {
    double kalman_cov_rx = 0.0;
    double kalman_cov_ry = 0.0;
    float kalman_cov_angle_rad = 0.0f;
    bool frame_infer_skipped = false;
};

struct AccelerationStats {
    std::uint64_t processed = 0, skipped = 0, reused = 0;
    bool yuv_direct = false;
    int interval = 1;
    SchedulingStats scheduling{};
    RobustnessStats robustness{};
    FrontEndStats frontend{};
    VisualStats visuals{};
    bool clip_triggered = false;
    FramePredictionStats frame_prediction{};
    SweepStats sweep{};
    SafetyStats safety{};
    ClinicalStats clinical{};
    RtLesionMemory memory{};
    IgtlStats igtl{};
    LumenOptics optics{};
    WorkflowStats workflow{};
};

inline RtTelemetryP21 idle_p21(std::string_view id, std::uint64_t count, int interval = 1) {
    return {idle_p20(id, count), 0, 0, 0, interval};
}

template<class Output>
inline void append_p21_json(Output out, const AccelerationStats& stats) {
    std::format_to(out, R"(,"frames_processed":{},"infer_skipped_frames":{},"track_feature_reused_frames":{},)"
                   R"("yuv_direct_preprocess_active":{},"detect_interval":)",
                   stats.processed, stats.skipped, stats.reused, stats.yuv_direct);
    if (stats.interval == 0) std::format_to(out, R"("auto")");
    else std::format_to(out, "{}", stats.interval);
}

inline std::string health_json(const RtTelemetryP21& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p20, state);
    json.replace(json.find("\"schema_version\":20"), 19, "\"schema_version\":21");
    json.pop_back();
    append_p21_json(std::back_inserter(json), {processed, p.infer_skipped_frames, p.track_feature_reused_frames,
                                              p.yuv_direct_preprocess_active != 0, p.detect_interval});
    json += '}';
    return json;
}

inline RtTelemetryP22 idle_p22(std::string_view id, std::uint64_t count, int interval = 1, bool spin = false) {
    return {idle_p21(id, count, interval), 0, 0, 0, spin ? 1 : 0};
}

template<class Output>
inline void append_p22_json(Output out, const SchedulingStats& stats) {
    std::format_to(out, R"(,"queue_wait_p50_ms":{},"queue_wait_p95_ms":{},)"
                   R"("extrapolation_aborted_frames":{},"ort_spinning_enabled":{})",
                   stats.queue_p50, stats.queue_p95, stats.aborted, stats.spinning);
}

inline std::string health_json(const RtTelemetryP22& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p21, state, processed);
    json.replace(json.find("\"schema_version\":21"), 19, "\"schema_version\":22");
    json.pop_back();
    append_p22_json(std::back_inserter(json), {p.queue_wait_p50_ms, p.queue_wait_p95_ms,
                                              p.extrapolation_aborted_frames, p.ort_spinning_enabled != 0});
    json += '}';
    return json;
}

inline RtTelemetryP23 idle_p23(std::string_view id, std::uint64_t count, int interval = 1, bool spin = false) {
    return {idle_p22(id, count, interval, spin), 0, 0, 0, 0};
}

template<class Output, class Stats>
inline void append_p23_json(Output out, const Stats& stats) {
    std::format_to(out, R"(,"glare_ratio":{},"artifact_suppressed_frames":{},)"
                   R"("fec_recovered_packets":{},"current_target_bitrate_kbps":{})",
                   stats.glare_ratio, stats.artifact_suppressed_frames,
                   stats.fec_recovered_packets, stats.current_target_bitrate_kbps);
}

inline std::string health_json(const RtTelemetryP23& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p22, state, processed);
    json.replace(json.find("\"schema_version\":22"), 19, "\"schema_version\":23");
    json.pop_back();
    append_p23_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

inline RtTelemetryP24 idle_p24(std::string_view id, std::uint64_t count, int interval = 1,
                              bool spin = false, bool fused_frontend = true) {
    return {idle_p23(id, count, interval, spin), fused_frontend ? 1 : 0, 0, 0};
}

template<class Output, class Stats>
inline void append_p24_json(Output out, const Stats& stats) {
    std::format_to(out, R"(,"fused_frontend_active":{},"gray_plane_reused_frames":{},"blur_suppressed_frames":{})",
                   stats.fused_frontend_active != 0, stats.gray_plane_reused_frames, stats.blur_suppressed_frames);
}

inline std::string health_json(const RtTelemetryP24& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p23, state, processed);
    json.replace(json.find("\"schema_version\":23"), 19, "\"schema_version\":24");
    json.pop_back();
    append_p24_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

inline RtTelemetryP25 idle_p25(std::string_view id, std::uint64_t count, int interval = 1,
                              bool spin = false, bool fused = true, int privacy = RT_PRIVACY_VIGNETTE,
                              int hud = RT_HUD_PRECISION) {
    return {idle_p24(id, count, interval, spin, fused), privacy, hud, 0};
}

template<class Output, class Stats>
inline void append_p25_json(Output out, const Stats& stats) {
    std::format_to(out, R"(,"privacy_mask_mode":{},"hud_style_mode":{},"privacy_masked_ratio":{})",
                   stats.privacy_mask_mode, stats.hud_style_mode, stats.privacy_masked_ratio);
}

inline std::string health_json(const RtTelemetryP25& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p24, state, processed);
    json.replace(json.find("\"schema_version\":24"), 19, "\"schema_version\":25");
    json.pop_back();
    append_p25_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

inline RtTelemetryP26 idle_p26(std::string_view id, std::uint64_t count, int interval = 1,
                              bool spin = false, bool fused = true, int privacy = RT_PRIVACY_VIGNETTE,
                              int hud = RT_HUD_PRECISION, bool trail = true, bool radar = true) {
    return {idle_p25(id, count, interval, spin, fused, privacy, hud), trail, radar, 0};
}

template<class Output, class Stats>
inline void append_p26_json(Output out, const Stats& stats) {
    std::format_to(out, R"(,"hud_trail_active":{},"hud_radar_active":{},"active_track_trail_len":{})",
                   stats.hud_trail_active, stats.hud_radar_active, stats.active_track_trail_len);
}

inline std::string health_json(const RtTelemetryP26& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p25, state, processed);
    json.replace(json.find("\"schema_version\":25"), 19, "\"schema_version\":26");
    json.pop_back();
    append_p26_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

inline RtTelemetryP27 idle_p27(std::string_view id, std::uint64_t count, int interval = 1,
                              bool spin = false, bool fused = true, int privacy = RT_PRIVACY_VIGNETTE,
                              int hud = RT_HUD_PRECISION, bool trail = true, bool radar = true) {
    return {idle_p26(id, count, interval, spin, fused, privacy, hud, trail, radar), 0, 0, 0, 0, 0, 0};
}

template<class Output, class Stats>
inline void append_p27_json(Output out, const Stats& stats, double infer_ms, double track_ms) {
    std::format_to(out, R"(,"kalman_cov_rx":{},"kalman_cov_ry":{},"kalman_cov_angle_rad":{},)"
                   R"("last_frame_infer_ms":{},"last_frame_track_ms":{},"frame_infer_skipped":{})",
                   stats.kalman_cov_rx, stats.kalman_cov_ry, stats.kalman_cov_angle_rad,
                   infer_ms, track_ms, stats.frame_infer_skipped != 0);
}

inline std::string health_json(const RtTelemetryP27& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p26, state, processed);
    json.replace(json.find("\"schema_version\":26"), 19, "\"schema_version\":27");
    json.pop_back();
    append_p27_json(std::back_inserter(json), p, p.last_frame_infer_ms, p.last_frame_track_ms);
    json += '}';
    return json;
}

inline RtTelemetryP28 idle_p28(std::string_view id, std::uint64_t count, int interval = 1,
                              bool spin = false, bool fused = true, int privacy = RT_PRIVACY_VIGNETTE,
                              int hud = RT_HUD_PRECISION, bool trail = true, bool radar = true) {
    return {idle_p27(id, count, interval, spin, fused, privacy, hud, trail, radar), 0, 0, 0x0f, 0, 0};
}

template<class Output, class Stats>
inline void append_p28_json(Output out, const Stats& stats) {
    std::format_to(out, R"(,"sweep_depth_mm":{},"sweep_arc_length_px":{},"uncovered_quadrant_mask":{},)"
                   R"("sweep_dx_px":{},"sweep_dy_px":{})",
                   stats.sweep_depth_mm, stats.sweep_arc_length_px, stats.uncovered_quadrant_mask,
                   stats.sweep_dx_px, stats.sweep_dy_px);
}

inline std::string health_json(const RtTelemetryP28& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p27, state, processed);
    json.replace(json.find("\"schema_version\":27"), 19, "\"schema_version\":28");
    json.pop_back();
    append_p28_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

inline RtTelemetryP29 with_safety(const RtTelemetryP28& p28, const SafetyStats& stats = {}) {
    return {p28, stats.hotpath_alloc_count, process_working_set_mb(true), stats.watchdog_state,
            stats.bypass_active ? 1 : 0, stats.watchdog_trip_count, stats.bypass_frames};
}

template<class Output, class Stats>
inline void append_p29_json(Output out, const Stats& stats) {
    std::format_to(out, R"(,"hotpath_alloc_count":{},"peak_working_set_mb":{},"watchdog_state":{},)"
                        R"("watchdog_trip_count":{},"bypass_frames":{},"bypass_active":{})",
                   stats.hotpath_alloc_count, stats.peak_working_set_mb, stats.watchdog_state,
                   stats.watchdog_trip_count, stats.bypass_frames, stats.bypass_active != 0);
}

inline std::string health_json(const RtTelemetryP29& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p28, state, processed);
    json.replace(json.find("\"schema_version\":28"), 19, "\"schema_version\":29");
    json.pop_back();
    append_p29_json(std::back_inserter(json), p);
    json += '}';
    return json;
}

template<class Output>
inline void append_p30_json(Output out, const ClinicalStats& stats) {
    const auto& m = stats.morphology;
    std::format_to(out, R"(,"clinical_interlock_active":{},"audit_chain_length":{},)"
                   R"("lesion_area_mm2":{},"lesion_irregularity_index":{},"lesion_diameter_mm":{})",
                   stats.clinical_interlock_active, stats.audit_chain_length,
                   m.lesion_area_mm2, m.lesion_irregularity_index, m.lesion_diameter_mm);
}

inline RtTelemetryP30 with_clinical(const RtTelemetryP29& p29, const ClinicalStats& stats = {}) {
    const auto& m = stats.morphology;
    return {p29, stats.clinical_interlock_active ? 1 : 0,
            static_cast<std::uint32_t>(std::min<std::uint64_t>(stats.audit_chain_length, UINT32_MAX)),
            m.lesion_area_mm2, m.lesion_irregularity_index, m.lesion_diameter_mm};
}

inline std::string health_json(const RtTelemetryP30& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p29, state, processed);
    json.replace(json.find("\"schema_version\":29"), 19, "\"schema_version\":30");
    json.pop_back();
    append_p30_json(std::back_inserter(json), {p.clinical_interlock_active != 0, p.audit_chain_length,
        {p.lesion_diameter_mm, p.lesion_area_mm2, p.lesion_irregularity_index, p.lesion_area_mm2 > 0}});
    json += '}';
    return json;
}

template<class Output>
inline void append_p31_json(Output out, const VesselnessStats& v) {
    if (v.valid()) {
        std::format_to(out, R"(,"vascular_density_index":{},"frangi_roi_ms":{})",
                       v.vascular_density_index, v.frangi_roi_ms);
    } else {
        std::format_to(out, R"(,"vascular_density_index":null,"frangi_roi_ms":null)");
    }
}

inline RtTelemetryP31 with_vessels(const RtTelemetryP30& p30, const VesselnessStats& v = {}) {
    return {p30, v.vascular_density_index, v.frangi_roi_ms};
}

inline std::string health_json(const RtTelemetryP31& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p30, state, processed);
    json.replace(json.find("\"schema_version\":30"), 19, "\"schema_version\":31");
    json.pop_back();
    append_p31_json(std::back_inserter(json), {p.vascular_density_index, p.frangi_roi_ms});
    json += '}';
    return json;
}

inline RtTelemetryP32 with_memory(const RtTelemetryP31& p31, const EventMetrics& e = {},
                                  const RtLesionMemory& memory = {}) {
    const auto& c = e.cleanliness;
    return {p31, e.unique_lesion_count, e.reid_recall_count, c.bbps_score, e.unique_lesion_id,
            c.low() ? 1u : 0u, c.mucosa_visible_ratio, c.obscured_ratio, memory};
}

template<class Output>
inline void append_p32_json(Output out, const EventMetrics& e, const RtLesionMemory& memory) {
    std::format_to(out, R"(,"unique_lesion_count":{},"reid_recall_count":{},"unique_lesion_id":{},)",
                   e.unique_lesion_count, e.reid_recall_count, e.unique_lesion_id);
    const auto& c = e.cleanliness;
    if (c.bbps_score >= 0 && c.bbps_score <= 3) {
        std::format_to(out, R"("bbps_score":{},"low_cleanliness":{},"mucosa_visible_ratio":{},"obscured_ratio":{})",
                       c.bbps_score, c.low(), c.mucosa_visible_ratio, c.obscured_ratio);
    } else {
        std::format_to(out, R"("bbps_score":null,"low_cleanliness":null,"mucosa_visible_ratio":null,"obscured_ratio":null)");
    }
    std::format_to(out, R"(,"lesion_links":[)");
    for (std::uint32_t i = 0; i < memory.link_count && i < RT_MAX_TRACKS; ++i) {
        const auto& link = memory.links[i];
        std::format_to(out, R"({}{{"track_id":{},"unique_lesion_id":{}}})",
                       i ? "," : "", link.track_id, link.unique_lesion_id);
    }
    std::format_to(out, R"(],"ghost_anchors":[)");
    for (std::uint32_t i = 0; i < memory.ghost_count && i < RT_MAX_GHOSTS; ++i) {
        const auto& g = memory.ghosts[i];
        std::format_to(out, R"({}{{"state":"GHOST_MEMORY","unique_lesion_id":{},"track_id":{},"box":[{},{},{},{}],)"
                       R"("velocity":[{},{}],"seconds_away":{},"diameter_mm":{},"vascular_density_index":{}}})",
                       i ? "," : "", g.unique_lesion_id, g.track_id, g.x1, g.y1, g.x2, g.y2, g.vx, g.vy,
                       g.seconds_away, g.diameter_mm, g.vascular_density_index);
    }
    std::format_to(out, "]");
}

inline std::string health_json(const RtTelemetryP32& p, std::string_view state, std::uint64_t processed = 0) {
    auto json = health_json(p.p31, state, processed);
    json.replace(json.find("\"schema_version\":31"), 19, "\"schema_version\":32");
    json.pop_back();
    append_p32_json(std::back_inserter(json), {p.unique_lesion_count, p.reid_recall_count, p.unique_lesion_id,
                    {p.bbps_score, p.mucosa_visible_ratio, p.obscured_ratio}}, p.memory);
    json += '}';
    return json;
}

template<class Output>
inline void append_p33_json(Output out, const IgtlStats& s) {
    std::format_to(out, R"(,"igtl_port":{},"igtl_connected_clients":{},"igtl_packets_sent":{},)"
                   R"("igtl_bytes_sent":{},"igtl_frames_serialized":{},"igtl_serialization_ns":{})",
                   s.port, s.clients, s.packets, s.bytes, s.frames, s.serialization_ns);
}

template<class Output>
inline void append_p34_json(Output out, const LumenOptics& s) {
    std::format_to(out, R"(,"lumen_center_x":{},"lumen_center_y":{},"lumen_confidence":{},)"
                   R"("optics_comp_ms":{},"optics_enabled":{},"optics_strength":{})",
                   s.lumen_center_x, s.lumen_center_y, s.lumen_confidence,
                   s.optics_comp_ms, s.enabled, s.strength);
}

template<class Output>
inline void append_p35_json(Output out, const WorkflowStats& s) {
    std::format_to(out, R"(,"workflow_phase":{},"effective_withdrawal_sec":{},"autodoc_captured_count":{},)"
                   R"("workflow_phase_ns":{})", static_cast<int>(s.phase), s.effective_withdrawal_sec,
                   s.autodoc_captured_count, s.workflow_phase_ns);
}

template<class Output>
inline void append_p36_json(Output out, const InstrumentStats& t) {
    std::format_to(out, R"(,"tool_present":{},"tool_interaction_active":{},"instrument_guard_ns":{})",
                   static_cast<int>(t.tool_present), static_cast<int>(t.tool_interaction_active), t.instrument_guard_ns);
    if (t.tool_present)
        std::format_to(out, R"(,"tool_tip_x":{},"tool_tip_y":{})", t.tool_tip_x, t.tool_tip_y);
    else
        std::format_to(out, R"(,"tool_tip_x":null,"tool_tip_y":null)");
    if (t.tool_lesion_distance_mm >= 0)
        std::format_to(out, R"(,"tool_lesion_distance_mm":{},"tool_boundary_x":{},"tool_boundary_y":{})",
                       t.tool_lesion_distance_mm, t.tool_boundary_x, t.tool_boundary_y);
    else
        std::format_to(out, R"(,"tool_lesion_distance_mm":null,"tool_boundary_x":null,"tool_boundary_y":null)");
}

template<class Output>
inline void append_p37_json(Output out, const LumenStats& s) {
    std::format_to(out, R"(,"lumen_coverage_pct":{},"lumen_keyframes_count":{},"lumen_mosaic_ns":{},"lumen_mt_enabled":{})",
                   s.lumen_coverage_pct, s.lumen_keyframes_count, s.lumen_mosaic_ns, s.lumen_mt_enabled);
    const auto& p = s.phenotype;
    if (p.paris_class_code && p.nice_class_code)
        std::format_to(out, R"(,"paris_class_code":{},"nice_class_code":{})", p.paris_class_code, p.nice_class_code);
    else
        std::format_to(out, R"(,"paris_class_code":null,"nice_class_code":null)");
    std::format_to(out, R"(,"lumen_grid":[)");
    for (std::size_t i = 0; i < s.lumen_grid.size(); ++i)
        std::format_to(out, "{}{}", i ? "," : "", s.lumen_grid[i]);
    std::format_to(out, "]");
}

template<class Output>
inline void append_p38_json(Output out, const SpecularStats& s) {
    std::format_to(out, R"(,"specular_restore_active":{},"specular_restored_pixels":{},"specular_restore_ms":{})",
                   s.active, s.pixels, s.ms);
}

template<class Output>
inline void append_p39_json(Output out, const BoundaryStats& s) {
    std::format_to(out, R"(,"boundary_uncertainty_score":{},"contour_uncertainty_mm":{},"size_risk_tier":{},"boundary_estimator_ns":{})",
                   s.boundary_uncertainty_score, s.contour_uncertainty_mm, s.size_risk_tier, s.boundary_estimator_ns);
}

template<class Output>
inline void append_p40_json(Output out, const OdometryStats& o, std::uint32_t exports) {
    std::format_to(out, R"(,"odom_lcc_gain":{},"odom_radial_offset_mm":{},"odom_damped_steps":{},)"
                   R"("clinical_bundle_exports":{},"odom_x_mm":{},"odom_y_mm":{},"odom_compute_ns":{})",
                   o.odom_lcc_gain, o.odom_radial_offset_mm, o.odom_damped_steps, exports,
                   o.x_mm, o.y_mm, o.odom_compute_ns);
}

template<class Output>
inline void append_p41_json(Output out, const MultiLesionStats& s) {
    std::format_to(out, R"(,"safety_first_active":{},"active_lesion_count":{},"small_lesion_rescued_count":{},)"
                   R"("multi_tracker_mean_iou":{},"multi_tracker_matches":{},"multi_tracker_ns":{},"active_lesions":[)",
                   s.safety_first_active, s.active_lesion_count, s.small_lesion_rescued_count,
                   s.mean_iou, s.matches, s.compute_ns);
    for (int i = 0; i < s.active_lesion_count; ++i) {
        const auto& t = s.lesions[i];
        const auto& b = t.box;
        std::format_to(out, R"({}{{"id":{},"box":[{},{},{},{}],"conf":{},"primary":{},"rescued":{}}})",
                       i ? "," : "", t.id, b.x1, b.y1, b.x2, b.y2, b.score, t.primary, t.rescued);
    }
    *out++ = ']';
}

inline std::string navigation_health(const RtTelemetryP32& p, std::string_view state,
                                     const IgtlStats& stats = {}, std::uint64_t processed = 0,
                                     const LumenOptics& optics = {}, const WorkflowStats& workflow = {},
                                     const InstrumentStats& instrument = {}, const LumenStats& lumen = {},
                                     const SpecularStats& specular = {}, bool specular_enabled = true,
                                     const BoundaryStats& boundary = {}, const OdometryStats& odometry = {},
                                     std::uint32_t exports = 0, const MultiLesionStats& multi = {},
                                     bool safety_first = true) {
    auto json = health_json(p, state, processed);
    json.replace(json.find("\"schema_version\":32"), 19, "\"schema_version\":41");
    json.pop_back();
    append_p33_json(std::back_inserter(json), stats);
    append_p34_json(std::back_inserter(json), optics);
    append_p35_json(std::back_inserter(json), workflow);
    append_p36_json(std::back_inserter(json), instrument);
    append_p37_json(std::back_inserter(json), lumen);
    append_p38_json(std::back_inserter(json), specular);
    append_p39_json(std::back_inserter(json), boundary);
    append_p40_json(std::back_inserter(json), odometry, exports);
    append_p41_json(std::back_inserter(json), multi);
    std::format_to(std::back_inserter(json), R"(,"safety_first":{})", safety_first);
    std::format_to(std::back_inserter(json), R"(,"specular_restore":{})", specular_enabled);
    json += '}';
    return json;
}

} // namespace rt
