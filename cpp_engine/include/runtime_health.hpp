#pragma once

#include "rt_c_api.h"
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
inline double process_working_set_mb() noexcept {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return counters.WorkingSetSize / (1024.0 * 1024.0);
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

} // namespace rt
