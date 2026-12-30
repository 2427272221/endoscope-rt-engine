#pragma once

#include "rt_c_api.h"
#include <format>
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

inline std::string health_json(const RtTelemetryP12& p, std::string_view state) {
    const auto& t = p.p11.p10.p9.p8.p7.p6.p5.p4.p2.qc.base;
    const auto& m = p.p11.p10.p9.p8;
    return std::format(
        R"({{"schema_version":12,"state":"{}","healthy":{},"working_set_mb":{},)"
        R"("queues":{{"worker":{{"current":{},"high_water":{}}},)"
        R"("audio_capture":{{"current":{},"high_water":{}}},)"
        R"("audio_cue":{{"current":{},"high_water":{}}},)"
        R"("audio_marker":{{"current":{},"high_water":{}}}}},)"
        R"("stages_ms":{{"demux":{},"decode":{},"sws":{},"quality":{},"preprocess":{},)"
        R"("infer":{},"postprocess":{},"tracker":{},"osd":{},"stream_encode":{},"total":{}}},)"
        R"("rtp":{{"packets_sent":{},"bytes_sent":{},"packets_dropped":{},"send_errors":{}}},)"
        R"("vad":{{"bandpass_rms_dbfs":{},"zero_crossing_rate":{},"noise_suppressed":{}}},"pip_enabled":{}}})",
        state, state != "error", p.working_set_mb,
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
} // namespace rt
