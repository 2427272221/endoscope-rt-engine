#pragma once

#include "rt_c_api.h"
#include "runtime_health.hpp"
#include "scale_calibrator.hpp"
#include "optical_flow_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <format>
#include <iterator>
#include <stdexcept>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rt {

inline MultiLesionStats associate_lesions(SafetyFirstMultiTracker& tracker,
        std::span<const Detection> boxes, const TrackerFrame& frame, bool enabled, bool blurred) {
    const auto& fov = frame.fov_rect;
    Detection primary{};
    for (const auto& t : frame.tracks) {
        if (t.id == frame.primary_track_id) {
            primary = {t.box.x1, t.box.y1, t.box.x2, t.box.y2};
            break;
        }
    }
    return tracker.update(boxes, {fov.x, fov.y, fov.x + fov.width, fov.y + fov.height},
                          frame.frame_index, enabled, blurred, primary);
}

inline std::vector<RtTrackInfo> snapshot_tracks(const TrackerFrame& frame) {
    std::vector<RtTrackInfo> result;
    const auto count = std::min<std::size_t>(frame.tracks.size(), RT_MAX_TRACKS);
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto& source = frame.tracks[index];
        RtTrackInfo info{};
        info.id = source.id;
        info.state = static_cast<int32_t>(source.state);
        info.x1 = source.box.x1;
        info.y1 = source.box.y1;
        info.x2 = source.box.x2;
        info.y2 = source.box.y2;
        info.predicted_x1 = source.predicted_box.x1;
        info.predicted_y1 = source.predicted_box.y1;
        info.predicted_x2 = source.predicted_box.x2;
        info.predicted_y2 = source.predicted_box.y2;
        info.confidence = source.confidence;
        info.observed = source.observed;
        info.low_conf = source.low_conf;
        info.hits = source.hits;
        info.missed = source.missed;
        info.age = source.age;
        info.duration_sec = source.duration_sec;
        info.norm_area_pct = source.norm_area_pct;
        info.eq_diameter_pct = source.eq_diameter_pct;
        info.aspect_ratio = source.aspect_ratio;
        info.velocity_px_s = source.velocity_px_s;
        info.trail_count = std::clamp(source.trail_count, 0, RT_MAX_TRAIL_POINTS);
        std::copy_n(source.trail_x.begin(), info.trail_count, info.trail_x);
        std::copy_n(source.trail_y.begin(), info.trail_count, info.trail_y);
        result.push_back(info);
    }
    return result;
}

inline std::vector<RtFlowVec> snapshot_flows(const TrackerFrame& frame) {
    std::vector<RtFlowVec> result;
    const auto count = std::min<std::size_t>(frame.flow_vectors.size(), RT_MAX_FLOW_VECTORS);
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto& v = frame.flow_vectors[index];
        result.push_back({v.x, v.y, v.dx, v.dy});
    }
    return result;
}

struct FramePacket {
    std::vector<uint8_t> data;
    int32_t header_bytes = 0;
    std::size_t bitrate_offset = 0;

    FramePacket() { data.reserve(128 * 1024); }

    RtPacketView view() const {
        const auto size = static_cast<int32_t>(data.size());
        return {data.data(), size, header_bytes, size - 8 - header_bytes};
    }

    // Legacy RTFR baseline remains available without an H264 encoder.
    void pack(const RtTelemetryP8& p8,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, const std::vector<uint8_t>& jpeg, double jpeg_ms,
              std::uint64_t capture_ns = 0) {
        RtTelemetryP9 p9{};
        p9.p8 = p8;
        std::copy_n("mjpeg", 5, p9.stream_codec_label);
        p9.stream_keyframe = 1;
        pack(p9, tracks, flows, ep, binding, dropped, jpeg, jpeg_ms, capture_ns);
    }

    void set_stream_bitrate(double kbps) {
        std::format_to(data.begin() + bitrate_offset, "{:.6e}", kbps);
    }

    std::string_view metadata_json() const {
        return {reinterpret_cast<const char*>(data.data() + 8),
                static_cast<std::size_t>(header_bytes)};
    }

    void pack(const RtTelemetryP20& p20,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}, const AccelerationStats* acceleration = nullptr) {
        pack(p20.p19, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, markers, cues, &p20, acceleration);
    }

    void pack(const RtTelemetryP19& p19,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}, const RtTelemetryP20* p20 = nullptr,
              const AccelerationStats* acceleration = nullptr) {
        const auto& p18 = p19.p18;
        const auto& p17 = p18.p17;
        const auto& p16 = p17.p16;
        const auto& p15 = p16.p15;
        const auto& p14 = p15.p14;
        const auto& p13 = p14.p13;
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12,
             &p13, &p14, &p15, &p16, &p17, &p18, &p19, p20, acceleration);
    }

    void pack(const RtTelemetryP18& p18,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        const auto& p17 = p18.p17;
        const auto& p16 = p17.p16;
        const auto& p15 = p16.p15;
        const auto& p14 = p15.p14;
        const auto& p13 = p14.p13;
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12,
             &p13, &p14, &p15, &p16, &p17, &p18);
    }

    void pack(const RtTelemetryP17& p17,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        const auto& p16 = p17.p16;
        const auto& p15 = p16.p15;
        const auto& p14 = p15.p14;
        const auto& p13 = p14.p13;
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12,
             &p13, &p14, &p15, &p16, &p17);
    }

    void pack(const RtTelemetryP16& p16,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        const auto& p15 = p16.p15;
        const auto& p14 = p15.p14;
        const auto& p13 = p14.p13;
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12, &p13, &p14, &p15, &p16);
    }

    void pack(const RtTelemetryP15& p15,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        const auto& p14 = p15.p14;
        const auto& p13 = p14.p13;
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12, &p13, &p14, &p15);
    }

    void pack(const RtTelemetryP14& p14,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        const auto& p13 = p14.p13;
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12, &p13, &p14);
    }

    void pack(const RtTelemetryP13& p13,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        const auto& p12 = p13.p12;
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12, &p13);
    }

    void pack(const RtTelemetryP12& p12,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        pack(p12.p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p12.p11.p10, markers, cues, &p12.p11, &p12);
    }

    void pack(const RtTelemetryP11& p11,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}) {
        pack(p11.p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p11.p10, markers, cues, &p11);
    }

    void pack(const RtTelemetryP10& p10,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> payload, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, std::span<const std::int64_t> markers = {}) {
        pack(p10.p9, tracks, flows, ep, binding, dropped, payload, encode_ms,
             capture_ns, codec, h264, &p10, markers);
    }

    void pack(const RtTelemetryP9& p9,
              const std::vector<RtTrackInfo>& tracks,
              const std::vector<RtFlowVec>& flows, const char* ep, bool binding,
              int dropped, std::span<const uint8_t> jpeg, double encode_ms,
              std::uint64_t capture_ns = 0, std::string_view codec = {},
              bool h264 = false, const RtTelemetryP10* audio = nullptr,
              std::span<const std::int64_t> markers = {},
              std::span<const std::int16_t> cues = {}, const RtTelemetryP11* p11 = nullptr,
              const RtTelemetryP12* p12 = nullptr, const RtTelemetryP13* p13 = nullptr,
              const RtTelemetryP14* p14 = nullptr, const RtTelemetryP15* p15 = nullptr,
              const RtTelemetryP16* p16 = nullptr, const RtTelemetryP17* p17 = nullptr,
              const RtTelemetryP18* p18 = nullptr, const RtTelemetryP19* p19 = nullptr,
              const RtTelemetryP20* p20 = nullptr, const AccelerationStats* acceleration = nullptr) {
        const auto& p8 = p9.p8;
        const double jpeg_ms = h264 ? 0.0 : encode_ms;
        const auto& p7 = p8.p7;
        const auto& snapshot = p7.p6;
        const auto& qc = snapshot.p5.p4.p2.qc;
        const auto& mask = snapshot.p5.p4.p2.refinement;
        const auto& physical = snapshot.p5.physical;
        const auto& radar = snapshot.p5.p4.radar;
        const auto& t = qc.base;
        const auto& coverage = radar.quadrant_coverage;
        // RTFR must remain JPEG-only for legacy consumers validating its EOI.
        if (!h264) cues = {};
        const auto start = std::chrono::steady_clock::now();
        data.resize(8);
        auto out = std::back_inserter(data);
        const auto audio_bytes = cues.size_bytes();
        std::format_to(out,
            R"({{"pts_us":{},"keyframe":{},"is_keyframe":{},"codec":"{}","avc_codec_string":"{}","stream_encode_ms":{},)",
            p8.pts_us, p9.stream_keyframe != 0, p9.stream_keyframe != 0, codec, codec, encode_ms);
        std::format_to(out,
            R"("video_bytes":{},"audio_bytes":{},"audio_sample_rate":{},"audio_channels":1,"audio_format":"pcm_s16le","audio_pts_us":{},)",
            jpeg.size(), audio_bytes, audio_bytes ? 48000 : 0, p8.pts_us);
        if (p19) {
            append_p19_json(out, *p19);
            if (p20) append_p20_json(out, *p20);
            if (acceleration) {
                append_p21_json(out, *acceleration);
                append_p22_json(out, acceleration->scheduling);
                append_p23_json(out, acceleration->robustness);
                std::format_to(out, R"(,"schema_version":41,"clip_triggered":{})", acceleration->clip_triggered);
                append_p24_json(out, acceleration->frontend);
                append_p25_json(out, acceleration->visuals);
                append_p26_json(out, acceleration->visuals);
                append_p27_json(out, acceleration->frame_prediction, t.last_infer_ms, t.last_tracker_ms);
                append_p28_json(out, acceleration->sweep);
                append_p29_json(out, acceleration->safety);
                append_p30_json(out, acceleration->clinical);
                append_p31_json(out, acceleration->clinical.vessels);
                append_p32_json(out, acceleration->clinical.events, acceleration->memory);
                append_p33_json(out, acceleration->igtl);
                append_p34_json(out, acceleration->optics);
                append_p35_json(out, acceleration->workflow);
                append_p36_json(out, acceleration->clinical.instrument);
                append_p37_json(out, acceleration->clinical.lumen);
                append_p38_json(out, acceleration->clinical.specular);
                append_p39_json(out, acceleration->clinical.boundary);
                append_p40_json(out, acceleration->clinical.odometry, acceleration->clinical.clinical_bundle_exports);
                append_p41_json(out, acceleration->clinical.multi);
            }
            data.push_back(',');
        }
        if (p18) {
            std::format_to(out,
                R"("srtp_active":{},"srtp_protected_packets":{},"srtp_auth_failures":{},"hls_variant_count":{},)",
                p18->srtp_active != 0, p18->srtp_protected_packets,
                p18->srtp_auth_failures, p18->hls_variant_count);
        }
        if (p17) {
            std::format_to(out,
                R"("hls_active_segments":{},"hls_sequence":{},"vascular_enhance_active":{},"cold_start_first_frame_ms":{},)",
                p17->hls_active_segments, p17->hls_sequence, p17->vascular_enhance_active != 0,
                p17->cold_start_first_frame_ms);
        }
        std::format_to(out,
            R"("frame_index":{},"capture_ns":{},"active_ep":"{}","io_binding":{},"payload_bytes":{},)"
            R"("ep_device_label":"{}","ep_fallback":{},"io_binding_fallback":{},)"
            R"("telemetry":{{"frame_gap":{},"dropped_frames":{},"e2e_latency_ms":{:.3f},)"
            R"("decode_ms":{},"quality_ms":{},"preprocess_ms":{},)"
            R"("infer_ms":{},"postprocess_ms":{},"tracker_ms":{},"jpeg_ms":{:.3f},"jpeg_encode_ms":{:.6f},)"
            R"("blur_score":{},"glare_ratio":{},"is_degraded":{},"cam_dx":{},"cam_dy":{},)"
            R"("optical_modality":{},"nice_type":{},"nice_confidence":{},)"
            R"("tentative_tracks":{},"active_tracks":{},"confirmed_tracks":{},"coasting_tracks":{},)"
            R"("id_switches":{},"filtered_noise":{},"primary_track_measured":{},"primary_low_conf":{},)",
            t.frame_index, capture_ns, ep, binding, jpeg.size() + audio_bytes, snapshot.ep_device_label,
            snapshot.ep_fallback != 0, snapshot.io_binding_fallback != 0,
            t.frame_gap, dropped, t.last_total_ms,
            t.last_decode_ms, t.last_quality_ms, t.last_preprocess_ms, t.last_infer_ms,
            t.last_postprocess_ms, t.last_tracker_ms, jpeg_ms, qc.jpeg_encode_ms,
            t.blur_score, acceleration ? acceleration->robustness.glare_ratio : t.glare_ratio,
            t.is_degraded != 0, t.cam_dx, t.cam_dy, qc.optical_modality,
            qc.nice_type, qc.nice_confidence, t.tentative_tracks, t.active_tracks,
            t.confirmed_tracks, t.coasting_tracks, t.id_switches, t.filtered_noise,
            t.primary_track_measured != 0, t.primary_low_conf != 0);
        std::format_to(out,
            R"("cam_scale":{},"camera_sweep_px_s":{},"withdrawal_status":{},"reid_recoveries":{},)"
            R"("caution_frames":{},"rapid_frames":{},"rapid_events":{},)"
            R"("quadrant_coverage":[{},{},{},{}],"blind_spot_mask":{},)",
            qc.cam_scale, qc.camera_sweep_px_s, qc.withdrawal_status, qc.reid_recoveries,
            qc.caution_frames, qc.rapid_frames, qc.rapid_events,
            coverage[0], coverage[1], coverage[2], coverage[3], radar.blind_spot_mask);
        std::format_to(out,
            R"("relative_depth":{},"calibrated_sweep_speed":{},"axial_motion_score":{},"depth_backend":"{}",)",
            snapshot.relative_depth, snapshot.calibrated_sweep_speed, snapshot.axial_motion_score,
            snapshot.depth_model_active ? "ONNX" : "PROXY");
        std::format_to(out,
            R"("phi_masked_regions":{},"hard_cases_mined":{},"hard_cases_dropped":{},"hard_case_errors":{},)"
            R"("gallery_recoveries":{},"phi_mode":{},"phi_mask_ms":{},"frame_width":{},"frame_height":{},)",
            p7.phi_masked_regions, p7.hard_cases_mined, p7.hard_cases_dropped, p7.hard_case_errors,
            p7.gallery_recoveries, p7.phi_mode, p7.phi_mask_ms, t.frame_width, t.frame_height);
        std::format_to(out,
            R"("demuxer_backend":"{}","hw_decode_active":{},"pts_us":{},)"
            R"("video_encoder_backend":"{}","demux_ms":{},"media_decode_ms":{},"sws_ms":{},)"
            R"("video_record_dropped":{},"video_record_encoded":{},"video_encode_ms":{},)",
            p8.demuxer_backend, p8.hw_decode_active != 0, p8.pts_us,
            p8.video_encoder_backend, p8.demux_ms, p8.media_decode_ms, p8.sws_ms,
            p8.video_record_dropped, p8.video_record_encoded, p8.video_encode_ms);
        std::format_to(out, R"("stream_codec_label":"{}","stream_bitrate_kbps":)",
                       p9.stream_codec_label);
        bitrate_offset = data.size();
        std::format_to(out, "{:.6e}", p9.stream_bitrate_kbps);
        std::format_to(out,
            R"(,"sei_packets_injected":{},"rtp_packets_sent":{},"stream_keyframe":{},)",
            p9.sei_packets_injected, p9.rtp_packets_sent, p9.stream_keyframe != 0);
        if (p11) {
            std::format_to(out,
                R"("clock_domain":"{}","osd_enabled":{},"osd_compose_ms":{},)",
                p11->clock_domain ? "LIVE_MASTER" : "FILE_PTS",
                p11->osd_enabled != 0, p11->osd_compose_ms);
        }
        if (p12) {
            std::format_to(out,
                R"("working_set_mb":{},"rtp_bytes_sent":{},"rtp_packets_dropped":{},"rtp_send_errors":{},)"
                R"("vad_noise_suppressed":{},"bandpass_rms_dbfs":{},"zero_crossing_rate":{},"pip_enabled":{},)"
                R"("worker_busy":{},"worker_queue_depth":{},"worker_queue_high_water":{},)"
                R"("audio_capture_depth":{},"audio_capture_high_water":{},"audio_cue_depth":{},"audio_cue_high_water":{},)"
                R"("audio_marker_depth":{},"audio_marker_high_water":{},)",
                p12->working_set_mb, p12->rtp_bytes_sent, p12->rtp_packets_dropped, p12->rtp_send_errors,
                p12->vad_noise_suppressed, p12->bandpass_rms_dbfs, p12->zero_crossing_rate, p12->pip_enabled != 0,
                p12->worker_busy != 0, p12->worker_queue_depth, p12->worker_queue_high_water,
                p12->audio_capture_depth, p12->audio_capture_high_water, p12->audio_cue_depth, p12->audio_cue_high_water,
                p12->audio_marker_depth, p12->audio_marker_high_water);
        }
        if (p13) {
            std::format_to(out,
                R"("osd_simd_active":{},"abr_target_bitrate_kbps":{},)"
                R"("rtcp_fraction_lost":{},"rtcp_jitter_ms":{},"rtcp_rr_received":{},)"
                R"("encode_queue_depth":{},"encode_dropped_frames":{},"async_encode_ms":{},)",
                p13->osd_simd_active != 0, p13->abr_target_bitrate_kbps,
                p13->rtcp_fraction_lost, p13->rtcp_jitter_ms, p13->rtcp_rr_received,
                p13->encode_queue_depth, p13->encode_dropped_frames, p13->async_encode_ms);
        }
        if (p14) {
            std::format_to(out,
                R"("rtsp_active_sessions":{},"rtsp_port":{},"yuv_simd_active":{},)"
                R"("aux_stream_active":{},"log_dropped_entries":{},"log_queue_depth":{},"log_queue_high_water":{},)",
                p14->rtsp_active_sessions, p14->rtsp_port, p14->yuv_simd_active != 0,
                p14->aux_stream_active != 0, p14->log_dropped_entries,
                p14->log_queue_depth, p14->log_queue_high_water);
        }
        if (p15) {
            std::format_to(out,
                R"("rtsp_tcp_sessions":{},"rtsp_udp_sessions":{},"rtsp_audio_packets_sent":{},)"
                R"("clips_saved_count":{},"active_conf_threshold":{},"latest_clip_path":")",
                p15->rtsp_tcp_sessions, p15->rtsp_udp_sessions, p15->rtsp_audio_packets_sent,
                p15->clips_saved_count, p15->active_conf_threshold);
            for (const unsigned char c : p15->latest_clip_path) {
                if (!c) break;
                if (c == '"' || c == '\\') { data.push_back('\\'); data.push_back(c); }
                else if (c < 32) std::format_to(out, "\\u{:04x}", unsigned(c));
                else data.push_back(c);
            }
            std::format_to(out, R"(",)" );
        }
        if (audio) {
            std::format_to(out,
                R"("audio_backend_label":"{}","av_sync_offset_ms":{},"av_sync_state":{},)"
                R"("audio_rms_dbfs":{},"acoustic_alerts_played":{},"voice_markers_count":{},)"
                R"("audio_sample_rate":{},"audio_muted":{},"voice_activity_active":{},)"
                R"("audio_pts_us":{},"av_sync_corrections":{},"cue_response_latency_ms":{},)",
                audio->audio_backend_label, audio->av_sync_offset_ms, audio->av_sync_state,
                audio->audio_rms_dbfs, audio->acoustic_alerts_played, audio->voice_markers_count,
                audio->audio_sample_rate, audio->audio_muted != 0, audio->voice_activity_active != 0,
                audio->audio_pts_us, audio->av_sync_corrections, audio->cue_response_latency_ms);
        }
        if (p16) {
            std::format_to(out,
                R"("avc_codec_string":"{}","rtsp_sessions_reaped":{},"rtcp_nack_received":{},)"
                R"("rtp_retransmitted_packets":{},"shm_frames_published":{},)",
                p16->avc_codec_string, p16->rtsp_sessions_reaped, p16->rtcp_nack_received,
                p16->rtp_retransmitted_packets, p16->shm_frames_published);
        }
        if (p18) {
            std::format_to(out,
                R"("srtp_active":{},"srtp_protected_packets":{},"srtp_auth_failures":{},"hls_variant_count":{},)",
                p18->srtp_active != 0, p18->srtp_protected_packets,
                p18->srtp_auth_failures, p18->hls_variant_count);
        }
        if (p17) {
            std::format_to(out,
                R"("hls_active_segments":{},"hls_sequence":{},"vascular_enhance_active":{},"cold_start_first_frame_ms":{},)",
                p17->hls_active_segments, p17->hls_sequence, p17->vascular_enhance_active != 0,
                p17->cold_start_first_frame_ms);
        }
        std::format_to(out, R"("governor_level":{},"stage2_runs":{},)",
                       mask.governor_level, mask.stage2_runs);
        std::format_to(out,
            R"("seg_backend":"{}","forceps_span_mm":{},"scale_calibrated":{},"scale_mm_per_px":{},)",
            seg_backend_name(physical.seg_backend), physical.forceps_span_mm,
            physical.scale_calibrated != 0, physical.scale_mm_per_px);
        if (physical.physical_area_mm2 > 0) {
            std::format_to(out, R"("physical_diameter_mm":{},"physical_area_mm2":{},)",
                           physical.physical_diameter_mm, physical.physical_area_mm2);
        } else {
            std::format_to(out, R"("physical_diameter_mm":null,"physical_area_mm2":null,)");
        }
        if (mask.contour_count) {
            std::format_to(out,
                R"("mask_track_id":{},"mask_frame_index":{},"mask_area_pct":{},)"
                R"("mask_eq_diameter_pct":{},"circularity":{},"bbox_overestimation_pct":{},)"
                R"("mask_bbox_area_pct":{},"mask_raw_area_pct":{},"contour":[)",
                mask.mask_track_id, mask.mask_frame_index, mask.mask_area_pct,
                mask.mask_eq_diameter_pct, mask.circularity, mask.bbox_overestimation_pct,
                mask.mask_bbox_area_pct, mask.mask_raw_area_pct);
            for (int i = 0; i < mask.contour_count; ++i) {
                if (i) data.push_back(',');
                std::format_to(out, "[{:.6f},{:.6f}]", mask.contour_x[i], mask.contour_y[i]);
            }
            std::format_to(out, "],");
        } else {
            std::format_to(out,
                R"("mask_track_id":null,"mask_frame_index":null,"mask_area_pct":null,)"
                R"("mask_eq_diameter_pct":null,"circularity":null,"bbox_overestimation_pct":null,)"
                R"("mask_bbox_area_pct":null,"mask_raw_area_pct":null,"contour":[],)");
        }
        if (t.primary_track_id > 0) {
            const auto primary = std::find_if(tracks.begin(), tracks.end(),
                [&](const auto& track) { return track.id == t.primary_track_id; });
            std::format_to(out,
                R"("primary_track_id":{},"dwell_sec":{:.3f},"norm_area_pct":{},)"
                R"("eq_diameter_pct":{},"aspect_ratio":{},"velocity_px_s":{})",
                t.primary_track_id, primary != tracks.end() ? primary->duration_sec : 0.0,
                t.norm_area_pct, t.eq_diameter_pct, t.aspect_ratio, t.velocity_px_s);
        } else {
            std::format_to(out,
                R"("primary_track_id":null,"dwell_sec":null,"norm_area_pct":null,)"
                R"("eq_diameter_pct":null,"aspect_ratio":null,"velocity_px_s":null)");
        }
        std::format_to(out,
            R"(}},"fov":{{"x":{},"y":{},"width":{},"height":{}}},"tracks":[)",
            t.fov_x, t.fov_y, t.fov_width, t.fov_height);
        for (const auto& track : tracks) {
            if (&track != &tracks.front()) data.push_back(',');
            std::format_to(out,
                R"({{"id":{},"state":{},"box":[{},{},{},{}],"predicted_bbox":[{},{},{},{}],)"
                R"("conf":{},"observed":{},"low_conf":{},"missed":{},"duration_sec":{:.3f},)"
                R"("norm_area_pct":{},"eq_diameter_pct":{},"aspect_ratio":{},"velocity_px_s":{},)"
                R"("trajectory":[)",
                track.id, track.state, track.x1, track.y1, track.x2, track.y2,
                track.predicted_x1, track.predicted_y1, track.predicted_x2, track.predicted_y2,
                track.confidence, track.observed != 0, track.low_conf != 0, track.missed,
                track.duration_sec, track.norm_area_pct, track.eq_diameter_pct,
                track.aspect_ratio, track.velocity_px_s);
            for (int i = 0; i < track.trail_count; ++i) {
                if (i) data.push_back(',');
                std::format_to(out, "[{:.2f},{:.2f}]", track.trail_x[i], track.trail_y[i]);
            }
            std::format_to(out, "]}}");
        }
        std::format_to(out, R"(],"flow_vectors":[)");
        for (const auto& flow : flows) {
            if (&flow != &flows.front()) data.push_back(',');
            std::format_to(out, R"({{"x":{:.2f},"y":{:.2f},"dx":{:.3f},"dy":{:.3f}}})",
                           flow.x, flow.y, flow.dx, flow.dy);
        }
        std::format_to(out, R"(],"events":[)");
        for (std::size_t i = 0; i < markers.size(); ++i) {
            if (i) data.push_back(',');
            std::format_to(out, R"({{"type":"voice_activity","pts_us":{}}})", markers[i]);
        }
        std::format_to(out, R"(],"pack_ms":)");
        const auto timing_offset = data.size();
        std::format_to(out, "{:.6e}}}", 0.0);
        if (data.size() + jpeg.size() + audio_bytes > INT32_MAX) {
            throw std::length_error("frame packet exceeds the ABI size limit");
        }
        header_bytes = static_cast<int32_t>(data.size() - 8);
        std::copy_n(h264 ? "RTAV" : "RTFR", 4, data.begin());
        for (int i = 0; i < 4; ++i) {
            data[4 + i] = static_cast<uint8_t>(header_bytes >> (8 * i));
        }
        data.reserve(data.size() + jpeg.size() + audio_bytes);
        data.insert(data.end(), jpeg.begin(), jpeg.end());
        // Encode explicitly rather than depending on host endianness. Only the
        // separate cue bus is accepted here; microphone PCM stays native.
        for (const auto sample : cues) {
            const auto bits = static_cast<std::uint16_t>(sample);
            data.push_back(static_cast<std::uint8_t>(bits));
            data.push_back(static_cast<std::uint8_t>(bits >> 8));
        }
        // Include encoding/SEI work and the final encoded payload copy.
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const double pack_ms = encode_ms + std::chrono::duration<double, std::milli>(elapsed).count();
        std::format_to(data.begin() + timing_offset, "{:.6e}", pack_ms);
    }
};

}  // namespace rt
