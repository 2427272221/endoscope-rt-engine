"""ctypes binding for the C-ABI rt_core engine with borrowed frame views."""

from __future__ import annotations

import base64
import binascii
import ctypes
import ipaddress
import json
import math
import os
import threading
import tempfile
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_uint32,
    c_uint64,
    c_uint8,
    c_void_p,
)
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DLL_PATH = PROJECT_ROOT / "cpp_engine" / "build" / "rt_core.dll"

RT_CORE_API_VERSION = 1
RT_MAX_TRACKS = 64
RT_MAX_FLOW_VECTORS = 80
RT_MAX_TRAIL_POINTS = 30
RT_MAX_CONTOUR_POINTS = 24

RT_RC_OK = 0
RT_RC_NEW_FRAME = 1
RT_RC_ENDED = 2
RT_RC_ERR_ARGUMENT = -1
RT_RC_ERR_STATE = -2
RT_RC_ERR_RUNTIME = -3


class RtFrameView(Structure):
    _fields_ = [
        ("data", POINTER(c_uint8)),
        ("stride_bytes", c_int32),
        ("size_bytes", c_int32),
    ]


class RtPacketView(Structure):
    _fields_ = [
        ("data", POINTER(c_uint8)),
        ("size_bytes", c_int32),
        ("header_bytes", c_int32),
        ("jpeg_bytes", c_int32),
    ]


class RtTrackInfo(Structure):
    _fields_ = [
        ("id", c_int32),
        ("state", c_int32),
        ("x1", c_float),
        ("y1", c_float),
        ("x2", c_float),
        ("y2", c_float),
        ("predicted_x1", c_float),
        ("predicted_y1", c_float),
        ("predicted_x2", c_float),
        ("predicted_y2", c_float),
        ("confidence", c_float),
        ("observed", c_int32),
        ("low_conf", c_int32),
        ("hits", c_int32),
        ("missed", c_int32),
        ("age", c_int32),
        ("duration_sec", c_double),
        ("norm_area_pct", c_float),
        ("eq_diameter_pct", c_float),
        ("aspect_ratio", c_float),
        ("velocity_px_s", c_float),
        ("trail_count", c_int32),
        ("trail_x", c_float * RT_MAX_TRAIL_POINTS),
        ("trail_y", c_float * RT_MAX_TRAIL_POINTS),
    ]


class RtFlowVec(Structure):
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("dx", c_float),
        ("dy", c_float),
    ]


class RtTelemetry(Structure):
    _fields_ = [
        ("api_version", c_int32),
        ("frame_index", c_int32),
        ("frame_gap", c_int32),
        ("frame_width", c_int32),
        ("frame_height", c_int32),
        ("frame_channels", c_int32),
        ("has_frame", c_int32),
        ("is_degraded", c_int32),
        ("tentative_tracks", c_int32),
        ("active_tracks", c_int32),
        ("confirmed_tracks", c_int32),
        ("coasting_tracks", c_int32),
        ("id_switches", c_int32),
        ("filtered_noise", c_int32),
        ("primary_track_id", c_int32),
        ("primary_track_measured", c_int32),
        ("primary_low_conf", c_int32),
        ("track_count", c_int32),
        ("flow_count", c_int32),
        ("capacity", c_int32),
        ("render_annotations", c_int32),
        ("reserved", c_int32),
        ("norm_area_pct", c_double),
        ("eq_diameter_pct", c_double),
        ("aspect_ratio", c_double),
        ("velocity_px_s", c_double),
        ("blur_score", c_float),
        ("glare_ratio", c_float),
        ("fov_x", c_float),
        ("fov_y", c_float),
        ("fov_width", c_float),
        ("fov_height", c_float),
        ("fov_area", c_float),
        ("cam_dx", c_float),
        ("cam_dy", c_float),
        ("reserved_padding", c_int32),
        ("last_preprocess_ms", c_double),
        ("last_quality_ms", c_double),
        ("last_infer_ms", c_double),
        ("last_decode_ms", c_double),
        ("last_postprocess_ms", c_double),
        ("last_tracker_ms", c_double),
        ("last_total_ms", c_double),
    ]


class RtTelemetryEx(RtTelemetry):
    _fields_ = [
        ("cam_scale", c_float),
        ("camera_sweep_px_s", c_float),
        ("withdrawal_status", c_int32),
        ("reid_recoveries", c_int32),
        ("caution_frames", c_int32),
        ("rapid_frames", c_int32),
        ("rapid_events", c_int32),
        ("optical_modality", c_int32),
        ("nice_type", c_int32),
        ("nice_confidence", c_float),
        ("jpeg_encode_ms", c_double),
    ]


class RtTelemetryP2(RtTelemetryEx):
    _fields_ = [
        ("governor_level", c_int32),
        ("stage2_runs", c_int32),
        ("mask_track_id", c_int32),
        ("mask_frame_index", c_int32),
        ("mask_area_pct", c_float),
        ("mask_eq_diameter_pct", c_float),
        ("circularity", c_float),
        ("bbox_overestimation_pct", c_float),
        ("mask_bbox_area_pct", c_float),
        ("mask_raw_area_pct", c_float),
        ("contour_count", c_int32),
        ("contour_x", c_float * RT_MAX_CONTOUR_POINTS),
        ("contour_y", c_float * RT_MAX_CONTOUR_POINTS),
        ("nice_type", c_int32),
        ("nice_confidence", c_float),
    ]

    @property
    def contour(self):
        return list(zip(self.contour_x[:self.contour_count], self.contour_y[:self.contour_count]))


class RtTelemetryP4(RtTelemetryP2):
    _fields_ = [
        ("quadrant_coverage", c_float * 4),
        ("blind_spot_mask", c_int32),
    ]


class RtTelemetryP5(RtTelemetryP4):
    _fields_ = [
        ("seg_backend", c_int32),
        ("scale_calibrated", c_int32),
        ("forceps_span_mm", c_float),
        ("scale_mm_per_px", c_float),
        ("physical_diameter_mm", c_float),
        ("physical_area_mm2", c_float),
    ]

    @property
    def seg_backend_name(self):
        return {0: "HEURISTIC_ROI", 1: "ONNX_SEG", 2: "DISABLED"}.get(self.seg_backend, "UNKNOWN")


class RtTelemetryP6(RtTelemetryP5):
    _fields_ = [
        ("ep_device_label", ctypes.c_char * 32),
        ("relative_depth", c_float),
        ("calibrated_sweep_speed", c_float),
        ("axial_motion_score", c_float),
        ("depth_model_active", c_int32),
        ("ep_fallback", c_int32),
        ("io_binding_fallback", c_int32),
    ]


class RtTelemetryP7(RtTelemetryP6):
    _fields_ = [
        ("phi_masked_regions", c_int32), ("hard_cases_mined", c_int32),
        ("hard_cases_dropped", c_int32), ("hard_case_errors", c_int32),
        ("gallery_recoveries", c_int32), ("phi_mode", c_int32), ("phi_mask_ms", c_double),
    ]


class RtTelemetryP8(RtTelemetryP7):
    _fields_ = [
        ("demuxer_backend", ctypes.c_char * 24),
        ("video_encoder_backend", ctypes.c_char * 32),
        ("hw_decode_active", c_int32), ("media_reserved", c_int32),
        ("pts_us", c_int64), ("demux_ms", c_double),
        ("media_decode_ms", c_double), ("sws_ms", c_double),
        ("video_record_dropped", c_uint64), ("video_record_encoded", c_uint64),
        ("video_encode_ms", c_double),
    ]

    def media_dict(self):
        """JSON-compatible actual backend labels and per-frame media timings."""
        return {
            "demuxer_backend": self.demuxer_backend.decode("ascii"),
            "video_encoder_backend": self.video_encoder_backend.decode("ascii"),
            "hw_decode_active": bool(self.hw_decode_active),
            "pts_us": int(self.pts_us),
            "demux_ms": float(self.demux_ms),
            "media_decode_ms": float(self.media_decode_ms),
            "sws_ms": float(self.sws_ms),
            "video_record_dropped": int(self.video_record_dropped),
            "video_record_encoded": int(self.video_record_encoded),
            "video_encode_ms": float(self.video_encode_ms),
        }


class RtTelemetryP9(RtTelemetryP8):
    _fields_ = [
        ("stream_codec_label", ctypes.c_char * 32),
        ("stream_bitrate_kbps", c_double),
        ("sei_packets_injected", c_uint64),
        ("rtp_packets_sent", c_uint64),
        ("stream_keyframe", c_int32), ("stream_reserved", c_int32),
    ]

    def stream_dict(self):
        """Stream counters; RTP is an optional native transport independent of WebSocket."""
        return {
            "stream_codec_label": self.stream_codec_label.decode("ascii"),
            "stream_bitrate_kbps": float(self.stream_bitrate_kbps),
            "sei_packets_injected": int(self.sei_packets_injected),
            "rtp_packets_sent": int(self.rtp_packets_sent),
            "stream_keyframe": bool(self.stream_keyframe),
        }


class RtTelemetryP10(RtTelemetryP9):
    _fields_ = [
        ("audio_backend_label", ctypes.c_char * 32),
        ("av_sync_offset_ms", c_double), ("av_sync_state", c_int32),
        ("audio_rms_dbfs", c_float), ("acoustic_alerts_played", c_uint64),
        ("voice_markers_count", c_uint64), ("audio_sample_rate", c_int32),
        ("audio_muted", c_int32), ("voice_activity_active", c_int32),
        ("audio_reserved", c_int32), ("audio_pts_us", c_int64),
        ("av_sync_corrections", c_uint64), ("cue_response_latency_ms", c_double),
    ]

    def audio_dict(self):
        """Source-media PTS for replay; live capture uses inspection steady-clock t0."""
        return {
            "audio_backend_label": self.audio_backend_label.decode("ascii"),
            "av_sync_offset_ms": float(self.av_sync_offset_ms),
            "av_sync_state": int(self.av_sync_state),
            "audio_rms_dbfs": float(self.audio_rms_dbfs),
            "acoustic_alerts_played": int(self.acoustic_alerts_played),
            "voice_markers_count": int(self.voice_markers_count),
            "audio_sample_rate": int(self.audio_sample_rate),
            "audio_muted": bool(self.audio_muted),
            "voice_activity_active": bool(self.voice_activity_active),
            "audio_pts_us": int(self.audio_pts_us),
            "av_sync_corrections": int(self.av_sync_corrections),
            "cue_response_latency_ms": float(self.cue_response_latency_ms),
        }


class RtTelemetryP11(RtTelemetryP10):
    _fields_ = [
        ("clock_domain", c_int32), ("osd_enabled", c_int32),
        ("osd_compose_ms", c_double),
    ]

    def av4_dict(self):
        return {
            "clock_domain": {0: "FILE_PTS", 1: "LIVE_MASTER"}.get(self.clock_domain, "UNKNOWN"),
            "osd_enabled": bool(self.osd_enabled),
            "osd_compose_ms": float(self.osd_compose_ms),
        }


class RtTelemetryP12(RtTelemetryP11):
    _fields_ = [
        ("working_set_mb", c_double),
        ("rtp_bytes_sent", c_uint64), ("rtp_packets_dropped", c_uint64),
        ("rtp_send_errors", c_uint64), ("vad_noise_suppressed", c_uint64),
        ("bandpass_rms_dbfs", c_float), ("zero_crossing_rate", c_float),
        ("pip_enabled", c_int32), ("worker_busy", c_int32),
        ("worker_queue_depth", c_uint64), ("worker_queue_high_water", c_uint64),
        ("audio_capture_depth", c_uint64), ("audio_capture_high_water", c_uint64),
        ("audio_cue_depth", c_uint64), ("audio_cue_high_water", c_uint64),
        ("audio_marker_depth", c_uint64), ("audio_marker_high_water", c_uint64),
        ("stream_encode_ms", c_double),
    ]

    def av5_dict(self):
        """Flat P12 frame metrics, including optional RTP and bounded queue counters."""
        values = {name: getattr(self, name) for name, _ in RtTelemetryP12._fields_}
        values["pip_enabled"] = bool(self.pip_enabled)
        values["worker_busy"] = bool(self.worker_busy)
        values["rtp_packets_sent"] = int(self.rtp_packets_sent)
        return values


class RtTelemetryP13(RtTelemetryP12):
    _fields_ = [
        ("osd_simd_active", c_int32), ("abr_target_bitrate_kbps", c_int32),
        ("rtcp_fraction_lost", c_double), ("rtcp_jitter_ms", c_double),
        ("rtcp_rr_received", c_uint64), ("encode_queue_depth", c_uint64),
        ("encode_dropped_frames", c_uint64), ("async_encode_ms", c_double),
    ]

    def av6_dict(self):
        values = {name: getattr(self, name) for name, _ in RtTelemetryP13._fields_}
        values["osd_simd_active"] = bool(self.osd_simd_active)
        return values


class RtTelemetryP14(RtTelemetryP13):
    _fields_ = [
        ("rtsp_active_sessions", c_int32), ("rtsp_port", c_int32),
        ("yuv_simd_active", c_int32), ("aux_stream_active", c_int32),
        ("log_dropped_entries", c_uint64), ("log_queue_depth", c_uint64),
        ("log_queue_high_water", c_uint64),
    ]

    def av7_dict(self):
        values = {name: getattr(self, name) for name, _ in RtTelemetryP14._fields_}
        values["yuv_simd_active"] = bool(self.yuv_simd_active)
        values["aux_stream_active"] = bool(self.aux_stream_active)
        return values


class RtTelemetryP15(RtTelemetryP14):
    _fields_ = [
        ("rtsp_tcp_sessions", c_int32), ("rtsp_udp_sessions", c_int32),
        ("rtsp_audio_packets_sent", c_uint64), ("clips_saved_count", c_uint64),
        ("active_conf_threshold", c_float), ("latest_clip_path", ctypes.c_char * 512),
    ]

    def av8_dict(self):
        values = {name: getattr(self, name) for name, _ in RtTelemetryP15._fields_}
        values["latest_clip_path"] = self.latest_clip_path.decode("utf-8", errors="replace")
        return values


class RtTelemetryP16(RtTelemetryP15):
    _fields_ = [
        ("avc_codec_string", ctypes.c_char * 16),
        ("rtsp_sessions_reaped", c_uint64), ("rtcp_nack_received", c_uint64),
        ("rtp_retransmitted_packets", c_uint64), ("shm_frames_published", c_uint64),
    ]

    def av9_dict(self):
        values = {name: getattr(self, name) for name, _ in RtTelemetryP16._fields_}
        values["avc_codec_string"] = self.avc_codec_string.decode("ascii", errors="replace")
        return values


def _validate_av9_config(rtsp_timeout_sec, shm_sink):
    if isinstance(rtsp_timeout_sec, bool) or not isinstance(rtsp_timeout_sec, int) or not 1 <= rtsp_timeout_sec <= 86400:
        raise ValueError("rtsp_timeout_sec must be an integer in 1..86400")
    if not isinstance(shm_sink, str) or "\x00" in shm_sink:
        raise ValueError("shm_sink must be a mapping name without NUL characters")


class RtTelemetryP17(RtTelemetryP16):
    _fields_ = [
        ("hls_active_segments", c_uint64), ("hls_sequence", c_uint64),
        ("vascular_enhance_active", c_int32), ("p17_reserved", c_int32),
        ("cold_start_first_frame_ms", c_double),
    ]

    def av10_dict(self):
        return {
            "hls_active_segments": int(self.hls_active_segments),
            "hls_sequence": int(self.hls_sequence),
            "vascular_enhance_active": bool(self.vascular_enhance_active),
            "cold_start_first_frame_ms": float(self.cold_start_first_frame_ms),
        }


def _validate_enhance_vascular(mode):
    if not isinstance(mode, str) or mode not in {"auto", "on", "off"}:
        raise ValueError("enhance_vascular must be auto, on or off")


class RtTelemetryP18(RtTelemetryP17):
    _fields_ = [("srtp_active", c_int32), ("hls_variant_count", c_int32),
                ("srtp_protected_packets", c_uint64), ("srtp_auth_failures", c_uint64)]

    def av11_dict(self):
        return {"srtp_active": bool(self.srtp_active),
                "hls_variant_count": int(self.hls_variant_count),
                "srtp_protected_packets": int(self.srtp_protected_packets),
                "srtp_auth_failures": int(self.srtp_auth_failures)}


class RtTelemetryP19(RtTelemetryP18):
    _fields_ = [
        ("srtcp_protected_packets", c_uint64), ("srtcp_auth_failures", c_uint64),
        ("gpu_preprocess_active", c_int32), ("gpu_adapter_name", c_char * 128),
        ("eqi_score", c_double), ("eqi_stability_score", c_double),
        ("eqi_coverage_score", c_double), ("eqi_duration_score", c_double),
        ("eqi_modality_score", c_double), ("eqi_measurement_score", c_double),
        ("eqi_effective_seconds", c_double),
    ]

    def av12_dict(self):
        return {"srtcp_protected_packets": int(self.srtcp_protected_packets),
                "srtcp_auth_failures": int(self.srtcp_auth_failures),
                "gpu_preprocess_active": bool(self.gpu_preprocess_active),
                "gpu_adapter_name": bytes(self.gpu_adapter_name).decode("utf-8", errors="replace"),
                **{name: float(getattr(self, name)) for name, _ in RtTelemetryP19._fields_ if name.startswith("eqi_")}}


AV12_FIELDS = tuple(name for name, _ in RtTelemetryP19._fields_)
LATENCY_STAGES = ("decode", "preprocess", "infer", "track", "osd", "encode", "e2e")
LATENCY_PERCENTILES = ("p50", "p95", "p99")


class RtTelemetryP20(RtTelemetryP19):
    _fields_ = [
        ("latency_ms", (c_double * 3) * 7),
        ("active_case_id", c_char * 32), ("total_cases_count", c_uint64),
        ("gpu_transfer_mode", c_char * 32),
    ]

    def av13_dict(self):
        return {
            "latency_ms": {stage: dict(zip(LATENCY_PERCENTILES, row))
                           for stage, row in zip(LATENCY_STAGES, self.latency_ms)},
            "active_case_id": self.active_case_id.decode("utf-8", errors="replace"),
            "total_cases_count": self.total_cases_count,
            "gpu_transfer_mode": self.gpu_transfer_mode.decode("utf-8", errors="replace"),
        }


AV13_FIELDS = tuple(name for name, _ in RtTelemetryP20._fields_)


class RtTelemetryP21(RtTelemetryP20):
    _fields_ = [
        ("infer_skipped_frames", c_uint64), ("track_feature_reused_frames", c_uint64),
        ("yuv_direct_preprocess_active", c_int32), ("detect_interval", c_int32),
    ]

    def av14_dict(self):
        return {
            "infer_skipped_frames": self.infer_skipped_frames,
            "track_feature_reused_frames": self.track_feature_reused_frames,
            "yuv_direct_preprocess_active": bool(self.yuv_direct_preprocess_active),
            "detect_interval": self.detect_interval or "auto",
        }


AV14_FIELDS = tuple(name for name, _ in RtTelemetryP21._fields_)


class RtTelemetryP22(RtTelemetryP21):
    _fields_ = [
        ("queue_wait_p50_ms", c_double), ("queue_wait_p95_ms", c_double),
        ("extrapolation_aborted_frames", c_uint64), ("ort_spinning_enabled", c_int32),
    ]

    def av15_dict(self):
        return {
            "queue_wait_p50_ms": self.queue_wait_p50_ms,
            "queue_wait_p95_ms": self.queue_wait_p95_ms,
            "extrapolation_aborted_frames": self.extrapolation_aborted_frames,
            "ort_spinning_enabled": bool(self.ort_spinning_enabled),
        }


AV15_FIELDS = tuple(name for name, _ in RtTelemetryP22._fields_)


class RtTelemetryP23(RtTelemetryP22):
    # Only this view shadows the original float. P22 and earlier views
    # continue to read the original field in the unchanged prefix.
    _fields_ = [
        ("glare_ratio", c_double), ("artifact_suppressed_frames", c_uint64),
        ("fec_recovered_packets", c_uint64), ("current_target_bitrate_kbps", c_int32),
    ]

    def av16_dict(self):
        return {name: getattr(self, name) for name in AV16_FIELDS}


AV16_FIELDS = tuple(name for name, _ in RtTelemetryP23._fields_)


class RtTelemetryP24(RtTelemetryP23):
    _fields_ = [
        ("fused_frontend_active", c_int32), ("gray_plane_reused_frames", c_uint64),
        ("blur_suppressed_frames", c_uint64),
    ]

    def av17_dict(self):
        return {
            "fused_frontend_active": bool(self.fused_frontend_active),
            "gray_plane_reused_frames": self.gray_plane_reused_frames,
            "blur_suppressed_frames": self.blur_suppressed_frames,
        }


AV17_FIELDS = tuple(name for name, _ in RtTelemetryP24._fields_)


class RtTelemetryP25(RtTelemetryP24):
    _fields_ = [
        ("privacy_mask_mode", c_int32), ("hud_style_mode", c_int32), ("privacy_masked_ratio", c_double),
    ]

    def av18_dict(self):
        return {name: getattr(self, name) for name in AV18_FIELDS}


AV18_FIELDS = tuple(name for name, _ in RtTelemetryP25._fields_)


class RtTelemetryP26(RtTelemetryP25):
    _fields_ = [
        ("hud_trail_active", c_int32), ("hud_radar_active", c_int32), ("active_track_trail_len", c_int32),
    ]

    def av19_dict(self):
        return {name: getattr(self, name) for name in AV19_FIELDS}


AV19_FIELDS = tuple(name for name, _ in RtTelemetryP26._fields_)


class RtTelemetryP27(RtTelemetryP26):
    _fields_ = [
        ("kalman_cov_rx", c_double), ("kalman_cov_ry", c_double),
        ("last_frame_infer_ms", c_double), ("last_frame_track_ms", c_double),
        ("kalman_cov_angle_rad", c_float), ("frame_infer_skipped", c_int32),
    ]

    def av20_dict(self):
        return {
            "kalman_cov_rx": self.kalman_cov_rx, "kalman_cov_ry": self.kalman_cov_ry,
            "last_frame_infer_ms": self.last_frame_infer_ms, "last_frame_track_ms": self.last_frame_track_ms,
            "kalman_cov_angle_rad": self.kalman_cov_angle_rad, "frame_infer_skipped": bool(self.frame_infer_skipped),
        }


AV20_FIELDS = tuple(name for name, _ in RtTelemetryP27._fields_)


class RtTelemetryP28(RtTelemetryP27):
    _fields_ = [
        ("sweep_depth_mm", c_double), ("sweep_arc_length_px", c_double),
        ("uncovered_quadrant_mask", c_uint32), ("sweep_dx_px", c_float), ("sweep_dy_px", c_float),
    ]

    def av21_dict(self):
        return {name: getattr(self, name) for name in AV21_FIELDS}


AV21_FIELDS = tuple(name for name, _ in RtTelemetryP28._fields_)
AV21_IDLE = {"sweep_depth_mm": 0.0, "sweep_arc_length_px": 0.0, "uncovered_quadrant_mask": 15,
             "sweep_dx_px": 0.0, "sweep_dy_px": 0.0}


class RtTelemetryP29(RtTelemetryP28):
    _fields_ = [
        ("hotpath_alloc_count", c_uint64), ("peak_working_set_mb", c_double),
        ("watchdog_state", c_int32), ("bypass_active", c_int32),
        ("watchdog_trip_count", c_uint64), ("bypass_frames", c_uint64),
    ]

    def av22_dict(self):
        return {key: bool(self.bypass_active) if key == "bypass_active" else getattr(self, key)
                for key in AV22_FIELDS}


AV22_FIELDS = tuple(name for name, _ in RtTelemetryP29._fields_)


class RtTelemetryP30(RtTelemetryP29):
    _fields_ = [
        ("clinical_interlock_active", c_int32), ("audit_chain_length", c_uint32),
        ("lesion_area_mm2", c_double), ("lesion_irregularity_index", c_double),
        ("lesion_diameter_mm", c_double),
    ]

    def av23_dict(self):
        return {
            "clinical_interlock_active": bool(self.clinical_interlock_active),
            "audit_chain_length": int(self.audit_chain_length),
            "lesion_diameter_mm": float(self.lesion_diameter_mm),
            "lesion_area_mm2": float(self.lesion_area_mm2),
            "lesion_irregularity_index": float(self.lesion_irregularity_index),
        }


AV23_FIELDS = tuple(name for name, _ in RtTelemetryP30._fields_)


class RtTelemetryP31(RtTelemetryP30):
    _fields_ = [("vascular_density_index", c_double), ("frangi_roi_ms", c_double)]

    def av24_dict(self):
        if (getattr(self, "tool_interaction_active", 0) and 0 <= self.vascular_density_index <= 1
                and self.frangi_roi_ms == 0):
            return dict(vascular_density_index=self.vascular_density_index, frangi_roi_ms=0.0)
        if not 0 <= self.vascular_density_index <= 1 or not 0 < self.frangi_roi_ms < math.inf:
            return dict.fromkeys(AV24_FIELDS)
        return {key: float(getattr(self, key)) for key in AV24_FIELDS}


AV24_FIELDS = tuple(name for name, _ in RtTelemetryP31._fields_)


RT_MAX_GHOSTS = 16


class RtGhostAnchor(Structure):
    _fields_ = [("unique_lesion_id", c_uint32), ("track_id", c_int32),
                *[(k, c_float) for k in ("x1", "y1", "x2", "y2", "vx", "vy")],
                ("seconds_away", c_double), ("diameter_mm", c_double), ("vascular_density_index", c_double)]

    def as_dict(self):
        return dict(state="GHOST_MEMORY", unique_lesion_id=self.unique_lesion_id, track_id=self.track_id,
                    box=[self.x1, self.y1, self.x2, self.y2], velocity=[self.vx, self.vy],
                    seconds_away=self.seconds_away, diameter_mm=self.diameter_mm,
                    vascular_density_index=self.vascular_density_index)


class RtLesionLink(Structure):
    _fields_ = [("track_id", c_int32), ("unique_lesion_id", c_uint32)]


class RtLesionMemory(Structure):
    _fields_ = [("ghost_count", c_uint32), ("link_count", c_uint32),
                ("ghosts", RtGhostAnchor * RT_MAX_GHOSTS), ("links", RtLesionLink * RT_MAX_TRACKS)]


class RtTelemetryP32(RtTelemetryP31):
    _fields_ = [("unique_lesion_count", c_uint32), ("reid_recall_count", c_uint32),
                ("bbps_score", c_double), ("unique_lesion_id", c_uint32), ("low_cleanliness", c_uint32),
                ("mucosa_visible_ratio", c_double), ("obscured_ratio", c_double), ("memory", RtLesionMemory)]

    def av25_dict(self):
        valid = 0 <= self.bbps_score <= 3
        m = self.memory
        return dict(unique_lesion_count=self.unique_lesion_count, reid_recall_count=self.reid_recall_count,
                    unique_lesion_id=self.unique_lesion_id, bbps_score=self.bbps_score if valid else None,
                    low_cleanliness=self.bbps_score < 1.5 if valid else None,
                    mucosa_visible_ratio=self.mucosa_visible_ratio if valid else None,
                    obscured_ratio=self.obscured_ratio if valid else None,
                    ghost_anchors=[g.as_dict() for g in m.ghosts[:m.ghost_count]],
                    lesion_links=[dict(track_id=t.track_id, unique_lesion_id=t.unique_lesion_id)
                                  for t in m.links[:m.link_count]])


class RtTelemetryP33(RtTelemetryP32):
    _fields_ = [("igtl_connected_clients", c_uint32), ("igtl_port", c_uint32),
                ("igtl_packets_sent", c_uint64), ("igtl_bytes_sent", c_uint64)]

    def av26_dict(self):
        return {key: getattr(self, key) for key in AV26_FIELDS}


class RtTelemetryP34(RtTelemetryP33):
    _fields_ = [("lumen_center_x", c_float), ("lumen_center_y", c_float),
                ("lumen_confidence", c_float), ("optics_comp_ms", c_float)]

    def av27_dict(self):
        return {key: getattr(self, key) for key in AV27_FIELDS}


class RtTelemetryP35(RtTelemetryP34):
    _fields_ = [("workflow_phase", c_int32), ("autodoc_captured_count", c_uint32),
                ("effective_withdrawal_sec", c_double)]

    def av28_dict(self):
        return {key: getattr(self, key) for key in AV28_FIELDS}


class RtTelemetryP36(RtTelemetryP35):
    _fields_ = [("tool_present", c_int32), ("tool_interaction_active", c_int32),
                ("tool_tip_x", c_float), ("tool_tip_y", c_float), ("tool_lesion_distance_mm", c_double)]

    def av29_dict(self):
        return {key: value if value >= 0 else None for key in AV29_FIELDS
                for value in (getattr(self, key),)}


class RtTelemetryP37(RtTelemetryP36):
    _fields_ = [("lumen_coverage_pct", c_float), ("lumen_keyframes_count", c_uint32),
                ("paris_class_code", c_int32), ("nice_class_code", c_int32)]

    def av30_dict(self):
        return dict(lumen_coverage_pct=self.lumen_coverage_pct, lumen_keyframes_count=self.lumen_keyframes_count,
                    paris_class_code=self.paris_class_code or None, nice_class_code=self.nice_class_code or None)


class RtTelemetryP38(RtTelemetryP37):
    _fields_ = [("specular_restore_active", c_int32), ("specular_restored_pixels", c_uint32),
                ("specular_restore_ms", c_double)]

    def av31_dict(self):
        return dict(specular_restore_active=bool(self.specular_restore_active),
                    specular_restored_pixels=self.specular_restored_pixels,
                    specular_restore_ms=self.specular_restore_ms)


class RtTelemetryP39(RtTelemetryP38):
    _fields_ = [("boundary_uncertainty_score", c_float), ("contour_uncertainty_mm", c_float),
                ("size_risk_tier", c_int32), ("boundary_reserved", c_int32)]

    def av32_dict(self):
        return {key: getattr(self, key) for key in AV32_FIELDS}


class RtTelemetryP40(RtTelemetryP39):
    _fields_ = [("odom_lcc_gain", c_float), ("odom_radial_offset_mm", c_float),
                ("odom_damped_steps", c_uint32), ("clinical_bundle_exports", c_uint32)]

    def av33_dict(self):
        return {key: getattr(self, key) for key in AV33_FIELDS}


AV33_IDLE = dict(odom_lcc_gain=1., odom_radial_offset_mm=0., odom_damped_steps=0, clinical_bundle_exports=0)
AV33_FIELDS = tuple(AV33_IDLE)


class RtTelemetryP41(RtTelemetryP40):
    _fields_ = [("safety_first_active", c_int32), ("active_lesion_count", c_int32),
                ("small_lesion_rescued_count", c_uint32), ("tracker_reserved", c_uint32)]

    def av34_dict(self):
        return dict(safety_first_active=bool(self.safety_first_active), active_lesion_count=self.active_lesion_count,
                    small_lesion_rescued_count=self.small_lesion_rescued_count)


AV34_IDLE = dict(safety_first_active=True, active_lesion_count=0, small_lesion_rescued_count=0)
AV34_FIELDS = tuple(AV34_IDLE)
AV32_IDLE = dict(boundary_uncertainty_score=-1., contour_uncertainty_mm=-1., size_risk_tier=0)
AV32_FIELDS = tuple(AV32_IDLE)
AV31_FIELDS = tuple(key for key, _ in RtTelemetryP38._fields_)
AV31_IDLE = RtTelemetryP38().av31_dict()
AV30_FIELDS = tuple(key for key, _ in RtTelemetryP37._fields_)
AV30_IDLE = RtTelemetryP37().av30_dict()
AV29_FIELDS = tuple(key for key, _ in RtTelemetryP36._fields_)
AV29_IDLE = dict(tool_present=0, tool_interaction_active=0, tool_tip_x=None,
                 tool_tip_y=None, tool_lesion_distance_mm=None)
AV28_FIELDS = tuple(key for key, _ in RtTelemetryP35._fields_)
AV28_IDLE = dict(workflow_phase=0, effective_withdrawal_sec=0.0, autodoc_captured_count=0)
AV27_FIELDS = tuple(key for key, _ in RtTelemetryP34._fields_)
AV27_IDLE = dict(lumen_center_x=0.5, lumen_center_y=0.5, lumen_confidence=0.0, optics_comp_ms=0.0)


def _validate_optics(optics_enabled=False, optics_strength=0.7):
    if type(optics_enabled) is not bool:
        raise ValueError("optics_enabled must be a boolean")
    if type(optics_strength) not in (int, float) or not 0 <= optics_strength <= 1:
        raise ValueError("optics_strength must be a finite number in [0, 1]")


def _validate_igtl_port(port):
    if type(port) is not int or not -1 <= port <= 65535:
        raise ValueError("igtl_port must be -1 (auto) or an integer in 0..65535")


AV26_FIELDS = tuple(key for key, _ in RtTelemetryP33._fields_)
AV25_FIELDS = tuple(RtTelemetryP32().av25_dict())
_EXTENDED_POLLS = (("_p41", RtTelemetryP41), ("_p40", RtTelemetryP40), ("_p39", RtTelemetryP39), ("_p38", RtTelemetryP38), ("_p37", RtTelemetryP37), ("_p36", RtTelemetryP36), ("_p35", RtTelemetryP35), ("_p34", RtTelemetryP34), ("_p33", RtTelemetryP33), ("_p32", RtTelemetryP32), ("_p31", RtTelemetryP31), ("_p30", RtTelemetryP30), ("_p29", RtTelemetryP29), ("_p28", RtTelemetryP28), ("_p27", RtTelemetryP27),
                   ("_p26", RtTelemetryP26), ("_p25", RtTelemetryP25))
PRIVACY_MODES = ("vignette", "frosted", "solid", "off")
HUD_STYLES = ("precision", "classic")
_UNCHANGED = object()


def _visual_mode_codes(privacy_mode=_UNCHANGED, hud_style=_UNCHANGED):
    if privacy_mode is not _UNCHANGED and (not isinstance(privacy_mode, str) or privacy_mode not in PRIVACY_MODES):
        raise ValueError("privacy_mode must be vignette, frosted, solid or off")
    if hud_style is not _UNCHANGED and (not isinstance(hud_style, str) or hud_style not in HUD_STYLES):
        raise ValueError("hud_style must be precision or classic")
    return (-1 if privacy_mode is _UNCHANGED else PRIVACY_MODES.index(privacy_mode),
            -1 if hud_style is _UNCHANGED else HUD_STYLES.index(hud_style))


def _normalize_hud_toggle(name, value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value in ("on", "off"):
        return value == "on"
    raise ValueError(f"{name} must be a boolean or 'on'/'off'")


def _validate_fused_frontend(fused_frontend):
    if not isinstance(fused_frontend, int) or fused_frontend not in (0, 1):
        raise ValueError("fused_frontend must be 0 or 1")


def _validate_av16_config(kalman_track, fec_group):
    if not isinstance(kalman_track, int) or kalman_track not in (0, 1):
        raise ValueError("kalman_track must be 0 or 1")
    if (isinstance(fec_group, bool) or not isinstance(fec_group, int) or
            (fec_group != 0 and not 2 <= fec_group <= 32)):
        raise ValueError("fec_group must be 0 or an integer in 2..32")


def _normalize_detect_interval(value):
    if isinstance(value, str) and value in ("auto", "1", "2", "3"):
        return value if value == "auto" else int(value)
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 3:
        return value
    raise ValueError("detect_interval must be auto, 1, 2 or 3")


def _validate_av13_config(case_store, gpu_async=True):
    if not isinstance(gpu_async, bool):
        raise ValueError("gpu_async must be a boolean")
    if case_store is not None and (
            not isinstance(case_store, (str, os.PathLike)) or not isinstance(os.fspath(case_store), str)
            or not os.fspath(case_store) or "\x00" in os.fspath(case_store)):
        raise ValueError("case_store must be a nonempty local path without NUL characters")


def _validate_gpu_preprocess(mode):
    if not isinstance(mode, str) or mode not in {"auto", "d3d11", "cpu"}:
        raise ValueError("gpu_preprocess must be auto, d3d11 or cpu")


def _validate_srtp_key(key):
    if not isinstance(key, str):
        raise ValueError("SRTP key must be a 30-byte hex or base64 string")
    if not key:
        return
    value = key.removeprefix("inline:")
    try:
        if len(value) == 60:
            material = bytes.fromhex(value)
        else:
            material = base64.b64decode(value, validate=True)
        if len(material) != 30 or len(value) not in {40, 60}:
            raise ValueError
    except (ValueError, binascii.Error):
        raise ValueError("SRTP key must encode exactly 16 key bytes and 14 salt bytes") from None


class RtRuntimeConfig(Structure):
    _fields_ = [("mask", c_uint32), ("conf_threshold", c_float),
                ("abr_min_kbps", c_int32), ("abr_max_kbps", c_int32),
                ("burn_osd", c_int32), ("pip_enabled", c_int32)]


RUNTIME_CONFIG_BITS = {"conf_threshold": 1, "abr_min_kbps": 2, "abr_max_kbps": 4,
                       "burn_osd": 8, "pip_enabled": 16}


def _validate_runtime_config(values):
    if not isinstance(values, dict) or not values or values.keys() - RUNTIME_CONFIG_BITS.keys():
        raise ValueError("config requires only conf_threshold, abr_min_kbps, abr_max_kbps, burn_osd or pip_enabled")
    for name, value in values.items():
        if name == "conf_threshold":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1 or not math.isfinite(value):
                raise ValueError("conf_threshold must be a finite number in 0..1")
        elif name in {"abr_min_kbps", "abr_max_kbps"}:
            if isinstance(value, bool) or not isinstance(value, int) or not 64 <= value <= 100000:
                raise ValueError(f"{name} must be an integer in 64..100000 kbps")
        elif not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
    if values.get("abr_min_kbps", 1) > values.get("abr_max_kbps", 2**31 - 1):
        raise ValueError("abr_min_kbps must not exceed abr_max_kbps")


def _validate_av8_config(rtsp_auth, clip_dir):
    if not isinstance(rtsp_auth, str) or "\x00" in rtsp_auth or any(ord(char) < 32 or ord(char) == 127 for char in rtsp_auth):
        raise ValueError("rtsp_auth must be a username:password string without control characters")
    if rtsp_auth and (":" not in rtsp_auth or not all(rtsp_auth.split(":", 1))):
        raise ValueError("rtsp_auth requires a nonempty username and password")
    if (not isinstance(clip_dir, (str, os.PathLike))
            or not isinstance(os.fspath(clip_dir), str) or "\x00" in os.fspath(clip_dir)):
        raise ValueError("clip_dir must be a local path without NUL characters")


def _validate_av7_config(rtsp_port, yuv_simd, aux_video, log_file):
    if isinstance(rtsp_port, bool) or not isinstance(rtsp_port, int) or not 0 <= rtsp_port <= 65535:
        raise ValueError("rtsp_port must be an integer in 0..65535")
    if not isinstance(yuv_simd, bool):
        raise ValueError("yuv_simd must be a boolean")
    for name, value in (("aux_video", aux_video), ("log_file", log_file)):
        if (not isinstance(value, (str, os.PathLike))
                or not isinstance(os.fspath(value), str) or "\x00" in os.fspath(value)):
            raise ValueError(f"{name} must be a local path without NUL characters")


def _validate_av6_config(simd_enabled, async_media, rtcp_port):
    if not isinstance(simd_enabled, bool) or not isinstance(async_media, bool):
        raise ValueError("simd_enabled and async_media must be booleans")
    if isinstance(rtcp_port, bool) or not isinstance(rtcp_port, int) or not 0 <= rtcp_port <= 65535:
        raise ValueError("rtcp_port must be an integer in 0..65535")


def _validate_av5_config(pip_zoom, rtp_dst, sdp_out):
    if pip_zoom is not None and not isinstance(pip_zoom, bool):
        raise ValueError("pip_zoom must be None, True or False")
    if not isinstance(rtp_dst, str) or any(char.isspace() or ord(char) < 32 for char in rtp_dst):
        raise ValueError("rtp_dst must be host:port or [IPv6]:port")
    if rtp_dst:
        host, separator, port = rtp_dst.rpartition(":")
        bracketed = host.startswith("[") and host.endswith("]") and len(host) > 2
        if bracketed:
            try:
                ipaddress.IPv6Address(host[1:-1])
            except ValueError as exc:
                raise ValueError("rtp_dst has an invalid bracketed IPv6 address") from exc
        if (not separator or not host or not port.isascii() or not port.isdecimal()
                or not 1 <= int(port) <= 65535
                or any(char in host for char in "/\\@?#\x00")
                or (not bracketed and any(char in host for char in ":[]"))):
            raise ValueError("rtp_dst must be host:1..65535 or [IPv6]:1..65535")
    if (not isinstance(sdp_out, (str, os.PathLike))
            or not isinstance(os.fspath(sdp_out), str) or "\x00" in os.fspath(sdp_out)):
        raise ValueError("sdp_out must be a local path without NUL characters")
    if sdp_out and not rtp_dst:
        raise ValueError("sdp_out requires rtp_dst")


class CppCoreError(RuntimeError):
    """Raised when the C-ABI engine reports an error."""


class CppCoreUnsupportedError(CppCoreError):
    """The loaded DLL does not expose the requested optional feature."""


class CppCoreArgumentError(CppCoreError, ValueError):
    """Native validation rejected the complete requested update."""


class CppCoreStateError(CppCoreError):
    """The requested operation is not valid in the current engine state."""


class BorrowedFrame:
    """Read-only BGR view borrowed from the engine without copying pixels."""

    __slots__ = ("_view", "_buffer", "_address", "_width", "_height", "_frame_index")

    def __init__(self, view, width, height, frame_index):
        self._view = view
        self._address = ctypes.addressof(view.data.contents)
        self._width = int(width)
        self._height = int(height)
        self._frame_index = int(frame_index)
        self._buffer = (c_uint8 * int(view.size_bytes)).from_address(self._address)

    @property
    def address(self):
        return self._address

    @property
    def frame_index(self):
        return self._frame_index

    @property
    def stride_bytes(self):
        return int(self._view.stride_bytes)

    @property
    def size_bytes(self):
        return int(self._view.size_bytes)

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    def readonly_bytes(self):
        return memoryview(self._buffer).cast("B").toreadonly()


class _CoreLibrary:
    def __init__(self, dll_path):
        path = Path(dll_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"rt_core library not found: {path}")
        self.path = path
        self._dll_dir_handle = None
        if os.name == "nt" and hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(str(path.parent))
        self.lib = ctypes.CDLL(str(path))
        self._bind()

    def _bind(self):
        lib = self.lib
        lib.rt_engine_create.argtypes = [
            c_char_p,
            c_int32,
            c_int32,
            c_int32,
            c_int32,
        ]
        lib.rt_engine_create.restype = c_void_p
        lib.rt_engine_destroy.argtypes = [c_void_p]
        lib.rt_engine_destroy.restype = None
        lib.rt_engine_last_error.argtypes = [c_void_p]
        lib.rt_engine_last_error.restype = c_char_p
        lib.rt_engine_start.argtypes = [c_void_p, c_char_p]
        lib.rt_engine_start.restype = c_int32
        lib.rt_engine_pause.argtypes = [c_void_p]
        lib.rt_engine_pause.restype = c_int32
        lib.rt_engine_resume.argtypes = [c_void_p]
        lib.rt_engine_resume.restype = c_int32
        lib.rt_engine_step.argtypes = [c_void_p]
        lib.rt_engine_step.restype = c_int32
        if hasattr(lib, "rt_engine_step_async"):
            lib.rt_engine_step_async.argtypes = [c_void_p]
            lib.rt_engine_step_async.restype = c_int32
        lib.rt_engine_stop.argtypes = [c_void_p]
        lib.rt_engine_stop.restype = c_int32
        lib.rt_engine_poll_latest_view.argtypes = [
            c_void_p,
            POINTER(RtTelemetry),
            POINTER(RtTrackInfo),
            c_int32,
            POINTER(c_int32),
            POINTER(RtFlowVec),
            c_int32,
            POINTER(c_int32),
            POINTER(RtFrameView),
        ]
        lib.rt_engine_poll_latest_view.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_ex"):
            lib.rt_engine_poll_latest_view_ex.argtypes = [
                c_void_p, POINTER(RtTelemetryEx), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_ex.restype = c_int32
        for suffix, telemetry in _EXTENDED_POLLS:
            poll = getattr(lib, "rt_engine_poll_latest_view" + suffix, None)
            if poll is not None:
                poll.argtypes = [c_void_p, POINTER(telemetry), *lib.rt_engine_poll_latest_view.argtypes[2:]]
                poll.restype = c_int32
        for suffix in ("p26", "p25"):
            configure = getattr(lib, "rt_engine_configure_" + suffix, None)
            if configure is not None:
                configure.argtypes = [c_void_p, c_int32, c_int32]
                configure.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p24"):
            lib.rt_engine_poll_latest_view_p24.argtypes = [
                c_void_p, POINTER(RtTelemetryP24), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p24.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p24"):
            lib.rt_engine_configure_p24.argtypes = [c_void_p, c_int32]
            lib.rt_engine_configure_p24.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p23"):
            lib.rt_engine_poll_latest_view_p23.argtypes = [
                c_void_p, POINTER(RtTelemetryP23), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p23.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p23"):
            lib.rt_engine_configure_p23.argtypes = [c_void_p, c_int32, c_int32]
            lib.rt_engine_configure_p23.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p22"):
            lib.rt_engine_poll_latest_view_p22.argtypes = [
                c_void_p, POINTER(RtTelemetryP22), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p22.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p21"):
            lib.rt_engine_poll_latest_view_p21.argtypes = [
                c_void_p, POINTER(RtTelemetryP21), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p21.restype = c_int32
        if hasattr(lib, "rt_engine_set_detect_interval"):
            lib.rt_engine_set_detect_interval.argtypes = [c_void_p, c_int32]
            lib.rt_engine_set_detect_interval.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p20"):
            lib.rt_engine_poll_latest_view_p20.argtypes = [
                c_void_p, POINTER(RtTelemetryP20), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p20.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p20"):
            lib.rt_engine_configure_p20.argtypes = [c_void_p, c_char_p, c_int32]
            lib.rt_engine_configure_p20.restype = c_int32
        if hasattr(lib, "rt_cases_json"):
            lib.rt_cases_json.argtypes = [c_char_p, c_char_p, c_char_p, POINTER(c_int32)]
            lib.rt_cases_json.restype = c_char_p
        if hasattr(lib, "rt_engine_poll_latest_view_p19"):
            lib.rt_engine_poll_latest_view_p19.argtypes = [
                c_void_p, POINTER(RtTelemetryP19), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p19.restype = c_int32
        if hasattr(lib, "rt_engine_configure_gpu_preprocess"):
            lib.rt_engine_configure_gpu_preprocess.argtypes = [c_void_p, c_char_p]
            lib.rt_engine_configure_gpu_preprocess.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p18"):
            lib.rt_engine_poll_latest_view_p18.argtypes = [
                c_void_p, POINTER(RtTelemetryP18), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p18.restype = c_int32
        if hasattr(lib, "rt_engine_configure_srtp"):
            lib.rt_engine_configure_srtp.argtypes = [c_void_p, c_char_p]
            lib.rt_engine_configure_srtp.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p17"):
            lib.rt_engine_poll_latest_view_p17.argtypes = [
                c_void_p, POINTER(RtTelemetryP17), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p17.restype = c_int32
        for name, arguments in (
                ("rt_engine_configure_safety_first", [c_void_p, c_int32]),
                ("rt_engine_configure_odom_damping", [c_void_p, c_int32]),
                ("rt_engine_configure_boundary_adaptation", [c_void_p, c_int32]),
                ("rt_engine_configure_specular_restore", [c_void_p, c_int32]),
                ("rt_engine_set_vascular_enhancement", [c_void_p, c_char_p]),
                ("rt_engine_get_hls_resource", [c_void_p, c_char_p, POINTER(RtPacketView)])):
            function = getattr(lib, name, None)
            if function is not None:
                function.argtypes = arguments
                function.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p16"):
            lib.rt_engine_poll_latest_view_p16.argtypes = [
                c_void_p, POINTER(RtTelemetryP16), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p16.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p16"):
            lib.rt_engine_configure_p16.argtypes = [c_void_p, c_int32, c_char_p]
            lib.rt_engine_configure_p16.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p15"):
            lib.rt_engine_poll_latest_view_p15.argtypes = [
                c_void_p, POINTER(RtTelemetryP15), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p15.restype = c_int32
        for name, arguments in (
                ("rt_engine_configure_p15", [c_void_p, c_char_p, c_char_p]),
                ("rt_engine_update_runtime_config", [c_void_p, POINTER(RtRuntimeConfig)]),
                ("rt_engine_trigger_event_clip", [c_void_p])):
            function = getattr(lib, name, None)
            if function is not None:
                function.argtypes = arguments
                function.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p14"):
            lib.rt_engine_poll_latest_view_p14.argtypes = [
                c_void_p, POINTER(RtTelemetryP14), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p14.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p14"):
            lib.rt_engine_configure_p14.argtypes = [c_void_p, c_int32, c_int32, c_char_p, c_char_p]
            lib.rt_engine_configure_p14.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p13"):
            lib.rt_engine_poll_latest_view_p13.argtypes = [
                c_void_p, POINTER(RtTelemetryP13), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p13.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p13"):
            lib.rt_engine_configure_p13.argtypes = [c_void_p, c_int32, c_int32, c_int32]
            lib.rt_engine_configure_p13.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p12"):
            lib.rt_engine_poll_latest_view_p12.argtypes = [
                c_void_p, POINTER(RtTelemetryP12), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p12.restype = c_int32
        if hasattr(lib, "rt_engine_configure_p12"):
            lib.rt_engine_configure_p12.argtypes = [c_void_p, c_int32, c_char_p, c_char_p]
            lib.rt_engine_configure_p12.restype = c_int32
        for name, args, result in (
            ("rt_engine_export_dicom_sr", [c_void_p, c_char_p], c_int32),
            ("rt_engine_get_clinical_bundle", [c_void_p, POINTER(c_uint32)], POINTER(c_uint8)),
            ("rt_engine_get_dicom_sr", [c_void_p, POINTER(c_uint32)], POINTER(c_uint8)),
            ("rt_engine_get_fhir_bundle_json", [c_void_p], c_char_p),
            ("rt_engine_get_photodoc_json", [c_void_p], c_char_p),
            ("rt_engine_reset_photodoc", [c_void_p], c_int32),
            ("rt_engine_get_audit_verify_json", [c_void_p], c_char_p),
            ("rt_engine_configure_lumen_mt", [c_void_p, c_int32], c_int32),
            ("rt_engine_configure_instrument_guard", [c_void_p, c_int32], c_int32),
            ("rt_engine_configure_camera_intrinsics", [c_void_p] + [c_double] * 7, c_int32),
        ):
            function = getattr(lib, name, None)
            if function is not None:
                function.argtypes, function.restype = args, result
        if hasattr(lib, "rt_engine_get_health_json"):
            lib.rt_engine_get_health_json.argtypes = [c_void_p]
            lib.rt_engine_get_health_json.restype = c_char_p
        if hasattr(lib, "rt_engine_poll_latest_view_p11"):
            lib.rt_engine_poll_latest_view_p11.argtypes = [
                c_void_p, POINTER(RtTelemetryP11), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p11.restype = c_int32
            lib.rt_engine_configure_p11.argtypes = [c_void_p, c_char_p, c_int32, c_int32, c_int32]
            lib.rt_engine_configure_p11.restype = c_int32
            lib.rt_engine_export_dicom_sc.argtypes = [c_void_p, c_char_p]
            lib.rt_engine_export_dicom_sc.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p10"):
            lib.rt_engine_poll_latest_view_p10.argtypes = [
                c_void_p, POINTER(RtTelemetryP10), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p10.restype = c_int32
            lib.rt_engine_set_audio_muted.argtypes = [c_void_p, c_int32]
            lib.rt_engine_set_audio_muted.restype = c_int32
            lib.rt_engine_configure_audio.argtypes = [c_void_p, c_char_p, c_int32]
            lib.rt_engine_configure_audio.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p9"):
            lib.rt_engine_poll_latest_view_p9.argtypes = [
                c_void_p, POINTER(RtTelemetryP9), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p9.restype = c_int32
            lib.rt_engine_set_stream_codec.argtypes = [c_void_p, c_char_p]
            lib.rt_engine_set_stream_codec.restype = c_int32
            lib.rt_engine_request_keyframe.argtypes = [c_void_p]
            lib.rt_engine_request_keyframe.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p8"):
            lib.rt_engine_poll_latest_view_p8.argtypes = [
                c_void_p, POINTER(RtTelemetryP8), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p8.restype = c_int32
            lib.rt_engine_configure_media.argtypes = [c_void_p, c_char_p, c_char_p]
            lib.rt_engine_configure_media.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p7"):
            lib.rt_engine_poll_latest_view_p7.argtypes = [
                c_void_p, POINTER(RtTelemetryP7), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p7.restype = c_int32
            lib.rt_engine_configure_p7.argtypes = [c_void_p, c_char_p, c_char_p]
            lib.rt_engine_configure_p7.restype = c_int32
            lib.rt_engine_mining_stats.argtypes = [c_void_p] + [POINTER(c_int32)] * 3
            lib.rt_engine_mining_stats.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p6"):
            lib.rt_engine_poll_latest_view_p6.argtypes = [
                c_void_p, POINTER(RtTelemetryP6), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p6.restype = c_int32
            lib.rt_engine_create_p6.argtypes = [
                *lib.rt_engine_create.argtypes, c_char_p, c_int32, c_int32, c_int32, c_char_p
            ]
            lib.rt_engine_create_p6.restype = c_void_p
            lib.rt_engine_ep_device_label.argtypes = [c_void_p]
            lib.rt_engine_ep_device_label.restype = c_char_p
        if hasattr(lib, "rt_engine_poll_latest_view_p5"):
            lib.rt_engine_poll_latest_view_p5.argtypes = [
                c_void_p, POINTER(RtTelemetryP5), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p5.restype = c_int32
            for fn in (lib.rt_engine_set_forceps_span_mm, lib.rt_engine_inject_forceps_span_px):
                fn.argtypes = [c_void_p, c_float]
                fn.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p4"):
            lib.rt_engine_poll_latest_view_p4.argtypes = [
                c_void_p, POINTER(RtTelemetryP4), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p4.restype = c_int32
        if hasattr(lib, "rt_engine_poll_latest_view_p2"):
            lib.rt_engine_poll_latest_view_p2.argtypes = [
                c_void_p, POINTER(RtTelemetryP2), *lib.rt_engine_poll_latest_view.argtypes[2:]
            ]
            lib.rt_engine_poll_latest_view_p2.restype = c_int32
            lib.rt_engine_configure_stage2.argtypes = [c_void_p, c_char_p, c_double]
            lib.rt_engine_configure_stage2.restype = c_int32
        lib.rt_engine_poll_latest_packet.argtypes = [c_void_p, POINTER(RtPacketView)]
        lib.rt_engine_poll_latest_packet.restype = c_int32
        lib.rt_engine_set_model.argtypes = [c_void_p, c_char_p]
        lib.rt_engine_set_model.restype = c_int32
        lib.rt_engine_active_ep.argtypes = [c_void_p]
        lib.rt_engine_active_ep.restype = c_char_p
        lib.rt_engine_set_jpeg_quality.argtypes = [c_void_p, c_int32]
        lib.rt_engine_set_jpeg_quality.restype = c_int32
        if hasattr(lib, "rt_engine_set_optical_modality_mode"):
            lib.rt_engine_set_optical_modality_mode.argtypes = [c_void_p, c_char_p]
            lib.rt_engine_set_optical_modality_mode.restype = c_int32
        if hasattr(lib, "rt_engine_get_chrome_trace_json"):
            lib.rt_engine_get_chrome_trace_json.argtypes = [c_void_p]
            lib.rt_engine_get_chrome_trace_json.restype = c_char_p
        if hasattr(lib, "rt_engine_configure_optics"):
            lib.rt_engine_configure_optics.argtypes = [c_void_p, c_int32, c_float]
            lib.rt_engine_configure_optics.restype = c_int32
        if hasattr(lib, "rt_engine_configure_igtl"):
            lib.rt_engine_configure_igtl.argtypes = [c_void_p, c_int32]
            lib.rt_engine_configure_igtl.restype = c_int32
        if hasattr(lib, "rt_engine_configure_polyp_memory"):
            lib.rt_engine_configure_polyp_memory.argtypes = [c_void_p, c_int32, c_int32]
            lib.rt_engine_configure_polyp_memory.restype = c_int32
        if hasattr(lib, "rt_engine_configure_watchdog"):
            lib.rt_engine_configure_watchdog.argtypes = [c_void_p, c_int32, c_int32]
            lib.rt_engine_configure_watchdog.restype = c_int32
        if hasattr(lib, "rt_engine_export_perfetto_trace"):
            lib.rt_engine_export_perfetto_trace.argtypes = [c_void_p, c_char_p]
            lib.rt_engine_export_perfetto_trace.restype = c_int32
        if hasattr(lib, "rt_engine_get_perfetto_trace_json"):
            lib.rt_engine_get_perfetto_trace_json.argtypes = [c_void_p]
            lib.rt_engine_get_perfetto_trace_json.restype = c_char_p


_LIBRARY_CACHE = {}
_LIBRARY_LOCK = threading.Lock()


def resolve_dll_path(dll_path=None):
    return Path(dll_path).resolve() if dll_path is not None else DEFAULT_DLL_PATH


def cpp_core_available(dll_path=None):
    path = resolve_dll_path(dll_path)
    if not path.is_file():
        return False
    try:
        _get_library(path)
        return True
    except (OSError, AttributeError):
        return False


def _get_library(dll_path=None):
    path = resolve_dll_path(dll_path)
    key = str(path)
    with _LIBRARY_LOCK:
        cached = _LIBRARY_CACHE.get(key)
        if cached is not None:
            return cached
        core = _CoreLibrary(path)
        _LIBRARY_CACHE[key] = core
        return core


def cases_json(case_store=None, action="list", value="", dll_path=None):
    """Return HTTP status and UTF-8 JSON from the native catalog, even without a running stream."""
    _validate_av13_config(case_store)
    if action not in ("list", "create", "select") or not isinstance(value, str) or "\x00" in value:
        raise ValueError("Invalid case request")
    function = getattr(_get_library(dll_path).lib, "rt_cases_json", None)
    if function is None:
        raise CppCoreUnsupportedError("Case management requires the P20 DLL")
    status = c_int32()
    body = function(os.fsencode(case_store) if case_store is not None else None,
                    action.encode("ascii"), value.encode("utf-8"), byref(status))
    if not body:
        raise CppCoreError("Native case catalog is unavailable")
    return status.value, body


class CppCoreEngine:
    """Owns one native engine handle. All calls are serialized per instance.

    Frames returned by poll_latest_view borrow engine memory. Do not use a
    returned frame after the next poll_latest_view call, start, or destroy.
    """

    def __init__(
        self,
        model_path,
        width,
        height,
        capacity=4,
        render_annotations=True,
        dll_path=None,
        jpeg_quality=75,
        seg_model=None,
        latency_target_ms=120.0,
        forceps_span_mm=7.0,
        depth_model=None,
        ep="auto",
        gpu_id=0,
        io_binding=True,
        threads=0,
        phi_mask=None,
        mine_dir=None,
        demuxer=None,
        record_mp4_path=None,
        stream_codec=None,
        audio_source="auto",
        audio_mute=False,
        clock_domain="auto",
        burn_osd=False,
        live_loop=False,
        io_timeout_ms=2000,
        pip_zoom=None,
        rtp_dst="",
        sdp_out="",
        simd_enabled=True,
        async_media=True,
        rtcp_port=0,
        rtsp_port=0,
        yuv_simd=True,
        aux_video="",
        log_file="",
        rtsp_auth="",
        clip_dir="",
        rtsp_timeout_sec=15,
        shm_sink="",
        enhance_vascular="auto",
        srtp_key="",
        gpu_preprocess="auto",
        case_store=None,
        gpu_async=True,
        detect_interval=1,
        kalman_track=1,
        fec_group=0,
        fused_frontend=True,
        privacy_mode="vignette",
        hud_style="precision",
        hud_trail=True,
        hud_radar=True,
        camera_intrinsics=None,
        igtl_port=0,
        optics_enabled=False,
        optics_strength=0.7,
        specular_restore=True,
        safety_first=True,
    ):
        self._core = _get_library(dll_path)
        self._lib = self._core.lib
        self._handle = None
        self._dicom_dir = None
        self._lock = threading.RLock()
        _validate_av5_config(pip_zoom, rtp_dst, sdp_out)
        _validate_av6_config(simd_enabled, async_media, rtcp_port)
        _validate_av7_config(rtsp_port, yuv_simd, aux_video, log_file)
        _validate_igtl_port(igtl_port)
        _validate_optics(optics_enabled, optics_strength)
        self._safety_first = _normalize_hud_toggle("safety_first", safety_first)
        specular_restore = _normalize_hud_toggle("specular_restore", specular_restore)
        _validate_av8_config(rtsp_auth, clip_dir)
        _validate_av9_config(rtsp_timeout_sec, shm_sink)
        _validate_enhance_vascular(enhance_vascular)
        _validate_srtp_key(srtp_key)
        _validate_gpu_preprocess(gpu_preprocess)
        _validate_av13_config(case_store, gpu_async)
        detect_interval = _normalize_detect_interval(detect_interval)
        _validate_av16_config(kalman_track, fec_group)
        _validate_fused_frontend(fused_frontend)
        _visual_mode_codes(privacy_mode, hud_style)
        hud_trail = _normalize_hud_toggle("hud_trail", hud_trail)
        hud_radar = _normalize_hud_toggle("hud_radar", hud_radar)
        for suffix, telemetry in (*_EXTENDED_POLLS,
                                  ("_p24", RtTelemetryP24), ("_p23", RtTelemetryP23),
                                  ("_p22", RtTelemetryP22), ("_p21", RtTelemetryP21),
                                  ("_p20", RtTelemetryP20), ("_p19", RtTelemetryP19),
                                  ("_p18", RtTelemetryP18), ("_p17", RtTelemetryP17),
                                  ("_p16", RtTelemetryP16), ("_p15", RtTelemetryP15),
                                  ("_p14", RtTelemetryP14), ("_p13", RtTelemetryP13),
                                  ("_p12", RtTelemetryP12), ("_p11", RtTelemetryP11),
                                  ("_p10", RtTelemetryP10), ("_p9", RtTelemetryP9),
                                  ("_p8", RtTelemetryP8), ("_p7", RtTelemetryP7),
                                  ("_p6", RtTelemetryP6), ("_p5", RtTelemetryP5),
                                  ("_p4", RtTelemetryP4),
                                  ("_p2", RtTelemetryP2),
                                  ("_ex", RtTelemetryEx), ("", RtTelemetry)):
            self._poll_view = getattr(self._lib, "rt_engine_poll_latest_view" + suffix, None)
            if self._poll_view:
                self._telemetry = telemetry()
                break
        self._reset_sweep()
        self._tracks = (RtTrackInfo * RT_MAX_TRACKS)()
        self._flows = (RtFlowVec * RT_MAX_FLOW_VECTORS)()
        self._track_count = c_int32()
        self._flow_count = c_int32()
        self._view = RtFrameView()
        self._packet = RtPacketView()
        self.packet_ended = False
        self.view_ended = False
        self._borrowed = None
        if audio_source not in {"auto", "wasapi", "synthetic", "off"}:
            raise ValueError("audio_source must be auto, wasapi, synthetic or off")
        if not isinstance(audio_mute, bool):
            raise ValueError("audio_mute must be a boolean")
        model_bytes = os.fsencode(str(model_path))
        args = (model_bytes, int(width), int(height), int(capacity), int(bool(render_annotations)))
        if not 0 <= gpu_id <= 2**31 - 1 or not 0 <= threads <= 2**31 - 1:
            raise ValueError("gpu_id and threads must be non-negative int32 values")
        if depth_model or ep != "auto" or gpu_id or not io_binding or threads:
            if not isinstance(self._telemetry, RtTelemetryP6):
                raise CppCoreError("EP and depth configuration require the P6 DLL")
            handle = self._lib.rt_engine_create_p6(
                *args, os.fsencode(ep), gpu_id, int(io_binding), threads, os.fsencode(depth_model or "")
            )
        else:
            handle = self._lib.rt_engine_create(*args)
        if not handle:
            raise CppCoreError(self._last_error(None) or "rt_engine_create failed")
        self._handle = handle
        self.width = int(width)
        self.height = int(height)
        self.capacity = int(capacity)
        try:
            self.configure_p20(case_store, gpu_async)
            if self.supports_detect_interval:
                self.set_detect_interval(detect_interval)
            elif detect_interval != 1:
                raise CppCoreUnsupportedError("Detection interval requires the P21 DLL")
            if self.supports_gpu_preprocess:
                self.configure_gpu_preprocess(gpu_preprocess)
            elif gpu_preprocess != "auto":
                raise CppCoreUnsupportedError("GPU preprocessing configuration requires the P19 DLL")
            if srtp_key:
                self.configure_srtp(srtp_key)
            if hasattr(self._lib, "rt_engine_set_vascular_enhancement"):
                self.set_vascular_enhancement(enhance_vascular)
            elif enhance_vascular != "auto":
                raise CppCoreUnsupportedError("Vascular enhancement requires the P17 DLL")
            if isinstance(self._telemetry, RtTelemetryP16):
                self.configure_av9(rtsp_timeout_sec, shm_sink)
            elif rtsp_timeout_sec != 15 or shm_sink:
                raise CppCoreUnsupportedError("AV9 configuration requires the P16 DLL")
            if isinstance(self._telemetry, RtTelemetryP15):
                self.configure_av8(rtsp_auth, clip_dir)
            elif rtsp_auth or clip_dir:
                raise CppCoreUnsupportedError("AV8 configuration requires the P15 DLL")
            if self.supports_safety_first or not self._safety_first:
                self.configure_safety_first(self._safety_first)
            if self.supports_specular_restore or not specular_restore:
                self.configure_specular_restore(specular_restore)
            if optics_enabled or optics_strength != 0.7:
                self.configure_optics(optics_enabled, optics_strength)
            if igtl_port:
                self.configure_igtl(igtl_port)
            if isinstance(self._telemetry, RtTelemetryP14):
                self.configure_p14(rtsp_port, yuv_simd, aux_video, log_file)
            elif rtsp_port or not yuv_simd or aux_video or log_file:
                raise CppCoreError("AV7 configuration requires the P14 DLL")
            if isinstance(self._telemetry, RtTelemetryP13):
                self.configure_p13(simd_enabled, async_media, rtcp_port)
            elif (simd_enabled, async_media, rtcp_port) != (True, True, 0):
                raise CppCoreError("AV6 configuration requires the P13 DLL")
            if isinstance(self._telemetry, RtTelemetryP12):
                self.configure_p12(pip_zoom, rtp_dst, sdp_out)
            elif pip_zoom is not None or rtp_dst or sdp_out:
                raise CppCoreError("AV5 configuration requires the P12 DLL")
            self.configure_p23(kalman_track, fec_group)
            self.configure_p24(fused_frontend)
            if self.supports_visual_modes:
                self.configure_p25(privacy_mode, hud_style)
            elif privacy_mode != "vignette" or hud_style != "precision":
                raise CppCoreUnsupportedError("Privacy mask and HUD configuration require the P25 DLL")
            if self.supports_hud_overlays:
                self.configure_p26(hud_trail, hud_radar)
            elif not hud_trail or not hud_radar:
                raise CppCoreUnsupportedError("HUD trail and radar configuration require the P26 DLL")
            if isinstance(self._telemetry, RtTelemetryP11):
                self.configure_p11(clock_domain, burn_osd, live_loop, io_timeout_ms)
            elif (clock_domain, burn_osd, live_loop, io_timeout_ms) != ("auto", False, False, 2000):
                raise CppCoreError("AV4 configuration requires the P11 DLL")
            if isinstance(self._telemetry, RtTelemetryP10):
                self.configure_audio(audio_source, audio_mute)
            elif audio_source != "auto" or audio_mute:
                raise CppCoreError("Audio configuration requires the P10 DLL")
            if stream_codec is not None:
                self.set_stream_codec(stream_codec)
            if demuxer is not None or record_mp4_path is not None:
                self.configure_media("ffmpeg" if demuxer is None else demuxer, record_mp4_path)
            # Explicit configuration (including the web gateway's default auto)
            # must never silently fall back to an unmasked legacy DLL.
            if phi_mask is not None or mine_dir is not None:
                if not isinstance(self._telemetry, RtTelemetryP7):
                    raise CppCoreError("Privacy configuration requires the P7 DLL")
                mode = "auto" if phi_mask is None else phi_mask
                self._check(self._lib.rt_engine_configure_p7(
                    handle, mode.encode(), os.fsencode(mine_dir or "")), "rt_engine_configure_p7")
            if jpeg_quality != 75:
                self.set_jpeg_quality(jpeg_quality)
            if seg_model is not None or latency_target_ms != 120.0:
                self.configure_stage2(seg_model, latency_target_ms)
            if camera_intrinsics is not None:
                self.configure_camera_intrinsics(*camera_intrinsics)
            if forceps_span_mm != 7.0:
                if not isinstance(self._telemetry, RtTelemetryP5):
                    raise CppCoreError("Forceps calibration requires the P5 DLL")
                self._check(self._lib.rt_engine_set_forceps_span_mm(handle, forceps_span_mm),
                            "rt_engine_set_forceps_span_mm")
        except Exception:
            self.destroy()
            raise

    @classmethod
    def create(
        cls,
        model_path,
        width,
        height,
        capacity=4,
        render_annotations=True,
        dll_path=None,
        jpeg_quality=75,
        seg_model=None,
        latency_target_ms=120.0,
        forceps_span_mm=7.0,
        depth_model=None,
        ep="auto",
        gpu_id=0,
        io_binding=True,
        threads=0,
        phi_mask=None,
        mine_dir=None,
        demuxer=None,
        record_mp4_path=None,
        stream_codec=None,
        audio_source="auto",
        audio_mute=False,
        clock_domain="auto",
        burn_osd=False,
        live_loop=False,
        io_timeout_ms=2000,
        pip_zoom=None,
        rtp_dst="",
        sdp_out="",
        simd_enabled=True,
        async_media=True,
        rtcp_port=0,
        rtsp_port=0,
        yuv_simd=True,
        aux_video="",
        log_file="",
        rtsp_auth="",
        clip_dir="",
        rtsp_timeout_sec=15,
        shm_sink="",
        enhance_vascular="auto",
        srtp_key="",
        gpu_preprocess="auto",
        case_store=None,
        gpu_async=True,
        detect_interval=1,
        kalman_track=1,
        fec_group=0,
        fused_frontend=True,
        privacy_mode="vignette",
        hud_style="precision",
        hud_trail=True,
        hud_radar=True,
        camera_intrinsics=None,
        igtl_port=0,
        optics_enabled=False,
        optics_strength=0.7,
        specular_restore=True,
        safety_first=True,
    ):
        return cls(model_path, width, height, capacity, render_annotations, dll_path,
                   jpeg_quality, seg_model, latency_target_ms, forceps_span_mm,
                   depth_model, ep, gpu_id, io_binding, threads, phi_mask, mine_dir,
                   demuxer, record_mp4_path, stream_codec, audio_source, audio_mute,
                   clock_domain, burn_osd, live_loop, io_timeout_ms, pip_zoom, rtp_dst, sdp_out,
                   simd_enabled, async_media, rtcp_port, rtsp_port, yuv_simd, aux_video, log_file,
                   rtsp_auth, clip_dir, rtsp_timeout_sec, shm_sink, enhance_vascular, srtp_key,
                   gpu_preprocess, case_store, gpu_async, detect_interval, kalman_track, fec_group, fused_frontend,
                   privacy_mode, hud_style, hud_trail, hud_radar, camera_intrinsics, igtl_port,
                   optics_enabled, optics_strength, specular_restore, safety_first)

    def _reset_sweep(self):
        # The borrowed view persists across starts, before the next frame is polled.
        if isinstance(self._telemetry, RtTelemetryP28):
            for key, value in AV21_IDLE.items():
                setattr(self._telemetry, key, value)

        if isinstance(self._telemetry, RtTelemetryP29):
            for key in AV22_FIELDS:
                setattr(self._telemetry, key, 0)

        if isinstance(self._telemetry, RtTelemetryP30):
            for key in AV23_FIELDS:
                setattr(self._telemetry, key, 0)

        if isinstance(self._telemetry, RtTelemetryP31):
            self._telemetry.vascular_density_index = -1
            self._telemetry.frangi_roi_ms = 0

        if isinstance(self._telemetry, RtTelemetryP32):
            for key, _ in RtTelemetryP32._fields_[:-1]:
                setattr(self._telemetry, key, 0)
            self._telemetry.bbps_score = -1
            self._telemetry.memory = RtLesionMemory()

        if isinstance(self._telemetry, RtTelemetryP33):
            for key in AV26_FIELDS:
                setattr(self._telemetry, key, 0)

        if isinstance(self._telemetry, RtTelemetryP34):
            for key, value in AV27_IDLE.items():
                setattr(self._telemetry, key, value)

        if isinstance(self._telemetry, RtTelemetryP35):
            for key, value in AV28_IDLE.items():
                setattr(self._telemetry, key, value)

        if isinstance(self._telemetry, RtTelemetryP36):
            for key, value in AV29_IDLE.items():
                setattr(self._telemetry, key, -1 if value is None else value)

        if isinstance(self._telemetry, RtTelemetryP37):
            for key in AV30_FIELDS:
                setattr(self._telemetry, key, 0)

        if isinstance(self._telemetry, RtTelemetryP38):
            for key in AV31_FIELDS:
                setattr(self._telemetry, key, 0)

        if isinstance(self._telemetry, RtTelemetryP39):
            for key, value in AV32_IDLE.items():
                setattr(self._telemetry, key, value)
            self._telemetry.boundary_reserved = 0

        if isinstance(self._telemetry, RtTelemetryP40):
            for key, value in AV33_IDLE.items():
                setattr(self._telemetry, key, value)

        if isinstance(self._telemetry, RtTelemetryP41):
            self._telemetry.safety_first_active = self._safety_first
            self._telemetry.active_lesion_count = self._telemetry.small_lesion_rescued_count = 0
            self._telemetry.tracker_reserved = 0

    @property
    def supports_safety_first(self):
        return hasattr(self._lib, "rt_engine_configure_safety_first")

    def configure_safety_first(self, enabled):
        enabled = _normalize_hud_toggle("safety_first", enabled)
        with self._lock:
            if not self.supports_safety_first:
                raise CppCoreUnsupportedError("Safety-First requires the P41 DLL")
            self._check(self._lib.rt_engine_configure_safety_first(self._require_handle(), enabled),
                        "rt_engine_configure_safety_first")
            self._safety_first = enabled

    def av34_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP41):
                raise CppCoreUnsupportedError("Multi-lesion tracking requires the P41 DLL")
            return self._telemetry.av34_dict()

    def av33_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP40):
                raise CppCoreUnsupportedError("Odometry requires the P40 DLL")
            return self._telemetry.av33_dict()

    def av32_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP39):
                raise CppCoreUnsupportedError("Boundary uncertainty requires the P39 DLL")
            return self._telemetry.av32_dict()

    def configure_boundary_adaptation(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("boundary adaptation must be boolean")
        with self._lock:
            name = "rt_engine_configure_boundary_adaptation"
            if not hasattr(self._lib, name):
                raise CppCoreUnsupportedError("Boundary adaptation requires the P39 DLL")
            self._check(getattr(self._lib, name)(self._require_handle(), enabled), name)

    def configure_odom_damping(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("odometry damping must be boolean")
        with self._lock:
            name = "rt_engine_configure_odom_damping"
            if not hasattr(self._lib, name):
                raise CppCoreUnsupportedError("Odometry damping requires the P40 DLL")
            self._check(getattr(self._lib, name)(self._require_handle(), enabled), name)

    def av31_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP38):
                raise CppCoreUnsupportedError("Specular restoration requires the P38 DLL")
            return self._telemetry.av31_dict()

    @property
    def supports_specular_restore(self):
        return hasattr(self._lib, "rt_engine_configure_specular_restore")

    def configure_specular_restore(self, enabled):
        enabled = _normalize_hud_toggle("specular_restore", enabled)
        with self._lock:
            if not self.supports_specular_restore:
                raise CppCoreUnsupportedError("Specular restoration requires the P38 DLL")
            self._check(self._lib.rt_engine_configure_specular_restore(self._require_handle(), enabled),
                        "rt_engine_configure_specular_restore")

    def av30_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP37):
                raise CppCoreUnsupportedError("Lumen mosaic requires the P37 DLL")
            return self._telemetry.av30_dict()

    def configure_lumen_mt(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("lumen_mt must be boolean")
        with self._lock:
            name = "rt_engine_configure_lumen_mt"
            if not hasattr(self._lib, name):
                raise CppCoreUnsupportedError("Exposure filtering requires the P37 DLL")
            self._check(getattr(self._lib, name)(self._require_handle(), enabled), name)

    def av29_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP36):
                raise CppCoreUnsupportedError("Instrument telemetry requires the P36 DLL")
            return self._telemetry.av29_dict()

    def configure_instrument_guard(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("instrument_guard must be boolean")
        with self._lock:
            name = "rt_engine_configure_instrument_guard"
            if not hasattr(self._lib, name):
                raise CppCoreUnsupportedError("Instrument guard requires the P36 DLL")
            self._check(getattr(self._lib, name)(self._require_handle(), enabled), name)

    def av28_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP35):
                raise CppCoreUnsupportedError("Workflow telemetry requires the P35 DLL")
            return self._telemetry.av28_dict()

    def photodoc(self):
        return self._clinical_json("rt_engine_get_photodoc_json")

    def reset_photodoc(self):
        with self._lock:
            function = self._clinical_function("rt_engine_reset_photodoc")
            self._check(function(self._require_handle()), "rt_engine_reset_photodoc")
            if isinstance(self._telemetry, RtTelemetryP35):
                self._telemetry.autodoc_captured_count = 0

    @property
    def supports_optics(self):
        return isinstance(self._telemetry, RtTelemetryP34) and hasattr(self._lib, "rt_engine_configure_optics")

    def configure_optics(self, enabled, strength=0.7):
        _validate_optics(enabled, strength)
        with self._lock:
            if not self.supports_optics:
                raise CppCoreUnsupportedError("Optical compensation requires the P34 DLL")
            self._check(self._lib.rt_engine_configure_optics(self._require_handle(), enabled, strength),
                        "rt_engine_configure_optics")

    def av27_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP34):
                raise CppCoreUnsupportedError("AV27 telemetry requires the P34 DLL")
            return self._telemetry.av27_dict()

    def av26_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP33):
                raise CppCoreUnsupportedError("OpenIGTLink telemetry requires the P33 DLL")
            return self._telemetry.av26_dict()

    def configure_igtl(self, port=18944):
        _validate_igtl_port(port)
        with self._lock:
            configure = getattr(self._lib, "rt_engine_configure_igtl", None)
            if configure is None:
                raise CppCoreUnsupportedError("OpenIGTLink requires the P33 DLL")
            self._check(configure(self._require_handle(), port), "rt_engine_configure_igtl")

    def av25_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP32):
                raise CppCoreUnsupportedError("AV25 telemetry requires the P32 DLL")
            return self._telemetry.av25_dict()

    def av24_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP31):
                raise CppCoreUnsupportedError("AV24 telemetry requires the P31 DLL")
            return self._telemetry.av24_dict()

    def av23_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP30):
                raise CppCoreUnsupportedError("AV23 telemetry requires the P30 DLL")
            return self._telemetry.av23_dict()

    def av22_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP29):
                raise CppCoreUnsupportedError("AV22 telemetry requires the P29 DLL")
            return self._telemetry.av22_dict()

    def av21_telemetry(self):
        """Read the last polled sweep estimate without advancing either cursor."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP28):
                raise CppCoreUnsupportedError("AV21 telemetry requires the P28 DLL")
            return self._telemetry.av21_dict()

    def av20_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP27):
                raise CppCoreUnsupportedError("AV20 telemetry requires the P27 DLL")
            return self._telemetry.av20_dict()

    @property
    def supports_hud_overlays(self):
        return hasattr(self._lib, "rt_engine_configure_p26")

    def configure_p26(self, hud_trail=_UNCHANGED, hud_radar=_UNCHANGED):
        """Set HUD overlays before start or live, leaving omitted flags unchanged."""
        trail = -1 if hud_trail is _UNCHANGED else int(_normalize_hud_toggle("hud_trail", hud_trail))
        radar = -1 if hud_radar is _UNCHANGED else int(_normalize_hud_toggle("hud_radar", hud_radar))
        with self._lock:
            if not self.supports_hud_overlays:
                raise CppCoreUnsupportedError("HUD trail and radar configuration require the P26 DLL")
            return self._check(self._lib.rt_engine_configure_p26(self._require_handle(), trail, radar),
                               "rt_engine_configure_p26")

    def av19_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP26):
                raise CppCoreUnsupportedError("AV19 telemetry requires the P26 DLL")
            return self._telemetry.av19_dict()

    @property
    def supports_visual_modes(self):
        return hasattr(self._lib, "rt_engine_configure_p25")

    def configure_p25(self, privacy_mode=_UNCHANGED, hud_style=_UNCHANGED):
        """Set either or both output modes before start or live; leave omitted modes unchanged."""
        privacy, hud = _visual_mode_codes(privacy_mode, hud_style)
        with self._lock:
            if not self.supports_visual_modes:
                raise CppCoreUnsupportedError("Privacy mask and HUD configuration require the P25 DLL")
            return self._check(self._lib.rt_engine_configure_p25(self._require_handle(), privacy, hud),
                               "rt_engine_configure_p25")

    def av18_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP25):
                raise CppCoreUnsupportedError("AV18 telemetry requires the P25 DLL")
            return self._telemetry.av18_dict()

    def configure_p24(self, fused_frontend=True):
        """Select fused grayscale generation and tracker reuse before start."""
        _validate_fused_frontend(fused_frontend)
        with self._lock:
            handle = self._require_handle()
            function = getattr(self._lib, "rt_engine_configure_p24", None)
            if function is None:
                if not fused_frontend:
                    raise CppCoreUnsupportedError("Front-end configuration requires the P24 DLL")
                return RT_RC_OK
            return self._check(function(handle, int(fused_frontend)), "rt_engine_configure_p24")

    def av17_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP24):
                raise CppCoreUnsupportedError("AV17 telemetry requires the P24 DLL")
            return self._telemetry.av17_dict()

    def configure_p23(self, kalman_track=1, fec_group=0):
        """Configure native tracking and optional RTP parity before start."""
        _validate_av16_config(kalman_track, fec_group)
        with self._lock:
            handle = self._require_handle()
            function = getattr(self._lib, "rt_engine_configure_p23", None)
            if function is None:
                if kalman_track != 1 or fec_group:
                    raise CppCoreUnsupportedError("Kalman and FEC configuration require the P23 DLL")
                return RT_RC_OK
            return self._check(function(handle, kalman_track, fec_group), "rt_engine_configure_p23")

    def av16_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP23):
                raise CppCoreUnsupportedError("AV16 telemetry requires the P23 DLL")
            return self._telemetry.av16_dict()

    @property
    def supports_detect_interval(self):
        return hasattr(self._lib, "rt_engine_set_detect_interval")

    def set_detect_interval(self, interval):
        """Set the detector cadence before starting or on a live stream."""
        interval = _normalize_detect_interval(interval)
        with self._lock:
            function = getattr(self._lib, "rt_engine_set_detect_interval", None)
            if function is None:
                raise CppCoreUnsupportedError("Detection interval requires the P21 DLL")
            return self._check(function(self._require_handle(), 0 if interval == "auto" else interval),
                               "rt_engine_set_detect_interval")

    def av15_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP22):
                raise CppCoreUnsupportedError("AV15 telemetry requires the P22 DLL")
            return self._telemetry.av15_dict()

    def av14_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP21):
                raise CppCoreUnsupportedError("AV14 telemetry requires the P21 DLL")
            return self._telemetry.av14_dict()

    def configure_p20(self, case_store=None, gpu_async=True):
        _validate_av13_config(case_store, gpu_async)
        with self._lock:
            handle = self._require_handle()
            function = getattr(self._lib, "rt_engine_configure_p20", None)
            if function is None:
                if case_store is not None or not gpu_async:
                    raise CppCoreUnsupportedError("Case store and GPU transfer configuration require the P20 DLL")
                return RT_RC_OK
            path = os.fsencode(case_store) if case_store is not None else None
            rc = self._check(function(handle, path, int(gpu_async)), "rt_engine_configure_p20")
            self._dicom_dir = Path(case_store or "data/cases_catalog.jsonl").absolute().parent / "dicoms"
            return rc

    def av13_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP20):
                raise CppCoreUnsupportedError("AV13 telemetry requires the P20 DLL")
            return self._telemetry.av13_dict()

    @property
    def supports_gpu_preprocess(self):
        return hasattr(self._lib, "rt_engine_configure_gpu_preprocess")

    def configure_gpu_preprocess(self, mode="auto"):
        """Configure preprocessing while stopped; auto tolerates legacy DLLs."""
        _validate_gpu_preprocess(mode)
        with self._lock:
            handle = self._require_handle()
            function = getattr(self._lib, "rt_engine_configure_gpu_preprocess", None)
            if function is None:
                if mode == "auto":
                    return RT_RC_OK
                raise CppCoreUnsupportedError("GPU preprocessing configuration requires the P19 DLL")
            return self._check(function(handle, mode.encode("ascii")), "rt_engine_configure_gpu_preprocess")

    def av12_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP19):
                raise CppCoreUnsupportedError("AV12 telemetry requires the P19 DLL")
            return self._telemetry.av12_dict()

    def configure_srtp(self, key=""):
        """Set the RTP key while stopped; never log or echo key material."""
        _validate_srtp_key(key)
        with self._lock:
            function = getattr(self._lib, "rt_engine_configure_srtp", None)
            if function is None:
                raise CppCoreUnsupportedError("SRTP requires the P18 DLL")
            return self._check(function(self._require_handle(), key.encode("ascii")),
                               "rt_engine_configure_srtp")

    def av11_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP18):
                raise CppCoreUnsupportedError("AV11 telemetry requires the P18 DLL")
            return self._telemetry.av11_dict()

    @property
    def supports_vascular_enhancement(self):
        return hasattr(self._lib, "rt_engine_set_vascular_enhancement")

    def set_vascular_enhancement(self, mode):
        """Change output-only vascular enhancement at the next frame boundary."""
        _validate_enhance_vascular(mode)
        with self._lock:
            function = getattr(self._lib, "rt_engine_set_vascular_enhancement", None)
            if function is None:
                raise CppCoreUnsupportedError("Vascular enhancement requires the P17 DLL")
            return self._check(function(self._require_handle(), mode.encode("ascii")),
                               "rt_engine_set_vascular_enhancement")

    def get_hls_resource(self, name):
        """Copy one HLS resource under the engine lock; never expose native bytes.

        Not-ready manifests raise CppCoreStateError; invalid names or missing/
        expired segments raise CppCoreArgumentError (also a ValueError).
        """
        if not isinstance(name, str):
            raise ValueError("HLS resource name must be a string")
        leaf = name.removeprefix("high/") if name.startswith("high/") else name.removeprefix("low/")
        segment = leaf.startswith("seg_") and leaf.endswith(".m4s")
        digits = leaf[4:-4] if segment else ""
        segment = bool(digits) and len(digits) <= 20 and digits.isascii() and digits.isdecimal()
        if name != "master.m3u8" and leaf not in {"stream.m3u8", "init.mp4"} and not segment:
            raise ValueError("Invalid HLS resource name")
        with self._lock:
            function = getattr(self._lib, "rt_engine_get_hls_resource", None)
            if function is None:
                raise CppCoreUnsupportedError("HLS output requires the P17 DLL")
            view = RtPacketView()
            self._check(function(self._require_handle(), name.encode("ascii"), byref(view)),
                        "rt_engine_get_hls_resource")
            if view.size_bytes <= 0 or not view.data:
                raise CppCoreError("Native HLS resource is empty")
            return ctypes.string_at(view.data, view.size_bytes)

    def av10_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP17):
                raise CppCoreUnsupportedError("AV10 telemetry requires the P17 DLL")
            return self._telemetry.av10_dict()

    def configure_av9(self, rtsp_timeout_sec=15, shm_sink=""):
        """Configure the session watchdog and named video bus while stopped."""
        _validate_av9_config(rtsp_timeout_sec, shm_sink)
        with self._lock:
            function = getattr(self._lib, "rt_engine_configure_p16", None)
            if function is None:
                raise CppCoreUnsupportedError("AV9 configuration requires the P16 DLL")
            return self._check(function(self._require_handle(), rtsp_timeout_sec, shm_sink.encode("utf-8")),
                               "rt_engine_configure_p16")

    def av9_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP16):
                raise CppCoreUnsupportedError("AV9 telemetry requires the P16 DLL")
            return self._telemetry.av9_dict()

    def _av8_function(self, name):
        function = getattr(self._lib, name, None)
        if function is None:
            raise CppCoreUnsupportedError("AV8 control requires the P15 DLL")
        return function

    def configure_av8(self, rtsp_auth="", clip_dir=""):
        """Configure optional RTSP authentication and local event clips while stopped."""
        _validate_av8_config(rtsp_auth, clip_dir)
        with self._lock:
            return self._check(self._av8_function("rt_engine_configure_p15")(
                self._require_handle(), rtsp_auth.encode("utf-8"), os.fsencode(clip_dir)),
                "rt_engine_configure_p15")

    def update_runtime_config(self, **values):
        """Apply one complete validated masked update, without restarting the engine."""
        _validate_runtime_config(values)
        config = RtRuntimeConfig(mask=sum(RUNTIME_CONFIG_BITS[name] for name in values), **values)
        with self._lock:
            return self._check(self._av8_function("rt_engine_update_runtime_config")(
                self._require_handle(), byref(config)), "rt_engine_update_runtime_config")

    def trigger_event_clip(self):
        """Queue an event clip request; completion is reported by telemetry."""
        with self._lock:
            self._check(self._av8_function("rt_engine_trigger_event_clip")(
                self._require_handle()), "rt_engine_trigger_event_clip")
            return True

    def av8_telemetry(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP15):
                raise CppCoreUnsupportedError("AV8 telemetry requires the P15 DLL")
            return self._telemetry.av8_dict()

    def configure_p14(self, rtsp_port=0, yuv_simd=True, aux_video="", log_file=""):
        """Configure RTSP, YUV SIMD, auxiliary video and local logging while stopped."""
        _validate_av7_config(rtsp_port, yuv_simd, aux_video, log_file)
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP14):
                raise CppCoreError("AV7 configuration requires the P14 DLL")
            return self._check(self._lib.rt_engine_configure_p14(
                self._require_handle(), rtsp_port, int(yuv_simd), os.fsencode(aux_video),
                os.fsencode(log_file)), "rt_engine_configure_p14")

    def av7_telemetry(self):
        """Return the last P14 snapshot without consuming a frame or packet."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP14):
                raise CppCoreError("AV7 telemetry requires the P14 DLL")
            return self._telemetry.av7_dict()

    def configure_p13(self, simd_enabled=True, async_media=True, rtcp_port=0):
        """Configure SIMD OSD, asynchronous media and RTCP feedback while stopped."""
        _validate_av6_config(simd_enabled, async_media, rtcp_port)
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP13):
                raise CppCoreError("AV6 configuration requires the P13 DLL")
            return self._check(self._lib.rt_engine_configure_p13(
                self._require_handle(), int(simd_enabled), int(async_media), rtcp_port),
                "rt_engine_configure_p13")

    def av6_telemetry(self):
        """Return the last P13 snapshot without consuming a frame or packet."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP13):
                raise CppCoreError("AV6 telemetry requires the P13 DLL")
            return self._telemetry.av6_dict()

    def configure_p12(self, pip_zoom=None, rtp_dst="", sdp_out=""):
        """Configure PiP and optional RTP/SDP output while stopped."""
        _validate_av5_config(pip_zoom, rtp_dst, sdp_out)
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP12):
                raise CppCoreError("AV5 configuration requires the P12 DLL")
            return self._check(self._lib.rt_engine_configure_p12(
                self._require_handle(), -1 if pip_zoom is None else int(pip_zoom),
                rtp_dst.encode("utf-8"), os.fsencode(sdp_out)), "rt_engine_configure_p12")

    def health(self):
        """Copy thread-local borrowed native JSON under the handle lock."""
        with self._lock:
            function = getattr(self._lib, "rt_engine_get_health_json", None)
            if function is None:
                raise CppCoreError("Native health telemetry requires the P12 DLL")
            raw = function(self._require_handle())
            if not raw:
                raise CppCoreError("Native health telemetry is unavailable")
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise CppCoreError("Native health telemetry must be a JSON object")
            return value

    def av5_telemetry(self):
        """Return the last P12 frame snapshot without advancing a poll cursor."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP12):
                raise CppCoreError("AV5 telemetry requires the P12 DLL")
            return self._telemetry.av5_dict()

    def configure_p11(self, clock_domain="auto", burn_osd=False, live_loop=False, io_timeout_ms=2000):
        """Configure output-only OSD and the media clock while stopped."""
        if clock_domain not in {"auto", "file", "live"}:
            raise ValueError("clock_domain must be auto, file or live")
        if not isinstance(burn_osd, bool) or not isinstance(live_loop, bool):
            raise ValueError("burn_osd and live_loop must be booleans")
        if isinstance(io_timeout_ms, bool) or not isinstance(io_timeout_ms, int) or not 1 <= io_timeout_ms <= 60000:
            raise ValueError("io_timeout_ms must be an integer in 1..60000")
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP11):
                raise CppCoreError("AV4 configuration requires the P11 DLL")
            return self._check(self._lib.rt_engine_configure_p11(
                self._require_handle(), clock_domain.encode("ascii"), int(burn_osd), int(live_loop),
                io_timeout_ms), "rt_engine_configure_p11")

    def _clinical_function(self, name):
        function = getattr(self._lib, name, None)
        if function is None:
            version = "P35" if "photodoc" in name else "P30"
            raise CppCoreUnsupportedError(f"{name} requires the {version} DLL")
        return function

    def configure_camera_intrinsics(self, fx, fy, cx, cy, k1, k2, working_dist_mm):
        values = (fx, fy, cx, cy, k1, k2, working_dist_mm)
        if not all(math.isfinite(v) for v in values) or (any(values) and min(fx, fy, working_dist_mm) <= 0):
            raise ValueError("Camera requires finite intrinsics and positive focal lengths and distance")
        with self._lock:
            name = "rt_engine_configure_camera_intrinsics"
            self._check(self._clinical_function(name)(self._require_handle(), *values), name)

    def export_dicom_sr(self):
        with self._lock:
            size = c_uint32()
            data = self._clinical_function("rt_engine_get_dicom_sr")(self._require_handle(), byref(size))
            if not data or not size.value:
                raise CppCoreStateError("DICOM SR export requires a frame")
            return ctypes.string_at(data, size.value)

    def export_bundle(self):
        with self._lock:
            size = c_uint32()
            data = self._clinical_function("rt_engine_get_clinical_bundle")(self._require_handle(), byref(size))
            if not data or not size.value:
                raise CppCoreStateError("Clinical bundle export requires a frame")
            return ctypes.string_at(data, size.value)

    def _clinical_json(self, name):
        with self._lock:
            raw = self._clinical_function(name)(self._require_handle())
            if not raw:
                raise CppCoreStateError("Clinical snapshot unavailable")
            return json.loads(raw)

    def export_fhir(self):
        return self._clinical_json("rt_engine_get_fhir_bundle_json")

    def verify_audit(self):
        return self._clinical_json("rt_engine_get_audit_verify_json")

    def export_dicom_sc(self):
        """Return the cached, OSD-composited research Secondary Capture dataset."""
        with self._lock:
            function = getattr(self._lib, "rt_engine_export_dicom_sc", None)
            if function is None:
                raise CppCoreError("DICOM Secondary Capture requires the P11 DLL")
            handle = self._require_handle()
            directory = self._dicom_dir
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=directory, prefix="keyframe_", suffix=".dcm", delete=False) as output:
                path = Path(output.name)
            saved = False
            try:
                self._check(function(handle, os.fsencode(path)), "rt_engine_export_dicom_sc")
                # The native writer records this exact path. Check after export so
                # a concurrent first case creation cannot lose its keyframe.
                saved = directory is not None
                if saved and self.health()["total_cases_count"] == 0:
                    saved = False
                return path.read_bytes()
            finally:
                if not saved:
                    path.unlink(missing_ok=True)

    def configure_audio(self, audio_source="auto", audio_mute=False):
        """Configure capture and cues; RTAV transports synthesized cues only."""
        if audio_source not in {"auto", "wasapi", "synthetic", "off"}:
            raise ValueError("audio_source must be auto, wasapi, synthetic or off")
        if not isinstance(audio_mute, bool):
            raise ValueError("audio_mute must be a boolean")
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP10):
                raise CppCoreError("Audio configuration requires the P10 DLL")
            return self._check(self._lib.rt_engine_configure_audio(
                self._require_handle(), audio_source.encode("ascii"), int(audio_mute)),
                "rt_engine_configure_audio")

    def set_audio_muted(self, muted):
        """Mute native acoustic cues without restarting capture or video."""
        if not isinstance(muted, bool):
            raise ValueError("muted must be a boolean")
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP10):
                raise CppCoreError("Audio mute control requires the P10 DLL")
            return self._check(self._lib.rt_engine_set_audio_muted(
                self._require_handle(), int(muted)), "rt_engine_set_audio_muted")

    def audio_telemetry(self):
        """Return the last P10 snapshot; synthetic replay does not measure hardware drift."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP10):
                raise CppCoreError("Audio telemetry requires the P10 DLL")
            return self._telemetry.audio_dict()

    def configure_media(self, demuxer="ffmpeg", record_mp4_path=None):
        """Configure while stopped; new native engines default to FFmpeg without a call."""
        if demuxer not in {"ffmpeg", "opencv"}:
            raise ValueError("demuxer must be ffmpeg or opencv")
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP8):
                raise CppCoreError("Media configuration requires the P8 DLL")
            return self._check(self._lib.rt_engine_configure_media(
                self._require_handle(), demuxer.encode("ascii"), os.fsencode(record_mp4_path or "")),
                "rt_engine_configure_media")

    def set_stream_codec(self, stream_codec):
        """Select H.264 RTAV or MJPEG RTFR, including during playback."""
        if stream_codec not in {"h264", "mjpeg"}:
            raise ValueError("stream_codec must be h264 or mjpeg")
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP9):
                raise CppCoreError("Stream configuration requires the P9 DLL")
            return self._check(self._lib.rt_engine_set_stream_codec(
                self._require_handle(), stream_codec.encode("ascii")), "rt_engine_set_stream_codec")

    def request_keyframe(self):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP9):
                raise CppCoreError("Keyframe control requires the P9 DLL")
            return self._check(self._lib.rt_engine_request_keyframe(
                self._require_handle()), "rt_engine_request_keyframe")

    def stream_telemetry(self):
        """Return the last polled P9 stream snapshot without changing the view cursor."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP9):
                raise CppCoreError("Stream telemetry requires the P9 DLL")
            return self._telemetry.stream_dict()

    def media_telemetry(self):
        """Return the last P8 snapshot; poll the view after EOF/stop for drained totals."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP8):
                raise CppCoreError("Media telemetry requires the P8 DLL")
            return self._telemetry.media_dict()

    def mining_stats(self):
        """Completed, dropped and failed cases. Call after stop for drained totals."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP7):
                raise CppCoreError("Mining statistics require the P7 DLL")
            values = [c_int32() for _ in range(3)]
            self._check(self._lib.rt_engine_mining_stats(
                self._require_handle(), *(byref(v) for v in values)), "rt_engine_mining_stats")
            return tuple(v.value for v in values)

    def configure_stage2(self, seg_model=None, latency_target_ms=120.0):
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP2):
                raise CppCoreError("Stage 2 configuration requires the P2 DLL")
            return self._check(self._lib.rt_engine_configure_stage2(
                self._require_handle(), os.fsencode(seg_model or ""), latency_target_ms),
                "rt_engine_configure_stage2")

    def inject_forceps_span_px(self, pixels):
        """Supply one replay measurement for the next paused step."""
        with self._lock:
            if not isinstance(self._telemetry, RtTelemetryP5):
                raise CppCoreError("Forceps calibration requires the P5 DLL")
            return self._check(self._lib.rt_engine_inject_forceps_span_px(
                self._require_handle(), pixels), "rt_engine_inject_forceps_span_px")

    @property
    def alive(self):
        return self._handle is not None

    def _require_handle(self):
        if self._handle is None:
            raise CppCoreError("engine has been destroyed")
        return self._handle

    def _last_error(self, handle):
        try:
            raw = self._lib.rt_engine_last_error(handle)
        except Exception:
            return ""
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _check(self, rc, action):
        if rc < 0:
            error = CppCoreArgumentError if rc == RT_RC_ERR_ARGUMENT else CppCoreStateError if rc == RT_RC_ERR_STATE else CppCoreError
            raise error(f"{action} failed ({rc}): {self._last_error(self._handle)}")
        return rc

    @property
    def active_ep(self):
        with self._lock:
            ep = self._lib.rt_engine_active_ep(self._require_handle())
            return ep.decode("ascii") if ep else None

    @property
    def ep_device_label(self):
        if not isinstance(self._telemetry, RtTelemetryP6):
            return None
        with self._lock:
            label = self._lib.rt_engine_ep_device_label(self._require_handle())
            return label.decode("ascii") if label else None

    def set_jpeg_quality(self, quality):
        if not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be in [1, 100]")
        with self._lock:
            return self._check(
                self._lib.rt_engine_set_jpeg_quality(self._require_handle(), quality),
                "rt_engine_set_jpeg_quality",
            )

    def set_optical_modality(self, mode):
        mode = str(mode).strip().lower()
        if mode not in {"auto", "wli", "nbi"}:
            raise ValueError("optical modality must be auto, wli or nbi")
        function = getattr(self._lib, "rt_engine_set_optical_modality_mode", None)
        if function is None:
            raise CppCoreError("rt_core.dll does not expose optical modality routing")
        with self._lock:
            return self._check(
                function(self._require_handle(), os.fsencode(mode)),
                "rt_engine_set_optical_modality_mode",
            )

    def configure_polyp_memory(self, enabled=True, lost_frames=8):
        if type(enabled) is not bool or type(lost_frames) is not int or not 1 <= lost_frames < 2**31:
            raise ValueError("expected a boolean and a positive int32 loss threshold")
        with self._lock:
            name = "rt_engine_configure_polyp_memory"
            configure = getattr(self._lib, name, None)
            if configure is None:
                raise CppCoreUnsupportedError("polyp memory requires the P32 DLL")
            self._check(configure(self._require_handle(), int(enabled), lost_frames), name)

    def configure_watchdog(self, timeout_ms=150, stall_frames=0):
        if (type(timeout_ms) is not int or not 1 <= timeout_ms <= 60000 or
                type(stall_frames) is not int or not 0 <= stall_frames <= 2**31 - 1):
            raise ValueError("invalid watchdog timeout or stall window")
        with self._lock:
            configure = getattr(self._lib, "rt_engine_configure_watchdog", None)
            if configure is None:
                raise CppCoreUnsupportedError("watchdog requires the P29 DLL")
            self._check(configure(self._require_handle(), timeout_ms, stall_frames), "rt_engine_configure_watchdog")

    def export_chrome_trace(self):
        with self._lock:
            function = getattr(self._lib, "rt_engine_get_chrome_trace_json", None)
            if function is None:
                return '{"traceEvents":[]}'
            trace = function(self._require_handle())
            if not trace:
                raise CppCoreError("Chrome trace export failed")
            return trace.decode("utf-8")

    def export_perfetto_trace(self, path=None):
        """Return the current Chrome Trace JSON, or export it to a local path."""
        with self._lock:
            handle = self._require_handle()
            if path is not None:
                function = getattr(self._lib, "rt_engine_export_perfetto_trace", None)
                if function is None:
                    raise CppCoreError("rt_core.dll does not expose Perfetto export")
                self._check(function(handle, os.fsencode(str(path))),
                            "rt_engine_export_perfetto_trace")
            function = getattr(self._lib, "rt_engine_get_perfetto_trace_json", None)
            if function is None:
                return '{"traceEvents":[],"displayTimeUnit":"ms"}'
            raw = function(handle)
            return raw.decode("utf-8", errors="replace") if raw else (
                '{"traceEvents":[],"displayTimeUnit":"ms"}'
            )

    def get_perfetto_trace_json(self):
        return self.export_perfetto_trace()

    def set_model(self, model_path):
        """Replace the session while stopped or paused, without rewinding video."""
        with self._lock:
            return self._check(
                self._lib.rt_engine_set_model(self._require_handle(), os.fsencode(model_path)),
                "rt_engine_set_model",
            )

    def start(self, video_path, model_path=None):
        with self._lock:
            handle = self._require_handle()
            if model_path is not None:
                self.set_model(model_path)
            self.packet_ended = False
            self.view_ended = False
            self._borrowed = None
            result = self._check(
                self._lib.rt_engine_start(handle, os.fsencode(str(video_path))),
                "rt_engine_start",
            )
            self._reset_sweep()
            return result

    def pause(self):
        with self._lock:
            return self._check(
                self._lib.rt_engine_pause(self._require_handle()), "rt_engine_pause"
            )

    def resume(self):
        with self._lock:
            return self._check(
                self._lib.rt_engine_resume(self._require_handle()), "rt_engine_resume"
            )

    def step(self):
        with self._lock:
            return self._check(
                self._lib.rt_engine_step(self._require_handle()), "rt_engine_step"
            )

    def step_async(self):
        """Step a paused engine, waiting for inference publication but not media."""
        with self._lock:
            function = getattr(self._lib, "rt_engine_step_async", None)
            if function is None:
                raise CppCoreError("Asynchronous stepping requires the P13 DLL")
            return self._check(function(self._require_handle()), "rt_engine_step_async")

    def stop(self):
        with self._lock:
            if self._handle is None:
                return RT_RC_OK
            return self._check(self._lib.rt_engine_stop(self._handle), "rt_engine_stop")

    def destroy(self):
        with self._lock:
            if self._handle is None:
                return
            self._borrowed = None
            handle = self._handle
            self._handle = None
            try:
                self._lib.rt_engine_stop(handle)
            finally:
                self._lib.rt_engine_destroy(handle)

    close = destroy

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.destroy()

    def poll_latest_packet(self) -> memoryview | None:
        """Borrow RTAV/RTFR until the next successful packet poll, start or destroy."""
        with self._lock:
            packet = self._packet
            rc = self._check(
                self._lib.rt_engine_poll_latest_packet(self._require_handle(), byref(packet)),
                "rt_engine_poll_latest_packet",
            )
            self.packet_ended = rc == RT_RC_ENDED
            if rc in (RT_RC_OK, RT_RC_ENDED):
                return None
            if (
                rc != RT_RC_NEW_FRAME
                or not packet.data
                or packet.header_bytes < 2
                or packet.jpeg_bytes < 4
                or packet.size_bytes != 8 + packet.header_bytes + packet.jpeg_bytes
            ):
                raise CppCoreError("invalid RTAV/RTFR packet layout")
            buffer = (c_uint8 * packet.size_bytes).from_address(ctypes.addressof(packet.data.contents))
            return memoryview(buffer).cast("B").toreadonly()

    def poll_latest_view(self):
        """Return the next frame or None when no new frame is published."""
        with self._lock:
            handle = self._require_handle()
            self._borrowed = None
            rc = self._poll_view(
                handle,
                byref(self._telemetry),
                self._tracks,
                RT_MAX_TRACKS,
                byref(self._track_count),
                self._flows,
                RT_MAX_FLOW_VECTORS,
                byref(self._flow_count),
                byref(self._view),
            )
            self.view_ended = rc == RT_RC_ENDED
            if rc in (RT_RC_OK, RT_RC_ENDED):
                return None
            if rc != RT_RC_NEW_FRAME:
                self._check(rc, "rt_engine_poll_latest_view")
            if not self._view.data:
                raise CppCoreError("rt_engine_poll_latest_view returned a null frame")
            expected = self.width * self.height * 3
            if (
                self._view.size_bytes != expected
                or self._view.stride_bytes != self.width * 3
            ):
                raise CppCoreError(
                    "rt_engine_poll_latest_view returned an unexpected frame layout"
                )
            frame = BorrowedFrame(
                self._view,
                self.width,
                self.height,
                self._telemetry.frame_index,
            )
            self._borrowed = frame
            return frame

    def telemetry(self):
        with self._lock:
            return self._telemetry

    def track_count(self):
        with self._lock:
            return int(self._track_count.value)

    def flow_count(self):
        with self._lock:
            return int(self._flow_count.value)

    def tracks(self, limit=None):
        with self._lock:
            count = int(self._track_count.value)
            if limit is not None:
                count = min(count, int(limit))
            return [self._tracks[index] for index in range(count)]

    def flow_vectors(self, limit=None):
        with self._lock:
            count = int(self._flow_count.value)
            if limit is not None:
                count = min(count, int(limit))
            return [self._flows[index] for index in range(count)]
