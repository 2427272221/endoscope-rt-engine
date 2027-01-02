"""FastAPI side-by-side comparison console for baseline FIFO and optimized ring buffer."""

import asyncio
import base64
import json
import math
import stat
import struct
import shutil
import subprocess
from datetime import datetime, timezone
from urllib.parse import quote
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort
import uvicorn

cv2.setNumThreads(1)
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.phi_masker import mask_phi
from engine.pipeline import (
    DEFAULT_MODEL,
    decode_detections,
    detect_roi_box,
    prepare_frame,
    probe_video,
)
from engine.cpp_bridge import (
    CppCoreEngine, CppCoreError, CppCoreStateError, CppCoreUnsupportedError, cpp_core_available,
    _validate_av5_config, _validate_av6_config, _validate_av7_config,
    _validate_av8_config, _validate_av9_config, _validate_runtime_config, _validate_srtp_key,
    _validate_gpu_preprocess, _validate_av13_config, _validate_enhance_vascular, _normalize_detect_interval,
    _validate_av16_config, _validate_fused_frontend, _visual_mode_codes, PRIVACY_MODES, HUD_STYLES, cases_json,
    _normalize_hud_toggle, AV12_FIELDS, AV13_FIELDS, AV14_FIELDS, AV15_FIELDS, AV16_FIELDS, AV17_FIELDS,
    AV18_FIELDS, AV19_FIELDS, AV20_FIELDS, AV21_FIELDS, AV21_IDLE, AV22_FIELDS, AV23_FIELDS, AV24_FIELDS, AV25_FIELDS, AV26_FIELDS, _validate_igtl_port,
    AV27_FIELDS, AV27_IDLE, AV28_FIELDS, AV28_IDLE, AV29_FIELDS, AV29_IDLE, AV30_FIELDS, AV30_IDLE,
    AV31_FIELDS, AV31_IDLE, AV32_FIELDS, AV32_IDLE, AV33_FIELDS, AV33_IDLE, AV34_FIELDS, AV34_IDLE, _validate_optics,
)
from engine.ring_buffer import OverwriteRingBuffer
from engine.tracker_analyzer import PolypTrackerAnalyzer

WEB_DIR = PROJECT_ROOT / "web"
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "data/test_videos"
HOST = "0.0.0.0"
PORT = 2001
TARGET_FPS = 25.0
RING_CAPACITY = 4
JPEG_QUALITY = 72
JOIN_TIMEOUT_SEC = 8.0
HEALTH_SCHEMA_VERSION = 41
OPTIONAL_TELEMETRY_FIELDS = (AV12_FIELDS + AV13_FIELDS + AV14_FIELDS + AV15_FIELDS + AV16_FIELDS +
                             AV17_FIELDS + AV18_FIELDS + AV19_FIELDS + AV20_FIELDS + AV21_FIELDS + AV22_FIELDS + AV23_FIELDS + AV24_FIELDS + AV25_FIELDS + AV26_FIELDS + AV27_FIELDS + AV28_FIELDS + AV29_FIELDS +
                             AV30_FIELDS + AV31_FIELDS + AV32_FIELDS + AV33_FIELDS + AV34_FIELDS +
                             ("safety_first", "active_lesions", "multi_tracker_mean_iou", "multi_tracker_matches", "multi_tracker_ns") +
                             ("odom_x_mm", "odom_y_mm", "odom_compute_ns", "boundary_estimator_ns", "specular_restore", "lumen_grid", "lumen_mosaic_ns", "lumen_mt_enabled") +
                             ("workflow_phase_ns", "instrument_guard_ns", "tool_boundary_x", "tool_boundary_y") +
                             ("optics_enabled", "optics_strength") +
                             ("igtl_frames_serialized", "igtl_serialization_ns") +
                             ("frames_processed",))


def _split_runtime_config(values):
    if not isinstance(values, dict) or not values:
        raise ValueError("configuration must be a nonempty object")
    enhancement = values.get("enhance_vascular")
    if "enhance_vascular" in values:
        _validate_enhance_vascular(enhancement)
    interval = _normalize_detect_interval(values["detect_interval"]) if "detect_interval" in values else None
    runtime = {key: value for key, value in values.items() if key not in ("enhance_vascular", "detect_interval")}
    safety = (_normalize_hud_toggle("safety_first", runtime.pop("safety_first"))
              if "safety_first" in runtime else None)
    specular = (_normalize_hud_toggle("specular_restore", runtime.pop("specular_restore"))
                if "specular_restore" in runtime else None)
    optics = {key: runtime.pop(key) for key in ("optics_enabled", "optics_strength") if key in runtime}
    _validate_optics(**optics)
    visual = {key: runtime.pop(key) for key in ("privacy_mode", "hud_style") if key in runtime}
    if visual:
        _visual_mode_codes(**visual)
    overlays = {key: _normalize_hud_toggle(key, runtime.pop(key))
                for key in ("hud_trail", "hud_radar") if key in runtime}
    if runtime:
        _validate_runtime_config(runtime)
    return runtime, enhancement, interval, visual, overlays, optics, specular, safety


def _safe_clip_path(directory, filename):
    # ASGI already decodes the URL once. Reject residual encoding as well as
    # Windows separators/ADS syntax, including on a POSIX gateway.
    if (not filename or filename in {".", ".."} or
            any(char in filename for char in "/\\:%") or
            any(ord(char) < 32 or ord(char) == 127 for char in filename) or
            filename.endswith((".", " ")) or Path(filename).suffix.lower() != ".mp4"):
        return None
    try:
        if directory.is_symlink() or getattr(directory.lstat(), "st_file_attributes", 0) & 0x400:
            return None
        root = directory.resolve(strict=True)
        candidate = root / filename
        if (candidate.is_symlink() or getattr(candidate.lstat(), "st_file_attributes", 0) & 0x400 or
                not candidate.is_file() or candidate.resolve(strict=True).parent != root):
            return None
        return candidate
    except OSError:
        return None


def _single_byte_range(value, size):
    """None ignores an unsupported unit/multipart request; False selects 416."""
    if value is None:
        return None
    value = value.strip()
    if value[:6].lower() != "bytes=" or "," in value:
        return None
    if len(value) > 256:
        return False
    match = re.fullmatch(r"([0-9]*)-([0-9]*)", value[6:])
    if match is None or not any(match.groups()):
        return False
    first, last = match.groups()
    if not first:
        suffix = int(last)
        return False if not size or not suffix else (max(0, size - suffix), size - 1)
    start = int(first)
    end = int(last) if last else size - 1
    if last and start > end:
        return False
    return False if start >= size else (start, min(end, size - 1))


def _clip_sei_json(path):
    """Read project UUID SEI from AVCC NALs inside mdat, with bounded memory.

    No frame decoding or guessed measurements. The recorder's AVCC length and
    SEI type/size/UUID must all match before a JSON payload is accepted.
    """
    uuid = b"ENSC-RT-AV2-SEI0"
    limit = 1024 * 1024
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        while stream.tell() + 8 <= size:
            offset = stream.tell()
            length, kind = struct.unpack(">I4s", stream.read(8))
            header = 8
            if length == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    return
                length = struct.unpack(">Q", extended)[0]
                header = 16
            if length == 0:
                length = size - offset
            if length < header or offset + length > size:
                return
            end = offset + length
            if kind != b"mdat":
                stream.seek(end)
                continue
            buffer = b""
            need_read = True
            while stream.tell() < end or buffer:
                if need_read and stream.tell() < end:
                    buffer += stream.read(min(64 * 1024, end - stream.tell()))
                need_read = False
                found = buffer.find(uuid)
                if found < 0:
                    buffer = buffer[-8192:] if stream.tell() < end else b""
                    need_read = True
                    continue
                nal = buffer.rfind(b"\x06\x05", max(4, found - 8192), found)
                payload_size = 0
                cursor = nal + 2
                if nal >= 4:
                    while cursor < found and buffer[cursor] == 255:
                        payload_size += 255
                        cursor += 1
                    if cursor < found:
                        payload_size += buffer[cursor]
                        cursor += 1
                nal_size = int.from_bytes(buffer[nal - 4:nal], "big") if nal >= 4 else 0
                if cursor != found or not len(uuid) <= payload_size <= limit or not payload_size + 3 <= nal_size <= 2 * limit:
                    buffer = buffer[found + len(uuid):]
                    continue
                required = nal + nal_size
                while len(buffer) < required and stream.tell() < end:
                    buffer += stream.read(min(64 * 1024, end - stream.tell()))
                if len(buffer) < required:
                    break
                rbsp = buffer[nal + 1:required].replace(b"\x00\x00\x03", b"\x00\x00")
                cursor = 1
                while cursor < len(rbsp) and rbsp[cursor] == 255:
                    cursor += 1
                cursor += 1
                payload = rbsp[cursor:cursor + payload_size]
                if (payload.startswith(uuid) and len(payload) == payload_size and
                        rbsp[cursor + payload_size:] == b"\x80"):
                    try:
                        value = json.loads(payload[len(uuid):])
                        if isinstance(value, dict) and isinstance(value.get("telemetry"), dict):
                            yield value
                    except (ValueError, UnicodeError, RecursionError):
                        pass
                buffer = buffer[required:]
            stream.seek(end)


def _ffprobe_bytes(dump):
    """Decode ffprobe's offset/hex/ASCII format without consuming its ASCII column."""
    chunks = []
    for line in dump.splitlines():
        match = re.fullmatch(r"[0-9a-fA-F]+: ([0-9a-fA-F ]+?)(?:  .*|$)", line)
        if match:
            chunks.append(bytes.fromhex(match.group(1)))
    return b"".join(chunks)


def _reject_json_constant(_):
    raise ValueError("Non-finite JSON constant")


def _avcc_sei_records(data, length_size):
    """Project UUID user_data_unregistered SEI; never decode video pixels."""
    uuid = b"ENSC-RT-AV2-SEI0"
    offset = 0
    while offset < len(data):
        if offset + length_size > len(data):
            raise ValueError("Truncated AVCC length")
        size = int.from_bytes(data[offset:offset + length_size], "big")
        offset += length_size
        if not size or offset + size > len(data):
            raise ValueError("Truncated AVCC NAL")
        nal = data[offset:offset + size]
        offset += size
        if nal[0] & 0x80 or not 1 <= nal[0] & 31 <= 23:
            raise ValueError("Invalid NAL header")
        if nal[0] & 31 != 6:
            continue
        rbsp = bytearray()
        cursor = 1
        zeros = 0
        while cursor < len(nal):
            value = nal[cursor]
            cursor += 1
            if zeros >= 2:
                if value == 3:
                    if cursor >= len(nal) or nal[cursor] > 3:
                        raise ValueError("Invalid SEI emulation prevention")
                    zeros = 0
                    continue
                if value <= 2:
                    raise ValueError("Missing SEI emulation prevention")
            rbsp.append(value)
            zeros = zeros + 1 if value == 0 else 0
        cursor = 0
        records = []
        while cursor < len(rbsp) and rbsp[cursor:] != b"\x80":
            values = []
            for _ in range(2):
                total = 0
                while cursor < len(rbsp) and rbsp[cursor] == 255:
                    total += 255
                    cursor += 1
                if cursor >= len(rbsp):
                    raise ValueError("Truncated SEI length")
                total += rbsp[cursor]
                cursor += 1
                values.append(total)
            kind, length = values
            if cursor + length > len(rbsp):
                raise ValueError("Truncated SEI payload")
            payload = rbsp[cursor:cursor + length]
            cursor += length
            if kind == 5 and payload.startswith(uuid):
                try:
                    record = json.loads(payload[len(uuid):], parse_constant=_reject_json_constant)
                    if isinstance(record, dict) and isinstance(record.get("telemetry"), dict):
                        records.append(record)
                except (ValueError, UnicodeError, RecursionError):
                    pass
        if rbsp[cursor:] != b"\x80":
            raise ValueError("Missing SEI trailing bits")
        yield from records


def _read_clip_sei(path):
    """Return packet-PTS metadata on the browser's edit-list-adjusted video timeline."""
    bundled = PROJECT_ROOT / "third_party/ffmpeg/bin/ffprobe.exe"
    probe = str(bundled) if bundled.is_file() else shutil.which("ffprobe")
    if probe is None:
        raise CppCoreUnsupportedError("Local ffprobe is unavailable")
    try:
        completed = subprocess.run(
            [probe, "-v", "error", "-nofind_stream_info", "-protocol_whitelist", "file,pipe", "-f", "mov", "-select_streams", "v:0",
             "-show_packets", "-show_streams", "-show_data", "-show_entries",
             "stream=codec_name,width,height,start_time,duration,extradata:packet=pts_time,data",
             "-of", "json", str(path)], capture_output=True, timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Recorded clip metadata read timed out") from exc
    if completed.returncode:
        raise ValueError("Unreadable recorded clip")
    document = json.loads(completed.stdout)
    streams = document.get("streams", [])
    if not streams:
        raise ValueError("Recorded clip has no video stream")
    stream = streams[0]
    def number(value):
        try:
            value = float(value)
            return value if math.isfinite(value) else None
        except (ValueError, TypeError):
            return None
    duration = number(stream.get("duration"))
    result = {"filename": path.name, "width": stream.get("width", 0), "height": stream.get("height", 0),
              "duration_seconds": duration if duration is not None and duration >= 0 else None, "frames": []}
    if stream.get("codec_name") != "h264":
        return result
    extra = _ffprobe_bytes(stream.get("extradata", ""))
    length_size = (extra[4] & 3) + 1 if len(extra) >= 5 and extra[0] == 1 else 4
    packets = document.get("packets", [])
    origin = number(stream.get("start_time"))
    if origin is None:
        origin = min((pts for item in packets if (pts := number(item.get("pts_time"))) is not None), default=0)
    for packet in packets:
        pts = number(packet.get("pts_time"))
        if pts is None or pts < origin:
            continue
        try:
            records = list(_avcc_sei_records(_ffprobe_bytes(packet.get("data", "")), length_size))
        except ValueError:
            continue
        result["frames"].extend({"pts_sec": pts - origin, "metadata": record} for record in records)
    result["frames"].sort(key=lambda frame: frame["pts_sec"])
    return result


def _inspect_clip(path):
    metadata = {"available": False, "sei_frames": 0, "lesion_frames": None,
                "track_ids": [], "max_diameter_mm": None, "max_area_mm2": None}
    tracks = set()
    lesion_frames = 0
    try:
        for frame in _clip_sei_json(path):
            metadata["sei_frames"] += 1
            raw_tracks = frame.get("tracks")
            observed = [track for track in (raw_tracks if isinstance(raw_tracks, list) else [])
                        if isinstance(track, dict) and (track.get("observed") is True or
                            type(track.get("observed")) is int and track["observed"] == 1)]
            lesion_frames += bool(observed)
            tracks.update(track["id"] for track in observed
                          if type(track.get("id")) is int and track["id"] > 0)
            for source, target in (("physical_diameter_mm", "max_diameter_mm"),
                                   ("physical_area_mm2", "max_area_mm2")):
                value = frame["telemetry"].get(source)
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
                    metadata[target] = max(metadata[target] or value, value)
    except (OSError, ValueError, struct.error):
        pass
    if metadata["sei_frames"]:
        metadata.update(available=True, lesion_frames=lesion_frames, track_ids=sorted(tracks))
    video = cv2.VideoCapture(str(path))
    try:
        fps, frames = video.get(cv2.CAP_PROP_FPS), video.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frames / fps if fps > 0 and frames > 0 and math.isfinite(frames / fps) else None
    finally:
        video.release()
    return duration, metadata


def _create_inference_session(model_path, intra_threads, allow_spinning=True):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = max(1, int(intra_threads))
    options.inter_op_num_threads = 1
    if not allow_spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _natural_key(name):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]


def list_test_videos(video_dir):
    directory = Path(video_dir)
    if not directory.is_dir():
        return []
    names = [
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    ]
    return sorted(names, key=_natural_key)


def _jpeg_base64(frame):
    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _clamp_int(value):
    return int(max(0, value))


def _dashed_line(canvas, start, end, color, thickness=1, dash=7, gap=5):
    x1, y1 = start
    x2, y2 = end
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    length = (dx * dx + dy * dy) ** 0.5
    if length <= 0.0:
        return
    pos = 0.0
    step = float(dash + gap)
    while pos < length:
        stop = min(pos + dash, length)
        a = (int(round(x1 + dx * pos / length)), int(round(y1 + dy * pos / length)))
        b = (int(round(x1 + dx * stop / length)), int(round(y1 + dy * stop / length)))
        cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def _dashed_rect(canvas, box, color, thickness=1):
    x1, y1, x2, y2 = box
    _dashed_line(canvas, (x1, y1), (x2, y1), color, thickness)
    _dashed_line(canvas, (x2, y1), (x2, y2), color, thickness)
    _dashed_line(canvas, (x2, y2), (x1, y2), color, thickness)
    _dashed_line(canvas, (x1, y2), (x1, y1), color, thickness)


def _draw_label(canvas, text, x, y, color, width, height):
    font_scale = 0.44
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    label_x = int(min(max(2, x), max(2, width - text_w - 8)))
    label_y = y - text_h - baseline - 5
    if label_y < text_h + 6:
        label_y = min(height - baseline - 2, y + text_h + baseline + 7)
    top = max(0, label_y - text_h - 4)
    bottom = min(height - 1, label_y + baseline + 4)
    left = max(0, label_x - 4)
    right = min(width - 1, label_x + text_w + 6)
    cv2.rectangle(canvas, (left, top), (right, bottom), (18, 22, 26), -1)
    cv2.rectangle(canvas, (left, top), (right, bottom), color, 1)
    cv2.putText(
        canvas,
        text,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_baseline_frame(frame, detections):
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    color = (70, 70, 230)
    for detection in detections:
        x1 = int(max(0, min(width - 1, round(float(detection[0])))))
        y1 = int(max(0, min(height - 1, round(float(detection[1])))))
        x2 = int(max(0, min(width - 1, round(float(detection[2])))))
        y2 = int(max(0, min(height - 1, round(float(detection[3])))))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        _draw_label(
            canvas,
            f"DET {float(detection[4]):.2f}",
            x1,
            y1,
            color,
            width,
            height,
        )
    return canvas


def draw_optimized_frame(frame, snapshot):
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    primary_id = snapshot.get("primary_track_id")
    tracks = snapshot.get("tracks", ())

    for track in tracks:
        points = track.get("trajectory", ())
        if len(points) < 2:
            continue
        is_primary = primary_id is not None and track.get("id") == primary_id
        base = (110, 235, 80) if is_primary else (120, 200, 90)
        segment_count = len(points) - 1
        for index in range(1, len(points)):
            fade = 0.12 + 0.8 * (index / segment_count)
            color = tuple(int(channel * fade) for channel in base)
            a = (
                int(max(0, min(width - 1, round(float(points[index - 1][0]))))),
                int(max(0, min(height - 1, round(float(points[index - 1][1]))))),
            )
            b = (
                int(max(0, min(width - 1, round(float(points[index][0]))))),
                int(max(0, min(height - 1, round(float(points[index][1]))))),
            )
            cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)

    for track in tracks:
        box = track.get("box")
        if not box:
            continue
        x1 = int(max(0, min(width - 1, round(float(box[0])))))
        y1 = int(max(0, min(height - 1, round(float(box[1])))))
        x2 = int(max(0, min(width - 1, round(float(box[2])))))
        y2 = int(max(0, min(height - 1, round(float(box[3])))))
        if x2 <= x1 or y2 <= y1:
            continue
        is_primary = primary_id is not None and track.get("id") == primary_id
        observed = bool(track.get("observed"))
        low_conf = bool(track.get("low_conf"))
        if not observed:
            color = (150, 160, 170)
            tag = " PRED"
            _dashed_rect(canvas, (x1, y1, x2, y2), color, 1)
        elif low_conf:
            color = (40, 185, 240)
            tag = " LOW"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        else:
            color = (110, 235, 80) if is_primary else (120, 200, 90)
            tag = ""
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        _draw_label(
            canvas,
            f"ID {int(track['id']):02d}{tag}",
            x1,
            y1,
            color,
            width,
            height,
        )
    return canvas


def _empty_photodoc():
    return dict(AV28_IDLE, schema_version=HEALTH_SCHEMA_VERSION, timeline=[], photos=[],
                mean_quality=0.0, evaluated_frames=0, dropped_frames=0)


def _unavailable_health(state="idle", backend=None, reason="No native engine is active", specular_restore=True, safety_first=True):
    """Unavailable native resources are null, never invented zero measurements."""
    state = {"starting": "idle", "finished": "ended"}.get(state, state)
    return {
        "schema_version": HEALTH_SCHEMA_VERSION, "state": state, "healthy": False,
        "available": False, "native": False, "backend": backend, "reason": reason,
        "working_set_mb": None, "queues": None, "stages_ms": None,
        "rtp": None, "vad": None, "pip_enabled": None,
        "osd_simd_active": None, "abr_target_bitrate_kbps": None,
        "rtcp_fraction_lost": None, "rtcp_jitter_ms": None, "rtcp_rr_received": None,
        "encode_queue_depth": None, "encode_dropped_frames": None, "async_encode_ms": None,
        "rtcp": None, "async_encode": None,
        "rtsp_port": None, "rtsp_active_sessions": None, "yuv_simd_active": None,
        "aux_stream_active": None, "log_dropped_entries": None,
        "log_queue_depth": None, "log_queue_high_water": None,
        "rtsp_tcp_sessions": None, "rtsp_udp_sessions": None,
        "rtsp_audio_packets_sent": None, "clips_saved_count": None,
        "active_conf_threshold": None, "latest_clip_path": None,
        "avc_codec_string": None, "rtsp_sessions_reaped": None, "rtcp_nack_received": None,
        "rtp_retransmitted_packets": None, "shm_frames_published": None,
        "hls_active_segments": None, "hls_sequence": None,
        "srtp_active": None, "srtp_protected_packets": None, "srtp_auth_failures": None,
        "hls_variant_count": None,
        "vascular_enhance_active": None, "cold_start_first_frame_ms": None,
        **dict.fromkeys(OPTIONAL_TELEMETRY_FIELDS),
        # An unopened session has no covered quadrants. Unsupported backends stay null.
        **(dict(unique_lesion_count=0, reid_recall_count=0, unique_lesion_id=0,
                ghost_anchors=[], lesion_links=[]) if state == "idle" and backend is None else {}),
        **(dict.fromkeys(AV26_FIELDS + ("igtl_frames_serialized", "igtl_serialization_ns"), 0)
           if state == "idle" and backend is None else {}),
        **(dict(AV34_IDLE, safety_first=safety_first, safety_first_active=safety_first, active_lesions=[],
                multi_tracker_mean_iou=0., multi_tracker_matches=0, multi_tracker_ns=0)
           if state == "idle" and backend is None else {}),
        **(dict(AV29_IDLE, **AV30_IDLE, **AV31_IDLE, **AV32_IDLE, **AV33_IDLE,
                odom_x_mm=0., odom_y_mm=0., odom_compute_ns=0, boundary_estimator_ns=0, specular_restore=specular_restore, lumen_grid=[0] * 24, lumen_mosaic_ns=0,
                lumen_mt_enabled=True, instrument_guard_ns=0) if state == "idle" and backend is None else {}),
        **(dict(AV28_IDLE, workflow_phase_ns=0) if state == "idle" and backend is None else {}),
        **(dict(AV27_IDLE, optics_enabled=False, optics_strength=0.7)
           if state == "idle" and backend is None else {}),
        **(AV21_IDLE if state == "idle" and backend is None else {}),
        **(dict.fromkeys(AV23_FIELDS, 0) | {"clinical_interlock_active": False}
           if state == "idle" and backend is None else {}),
    }


class _RunContext:
    def __init__(self, fps, capacity):
        self.condition = threading.Condition()
        self.stop_requested = False
        self.paused = False
        self.capture_done = False
        self.left_done = False
        self.right_done = False
        self.state = "idle"
        self.error = None
        self.collector_steps = 0
        self.left_permits = 0
        self.right_permits = 0
        self.left_queue = queue.Queue()
        self.ring = OverwriteRingBuffer(capacity)
        self.latest = {"left": None, "right": None}
        self.version = 0
        self.captured = 0
        self.video_name = None
        self.video_path = None
        self.total_frames = 0
        self.width = 0
        self.height = 0
        self.source_fps = float(fps)
        self.requested_engine = "cpp"
        self.active_engine = None
        self.fallback_reason = None
        self.native_engine = None
        self.right_session = None
        self.active_ep = None
        self.ep_device_label = None
        self.available_models = []
        self.model_precision = None
        self.optical_modality_mode = "auto"
        self.stream_codec = "h264"
        self.audio_muted = False
        self.chrome_trace = '{"traceEvents":[]}'
        self.perfetto_trace = '{"traceEvents":[],"displayTimeUnit":"ms"}'
        self.dicom_sc = None
        self.clinical_exports = {}
        self.health_snapshot = None


class CompareEngine:
    def __init__(
        self,
        video_dir=DEFAULT_VIDEO_DIR,
        model_path=DEFAULT_MODEL,
        fps=TARGET_FPS,
        capacity=RING_CAPACITY,
        left_threads=None,
        right_threads=None,
        seg_model=None,
        latency_target_ms=120.0,
        right_only=False,
        forceps_span_mm=7.0,
        depth_model=None,
        ep="auto",
        gpu_id=0,
        io_binding=True,
        phi_mask="auto",
        mine_dir=None,
        demuxer="ffmpeg",
        record_mp4_path=None,
        stream_codec="h264",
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
        optics_enabled=False, optics_strength=0.7, specular_restore=True, safety_first=True,
    ):
        _validate_igtl_port(igtl_port)
        self.igtl_port = igtl_port
        _validate_optics(optics_enabled, optics_strength)
        self.optics_enabled, self.optics_strength = optics_enabled, optics_strength
        self.safety_first = _normalize_hud_toggle("safety_first", safety_first)
        self.specular_restore = _normalize_hud_toggle("specular_restore", specular_restore)
        _validate_av16_config(kalman_track, fec_group)
        _validate_fused_frontend(fused_frontend)
        _visual_mode_codes(privacy_mode, hud_style)
        self.privacy_mode = privacy_mode
        self.hud_style = hud_style
        self.hud_trail = _normalize_hud_toggle("hud_trail", hud_trail)
        self.hud_radar = _normalize_hud_toggle("hud_radar", hud_radar)
        self.fused_frontend = fused_frontend
        self.kalman_track = kalman_track
        self.fec_group = fec_group
        self.detect_interval = _normalize_detect_interval(detect_interval)
        _validate_enhance_vascular(enhance_vascular)
        self.enhance_vascular = enhance_vascular
        _validate_srtp_key(srtp_key)
        self.srtp_key = srtp_key
        _validate_gpu_preprocess(gpu_preprocess)
        self.gpu_preprocess = gpu_preprocess
        _validate_av13_config(case_store, gpu_async)
        self.case_store = case_store
        self.gpu_async = gpu_async
        self.right_only = right_only
        self.latency_target_ms = latency_target_ms
        self.seg_model = seg_model
        self.depth_model = depth_model
        self.phi_mask = phi_mask
        self.mine_dir = mine_dir
        if demuxer not in {"ffmpeg", "opencv"}:
            raise ValueError("demuxer must be ffmpeg or opencv")
        self.demuxer = demuxer
        self.record_mp4_path = record_mp4_path
        if stream_codec not in {"h264", "mjpeg"}:
            raise ValueError("stream_codec must be h264 or mjpeg")
        self.stream_codec = stream_codec
        if audio_source not in {"auto", "wasapi", "synthetic", "off"}:
            raise ValueError("audio_source must be auto, wasapi, synthetic or off")
        if not isinstance(audio_mute, bool):
            raise ValueError("audio_mute must be a boolean")
        self.audio_source = audio_source
        self.audio_muted = audio_mute
        self.clock_domain = clock_domain
        self.burn_osd = burn_osd
        self.live_loop = live_loop
        self.io_timeout_ms = io_timeout_ms
        _validate_av5_config(pip_zoom, rtp_dst, sdp_out)
        self.pip_zoom = pip_zoom
        self.rtp_dst = rtp_dst
        self.sdp_out = sdp_out
        _validate_av6_config(simd_enabled, async_media, rtcp_port)
        self.simd_enabled = simd_enabled
        self.async_media = async_media
        self.rtcp_port = rtcp_port
        _validate_av7_config(rtsp_port, yuv_simd, aux_video, log_file)
        self.rtsp_port = rtsp_port
        self.yuv_simd = yuv_simd
        self.aux_video = aux_video
        self.log_file = log_file
        _validate_av8_config(rtsp_auth, clip_dir)
        self.rtsp_auth = rtsp_auth
        self.clip_dir = clip_dir
        _validate_av9_config(rtsp_timeout_sec, shm_sink)
        self.rtsp_timeout_sec = rtsp_timeout_sec
        self.shm_sink = shm_sink
        self.ep = ep
        self.gpu_id = gpu_id
        self.io_binding = io_binding
        self.forceps_span_mm = forceps_span_mm
        self.camera_intrinsics = camera_intrinsics
        self.video_dir = Path(video_dir)
        self.model_path = Path(model_path)
        self.models = {
            "int8_qdq": self.model_path.with_name("polyp_best_int8_qdq.onnx"),
            "fp32": self.model_path,
        }
        self.fps = float(fps)
        self.capacity = int(capacity)
        cpu = os.cpu_count() or 4
        budget = max(2, min(5, cpu - 3))
        if right_threads is None:
            right_threads = max(1, budget - 1)
        if left_threads is None:
            left_threads = max(1, budget - int(right_threads))
        self.left_threads = int(max(1, left_threads))
        self.right_threads = int(max(1, right_threads))
        self._lock = threading.RLock()
        self._threads = []
        self._ctx = self._new_context()

    def _new_context(self, video_name=None, video_path=None, state="idle"):
        ctx = _RunContext(self.fps, self.capacity)
        ctx.video_name = video_name
        ctx.video_path = video_path
        ctx.state = state
        ctx.stream_codec = self.stream_codec
        ctx.audio_muted = self.audio_muted
        ctx.available_models = [name for name, path in self.models.items() if path.is_file()]
        ctx.model_precision = ctx.available_models[0] if ctx.available_models else None
        return ctx

    def list_videos(self):
        return list_test_videos(self.video_dir)

    def _resolve_precision(self, requested):
        if requested not in self.models:
            raise ValueError("model_precision must be int8_qdq or fp32")
        if requested == "int8_qdq" and not self.models[requested].is_file():
            requested = "fp32"
        if not self.models[requested].is_file():
            raise FileNotFoundError(f"model not found: {self.models[requested]}")
        return requested

    def start(self, video_name, right_engine="cpp", model_precision=None,
              optical_modality="auto", stream_codec=None):
        video_name = str(video_name or "").strip()
        right_engine = str(right_engine or "cpp").strip().lower()
        optical_modality = str(optical_modality or "auto").strip().lower()
        right_engine = {"cpp_ring": "cpp", "py_ring": "python"}.get(right_engine, right_engine)
        if right_engine not in {"cpp", "python"}:
            raise ValueError("right_engine must be cpp or python")
        if optical_modality not in {"auto", "wli", "nbi"}:
            raise ValueError("optical_modality must be auto, wli or nbi")
        codec = self.stream_codec if stream_codec is None else stream_codec
        if codec not in {"h264", "mjpeg"}:
            raise ValueError("stream_codec must be h264 or mjpeg")
        videos = self.list_videos()
        if video_name not in videos:
            raise ValueError(f"video not available: {video_name}")
        if model_precision is None:
            model_precision = self._ctx.model_precision or "int8_qdq"
        precision = self._resolve_precision(model_precision)
        self.stop()
        ctx = self._new_context(
            video_name=video_name,
            video_path=self.video_dir / video_name,
            state="starting",
        )
        ctx.requested_engine = right_engine
        ctx.model_precision = precision
        ctx.optical_modality_mode = optical_modality
        ctx.stream_codec = codec
        with self._lock:
            self._ctx = ctx
            self._threads = []
            worker = threading.Thread(
                target=self._bootstrap,
                args=(ctx,),
                name="compare-bootstrap",
                daemon=True,
            )
            self._threads.append(worker)
        worker.start()
        return ctx.state

    def _python_model(self, precision):
        session = _create_inference_session(
            self.models[precision], self.right_threads, allow_spinning=False
        )
        meta = session.get_inputs()[0]
        size = int(meta.shape[2])
        dummy = np.zeros((1, 3, size, size), dtype=np.float32)
        for _ in range(2):
            session.run(None, {meta.name: dummy})
        return session, meta.name, size

    def configure(self, model_precision):
        precision = self._resolve_precision(model_precision)
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state not in ("idle", "running", "paused") or ctx.right_done:
                raise RuntimeError("right engine is not ready for configuration")
            if ctx.model_precision == precision:
                return precision
            if ctx.native_engine is not None:
                native = ctx.native_engine
                if not ctx.paused:
                    native.pause()
                try:
                    native.set_model(self.models[precision])
                    ctx.active_ep = native.active_ep
                    ctx.ep_device_label = native.ep_device_label
                finally:
                    if not ctx.paused:
                        native.resume()
            elif ctx.active_engine == "python":
                ctx.right_session = self._python_model(precision)
                ctx.latest["right"] = None
            ctx.model_precision = precision
            ctx.condition.notify_all()
            return precision

    def configure_modality(self, optical_modality):
        mode = str(optical_modality or "auto").strip().lower()
        if mode not in {"auto", "wli", "nbi"}:
            raise ValueError("optical_modality must be auto, wli or nbi")
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state not in ("idle", "running", "paused"):
                raise RuntimeError("optical modality is not configurable in this state")
            if ctx.native_engine is not None:
                ctx.native_engine.set_optical_modality(mode)
            ctx.optical_modality_mode = mode
            ctx.condition.notify_all()
        return mode

    def configure_stream_codec(self, stream_codec):
        if stream_codec not in {"h264", "mjpeg"}:
            raise ValueError("stream_codec must be h264 or mjpeg")
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state not in ("idle", "starting", "running", "paused"):
                raise RuntimeError("stream codec is not configurable in this state")
            if ctx.native_engine is not None:
                ctx.native_engine.set_stream_codec(stream_codec)
            ctx.stream_codec = stream_codec
            self.stream_codec = stream_codec
            ctx.condition.notify_all()
        return stream_codec

    def set_audio_muted(self, muted):
        if not isinstance(muted, bool):
            raise ValueError("muted must be a boolean")
        with self._lock:
            ctx = self._ctx
            with ctx.condition:
                if ctx.native_engine is not None:
                    ctx.native_engine.set_audio_muted(muted)
                ctx.audio_muted = self.audio_muted = muted
                ctx.condition.notify_all()
        return muted

    def request_keyframe(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.native_engine is not None:
                ctx.native_engine.request_keyframe()

    def pause(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state != "running":
                raise RuntimeError(f"cannot pause in state {ctx.state}")
            if ctx.native_engine is not None:
                ctx.native_engine.pause()
            ctx.paused = True
            ctx.state = "paused"
            ctx.condition.notify_all()
        return ctx.state

    def resume(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state != "paused":
                raise RuntimeError(f"cannot resume in state {ctx.state}")
            if ctx.native_engine is not None:
                ctx.native_engine.resume()
            ctx.collector_steps = ctx.left_permits = ctx.right_permits = 0
            ctx.paused = False
            ctx.state = "running"
            ctx.condition.notify_all()
        return ctx.state

    def step(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state != "paused":
                raise RuntimeError("pause before stepping")
            if ctx.capture_done:
                if not ctx.left_done:
                    ctx.left_permits += 1
                if ctx.active_engine == "python" and not ctx.right_done:
                    ctx.right_permits += 1
            else:
                ctx.collector_steps += 1
            if ctx.native_engine is not None:
                ctx.native_engine.step()
            ctx.condition.notify_all()
        return ctx.state

    def reset(self):
        self.stop()
        with self._lock:
            self._ctx = self._new_context(state="idle")
        return "idle"

    def stop(self):
        with self._lock:
            ctx = self._ctx
            current = threading.current_thread()
        if ctx is not None:
            with ctx.condition:
                ctx.stop_requested = True
                self._close_native(ctx)
                ctx.condition.notify_all()
            try:
                ctx.ring.close()
            except Exception:
                pass
            try:
                ctx.left_queue.put_nowait(None)
            except Exception:
                pass
        deadline = time.monotonic() + JOIN_TIMEOUT_SEC
        while time.monotonic() < deadline:
            with self._lock:
                threads = [
                    thread
                    for thread in self._threads
                    if thread.is_alive() and thread is not current
                ]
            if not threads:
                break
            for thread in threads:
                thread.join(timeout=0.2)
        with self._lock:
            self._threads = [
                thread
                for thread in self._threads
                if thread.is_alive() and thread is not current
            ]

    def _close_native(self, ctx):
        if ctx.native_engine is not None:
            try:
                ctx.perfetto_trace = ctx.native_engine.export_perfetto_trace()
                ctx.chrome_trace = ctx.native_engine.export_chrome_trace()
            except Exception:
                pass
            try:
                ctx.dicom_sc = ctx.native_engine.export_dicom_sc()
            except (CppCoreError, OSError):
                pass  # A missing frame, unavailable exporter or unwritable path must not prevent teardown.
            for name in ("export_dicom_sr", "export_fhir", "export_bundle", "verify_audit", "photodoc"):
                try:
                    ctx.clinical_exports[name] = getattr(ctx.native_engine, name)()
                except (CppCoreError, OSError, ValueError, AttributeError):
                    pass
            try:
                # EOF health must be captured before stop changes the core state.
                self._health_locked(ctx)
                ended_health = ctx.health_snapshot if ctx.health_snapshot.get("state") == "ended" else None
                ctx.native_engine.stop()
                self._health_locked(ctx)
                if ended_health is not None:
                    # Preserve EOF resource measurements; clip completion can occur during stop's drain.
                    for key in ("rtsp_active_sessions", "rtsp_tcp_sessions", "rtsp_udp_sessions", "rtsp_audio_packets_sent",
                                "clips_saved_count", "active_conf_threshold", "latest_clip_path", "latency_ms",
                                "active_case_id", "total_cases_count"):
                        value = ctx.health_snapshot.get(key)
                        if value is not None:
                            ended_health[key] = value
                    ctx.health_snapshot = ended_health
            except Exception as exc:
                self._fail_context(ctx, exc)
            finally:
                ctx.native_engine.destroy()
                ctx.native_engine = None
            ctx.right_done = True
            self._maybe_finish_locked(ctx)

    def get_snapshot(self):
        """The socket must finish sending a borrowed packet before polling again."""
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            packet = None
            if ctx.native_engine is not None:
                try:
                    if not ctx.stop_requested:
                        packet = ctx.native_engine.poll_latest_packet()
                except Exception as exc:
                    self._fail_context(ctx, exc)
                if ctx.stop_requested or ctx.native_engine.packet_ended:
                    self._close_native(ctx)
            left = dict(ctx.latest["left"]) if ctx.latest["left"] is not None else None
            right = (
                dict(ctx.latest["right"]) if ctx.latest["right"] is not None else None
            )
            if left is not None:
                left["backlog_frames"] = int(ctx.left_queue.qsize())
            if right is not None:
                right["dropped_frames"] = int(ctx.ring.overwritten_count)
            return {
                "active_ep": ctx.active_ep,
                "ep_device_label": ctx.ep_device_label,
                "model_precision": ctx.model_precision,
                "available_models": ctx.available_models,
                "optical_modality_mode": ctx.optical_modality_mode,
                "stream_codec": ctx.stream_codec,
                "audio_muted": ctx.audio_muted,
                "audio_source": self.audio_source,
                "packet": packet,
                "right_done": ctx.right_done,
                "state": ctx.state,
                "error": ctx.error,
                "video": ctx.video_name,
                "total_frames": int(ctx.total_frames),
                "captured_frames": int(ctx.captured),
                "width": int(ctx.width),
                "height": int(ctx.height),
                "target_fps": self.fps,
                "version": int(ctx.version),
                "requested_engine": ctx.requested_engine,
                "active_engine": ctx.active_engine,
                "fallback_reason": ctx.fallback_reason,
                "left": left,
                "right": right,
            }

    def _health_locked(self, ctx):
        if ctx.native_engine is not None:
            try:
                snapshot = dict(ctx.native_engine.health())
            except (RuntimeError, AttributeError, ValueError, OSError):
                ctx.health_snapshot = _unavailable_health(
                    "error" if ctx.error else "ended" if ctx.state == "finished" else ctx.state,
                    ctx.active_engine, "Native core does not provide readable P12 health telemetry")
                return dict(ctx.health_snapshot)
            for key in ("osd_simd_active", "abr_target_bitrate_kbps", "rtcp_fraction_lost",
                        "rtcp_jitter_ms", "rtcp_rr_received", "encode_queue_depth",
                        "encode_dropped_frames", "async_encode_ms", "rtcp", "async_encode",
                        "rtsp_port", "rtsp_active_sessions", "yuv_simd_active", "aux_stream_active",
                        "log_dropped_entries", "log_queue_depth", "log_queue_high_water",
                        "rtsp_tcp_sessions", "rtsp_udp_sessions", "rtsp_audio_packets_sent",
                        "clips_saved_count", "active_conf_threshold", "latest_clip_path",
                        "avc_codec_string", "rtsp_sessions_reaped", "rtcp_nack_received",
                        "rtp_retransmitted_packets", "shm_frames_published",
                        "hls_active_segments", "hls_sequence", "vascular_enhance_active",
                        "cold_start_first_frame_ms", "srtp_active", "srtp_protected_packets",
                        "srtp_auth_failures", "hls_variant_count"):
                snapshot.setdefault(key, None)
            # Legacy cores publish these same frame timings, but no covariance or skip decision.
            stages = snapshot.get("stages_ms")
            if isinstance(stages, dict):
                snapshot.setdefault("last_frame_infer_ms", stages.get("infer"))
                snapshot.setdefault("last_frame_track_ms", stages.get("tracker"))
            for key in OPTIONAL_TELEMETRY_FIELDS:
                snapshot.setdefault(key, None)
            snapshot.update(schema_version=HEALTH_SCHEMA_VERSION, available=True, native=True, backend="cpp")
            if ctx.error:
                snapshot.update(state="error", healthy=False)
            ctx.health_snapshot = snapshot
            return dict(snapshot)
        if ctx.health_snapshot is not None:
            snapshot = dict(ctx.health_snapshot)
            if ctx.error:
                snapshot.update(state="error", healthy=False)
            return snapshot
        state = "ended" if ctx.state == "finished" else ctx.state
        return _unavailable_health(state, ctx.active_engine,
            "Python backend does not expose native resource telemetry" if ctx.active_engine == "python"
            else "No native engine is active", self.specular_restore, self.safety_first)

    def health(self):
        with self._lock:
            ctx = self._ctx
            with ctx.condition:
                return self._health_locked(ctx)

    def update_runtime_config(self, **values):
        """Serialize the whole update with session transitions and native polling."""
        runtime_values, enhancement, interval, visual, overlays, optics, specular, safety = _split_runtime_config(values)
        with self._lock:
            ctx = self._ctx
            with ctx.condition:
                if ctx.native_engine is None or ctx.stop_requested or ctx.state not in {"running", "paused"}:
                    raise CppCoreStateError("Runtime configuration requires an active native session")
                if enhancement is not None and not getattr(ctx.native_engine, "supports_vascular_enhancement", False):
                    raise CppCoreUnsupportedError("Vascular enhancement requires the native P17 engine")
                if interval is not None and not getattr(ctx.native_engine, "supports_detect_interval", False):
                    raise CppCoreUnsupportedError("Detection interval requires the native P21 engine")
                if visual and not getattr(ctx.native_engine, "supports_visual_modes", False):
                    raise CppCoreUnsupportedError("Privacy mask and HUD configuration require the native P25 engine")
                if overlays and not getattr(ctx.native_engine, "supports_hud_overlays", False):
                    raise CppCoreUnsupportedError("HUD trail and radar configuration require the native P26 engine")
                if optics and not getattr(ctx.native_engine, "supports_optics", False):
                    raise CppCoreUnsupportedError("Optical compensation requires the native P34 engine")
                if safety is not None and not getattr(ctx.native_engine, "supports_safety_first", False):
                    raise CppCoreUnsupportedError("Safety-First requires the native P41 engine")
                if specular is not None and not getattr(ctx.native_engine, "supports_specular_restore", False):
                    raise CppCoreUnsupportedError("Specular restoration requires the native P38 engine")
                if runtime_values:
                    ctx.native_engine.update_runtime_config(**runtime_values)
                if safety is not None:
                    ctx.native_engine.configure_safety_first(safety)
                    self.safety_first = safety
                if specular is not None:
                    ctx.native_engine.configure_specular_restore(specular)
                    self.specular_restore = specular
                if enhancement is not None:
                    ctx.native_engine.set_vascular_enhancement(enhancement)
                    self.enhance_vascular = enhancement
                if interval is not None:
                    ctx.native_engine.set_detect_interval(interval)
                    self.detect_interval = interval
                if visual:
                    ctx.native_engine.configure_p25(**visual)
                    self.privacy_mode = visual.get("privacy_mode", self.privacy_mode)
                    self.hud_style = visual.get("hud_style", self.hud_style)
                if optics:
                    current = ctx.native_engine.health()
                    enabled = optics.get("optics_enabled", current["optics_enabled"])
                    strength = optics.get("optics_strength", current["optics_strength"])
                    ctx.native_engine.configure_optics(enabled, strength)
                    self.optics_enabled, self.optics_strength = enabled, strength
                if overlays:
                    ctx.native_engine.configure_p26(**overlays)
                    self.hud_trail = overlays.get("hud_trail", self.hud_trail)
                    self.hud_radar = overlays.get("hud_radar", self.hud_radar)
                return self._health_locked(ctx)

    def get_hls_resource(self, name):
        with self._lock:
            ctx = self._ctx
            with ctx.condition:
                if ctx.native_engine is None or ctx.stop_requested:
                    raise CppCoreStateError("HLS requires an active native P17 session")
                return ctx.native_engine.get_hls_resource(name)

    def trigger_event_clip(self):
        with self._lock:
            ctx = self._ctx
            with ctx.condition:
                if ctx.native_engine is None or ctx.stop_requested or ctx.state not in {"running", "paused"}:
                    raise CppCoreStateError("Event clips require an active native session")
                return ctx.native_engine.trigger_event_clip()

    def export_chrome_trace(self):
        with self._lock:
            ctx = self._ctx
            with ctx.condition:
                if ctx.native_engine is not None:
                    return ctx.native_engine.export_chrome_trace()
                return ctx.chrome_trace

    def export_perfetto_trace(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.native_engine is not None:
                return ctx.native_engine.export_perfetto_trace()
            return ctx.perfetto_trace

    def photodoc(self, reset=False):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.native_engine is not None:
                if reset:
                    ctx.native_engine.reset_photodoc()
                return ctx.native_engine.photodoc()
            snapshot = ctx.clinical_exports.get("photodoc", _empty_photodoc())
            if reset:
                snapshot = dict(snapshot, photos=[], autodoc_captured_count=0,
                                evaluated_frames=0, dropped_frames=0, mean_quality=0.0)
                ctx.clinical_exports["photodoc"] = snapshot
                if ctx.health_snapshot:
                    ctx.health_snapshot["autodoc_captured_count"] = 0
            return snapshot

    def clinical_export(self, name):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.native_engine is not None:
                return getattr(ctx.native_engine, name)()
            if name not in ctx.clinical_exports:
                raise CppCoreStateError("No native clinical snapshot")
            return ctx.clinical_exports[name]

    def export_dicom_sc(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.native_engine is not None:
                return ctx.native_engine.export_dicom_sc()
            if ctx.dicom_sc is None:
                raise CppCoreStateError("No native keyframe is available for DICOM export")
            return ctx.dicom_sc

    def _bootstrap(self, ctx):
        left_session = None
        native_engine = None
        try:
            fps, width, height, total_frames = probe_video(ctx.video_path)
            right_model = self.models[ctx.model_precision]
            if not self.right_only:
                baseline = self.model_path if self.model_path.is_file() else right_model
                left_session = _create_inference_session(baseline, self.left_threads)
                meta = left_session.get_inputs()[0]
                left_input = meta.name
                image_size = int(meta.shape[2]) if len(meta.shape) > 2 else 416
                dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
                for _ in range(2):
                    left_session.run(None, {left_input: dummy})
            active_engine = "python"
            fallback_reason = None
            if ctx.requested_engine == "cpp":
                if cpp_core_available():
                    configured_audio_muted = ctx.audio_muted
                    native_engine = CppCoreEngine.create(
                        right_model,
                        width,
                        height,
                        capacity=self.capacity,
                        render_annotations=False,
                        seg_model=self.seg_model,
                        depth_model=self.depth_model,
                        phi_mask=self.phi_mask, mine_dir=self.mine_dir,
                        demuxer=self.demuxer, record_mp4_path=self.record_mp4_path,
                        stream_codec=ctx.stream_codec,
                        audio_source=self.audio_source, audio_mute=configured_audio_muted,
                        clock_domain=self.clock_domain, burn_osd=self.burn_osd,
                        live_loop=self.live_loop, io_timeout_ms=self.io_timeout_ms,
                        pip_zoom=self.pip_zoom, rtp_dst=self.rtp_dst, sdp_out=self.sdp_out,
                        simd_enabled=self.simd_enabled, async_media=self.async_media, rtcp_port=self.rtcp_port,
                        rtsp_port=self.rtsp_port, igtl_port=self.igtl_port, yuv_simd=self.yuv_simd,
                        aux_video=self.aux_video, log_file=self.log_file,
                        rtsp_auth=self.rtsp_auth, clip_dir=self.clip_dir,
                        rtsp_timeout_sec=self.rtsp_timeout_sec, shm_sink=self.shm_sink,
                        enhance_vascular=self.enhance_vascular,
                        optics_enabled=self.optics_enabled, optics_strength=self.optics_strength,
                        specular_restore=self.specular_restore, safety_first=self.safety_first,
                        srtp_key=self.srtp_key,
                        gpu_preprocess=self.gpu_preprocess,
                        case_store=self.case_store, gpu_async=self.gpu_async,
                        detect_interval=self.detect_interval,
                        kalman_track=self.kalman_track, fec_group=self.fec_group,
                        fused_frontend=self.fused_frontend,
                        privacy_mode=self.privacy_mode, hud_style=self.hud_style,
                        hud_trail=self.hud_trail, hud_radar=self.hud_radar,
                        ep=self.ep, gpu_id=self.gpu_id, io_binding=self.io_binding,
                        forceps_span_mm=self.forceps_span_mm, camera_intrinsics=self.camera_intrinsics,
                        latency_target_ms=self.latency_target_ms,
                    )
                    with ctx.condition:
                        native_engine.set_optical_modality(ctx.optical_modality_mode)
                        native_engine.set_stream_codec(ctx.stream_codec)
                        if ctx.audio_muted != configured_audio_muted:
                            native_engine.set_audio_muted(ctx.audio_muted)
                            configured_audio_muted = ctx.audio_muted
                        native_engine.start(ctx.video_path)
                        native_engine.resume()
                    active_engine = "cpp"
                else:
                    fallback_reason = "rt_core.dll unavailable"
            if active_engine == "python":
                if not self.hud_trail or not self.hud_radar:
                    raise CppCoreUnsupportedError("HUD trail and radar configuration require the native P26 engine")
                if self.privacy_mode != "vignette" or self.hud_style != "precision":
                    raise CppCoreUnsupportedError("Privacy mask and HUD configuration require the native P25 engine")
                if not self.fused_frontend:
                    raise CppCoreUnsupportedError("Front-end configuration requires the native P24 engine")
                if self.kalman_track != 1 or self.fec_group:
                    raise CppCoreUnsupportedError("Kalman and FEC configuration require the native P23 engine")
                if self.detect_interval != 1:
                    raise CppCoreUnsupportedError("Detection interval requires the native P21 engine")
                if self.case_store is not None or not self.gpu_async:
                    raise CppCoreUnsupportedError("Case store and GPU transfer configuration require the native P20 engine")
                if self.gpu_preprocess != "auto":
                    raise CppCoreUnsupportedError("GPU preprocessing configuration requires the native P19 engine")
                if self.srtp_key:
                    raise CppCoreUnsupportedError("SRTP requires the native P18 engine")
                if self.optics_enabled:
                    raise CppCoreUnsupportedError("Optical compensation requires the native P34 engine")
                if self.enhance_vascular != "auto":
                    raise CppCoreUnsupportedError("Vascular enhancement requires the native P17 engine")
                if self.right_only:
                    raise RuntimeError("Binary streaming mode requires the C++ engine")
                if self.mine_dir:
                    raise RuntimeError("Hard example mining requires the native P7 engine")
                if self.record_mp4_path:
                    raise RuntimeError("MP4 recording requires the native P8 engine")
                if self.rtsp_timeout_sec != 15 or self.shm_sink:
                    raise RuntimeError("RTSP watchdog and shared memory require the native P16 engine")
                if self.rtsp_auth or self.clip_dir:
                    raise RuntimeError("RTSP authentication and event clips require the native P15 engine")
                if self.rtsp_port or not self.yuv_simd or self.aux_video or self.log_file:
                    raise RuntimeError("RTSP, YUV SIMD, auxiliary video and logging configuration require the native P14 engine")
                if (self.simd_enabled, self.async_media, self.rtcp_port) != (True, True, 0):
                    raise RuntimeError("SIMD, async media and RTCP configuration require the native P13 engine")
                if self.pip_zoom is not None or self.rtp_dst or self.sdp_out:
                    raise RuntimeError("PiP and RTP configuration require the native P12 engine")
                if self.burn_osd or self.live_loop or self.clock_domain != "auto":
                    raise RuntimeError("Clock and OSD configuration require the native P11 engine")
                roi_box = detect_roi_box(ctx.video_path, width, height)
                ctx.right_session = self._python_model(ctx.model_precision)
            with ctx.condition:
                if ctx.stop_requested:
                    return
                ctx.width = int(width)
                ctx.height = int(height)
                ctx.total_frames = int(total_frames)
                ctx.source_fps = float(fps)
                ctx.active_engine = active_engine
                ctx.active_ep = native_engine.active_ep if native_engine else "CPUExecutionProvider"
                ctx.ep_device_label = native_engine.ep_device_label if native_engine else "CPU"
                ctx.fallback_reason = fallback_reason
                if native_engine is not None:
                    native_engine.set_stream_codec(ctx.stream_codec)
                    # A pre-start preference may change before ownership transfers.
                    if ctx.audio_muted != configured_audio_muted:
                        native_engine.set_audio_muted(ctx.audio_muted)
                ctx.native_engine = native_engine
                native_engine = None  # Only the socket polls and closes the handle.
                if self.right_only:
                    ctx.left_done = ctx.capture_done = True
                ctx.state = "running"
                ctx.condition.notify_all()
            if self.right_only:
                return
            workers = [threading.Thread(
                target=self._left_worker,
                args=(ctx, left_session, left_input, image_size),
                name="compare-left",
                daemon=True,
            )]
            if active_engine == "python":
                workers.append(threading.Thread(
                    target=self._right_worker,
                    args=(ctx, roi_box),
                    name="compare-right-python",
                    daemon=True,
                ))
            with self._lock:
                self._threads.extend(workers)
            if ctx.stop_requested:
                return
            for worker in workers:
                worker.start()
            self._capture_loop(ctx, ctx.video_path)
        except BaseException as exc:
            self._fail_context(ctx, exc)
        finally:
            if native_engine is not None:
                native_engine.destroy()

    def _fail_context(self, ctx, exc):
        with ctx.condition:
            if ctx.state == "error":
                return
            ctx.error = f"{type(exc).__name__}: {exc}"
            ctx.state = "error"
            ctx.stop_requested = True
            try:
                ctx.ring.close()
            except Exception:
                pass
            try:
                ctx.left_queue.put_nowait(None)
            except Exception:
                pass
            ctx.condition.notify_all()

    def _maybe_finish_locked(self, ctx):
        if ctx.state in ("error", "idle", "starting"):
            return
        if ctx.capture_done and ctx.left_done and ctx.right_done:
            ctx.state = "finished"

    def _publish(self, ctx, side, payload):
        with ctx.condition:
            if ctx.stop_requested:
                return
            ctx.latest[side] = payload
            ctx.version += 1
            ctx.condition.notify_all()

    def _capture_loop(self, ctx, video_path):
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open video: {video_path}")
        interval = 1.0 / self.fps
        next_deadline = time.perf_counter()
        frame_index = 0
        last_pts_us = -1
        try:
            while True:
                stepped = False
                with ctx.condition:
                    while not ctx.stop_requested:
                        if not ctx.paused:
                            break
                        if ctx.collector_steps > 0:
                            ctx.collector_steps -= 1
                            stepped = True
                            break
                        ctx.condition.wait(timeout=0.05)
                    if ctx.stop_requested:
                        break
                decode_start_ns = time.perf_counter_ns()
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                capture_ns = time.perf_counter_ns()
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) * 1000.0
                fallback = round(frame_index * 1e6 / ctx.source_fps)
                pts_us = round(timestamp) if np.isfinite(timestamp) and timestamp >= 0 else fallback
                if pts_us <= last_pts_us:
                    pts_us = max(fallback, last_pts_us + max(1, round(1e6 / ctx.source_fps)))
                last_pts_us = pts_us
                item = {
                    "pts_us": pts_us,
                    "media_decode_ms": (capture_ns - decode_start_ns) / 1e6,
                    "phi_masked_regions": mask_phi(frame, self.phi_mask),
                    "frame_index": frame_index,
                    "capture_ns": capture_ns,
                    "frame": frame,
                }
                with ctx.condition:
                    if ctx.stop_requested:
                        break
                    ctx.left_queue.put(item)
                    if ctx.active_engine == "python":
                        ctx.ring.put(item)
                    ctx.captured = frame_index + 1
                    if stepped and ctx.paused:
                        ctx.left_permits += 1
                        if ctx.active_engine == "python":
                            ctx.right_permits += 1
                    ctx.condition.notify_all()
                frame_index += 1
                if ctx.total_frames and frame_index >= ctx.total_frames:
                    break
                if not stepped:
                    next_deadline += interval
                    now = time.perf_counter()
                    delay = next_deadline - now
                    if delay > 0:
                        with ctx.condition:
                            ctx.condition.wait_for(
                                lambda: ctx.stop_requested or ctx.paused, timeout=delay
                            )
                            if ctx.paused:
                                next_deadline = time.perf_counter()
                    elif delay < -0.5:
                        next_deadline = time.perf_counter()
        finally:
            capture.release()
            with ctx.condition:
                ctx.capture_done = True
                try:
                    ctx.left_queue.put_nowait(None)
                except Exception:
                    pass
                self._maybe_finish_locked(ctx)
                ctx.condition.notify_all()

    def _left_worker(self, ctx, session, input_name, image_size):
        try:
            while True:
                item = ctx.left_queue.get()
                if item is None:
                    break
                with ctx.condition:
                    ctx.condition.wait_for(
                        lambda: ctx.stop_requested or not ctx.paused or ctx.left_permits
                    )
                    if ctx.stop_requested:
                        break
                    if ctx.paused:
                        ctx.left_permits -= 1
                frame = item["frame"]
                capture_ns = item["capture_ns"]
                frame_index = int(item["frame_index"])
                infer_start_ns = time.perf_counter_ns()
                tensor = prepare_frame(frame, image_size)
                outputs = session.run(None, {input_name: tensor})
                infer_done_ns = time.perf_counter_ns()
                detections = decode_detections(
                    outputs[0], image_size, ctx.width, ctx.height
                )
                canvas = draw_baseline_frame(frame, detections)
                jpeg_start_ns = time.perf_counter_ns()
                jpeg_base64 = _jpeg_base64(canvas)
                jpeg_encode_ms = (time.perf_counter_ns() - jpeg_start_ns) / 1e6
                payload = {
                    "frame_index": frame_index,
                    "e2e_latency_ms": round(
                        (infer_done_ns - capture_ns) / 1_000_000.0, 3
                    ),
                    "infer_ms": round(
                        (infer_done_ns - infer_start_ns) / 1_000_000.0, 3
                    ),
                    "backlog_frames": int(ctx.left_queue.qsize()),
                    "detections": int(len(detections)),
                    "jpeg_base64": jpeg_base64,
                    "jpeg_encode_ms": jpeg_encode_ms,
                }
                self._publish(ctx, "left", payload)
        except BaseException as exc:
            self._fail_context(ctx, exc)
        finally:
            with ctx.condition:
                ctx.left_done = True
                self._maybe_finish_locked(ctx)
                ctx.condition.notify_all()

    def _right_worker(self, ctx, roi_box):
        tracker = PolypTrackerAnalyzer(roi_box=roi_box, fps=self.fps)
        try:
            while True:
                with ctx.condition:
                    ctx.condition.wait_for(
                        lambda: (
                            ctx.stop_requested
                            or (ctx.capture_done and not ctx.ring.count)
                            or (
                                ctx.ring.count and (not ctx.paused or ctx.right_permits)
                            )
                        )
                    )
                    if ctx.stop_requested or not ctx.ring.count:
                        break
                    if ctx.paused:
                        ctx.right_permits -= 1
                    item = ctx.ring.get_latest(timeout=0)
                    session, input_name, image_size = ctx.right_session
                frame = item["frame"]
                capture_ns = item["capture_ns"]
                frame_index = int(item["frame_index"])
                infer_start_ns = time.perf_counter_ns()
                tensor = prepare_frame(frame, image_size)
                prepared_ns = time.perf_counter_ns()
                outputs = session.run(None, {input_name: tensor})
                infer_done_ns = time.perf_counter_ns()
                detections = decode_detections(
                    outputs[0], image_size, ctx.width, ctx.height
                )
                tracker_start_ns = time.perf_counter_ns()
                snapshot = tracker.update(
                    detections, frame_index, ctx.width, ctx.height
                )
                tracker_done_ns = time.perf_counter_ns()
                canvas = draw_optimized_frame(frame, snapshot)
                area = snapshot.get("primary_norm_area_pct")
                dwell = snapshot.get("primary_track_duration_sec")
                jpeg_start_ns = time.perf_counter_ns()
                jpeg_base64 = _jpeg_base64(canvas)
                jpeg_encode_ms = (time.perf_counter_ns() - jpeg_start_ns) / 1e6
                payload = {
                    "frame_index": frame_index,
                    "e2e_latency_ms": round(
                        (infer_done_ns - capture_ns) / 1_000_000.0, 3
                    ),
                    **dict.fromkeys(OPTIONAL_TELEMETRY_FIELDS),
                    "schema_version": HEALTH_SCHEMA_VERSION,
                    "frame_infer_skipped": False,
                    "infer_ms": (infer_done_ns - prepared_ns) / 1e6,
                    "postprocess_ms": (tracker_start_ns - infer_done_ns) / 1e6,
                    "decode_ms": item["media_decode_ms"],
                    "demuxer_backend": "OpenCV",
                    "hw_decode_active": False,
                    "pts_us": item["pts_us"],
                    "demux_ms": 0.0,
                    "media_decode_ms": item["media_decode_ms"],
                    "sws_ms": 0.0,
                    "video_encoder_backend": "",
                    "quality_ms": None,
                    "preprocess_ms": (prepared_ns - infer_start_ns) / 1e6,
                    "tracker_ms": (tracker_done_ns - tracker_start_ns) / 1e6,
                    "dropped_frames": int(ctx.ring.overwritten_count),
                    "primary_track_id": snapshot.get("primary_track_id"),
                    "norm_area_pct": float(area) if area is not None else None,
                    "dwell_sec": float(dwell) if dwell is not None else None,
                    "primary_track_measured": bool(
                        snapshot.get("primary_track_measured")
                    ),
                    "primary_low_conf": bool(snapshot.get("primary_low_conf")),
                    "active_tracks": int(snapshot.get("active_tracks", 0)),
                    "confirmed_tracks": int(snapshot.get("confirmed_tracks", 0)),
                    "id_switches": int(snapshot.get("id_switches", 0)),
                    "eq_diameter_pct": None,
                    "aspect_ratio": None,
                    "velocity_px_s": None,
                    "blur_score": None,
                    "is_degraded": None,
                    "cam_scale": None,
                    "camera_sweep_px_s": None,
                    "ep_device_label": "CPU",
                    "phi_masked_regions": item["phi_masked_regions"],
                    "phi_mode": ("auto", "corners", "off").index(self.phi_mask),
                    "hard_cases_mined": 0,
                    "relative_depth": None,
                    "calibrated_sweep_speed": None,
                    "axial_motion_score": None,
                    "withdrawal_status": None,
                    "quadrant_coverage": None,
                    "blind_spot_mask": None,
                    "reid_recoveries": None,
                    "governor_level": None,
                    "stage2_runs": None,
                    "seg_backend": None,
                    "forceps_span_mm": self.forceps_span_mm,
                    "scale_calibrated": False,
                    "scale_mm_per_px": None,
                    "physical_diameter_mm": None,
                    "physical_area_mm2": None,
                    "mask_track_id": None,
                    "mask_frame_index": None,
                    "mask_area_pct": None,
                    "mask_raw_area_pct": None,
                    "mask_bbox_area_pct": None,
                    "mask_eq_diameter_pct": None,
                    "circularity": None,
                    "bbox_overestimation_pct": None,
                    "contour": [],
                    "tracks": list(snapshot.get("tracks", ())),
                    "optical_modality": 1 if ctx.optical_modality_mode == "nbi" else 0,
                    "nice_type": 0,
                    "nice_confidence": 0.0,
                    "jpeg_encode_ms": jpeg_encode_ms,
                    "stream_encode_ms": jpeg_encode_ms,
                    "jpeg_base64": jpeg_base64,
                }
                payload["last_frame_infer_ms"] = payload["infer_ms"]
                payload["last_frame_track_ms"] = payload["tracker_ms"]
                with ctx.condition:
                    if session is ctx.right_session[0]:
                        self._publish(ctx, "right", payload)
        except BaseException as exc:
            self._fail_context(ctx, exc)
        finally:
            with ctx.condition:
                ctx.right_done = True
                self._maybe_finish_locked(ctx)
                ctx.condition.notify_all()


async def _handle_command(websocket, engine, message):
    if not isinstance(message, dict):
        await websocket.send_json({"type": "error", "message": "invalid message"})
        return
    message_type = message.get("type", message.get("action"))
    try:
        if message_type == "start":
            video = str(message.get("video", ""))
            right_engine = str(message.get("right_engine", "cpp") or "cpp")
            options = {}
            if "right_engine" in message:
                options["right_engine"] = right_engine
            if "model_precision" in message:
                options["model_precision"] = message["model_precision"]
            if "optical_modality" in message:
                options["optical_modality"] = message["optical_modality"]
            if "stream_codec" in message:
                options["stream_codec"] = message["stream_codec"]
            await asyncio.to_thread(engine.start, video, **options)
            await websocket.send_json(
                {
                    "type": "ack",
                    "action": "start",
                    "state": "starting",
                    "video": video,
                    "requested_engine": right_engine,
                }
            )
        elif message_type == "config":
            ack = {"type": "ack", "action": "config"}
            if "model_precision" in message:
                ack["model_precision"] = await asyncio.to_thread(engine.configure, message["model_precision"])
            if "stream_codec" in message:
                ack["stream_codec"] = await asyncio.to_thread(engine.configure_stream_codec, message["stream_codec"])
            if len(ack) == 2:
                raise ValueError("config requires model_precision or stream_codec")
            await websocket.send_json(ack)
        elif message_type == "stream_codec":
            codec = await asyncio.to_thread(engine.configure_stream_codec, message.get("stream_codec"))
            await websocket.send_json({"type": "ack", "action": "stream_codec", "stream_codec": codec})
        elif message_type == "audio_mute":
            muted = await asyncio.to_thread(engine.set_audio_muted, message.get("muted"))
            await websocket.send_json({"type": "ack", "action": "audio_mute", "audio_muted": muted})
        elif message_type == "keyframe":
            await asyncio.to_thread(engine.request_keyframe)
            await websocket.send_json({"type": "ack", "action": "keyframe"})
        elif message_type == "modality":
            mode = await asyncio.to_thread(
                engine.configure_modality, message.get("optical_modality", "auto")
            )
            await websocket.send_json(
                {"type": "ack", "action": "modality", "optical_modality": mode}
            )
        elif message_type == "pause":
            state = await asyncio.to_thread(engine.pause)
            await websocket.send_json(
                {"type": "ack", "action": "pause", "state": state}
            )
        elif message_type == "resume":
            state = await asyncio.to_thread(engine.resume)
            await websocket.send_json(
                {"type": "ack", "action": "resume", "state": state}
            )
        elif message_type == "step":
            state = await asyncio.to_thread(engine.step)
            await websocket.send_json({"type": "ack", "action": "step", "state": state})
        elif message_type == "reset":
            state = await asyncio.to_thread(engine.reset)
            await websocket.send_json(
                {"type": "ack", "action": "reset", "state": state}
            )
        else:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": f"unknown message type: {message_type}",
                }
            )
    except Exception as exc:
        await websocket.send_json(
            {
                "type": "error",
                "action": message_type,
                "message": str(exc),
            }
        )


def create_app(
    video_dir=None,
    model_path=None,
    engine_factory=None,
    web_dir=None,
    seg_model=None,
    latency_target_ms=120.0,
    right_only=False,
    forceps_span_mm=7.0,
    depth_model=None,
    ep="auto",
    gpu_id=0,
    io_binding=True,
    phi_mask="auto",
    mine_dir=None,
    demuxer="ffmpeg",
    record_mp4_path=None,
    stream_codec="h264",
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
    optics_enabled=False, optics_strength=0.7, specular_restore=True, safety_first=True,
):
    _validate_igtl_port(igtl_port)
    _validate_optics(optics_enabled, optics_strength)
    _validate_av16_config(kalman_track, fec_group)
    safety_first = _normalize_hud_toggle("safety_first", safety_first)
    specular_restore = _normalize_hud_toggle("specular_restore", specular_restore)
    _validate_fused_frontend(fused_frontend)
    _visual_mode_codes(privacy_mode, hud_style)
    hud_trail = _normalize_hud_toggle("hud_trail", hud_trail)
    hud_radar = _normalize_hud_toggle("hud_radar", hud_radar)
    detect_interval = _normalize_detect_interval(detect_interval)
    _validate_enhance_vascular(enhance_vascular)
    _validate_av5_config(pip_zoom, rtp_dst, sdp_out)
    _validate_av6_config(simd_enabled, async_media, rtcp_port)
    _validate_av7_config(rtsp_port, yuv_simd, aux_video, log_file)
    _validate_av8_config(rtsp_auth, clip_dir)
    _validate_av9_config(rtsp_timeout_sec, shm_sink)
    _validate_srtp_key(srtp_key)
    _validate_gpu_preprocess(gpu_preprocess)
    _validate_av13_config(case_store, gpu_async)
    resolved_video_dir = Path(video_dir) if video_dir is not None else DEFAULT_VIDEO_DIR
    resolved_model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
    resolved_web_dir = Path(web_dir) if web_dir is not None else WEB_DIR

    if engine_factory is None:

        def build_engine():
            return CompareEngine(
                video_dir=resolved_video_dir,
                model_path=resolved_model_path,
                seg_model=seg_model,
                latency_target_ms=latency_target_ms,
                right_only=right_only,
                forceps_span_mm=forceps_span_mm, camera_intrinsics=camera_intrinsics,
                phi_mask=phi_mask, mine_dir=mine_dir,
                demuxer=demuxer, record_mp4_path=record_mp4_path,
                stream_codec=stream_codec,
                audio_source=audio_source, audio_mute=audio_mute,
                clock_domain=clock_domain, burn_osd=burn_osd,
                live_loop=live_loop, io_timeout_ms=io_timeout_ms,
                pip_zoom=pip_zoom, rtp_dst=rtp_dst, sdp_out=sdp_out,
                simd_enabled=simd_enabled, async_media=async_media, rtcp_port=rtcp_port,
                rtsp_port=rtsp_port, igtl_port=igtl_port, yuv_simd=yuv_simd, aux_video=aux_video, log_file=log_file,
                rtsp_auth=rtsp_auth, clip_dir=clip_dir,
                rtsp_timeout_sec=rtsp_timeout_sec, shm_sink=shm_sink,
                enhance_vascular=enhance_vascular,
                optics_enabled=optics_enabled, optics_strength=optics_strength,
                specular_restore=specular_restore, safety_first=safety_first,
                srtp_key=srtp_key,
                gpu_preprocess=gpu_preprocess,
                case_store=case_store, gpu_async=gpu_async,
                detect_interval=detect_interval,
                kalman_track=kalman_track, fec_group=fec_group,
                fused_frontend=fused_frontend,
                privacy_mode=privacy_mode, hud_style=hud_style,
                hud_trail=hud_trail, hud_radar=hud_radar,
                depth_model=depth_model, ep=ep, gpu_id=gpu_id, io_binding=io_binding,
            )

        engine_factory = build_engine

    app = FastAPI(title="Endoscope Real-Time Lesion Tracking Console")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.video_dir = resolved_video_dir
    app.state.model_path = resolved_model_path
    app.state.active_engine = None
    app.state.chrome_trace = '{"traceEvents":[]}'
    app.state.health_snapshot = None

    @app.get("/api/health")
    def api_health(response: Response):
        response.headers["Cache-Control"] = "no-store"
        engine = app.state.active_engine
        if engine is not None:
            health = getattr(engine, "health", None)
            snapshot = health() if health is not None else _unavailable_health(
                reason="Active gateway engine has no native health API")
        else:
            snapshot = app.state.health_snapshot or _unavailable_health(specular_restore=specular_restore, safety_first=safety_first)
        # Case selection is available before opening a socket. Do not substitute
        # a new selection for the owner of a cached, completed examination.
        if snapshot.get("state") == "idle" and not snapshot.get("native"):
            try:
                status, body = cases_json(case_store)
                if status == 200:
                    catalog = json.loads(body)
                    snapshot.update(active_case_id=catalog["active_case_id"], total_cases_count=len(catalog["cases"]))
            except (CppCoreError, OSError, AttributeError):
                pass  # Absent and legacy DLLs leave the catalog fields unavailable.
        return snapshot

    def control_error(exc):
        status = (422 if isinstance(exc, ValueError) else
                  501 if isinstance(exc, (CppCoreUnsupportedError, AttributeError)) else
                  409 if isinstance(exc, CppCoreStateError) else 503)
        return JSONResponse({"detail": str(exc)}, status_code=status,
                            headers={"Cache-Control": "no-store"})

    def config_object(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("duplicate configuration field")
        return values

    async def read_control_json(request, *, utf8_only=False):
        limit = 32 * 1024
        length = request.headers.get("content-length")
        if length is not None and (not length.isascii() or not length.isdecimal() or
                                   len(length) > 20 or int(length) > limit):
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400,
                                headers={"Cache-Control": "no-store"})
        body = bytearray()
        async for chunk in request.stream():
            if len(chunk) > limit - len(body):
                return JSONResponse({"detail": "HTTP request too large"}, status_code=400,
                                    headers={"Cache-Control": "no-store"})
            body.extend(chunk)
        return json.loads(body.decode("utf-8") if utf8_only else body, object_pairs_hook=config_object)

    async def case_request(action, request=None, field=None):
        headers = {"Cache-Control": "no-store"}
        try:
            value = ""
            if request is not None:
                values = await read_control_json(request, utf8_only=True)
                if isinstance(values, Response):
                    return values
                if not isinstance(values, dict) or values.keys() != {field} or not isinstance(values[field], str):
                    raise ValueError("Invalid case request")
                value = values[field]
            status, body = await asyncio.to_thread(cases_json, case_store, action, value)
            return Response(body, status_code=status, media_type="application/json", headers=headers)
        except (ValueError, RecursionError):
            return JSONResponse({"detail": "Invalid case request"}, status_code=400, headers=headers)
        except (CppCoreError, OSError, AttributeError):
            return JSONResponse({"detail": "Case catalog unavailable"}, status_code=503, headers=headers)

    @app.get("/api/cases")
    async def api_cases():
        return await case_request("list")

    @app.post("/api/cases")
    async def api_create_case(request: Request):
        return await case_request("create", request, "note")

    @app.post("/api/cases/select")
    async def api_select_case(request: Request):
        return await case_request("select", request, "id")

    @app.post("/api/config")
    async def api_config(request: Request):
        try:
            values = await read_control_json(request)
            if isinstance(values, Response):
                return values
            _split_runtime_config(values)
            engine = app.state.active_engine
            if engine is None:
                raise CppCoreStateError("Runtime configuration requires an active native session")
            health = await asyncio.to_thread(engine.update_runtime_config, **values)
            return JSONResponse({"status": "applied", "updated": values, "health": health},
                                headers={"Cache-Control": "no-store"})
        except RecursionError:
            return control_error(ValueError("invalid runtime configuration JSON"))
        except (ValueError, CppCoreError, AttributeError) as exc:
            return control_error(exc)

    @app.post("/api/clip/trigger")
    async def api_trigger_clip():
        try:
            engine = app.state.active_engine
            if engine is None:
                raise CppCoreStateError("Event clips require an active native session")
            accepted = await asyncio.to_thread(engine.trigger_event_clip)
            if accepted is False:
                raise CppCoreStateError("Event clip request was not accepted")
            return JSONResponse({"status": "queued", "accepted": True}, status_code=202,
                                headers={"Cache-Control": "no-store"})
        except (ValueError, CppCoreError, AttributeError) as exc:
            return control_error(exc)

    @app.api_route("/api/webrtc/offer", methods=["GET", "HEAD", "POST"])
    def unavailable_webrtc():
        return JSONResponse({"available": False, "webrtc": False, "transport": "websocket",
                             "protocols": ["RTAV", "RTFR"], "rtp_transport": False,
                             "reason": "No local libdatachannel WebRTC transport is installed; "
                                       "use RTAV H264 over WebSocket or MJPEG fallback."},
                            status_code=501, headers={"Cache-Control": "no-store"})

    @app.api_route("/live/{name:path}", methods=["GET", "HEAD"])
    def api_hls(name: str, request: Request):
        headers = {"Cache-Control": "no-store"}
        if not re.fullmatch(r"master\.m3u8|(?:(?:high|low)/)?(?:stream\.m3u8|init\.mp4|seg_[0-9]+\.m4s)", name):
            return Response(status_code=404, headers=headers)
        engine = app.state.active_engine
        if engine is None:
            return Response(status_code=503, headers=headers)
        try:
            data = engine.get_hls_resource(name)
        except ValueError:
            return Response(status_code=404 if name.endswith(".m4s") else 503, headers=headers)
        except (CppCoreError, AttributeError):
            return Response(status_code=503, headers=headers)
        media_type = ("application/vnd.apple.mpegurl" if name.endswith(".m3u8") else
                      "video/mp4" if name.endswith(".mp4") else "video/iso.segment")
        headers["Content-Length"] = str(len(data))
        return Response(b"" if request.method == "HEAD" else data, media_type=media_type, headers=headers)

    clip_cache = {}
    clip_cache_lock = threading.Lock()

    @app.get("/api/clips")
    def api_clips():
        clips = []
        active_cache_keys = set()
        directory = Path(clip_dir) if clip_dir else None
        if directory is not None and directory.is_dir() and not directory.is_symlink():
            for candidate in sorted(directory.iterdir(), key=lambda path: path.name):
                try:
                    path = _safe_clip_path(directory, candidate.name)
                    if path is None:
                        continue
                    info = path.stat()
                    key = (candidate.name, info.st_size, info.st_mtime_ns)
                    with clip_cache_lock:
                        if key not in clip_cache:
                            clip_cache[key] = _inspect_clip(path)
                        duration, metadata = clip_cache[key]
                    active_cache_keys.add(key)
                    clips.append({"filename": path.name, "size_bytes": info.st_size,
                                  "created_at": datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat(),
                                  "duration_seconds": duration,
                                  "url": "/api/clips/" + quote(path.name, safe=""), "metadata": metadata})
                except OSError:
                    continue  # A recorder or external owner can remove a clip during enumeration.
        with clip_cache_lock:
            for key in tuple(clip_cache):
                if key not in active_cache_keys:
                    del clip_cache[key]
        return JSONResponse({"clips": clips}, headers={"Cache-Control": "no-store"})

    @app.get("/api/clips/{filename:path}/sei")
    def api_clip_sei(filename: str):
        headers = {"Cache-Control": "no-store"}
        path = _safe_clip_path(Path(clip_dir), filename) if clip_dir else None
        if path is None:
            return JSONResponse({"detail": "Clip not found"}, status_code=404, headers=headers)
        try:
            before = path.lstat()
            timeline = _read_clip_sei(path)
            current = _safe_clip_path(Path(clip_dir), filename)
            if current is None or not os.path.samestat(before, current.lstat()):
                return JSONResponse({"detail": "Clip not found"}, status_code=404, headers=headers)
            return JSONResponse(timeline, headers=headers)
        except (CppCoreUnsupportedError, FileNotFoundError):
            return JSONResponse({"detail": "Local clip metadata reader unavailable"}, status_code=503, headers=headers)
        except (OSError, ValueError, TypeError, RecursionError):
            return JSONResponse({"detail": "Unreadable recorded clip"}, status_code=422, headers=headers)

    @app.api_route("/api/clips/{filename:path}", methods=["GET", "HEAD"])
    def api_clip(filename: str, request: Request):
        path = _safe_clip_path(Path(clip_dir), filename) if clip_dir else None
        if path is None:
            return Response(status_code=404)
        handle = None
        try:
            handle = path.open("rb")
            info = os.fstat(handle.fileno())
            current = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or not os.path.samestat(info, current) or
                    getattr(current, "st_file_attributes", 0) & 0x400):
                handle.close()
                return Response(status_code=404)
        except OSError:
            if handle is not None:
                handle.close()
            return Response(status_code=404)
        size = info.st_size
        selected = (_single_byte_range(request.headers.get("range"), size)
                    if request.method == "GET" and "if-range" not in request.headers else None)
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
        if selected is False:
            handle.close()
            headers["Content-Range"] = f"bytes */{size}"
            return Response(status_code=416, headers=headers)
        start, end = selected if selected is not None else (0, size - 1)
        length = max(0, end - start + 1)
        headers["Content-Length"] = str(length)
        if selected is not None:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        status = 206 if selected is not None else 200
        if request.method == "HEAD":
            handle.close()
            return Response(status_code=status, media_type="video/mp4", headers=headers)

        def chunks():
            with handle:
                handle.seek(start)
                remaining = length
                while remaining:
                    data = handle.read(min(64 * 1024, remaining))
                    if not data:
                        return
                    remaining -= len(data)
                    yield data
        return StreamingResponse(chunks(), status_code=status, media_type="video/mp4", headers=headers,
                                 background=BackgroundTask(handle.close))

    @app.get("/api/videos")
    def api_videos():
        return {"videos": list_test_videos(resolved_video_dir)}

    def photo_response(reset=False):
        engine = app.state.active_engine
        try:
            payload = engine.photodoc(reset=reset) if engine is not None else _empty_photodoc()
        except (CppCoreError, AttributeError, ValueError, OSError) as exc:
            return control_error(exc)
        return JSONResponse(payload, headers={"Cache-Control": "no-store"})

    @app.get("/api/photodoc")
    def api_photodoc():
        return photo_response()

    @app.post("/api/photodoc/reset")
    def api_photodoc_reset():
        return photo_response(reset=True)

    @app.get("/api/export/dicom")
    def api_export_dicom():
        engine = app.state.active_engine
        try:
            if engine is None:
                raise CppCoreStateError("DICOM export requires a frame")
            dataset = engine.export_dicom_sc()
        except CppCoreStateError:
            return Response("DICOM export requires a frame\n", status_code=409, media_type="text/plain",
                            headers={"Cache-Control": "no-store"})
        except (CppCoreError, OSError):
            return Response("Cannot export DICOM\n", status_code=500, media_type="text/plain",
                            headers={"Cache-Control": "no-store"})
        return Response(content=dataset, media_type="application/dicom", headers={
            "Content-Disposition": 'attachment; filename="endoscope_keyframe_sc.dcm"',
            "Cache-Control": "no-store",
        })

    def clinical_response(name, media_type, filename=None):
        engine = app.state.active_engine
        headers = {"Cache-Control": "no-store"}
        try:
            if engine is None or not hasattr(engine, "clinical_export"):
                raise CppCoreStateError("No native session")
            value = engine.clinical_export(name)
        except (CppCoreStateError, CppCoreUnsupportedError):
            return JSONResponse({"detail": "Native snapshot unavailable"}, status_code=409, headers=headers)
        except (CppCoreError, OSError, ValueError):
            return JSONResponse({"detail": "Clinical export failed"}, status_code=500, headers=headers)
        if filename:
            headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        response = Response if isinstance(value, bytes) else JSONResponse
        return response(content=value, media_type=media_type, headers=headers)

    @app.get("/api/export/dicom-sr-dcm")
    def api_export_dicom_sr():
        return clinical_response("export_dicom_sr", "application/dicom", "endoscope_dicom_sr_tid1500.dcm")

    @app.get("/api/export/bundle")
    def api_export_bundle():
        return clinical_response("export_bundle", "application/zip", "clinical_bundle.zip")

    @app.get("/api/export/fhir")
    def api_export_fhir():
        return clinical_response("export_fhir", "application/fhir+json", "endoscope_fhir_r4_bundle.json")

    @app.get("/api/audit/verify")
    def api_verify_audit():
        return clinical_response("verify_audit", "application/json")

    @app.get("/api/trace/chrome")
    def api_chrome_trace():
        engine = app.state.active_engine
        trace = engine.export_chrome_trace() if engine is not None else app.state.chrome_trace
        return Response(content=trace, media_type="application/json", headers={
            "Content-Disposition": 'attachment; filename="trace_event.json"', "Cache-Control": "no-store"})

    @app.get("/api/trace/perfetto")
    def api_perfetto_trace():
        engine = app.state.active_engine
        trace = engine.export_perfetto_trace() if engine is not None else (
            '{"traceEvents":[],"displayTimeUnit":"ms"}'
        )
        return Response(
            content=trace,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="endoscope_perfetto_trace.json"'},
        )

    @app.websocket("/ws/compare")
    async def ws_compare(websocket: WebSocket):
        await websocket.accept()
        engine = engine_factory()
        app.state.active_engine = engine
        app.state.chrome_trace = '{"traceEvents":[]}'
        app.state.health_snapshot = None
        receiver = asyncio.create_task(websocket.receive_json())
        last_version = -1
        last_status = None
        try:
            await websocket.send_json(
                {
                    "type": "hello",
                    "state": "idle",
                    "fps": TARGET_FPS,
                    "ws_port": PORT,
                    "right_only": right_only,
                }
            )
            while True:
                done, _ = await asyncio.wait({receiver}, timeout=0.02)
                if receiver in done:
                    try:
                        message = receiver.result()
                    except WebSocketDisconnect:
                        break
                    if isinstance(message, dict) and message.get("type") in (
                        "start",
                        "reset",
                    ):
                        last_version = -1
                        last_status = None
                    await _handle_command(websocket, engine, message)
                    receiver = asyncio.create_task(websocket.receive_json())
                snapshot = await asyncio.to_thread(engine.get_snapshot)
                state = snapshot.get("state", "idle")
                error = snapshot.get("error")
                status = (state, error, snapshot.get("model_precision"),
                          snapshot.get("active_ep"), snapshot.get("ep_device_label"), snapshot.get("right_done"),
                          snapshot.get("optical_modality_mode"), snapshot.get("stream_codec"),
                          snapshot.get("audio_muted"))
                if status != last_status:
                    await websocket.send_json(
                        {
                            "type": "status",
                            "model_precision": snapshot.get("model_precision"),
                            "available_models": snapshot.get("available_models", []),
                            "optical_modality_mode": snapshot.get("optical_modality_mode", "auto"),
                            "stream_codec": snapshot.get("stream_codec", "h264"),
                            "audio_muted": snapshot.get("audio_muted", False),
                            "active_ep": snapshot.get("active_ep"),
                            "ep_device_label": snapshot.get("ep_device_label"),
                            "right_done": snapshot.get("right_done", False),
                            "state": state,
                            "error": error,
                            "video": snapshot.get("video"),
                            "total_frames": snapshot.get("total_frames", 0),
                            "captured_frames": snapshot.get("captured_frames", 0),
                            "width": snapshot.get("width", 0),
                            "height": snapshot.get("height", 0),
                            "target_fps": snapshot.get("target_fps", TARGET_FPS),
                            "requested_engine": snapshot.get("requested_engine"),
                            "active_engine": snapshot.get("active_engine"),
                            "fallback_reason": snapshot.get("fallback_reason"),
                        }
                    )
                    last_status = status
                packet = snapshot.get("packet")
                if packet is not None:
                    await websocket.send_bytes(packet)
                left = snapshot.get("left")
                right = snapshot.get("right")
                if snapshot.get("version", -1) != last_version and (
                    left is not None or right is not None
                ):
                    await websocket.send_json(
                        {
                            "type": "frame",
                            "state": state,
                            "video": snapshot.get("video"),
                            "total_frames": snapshot.get("total_frames", 0),
                            "captured_frames": snapshot.get("captured_frames", 0),
                            "optical_modality_mode": snapshot.get("optical_modality_mode", "auto"),
                            "requested_engine": snapshot.get("requested_engine"),
                            "active_engine": snapshot.get("active_engine"),
                            "fallback_reason": snapshot.get("fallback_reason"),
                            "left": left,
                            "right": right,
                        }
                    )
                    last_version = snapshot.get("version", -1)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await websocket.send_json(
                    {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                )
            except Exception:
                pass
        finally:
            receiver.cancel()
            try:
                await receiver
            except BaseException:
                pass
            await asyncio.to_thread(engine.stop)
            if app.state.active_engine is engine:
                health = getattr(engine, "health", None)
                app.state.health_snapshot = health() if health is not None else None
                if hasattr(engine, "export_chrome_trace"):
                    app.state.chrome_trace = engine.export_chrome_trace()
                app.state.active_engine = None

    if resolved_web_dir.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(resolved_web_dir), html=True),
            name="web",
        )
    return app


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--phi-mask", choices=("auto", "corners", "off"), default="auto")
    parser.add_argument("--privacy-mode", choices=PRIVACY_MODES, default="vignette",
                        help="Native output mask, independent of upstream --phi-mask")
    parser.add_argument("--hud-style", choices=HUD_STYLES, default="precision")
    parser.add_argument("--hud-trail", choices=("on", "off"), default="on")
    parser.add_argument("--hud-radar", choices=("on", "off"), default="on")
    parser.add_argument("--mine-dir", type=Path, help="Enable local native hard-example capture")
    parser.add_argument("--demuxer", choices=("ffmpeg", "opencv"), default="ffmpeg")
    parser.add_argument("--stream-codec", choices=("h264", "mjpeg"), default="h264")
    parser.add_argument("--audio-source", choices=("auto", "wasapi", "synthetic", "off"), default="auto")
    parser.add_argument("--audio-mute", action="store_true", help="Mute synthesized native and RTAV acoustic cues")
    parser.add_argument("--clock-domain", choices=("auto", "file", "live"), default="auto")
    parser.add_argument("--live", action="store_true", help="Use the live audio master clock")
    parser.add_argument("--live-loop", action="store_true", help="Loop the native source at its real-time cadence")
    parser.add_argument("--burn-osd", nargs="?", const="on", choices=("on", "off"), default="off")
    parser.add_argument("--io-timeout-ms", type=int, default=2000)
    parser.add_argument("--pip-zoom", nargs="?", const="on", choices=("on", "off"), default=None,
                        help="PiP zoom; omitted follows burn-osd")
    parser.add_argument("--rtp-dst", default="", help="Optional native RTP destination host:port")
    parser.add_argument("--sdp-out", type=Path, help="Local SDP output path; requires --rtp-dst")
    parser.add_argument("--no-simd", action="store_true", help="Use scalar native OSD composition")
    parser.add_argument("--async-media", choices=("on", "off"), default="on")
    parser.add_argument("--rtcp-port", type=int, default=0, help="Native RTCP receiver port; 0 disables feedback")
    parser.add_argument("--igtl-port", default=18944, type=lambda s: -1 if s == "auto" else int(s),
                        help="Native OpenIGTLink loopback port, auto for ephemeral, 0 to disable")
    parser.add_argument("--rtsp-port", type=int, default=0, help="Native RTSP server port; 0 disables RTSP")
    parser.add_argument("--rtsp-timeout-sec", type=int, default=15, help="Native session inactivity timeout, 1..86400 s")
    parser.add_argument("--shm-sink", default="", help="Optional Windows named BGR24 shared-memory mapping")
    parser.add_argument("--yuv-simd", choices=("on", "off"), default="on")
    parser.add_argument("--aux-video", type=Path, help="Local auxiliary video for output-only PiP")
    parser.add_argument("--log-file", type=Path, help="Local native asynchronous diagnostic log")
    parser.add_argument("--rtsp-auth", default="", help="Optional local RTSP username:password; never logged")
    parser.add_argument("--clip-dir", type=Path, help="Local compressed event-clip directory")
    parser.add_argument("--optics", choices=("on", "off"), default="off")
    parser.add_argument("--optics-strength", type=float, default=0.7)
    parser.add_argument("--safety-first", choices=("on", "off"), default="on")
    parser.add_argument("--specular-restore", choices=("on", "off"), default="on")
    parser.add_argument("--enhance-vascular", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--srtp-key", default="", help="Optional native SRTP key; never logged")
    parser.add_argument("--gpu-preprocess", choices=("auto", "d3d11", "cpu"), default="auto")
    parser.add_argument("--gpu-async", choices=("on", "off"), default="on")
    parser.add_argument("--detect-interval", choices=("auto", "1", "2", "3"), default="1")
    parser.add_argument("--kalman-track", type=int, choices=(0, 1), default=1, help="Enable native Kalman tracking")
    parser.add_argument("--fused-frontend", type=int, choices=(0, 1), default=1,
                        help="Fuse native frame analysis and reuse grayscale planes for tracking")
    parser.add_argument("--fec-group", type=int, choices=(0, *range(2, 33)), default=0, metavar="N",
                        help="Video RTP packets per XOR parity group, 2..32; 0 disables FEC")
    parser.add_argument("--case-store", type=Path, help="Native case catalog (default: data/cases_catalog.jsonl)")
    parser.add_argument("--record-mp4", type=Path, help="Record PHI-masked native frames as fragmented MP4")
    parser.add_argument("--seg-model", type=Path, help="Local ONNX ROI model for the C++ engine")
    parser.add_argument("--depth-model", type=Path, help="Local relative depth model for native QC")
    parser.add_argument("--ep", choices=("auto", "cpu", "dml", "openvino"), default="auto")
    parser.add_argument("--gpu-id", type=int, default=0, help="DirectML adapter index")
    parser.add_argument("--no-io-binding", action="store_true")
    camera_options = ("camera-fx", "camera-fy", "camera-cx", "camera-cy",
                      "camera-dist-k1", "camera-dist-k2", "working-dist-mm")
    for option in camera_options:
        parser.add_argument("--" + option, type=float, default=0)
    parser.add_argument("--forceps-span-mm", type=float, default=7.0)
    parser.add_argument("--latency-target-ms", type=float, default=120.0)
    parser.add_argument("--right-only", action="store_true", help="Forward C++ RTAV/RTFR without the FIFO baseline")
    args = parser.parse_args()
    camera = tuple(getattr(args, name.replace("-", "_")) for name in camera_options)
    app = create_app(camera_intrinsics=camera if any(camera) else None,
                     seg_model=args.seg_model, latency_target_ms=args.latency_target_ms,
                     right_only=args.right_only, forceps_span_mm=args.forceps_span_mm,
                     depth_model=args.depth_model, ep=args.ep, gpu_id=args.gpu_id,
                     phi_mask=args.phi_mask, mine_dir=args.mine_dir, io_binding=not args.no_io_binding,
                     demuxer=args.demuxer, record_mp4_path=args.record_mp4,
                     stream_codec=args.stream_codec, audio_source=args.audio_source,
                     audio_mute=args.audio_mute, clock_domain="live" if args.live else args.clock_domain,
                     burn_osd=args.burn_osd == "on", live_loop=args.live_loop,
                     io_timeout_ms=args.io_timeout_ms,
                     pip_zoom=None if args.pip_zoom is None else args.pip_zoom == "on",
                     rtp_dst=args.rtp_dst, sdp_out=args.sdp_out or "",
                     simd_enabled=not args.no_simd, async_media=args.async_media == "on",
                     rtcp_port=args.rtcp_port, rtsp_port=args.rtsp_port, igtl_port=args.igtl_port,
                     yuv_simd=args.yuv_simd == "on", aux_video=args.aux_video or "",
                     log_file=args.log_file or "", rtsp_auth=args.rtsp_auth,
                     clip_dir=args.clip_dir or "", rtsp_timeout_sec=args.rtsp_timeout_sec,
                     shm_sink=args.shm_sink, enhance_vascular=args.enhance_vascular,
                     optics_enabled=args.optics == "on", optics_strength=args.optics_strength,
                     specular_restore=args.specular_restore == "on", safety_first=args.safety_first == "on",
                     srtp_key=args.srtp_key, gpu_preprocess=args.gpu_preprocess,
                     case_store=args.case_store, gpu_async=args.gpu_async == "on",
                     detect_interval=args.detect_interval, kalman_track=args.kalman_track, fec_group=args.fec_group,
                     fused_frontend=args.fused_frontend, privacy_mode=args.privacy_mode, hud_style=args.hud_style,
                     hud_trail=args.hud_trail, hud_radar=args.hud_radar)
    uvicorn.run(app, host="127.0.0.1" if args.right_only else HOST, port=PORT, log_level="info", ws_per_message_deflate=False)
else:
    app = create_app()
