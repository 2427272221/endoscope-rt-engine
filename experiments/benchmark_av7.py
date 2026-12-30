"""AV7: paired native kernels and a real FFmpeg RTSP/UDP/H264+SEI client.

Default: one formal 242-frame 102.mp4 pass. --frames scales down checks.
Timings exclude decode/verification and OSD's one-time layout warmup. No historical
measurement is treated as a paired baseline; swscale is timed, not asserted to
use identical rounding. Temporary media/logs and child processes are scoped.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
FFPROBE = FFMPEG.with_name("ffprobe.exe")
PROBE = ROOT / "cpp_engine/build/av7_probe.exe"


def extract_sei(data):
    """Read UUID user_data_unregistered from actual received Annex-B bytes."""
    values = []
    for nal in re.split(b"\x00\x00(?:\x00)?\x01", data):
        if not nal or nal[0] & 31 != 6:
            continue
        rbsp = nal[1:].replace(b"\x00\x00\x03", b"\x00\x00")
        pos = 0
        while pos < len(rbsp) and rbsp[pos] != 128:
            kind = size = 0
            while pos < len(rbsp) and rbsp[pos] == 255:
                kind += 255
                pos += 1
            if pos == len(rbsp):
                raise ValueError("Truncated SEI kind")
            kind += rbsp[pos]
            pos += 1
            while pos < len(rbsp) and rbsp[pos] == 255:
                size += 255
                pos += 1
            if pos == len(rbsp):
                raise ValueError("Truncated SEI length")
            size += rbsp[pos]
            pos += 1
            payload = rbsp[pos:pos + size]
            if len(payload) != size:
                raise ValueError("Truncated SEI payload")
            if kind == 5 and payload[:16] == b"ENSC-RT-AV2-SEI0":
                values.append(json.loads(payload[16:]))
            pos += size
    return values


def rtsp_pass(video, model, frames, directory):
    capture = cv2.VideoCapture(str(video))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    received = directory / "received.h264"
    log = directory / "runtime.log"
    target = max(1, frames - 3)
    client = None
    with CppCoreEngine(model, width, height, ep="cpu", threads=2, stream_codec="h264",
                       audio_source="off", burn_osd=True, pip_zoom=True,
                       clock_domain="file", rtsp_port=port, aux_video=video,
                       log_file=log) as core:
        try:
            core.start(video)
            if core.step() != RT_RC_OK:
                raise AssertionError("Cannot prime SPS/PPS")
            core.poll_latest_packet()
            client = subprocess.Popen([
                str(FFMPEG), "-hide_banner", "-loglevel", "warning", "-nostdin",
                "-rtsp_transport", "udp", "-analyzeduration", "0", "-probesize", "32",
                "-i", f"rtsp://127.0.0.1:{port}/live", "-map", "0:v:0", "-an",
                "-c:v", "copy", "-frames:v", str(target), "-f", "h264", str(received),
            ], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            deadline = time.monotonic() + 5
            while not core.health()["rtsp_active_sessions"]:
                if client.poll() is not None:
                    raise RuntimeError("RTSP client failed: " + client.communicate()[1].decode(errors="replace")[-2000:])
                if time.monotonic() >= deadline:
                    raise TimeoutError("RTSP client did not negotiate PLAY")
                time.sleep(.002)
            observed = []
            started = time.perf_counter()
            for _ in range(1, frames):
                if core.step() != RT_RC_OK:
                    raise AssertionError("Clip ended early")
                core.poll_latest_view()
                core.poll_latest_packet()
                observed.append(core.av7_telemetry())
            wall_ms = (time.perf_counter() - started) * 1000
            _, stderr = client.communicate(timeout=10)
            if client.returncode:
                raise RuntimeError("FFmpeg RTSP receive failed: " + stderr.decode(errors="replace")[-2000:])
            final = core.health()
            core.stop()
        finally:
            if client is not None and client.poll() is None:
                client.kill()
                client.communicate(timeout=3)
    raw = received.read_bytes()
    sei = extract_sei(raw)
    decoded = subprocess.run([
        str(FFPROBE), "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_name,nb_read_frames", "-of", "json", str(received),
    ], capture_output=True, text=True, check=True, timeout=10)
    stream = json.loads(decoded.stdout)["streams"][0]
    decoded_frames = int(stream["nb_read_frames"])
    frame_indices = [item["frame_index"] for item in sei]
    if stream["codec_name"] != "h264" or decoded_frames != target or len(sei) != target:
        raise AssertionError("RTSP did not deliver one valid UUID SEI per decoded H264 frame")
    if frame_indices != sorted(set(frame_indices)):
        raise AssertionError("Received SEI frame order is not strictly monotonic")
    if not all(item["telemetry"]["rtsp_port"] == port for item in sei):
        raise AssertionError("RTSP AU did not preserve P14 SEI")
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    if not lines or lines[-1]["event"] != "engine_stop":
        raise AssertionError("Async structured logger did not drain")
    return {"input_frames": frames, "requested_client_frames": target,
            "decoded_h264_frames": decoded_frames, "sei_frames": len(sei),
            "sei_first_frame_index": frame_indices[0], "sei_last_frame_index": frame_indices[-1],
            "received_bytes": len(raw), "send_wall_ms": wall_ms,
            "aux_stream_observed": any(item["aux_stream_active"] for item in observed),
            "yuv_simd_observed": any(item["yuv_simd_active"] for item in observed),
            "max_rtsp_sessions": max(item["rtsp_active_sessions"] for item in observed),
            "log_entries": len(lines), "log_dropped_entries": final["log_dropped_entries"],
            "log_queue_high_water": final["log_queue_high_water"],
            "client": "local FFmpeg RTSP/1.0 over TCP control, RTP/UDP unicast; ffprobe decodes received H264",
            "boundary": "Model/startup/initial SPS-PPS frame excluded; synchronous stepped source with auxiliary loop. Client exits after bounded frame count and TEARDOWN; temporary files removed."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--frames", type=int, default=242)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.frames < 4:
        parser.error("--frames must be >= 4")
    with tempfile.TemporaryDirectory(prefix="rt-av7-") as temporary:
        directory = Path(temporary)
        native_path = directory / "kernels.json"
        subprocess.run([str(PROBE), "--video", str(args.video), "--frames", str(args.frames),
                        "--json", str(native_path)], cwd=ROOT, check=True, timeout=30)
        native = json.loads(native_path.read_text(encoding="utf-8"))
        network = rtsp_pass(args.video, args.model, args.frames, directory)
    result = {"experiment": "av7", "source_clip": args.video.stem,
              "requested_frames": args.frames, "kernels": native, "rtsp": network,
              "osd_boundary": "Real decoded 102.mp4 YUV420P planes; fixed-point BT601 limited-range scalar/AVX2 and swscale timed separately on same planes. OSD render_into uses reusable output after eight untimed warmups; full HUD/12-point contour/radar/lesion PiP, dual case also AUX FEED. Synthetic diagnostic overlays, not detector predictions. Decode, comparison, auxiliary scaling and encode outside single-OSD timing; dual timing includes cached auxiliary compositing.",
              "targets": {"osd_mean_below_1ms": native["osd_mean_ms"] < 1,
                          "osd_p95_below_1ms": native["osd_p95_ms"] < 1,
                          "p95_below_historical_av6_1_111ms": native["osd_p95_ms"] < 1.111},
              "checks": {"pixel_error_at_most_1": native["max_channel_error"] <= 1,
                         "rtsp_h264_sei_roundtrip": network["sei_frames"] == network["decoded_h264_frames"] > 0,
                         "aux_stream_active": network["aux_stream_observed"],
                         "logger_drained": network["log_entries"] > 0}}
    archive_dir = ROOT / "experiments"
    if (archive_dir / "results").is_dir():
        archive_dir /= "results"
    archive = archive_dir / ("av7_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with archive.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"archive": archive.relative_to(ROOT).as_posix(), "kernels": {k:v for k,v in native.items() if k != "samples"},
                      "rtsp": network, "targets": result["targets"], "checks": result["checks"]}, indent=2))
    if not all(result["checks"].values()):
        raise AssertionError("AV7 objective checks failed")
    if args.publish:
        from experiments.run_ablation import refresh_av7
        refresh_av7(archive)


if __name__ == "__main__":
    main()
