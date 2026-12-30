"""AV8 production-DLL dual-client TCP/UDP A/V and compressed pre-trigger DVR.

Default: one 242-frame 102.mp4 pass; --frames is a bounded development check.
Two independent FFmpeg clients receive the same source concurrently. Timings
include inference and media work, not model construction or client negotiation;
these are localhost observations, not network capacity or real-time guarantees.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av1 import free_port
from experiments.benchmark_av7 import extract_sei

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
FFPROBE = FFMPEG.with_name("ffprobe.exe")


def command(args):
    result = subprocess.run([str(arg) for arg in args], cwd=ROOT,
                            capture_output=True, timeout=20)
    if result.returncode:
        raise RuntimeError("FFmpeg verification failed: " + result.stderr.decode(errors="replace")[-1600:])
    return result.stdout


def measure_media(path):
    info = json.loads(command([FFPROBE, "-v", "error", "-count_frames", "-show_streams",
                               "-show_packets", "-of", "json", path]))
    video = next(stream for stream in info["streams"] if stream["codec_type"] == "video")
    audio = next(stream for stream in info["streams"] if stream["codec_type"] == "audio")
    if (video["codec_name"] != "h264" or audio["codec_name"] != "aac"
            or int(audio["sample_rate"]) != 48000 or audio["channels"] != 1):
        raise AssertionError("Expected H264 + mono AAC48k streams")
    raw = command([FFMPEG, "-v", "error", "-i", path, "-map", "0:v:0", "-c:v", "copy",
                   "-bsf:v", "h264_mp4toannexb", "-f", "h264", "pipe:1"])
    pcm = command([FFMPEG, "-v", "error", "-err_detect", "explode", "-i", path,
                   "-map", "0:a:0", "-f", "f32le", "pipe:1"])
    # Decode the entire video, rather than trusting a packet counter or moov.
    command([FFMPEG, "-v", "error", "-err_detect", "explode", "-i", path,
             "-map", "0:v:0", "-f", "null", "-"])
    sei = extract_sei(raw)
    indices = [item["frame_index"] for item in sei]
    packets = [packet for packet in info["packets"] if packet["stream_index"] == video["index"]]
    count = int(video["nb_read_frames"])
    if (count != len(indices) or not indices or indices != sorted(set(indices))
            or not pcm or "K" not in packets[0]["flags"]):
        raise AssertionError("Missing decoded frames, ordered SEI, audio samples or initial IDR")
    return {"decoded_h264_frames": count, "sei_frames": len(indices),
            "sei_first_frame_index": indices[0], "sei_last_frame_index": indices[-1],
            "sei_frame_indices": indices, "decoded_audio_samples": len(pcm) // 4,
            "audio_packet_count": sum(packet["stream_index"] == audio["index"] for packet in info["packets"]),
            "h264_sha256": hashlib.sha256(raw).hexdigest(),
            "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
            "nonzero_audio_decoded": any(pcm),
            "file_bytes": path.stat().st_size, "first_video_packet_keyframe": True,
            "first_video_pts_seconds": float(packets[0]["pts_time"])}


def percentile(values, percent=95):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def run_pass(frames, directory):
    capture = cv2.VideoCapture(str(VIDEO))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    port, target = free_port(), frames - 3
    clips = directory / "clips"
    clients, client_logs = {}, {}
    step_ms, timeline = [], []
    trigger_index = max(2, min(frames - 3, round(frames * .64)))
    trigger_ms = None
    with CppCoreEngine(MODEL, width, height, ep="cpu", threads=2,
                       stream_codec="h264", audio_source="synthetic", clock_domain="file",
                       rtsp_port=port, clip_dir=clips, burn_osd=True, pip_zoom=True) as core:
        try:
            core.start(VIDEO)
            if core.step() != RT_RC_OK:
                raise AssertionError("Cannot prime RTSP parameter sets")
            core.poll_latest_packet()
            for transport in ("tcp", "udp"):
                client_logs[transport] = tempfile.TemporaryFile()
                clients[transport] = subprocess.Popen([
                    str(FFMPEG), "-hide_banner", "-loglevel", "warning", "-nostdin",
                    "-rtsp_transport", transport, "-analyzeduration", "0", "-probesize", "32",
                    "-i", f"rtsp://127.0.0.1:{port}/live", "-map", "0:v:0", "-map", "0:a:0",
                    "-c", "copy", "-frames:v", str(target), "-shortest", "-f", "matroska",
                    str(directory / (transport + ".mkv"))], cwd=ROOT,
                    stdout=subprocess.DEVNULL, stderr=client_logs[transport])
            deadline = time.monotonic() + 10
            while True:
                health = core.health()
                if health.get("rtsp_tcp_sessions") == 1 and health.get("rtsp_udp_sessions") == 1:
                    break
                if any(client.poll() is not None for client in clients.values()):
                    raise RuntimeError("RTSP client exited before both PLAY sessions")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Both RTSP transports did not enter PLAY")
                time.sleep(.002)
            started = time.perf_counter()
            for source_index in range(1, frames):
                if source_index == trigger_index:
                    trigger_start = time.perf_counter()
                    if not core.trigger_event_clip():
                        raise AssertionError("Manual event trigger not accepted")
                    trigger_ms = (time.perf_counter() - trigger_start) * 1000
                tick = time.perf_counter()
                if core.step() != RT_RC_OK:
                    raise AssertionError("Source ended before requested frame count")
                step_ms.append((time.perf_counter() - tick) * 1000)
                core.poll_latest_view()
                core.poll_latest_packet()
                health = core.health()
                timeline.append({"source_frame": source_index, "step_ms": step_ms[-1],
                                 **{key: health.get(key) for key in
                                    ("rtsp_tcp_sessions", "rtsp_udp_sessions", "rtsp_audio_packets_sent",
                                     "clips_saved_count", "encode_dropped_frames", "encode_queue_depth")}})
            send_wall_ms = (time.perf_counter() - started) * 1000
            for transport, client in clients.items():
                client.wait(timeout=15)
                if client.returncode:
                    client_logs[transport].seek(0)
                    raise RuntimeError("FFmpeg " + transport + " receive failed: " +
                                       client_logs[transport].read().decode(errors="replace")[-1600:])
            core.stop()
            final = core.health()
        finally:
            for client in clients.values():
                if client.poll() is None:
                    client.kill()
                client.wait(timeout=5)
            for log in client_logs.values():
                log.close()
    received = {transport: measure_media(directory / (transport + ".mkv")) for transport in clients}
    for observation in received.values():
        if observation["decoded_h264_frames"] != target:
            raise AssertionError("A dual-track client did not receive the requested video frames")
        observation["receive_fps_over_send_window"] = target * 1000 / send_wall_ms
    first, second = received.values()
    equal_video = first["sei_frame_indices"] == second["sei_frame_indices"]
    if not equal_video or first["h264_sha256"] != second["h264_sha256"]:
        raise AssertionError("Concurrent TCP/UDP clients received different H264/SEI")
    observations = [measure_media(path) for path in sorted(clips.glob("*.mp4"))]
    manual = [clip for clip in observations
              if clip["sei_first_frame_index"] < trigger_index <= clip["sei_last_frame_index"]]
    if not manual:
        raise AssertionError("No saved event contains the manual trigger and pre-trigger history")
    clip = max(manual, key=lambda item: item["sei_last_frame_index"])
    pre_seconds = (trigger_index - clip["sei_first_frame_index"]) / fps
    post_seconds = (clip["sei_last_frame_index"] - trigger_index) / fps
    if (frames == 242 and (pre_seconds < 5 or post_seconds < 1.9)):
        raise AssertionError(f"Formal clip does not preserve pre5s plus post2s: pre={pre_seconds:.3f}s, "
                             f"post={post_seconds:.3f}s, trigger={trigger_index}, "
                             f"clip={clip['sei_first_frame_index']}..{clip['sei_last_frame_index']}")
    if final.get("clips_saved_count") != len(observations) or final.get("encode_dropped_frames") != 0:
        raise AssertionError("DVR count mismatch or dropped media in stepped pass")
    return {"clients": received, "input_frames": frames, "requested_client_frames": target,
            "send_wall_ms": send_wall_ms, "video_and_sei_equal": equal_video,
            "audio_sample_payload_equal": first["pcm_sha256"] == second["pcm_sha256"],
            "max_tcp_sessions": max(item["rtsp_tcp_sessions"] for item in timeline),
            "max_udp_sessions": max(item["rtsp_udp_sessions"] for item in timeline),
            "rtsp_audio_packets_sent": final["rtsp_audio_packets_sent"],
            "clips_saved_count": final["clips_saved_count"], "trigger_source_frame": trigger_index,
            "trigger_call_ms": trigger_ms, "pre_seconds": pre_seconds, "post_seconds": post_seconds,
            "manual_clip": clip, "clips": observations, "step_mean_ms": statistics.mean(step_ms),
            "step_p95_ms": percentile(step_ms), "step_max_ms": max(step_ms),
            "encode_dropped_frames": final["encode_dropped_frames"], "timeline": timeline,
            "boundary": "One CPU2 QDQ stepped localhost pass. Initial parameter-set frame and client negotiation excluded. Receive FPS uses shared source-send window, not link capacity. Trigger acceptance is timed separately from async mux/drain; no hard-real-time or statistically zero overhead claim. Temporary recordings and child processes cleaned."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=242)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if not 8 <= args.frames <= 242:
        parser.error("--frames must be in 8..242")
    with tempfile.TemporaryDirectory(prefix="endoscope_av8_") as temporary:
        result = run_pass(args.frames, Path(temporary))
    checks = {"dual_transport_video_sei_equal": result["video_and_sei_equal"],
              "both_aac_tracks_decode": all(run["decoded_audio_samples"] > 0 for run in result["clients"].values()),
              "warning_audio_nonzero": args.frames != 242 or all(run["nonzero_audio_decoded"] for run in result["clients"].values()),
              "two_concurrent_sessions": result["max_tcp_sessions"] == result["max_udp_sessions"] == 1,
              "dvr_starts_with_idr": result["manual_clip"]["first_video_packet_keyframe"],
              "dvr_has_pretrigger_history": result["pre_seconds"] > 0,
              "no_media_drops": result["encode_dropped_frames"] == 0}
    if args.frames != 242:
        if args.publish:
            parser.error("--publish requires all 242 source frames")
        print(json.dumps({"checks": checks, "rtsp_dvr": result}, indent=2))
        return
    archive = {"experiment": "av8", "source_clip": "102", "requested_frames": args.frames,
               "measured_at_utc": datetime.now(timezone.utc).isoformat(), "rtsp_dvr": result, "checks": checks}
    if not all(checks.values()):
        raise AssertionError("AV8 acceptance failed")
    directory = ROOT / "experiments/results"
    if not directory.is_dir():
        directory = ROOT / "experiments"
    destination = directory / ("av8_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(archive, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"archive": destination.relative_to(ROOT).as_posix(), "checks": checks,
                      "clients": result["clients"], "clips_saved_count": result["clips_saved_count"],
                      "pre_seconds": result["pre_seconds"], "post_seconds": result["post_seconds"],
                      "trigger_call_ms": result["trigger_call_ms"]}, indent=2))
    if args.publish:
        from experiments.run_ablation import refresh_av8
        refresh_av8(destination)


if __name__ == "__main__":
    main()
