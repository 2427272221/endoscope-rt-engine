"""AV-5 production P12, actual UDP/RFC6184, local FFmpeg and browser acceptance.

Default: all 242 frames of 102.mp4; --limit 1..242 is a shorter pipeline smoke.
The separate SDP decoder smoke always uses at most 16 source frames. Temporary
SDP/media, UDP sockets, receiver threads and child processes are invocation-owned.
Only numeric/allowlisted observations are retained in av5_<UTC>.json.
"""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import socket
from statistics import fmean
import struct
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_ENDED
from experiments.benchmark_av1 import BUILD, CLI, CDP, child, chrome_executable, free_port, wait_http
from experiments.benchmark_av4 import click, unpack_packet
from experiments.run_ablation import percentile

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
PROBE = BUILD / "av5_probe.exe"
HISTORICAL_MEAN_MS = 7.364917769
HISTORICAL_P95_MS = 10.227380
SEI_UUID = b"ENSC-RT-AV2-SEI0"
P12_FIELDS = (
    "working_set_mb", "rtp_packets_sent", "rtp_bytes_sent", "rtp_packets_dropped", "rtp_send_errors",
    "vad_noise_suppressed", "bandpass_rms_dbfs", "zero_crossing_rate", "pip_enabled", "worker_busy",
    "worker_queue_depth", "worker_queue_high_water", "audio_capture_depth", "audio_capture_high_water",
    "audio_cue_depth", "audio_cue_high_water", "audio_marker_depth", "audio_marker_high_water",
    "stream_encode_ms",
)
DOM_FIELDS = ("rtpSent", "rtpLoss", "vadBandpass", "vadSuppressed", "workingSet", "workerState",
              "workerQueue", "captureQueue", "cueQueue", "markerQueue", "pipState", "streamEncode")


def video_properties(video):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Cannot open local source clip")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if min(width, height) < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid source geometry or frame rate")
        return width, height, fps
    finally:
        capture.release()


def normalized_nals(annexb):
    """Normalize only Annex-B framing/trailing_zero_8bits, never H264 content."""
    parts = re.split(b"\x00\x00\x00\x01|\x00\x00\x01", annexb)
    if len(parts) < 2 or parts[0].strip(b"\0"):
        raise ValueError("Missing Annex-B start codes")
    nals = tuple(part.rstrip(b"\0") for part in parts[1:])
    if any(not nal or nal[0] & 128 for nal in nals):
        raise ValueError("Invalid H264 NAL header")
    return nals


def project_sei(nals):
    found = []
    for nal in nals:
        if nal[0] & 31 != 6:
            continue
        rbsp = re.sub(b"\x00\x00\x03(?=[\x00-\x03])", b"\x00\x00", nal[1:])
        cursor = 0
        while cursor < len(rbsp) and rbsp[cursor:] != b"\x80":
            values = []
            for _ in range(2):
                value = 0
                while cursor < len(rbsp) and rbsp[cursor] == 255:
                    value += 255
                    cursor += 1
                if cursor == len(rbsp):
                    raise ValueError("Truncated SEI type/length")
                value += rbsp[cursor]
                cursor += 1
                values.append(value)
            kind, length = values
            if cursor + length > len(rbsp):
                raise ValueError("Truncated SEI payload")
            payload = rbsp[cursor:cursor + length]
            cursor += length
            if kind == 5 and payload.startswith(SEI_UUID):
                found.append(json.loads(payload[len(SEI_UUID):]))
    return found


def pip_render_predicate(tracks, width, height, enabled):
    """Infer eligibility using the production renderer's gates; NOT visibility telemetry."""
    top = 82  # burn_osd=True always enables the HUD in this experiment.
    radar = width >= 300 and height >= 244
    bottom = height - (180 if radar else 8)
    if not enabled or width < 162 or bottom - top < 146:
        return False
    for track in tracks:
        box = tuple(float(getattr(track, key)) for key in ("x1", "y1", "x2", "y2"))
        x1, y1, x2, y2 = box
        if int(track.state) == 1 and all(map(math.isfinite, box)) and x2 > x1 and y2 > y1 and (
                min(x2, width) > max(x1, 0) and min(y2, height) > max(y1, 0)):
            return True
    return False


class UdpReceiver:
    """Drain concurrently; parsing is deferred so receiver work cannot delay recvfrom."""
    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            self.socket.bind(("127.0.0.1", 0))
            self.socket.settimeout(.15)
        except BaseException:
            self.socket.close()
            raise
        self.port = self.socket.getsockname()[1]
        self.buffer_bytes = self.socket.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        self.packets = []
        self.error = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._receive, name="av5-udp-receiver")

    def _receive(self):
        try:
            while True:
                try:
                    packet, _ = self.socket.recvfrom(65535)
                except socket.timeout:
                    if self.stopping.is_set():
                        break
                    continue
                self.packets.append((time.perf_counter(), packet))
        except OSError as error:
            if not self.stopping.is_set():
                self.error = error

    def __enter__(self):
        try:
            self.thread.start()
        except BaseException:
            self.socket.close()
            raise
        return self

    def __exit__(self, *_):
        self.stopping.set()
        self.thread.join(timeout=3)
        self.socket.close()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("UDP receiver did not stop")
        if self.error is not None:
            raise RuntimeError("UDP receiver failed") from self.error


def rtp_header(packet):
    if len(packet) < 12 or packet[0] >> 6 != 2 or packet[1] & 127 != 96:
        raise ValueError("Invalid RTP version/header/payload type")
    sequence, timestamp, ssrc = struct.unpack_from(">HII", packet, 2)
    offset = 12 + 4 * (packet[0] & 15)
    if packet[0] & 16:
        if offset + 4 > len(packet):
            raise ValueError("Truncated RTP extension")
        offset += 4 + 4 * struct.unpack_from(">H", packet, offset + 2)[0]
    end = len(packet)
    if packet[0] & 32:
        if not packet[-1] or packet[-1] > end - offset:
            raise ValueError("Invalid RTP padding")
        end -= packet[-1]
    if offset >= end:
        raise ValueError("Empty RTP payload")
    return sequence, timestamp, ssrc, bool(packet[1] & 128), packet[offset:end]


def reconstruct_rfc6184(packets):
    nals, fragment = [], None
    marked = False
    previous = None
    for sequence, marker, payload in packets:
        if previous is not None and sequence != (previous + 1) & 65535:
            return None
        previous = sequence
        if marked:
            raise ValueError("RTP packet after access-unit marker")
        kind = payload[0] & 31
        if 1 <= kind <= 23:
            if fragment is not None:
                return None
            nals.append(payload)
        elif kind == 24:  # STAP-A, even though today's native sender uses single/FU-A.
            if fragment is not None:
                return None
            offset = 1
            while offset < len(payload):
                if offset + 2 > len(payload):
                    raise ValueError("Truncated STAP-A length")
                length = struct.unpack_from(">H", payload, offset)[0]
                offset += 2
                if not length or offset + length > len(payload):
                    raise ValueError("Truncated STAP-A NAL")
                nals.append(payload[offset:offset + length])
                offset += length
        elif kind == 28:  # FU-A, preserving original NRI/type.
            if len(payload) < 3 or payload[1] & 32:
                raise ValueError("Invalid FU-A header")
            start, end = bool(payload[1] & 128), bool(payload[1] & 64)
            original = bytes([(payload[0] & 224) | (payload[1] & 31)])
            if start:
                if fragment is not None or end:
                    raise ValueError("Invalid FU-A start")
                fragment = bytearray(original)
            elif fragment is None:
                return None
            elif fragment[:1] != original:
                raise ValueError("FU-A header changed inside a fragment")
            fragment.extend(payload[2:])
            if end:
                nals.append(bytes(fragment))
                fragment = None
        else:
            raise ValueError("Unsupported RFC6184 packetization")
        marked = marker
    if not marked or fragment is not None or not nals:
        return None
    return tuple(nal.rstrip(b"\0") for nal in nals)


def analyze_udp(receiver, expected, final_p12):
    groups, extended_sequences = {}, set()
    duplicates = reordered = 0
    highest = None
    stream_ssrc = None
    for arrival, packet in receiver.packets:
        sequence, timestamp, ssrc, marker, payload = rtp_header(packet)
        if stream_ssrc is None:
            stream_ssrc = ssrc
        elif stream_ssrc != ssrc:
            raise AssertionError("Loopback received multiple RTP sources")
        extended = sequence if highest is None else highest + ((sequence - highest + 32768) % 65536 - 32768)
        if extended in extended_sequences:
            duplicates += 1
            continue
        if highest is not None and extended < highest:
            reordered += 1
        highest = extended if highest is None else max(highest, extended)
        extended_sequences.add(extended)
        groups.setdefault(timestamp, []).append((arrival, extended, sequence, marker, payload))
    completed, matched, sei_frames, completion_times = 0, 0, 0, []
    for timestamp, records in groups.items():
        records.sort(key=lambda row: row[1])
        nals = reconstruct_rfc6184([(row[2], row[3], row[4]) for row in records])
        if nals is None:
            continue
        completed += 1
        completion_times.append(max(row[0] for row in records))
        reference = expected.get(timestamp)
        if reference is None or nals != reference["nals"]:
            raise AssertionError("Same-PTS RTP H264 differs from normalized RTAV video bytes")
        metadata = project_sei(nals)
        if len(metadata) != 1 or metadata[0]["frame_index"] != reference["frame_index"] or (
                metadata[0]["telemetry"]["pts_us"] != reference["pts_us"]):
            raise AssertionError("RTP project SEI missing or misaligned")
        matched += 1
        sei_frames += 1
    unique = len(extended_sequences)
    gaps = max(extended_sequences) - min(extended_sequences) + 1 - unique if unique else 0
    sent = int(final_p12["rtp_packets_sent"])
    missing = max(0, sent - unique)
    span = max(completion_times) - min(completion_times) if len(completion_times) > 1 else None
    result = {
        "packets_sent": sent, "bytes_sent": int(final_p12["rtp_bytes_sent"]),
        "packets_received": len(receiver.packets), "unique_packets_received": unique,
        "bytes_received": sum(len(packet) for _, packet in receiver.packets),
        "sequence_gaps": gaps, "sequence_duplicates": duplicates, "sequence_reordered": reordered,
        "missing_sent_packets": missing, "loss_pct": 100 * missing / sent if sent else None,
        "packets_dropped": int(final_p12["rtp_packets_dropped"]), "send_errors": int(final_p12["rtp_send_errors"]),
        "completed_frames": completed, "payload_matched_frames": matched, "sei_frames": sei_frames,
        "receive_fps": (completed - 1) / span if span else None,
        "receive_span_seconds": span, "socket_receive_buffer_bytes": receiver.buffer_bytes,
        "comparison": "Exact normalized NAL bytes, same source PTS mapped to 90kHz RTP; Annex-B start codes/trailing zero bytes excluded",
        "rate_boundary": "First to last completed access-unit arrival on paced-by-step local inference; not source-FPS or sustained network capacity",
    }
    if not sent or unique != sent or result["bytes_received"] != result["bytes_sent"] or (
            gaps or duplicates or reordered or result["packets_dropped"] or result["send_errors"] or matched != len(expected)):
        raise AssertionError("UDP loopback did not deliver every source access unit exactly once")
    return result


def pipeline_pass(video, model, limit, directory):
    width, height, fps = video_properties(video)
    samples, expected = [], {}
    with UdpReceiver() as receiver:
        with CppCoreEngine(model, width, height, render_annotations=False, ep="cpu", threads=2,
                           burn_osd=True, pip_zoom=None, rtp_dst=f"127.0.0.1:{receiver.port}",
                           sdp_out=str(directory / "loopback.sdp"), audio_source="auto",
                           stream_codec="h264", latency_target_ms=1000000.0) as core:
            core.start(video)
            started = time.perf_counter()
            for _ in range(limit):
                if core.step() == RT_RC_ENDED:
                    raise AssertionError("Source ended before requested frame limit")
                frame, packet = core.poll_latest_view(), core.poll_latest_packet()
                if frame is None or packet is None or bytes(packet[:4]) != b"RTAV":
                    raise AssertionError("Each production step must publish both native view and RTAV packet")
                header, video_data, _ = unpack_packet(packet)
                telemetry, p12 = core.telemetry(), core.av5_telemetry()
                if int(telemetry.frame_index) != header["frame_index"] or int(telemetry.pts_us) != header["telemetry"]["pts_us"]:
                    raise AssertionError("Native view and packet are not the same frame/PTS")
                if not telemetry.osd_enabled or not p12["pip_enabled"] or telemetry.clock_domain != 0:
                    raise AssertionError("Expected CPU production burn-OSD/PiP-auto FILE_PTS configuration")
                for field in P12_FIELDS:
                    if field not in header["telemetry"] or not isinstance(header["telemetry"][field], (int, float, bool)):
                        raise AssertionError("Native RTAV omitted flat P12 telemetry")
                nals = normalized_nals(bytes(video_data))
                pts = int(telemetry.pts_us)
                timestamp = (pts // 1000000 * 90000 + pts % 1000000 * 9 // 100) & 0xffffffff
                if timestamp in expected:
                    raise AssertionError("Source PTS collided at RTP clock precision")
                metadata = project_sei(nals)
                if len(metadata) != 1 or metadata[0]["frame_index"] != header["frame_index"] or metadata[0]["telemetry"]["pts_us"] != pts:
                    raise AssertionError("Production RTAV project SEI does not identify this frame")
                expected[timestamp] = {"nals": nals, "pts_us": pts, "frame_index": int(telemetry.frame_index)}
                tracks = core.tracks()
                samples.append({"frame_index": int(telemetry.frame_index), "pts_us": pts,
                                "confirmed_tracks": int(telemetry.confirmed_tracks),
                                "pip_render_predicate": pip_render_predicate(tracks, width, height, p12["pip_enabled"]),
                                "osd_ms": float(telemetry.osd_compose_ms), "video_bytes": len(video_data),
                                "rtav_bytes": len(packet), "sei_messages": len(metadata), **p12})
            wall_ms = (time.perf_counter() - started) * 1000
            final_p12 = core.av5_telemetry()
            health = core.health()
            if health.get("schema_version") != 12 or health.get("rtp", {}).get("packets_sent") != final_p12["rtp_packets_sent"]:
                raise AssertionError("Native health and completed RTP sends disagree")
            core.stop()
    rtp = analyze_udp(receiver, expected, final_p12)
    osd = [sample["osd_ms"] for sample in samples]
    encode = [sample["stream_encode_ms"] for sample in samples]
    mean, p95 = fmean(osd), percentile(osd, 95)
    confirmed = sum(sample["confirmed_tracks"] > 0 for sample in samples)
    pip_predicate = sum(sample["pip_render_predicate"] for sample in samples)
    return {
        "frames": len(samples), "source_fps": fps, "width": width, "height": height,
        "ep_requested": "cpu", "threads": 2, "burn_osd": True, "pip_mode": "auto", "pip_enabled": True,
        "confirmed_frames": confirmed, "confirmed_frame_coverage_pct": 100 * confirmed / len(samples),
        "pip_predicate_frames": pip_predicate, "pip_predicate_coverage_pct": 100 * pip_predicate / len(samples),
        "coverage_basis": "Confirmed frames are observed P12/native track counts; PiP count is inferred from the exact renderer eligibility predicate, NOT measured compositor visibility",
        "osd_compose_mean_ms": mean, "osd_compose_p95_ms": p95,
        "historical_comparison": {
            "historical_mean_ms": HISTORICAL_MEAN_MS, "historical_p95_ms": HISTORICAL_P95_MS,
            "historical_mean_over_current_ratio": HISTORICAL_MEAN_MS / mean if mean else None,
            "historical_p95_over_current_ratio": HISTORICAL_P95_MS / p95 if p95 else None,
            "interpretation": "Historical ratios only, NOT a controlled paired speedup; different runs/workloads and PiP coverage may differ",
        },
        "stream_encode_mean_ms": fmean(encode), "stream_encode_p95_ms": percentile(encode, 95),
        "pipeline_wall_ms": wall_ms, "pipeline_effective_fps": len(samples) * 1000 / wall_ms,
        "rtp": rtp, "final_health": health, "samples": samples,
    }


@contextmanager
def available_rtp_pair():
    """Reserve/check both RTP and RTCP until immediately before FFmpeg launch."""
    sockets = []
    try:
        for _ in range(32):
            first = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            second = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                if port == 65535:
                    raise OSError("No adjacent RTCP port")
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                first.close()
                second.close()
                continue
            sockets = [first, second]
            yield port, sockets
            return
        raise RuntimeError("Cannot reserve a local RTP/RTCP port pair")
    finally:
        for sock in sockets:
            sock.close()


def ffmpeg_sdp_smoke(video, model, directory):
    width, height, fps = video_properties(video)
    sdp, raw = directory / "original.sdp", directory / "decoded.rgb"
    decoded_target = 8
    with available_rtp_pair() as (port, reservations):
        with CppCoreEngine(model, width, height, render_annotations=False, ep="cpu", threads=2,
                           burn_osd=True, pip_zoom=None, rtp_dst=f"127.0.0.1:{port}", sdp_out=str(sdp),
                           stream_codec="h264", audio_source="off", latency_target_ms=1000000.0) as core:
            core.start(video)
            # Native encoder must see one real frame to publish SPS/PPS in the original SDP.
            if core.step() == RT_RC_ENDED or core.poll_latest_view() is None or core.poll_latest_packet() is None:
                raise AssertionError("Cannot prime native SDP generation")
            original = sdp.read_bytes()
            if b"sprop-parameter-sets=" not in original or b"m=video " not in original:
                raise AssertionError("Native SDP lacks encoder parameter sets")
            for sock in reservations:
                sock.close()
            command = [str(FFMPEG), "-hide_banner", "-loglevel", "debug", "-nostdin", "-y",
                       "-protocol_whitelist", "file,udp,rtp", "-analyzeduration", "1", "-probesize", "32",
                       "-i", str(sdp), "-map", "0:v:0", "-an", "-frames:v", str(decoded_target),
                       "-pix_fmt", "rgb24", "-f", "rawvideo", str(raw)]
            ready, reader_error = threading.Event(), []
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            def consume_log():
                try:
                    for line in iter(process.stderr.readline, b""):
                        # Emitted after avformat_open_input opened SDP's UDP sockets.
                        if b"Before avformat_find_stream_info" in line:
                            ready.set()
                except OSError as error:
                    reader_error.append(error)
            reader = threading.Thread(target=consume_log, name="av5-ffmpeg-log")
            reader.start()
            sent_frames = 1
            try:
                if not ready.wait(timeout=10):
                    raise RuntimeError("Local FFmpeg did not open the original SDP receiver")
                core.request_keyframe()
                # At most 16 native frames including priming; decoder must output eight.
                for _ in range(15):
                    if process.poll() is not None:
                        break
                    if core.step() == RT_RC_ENDED or core.poll_latest_view() is None or core.poll_latest_packet() is None:
                        raise AssertionError("Native SDP smoke source ended early")
                    sent_frames += 1
                    time.sleep(1 / fps)
                try:
                    code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    raise AssertionError("FFmpeg did not decode eight RTP frames before the bounded smoke ended") from None
                reader.join(timeout=2)
                if code or reader_error:
                    raise AssertionError("Local FFmpeg failed decoding the original native SDP")
                frame_bytes = width * height * 3
                size = raw.stat().st_size if raw.is_file() else 0
                if size != decoded_target * frame_bytes:
                    raise AssertionError("FFmpeg command success did not produce eight complete RGB frames")
                with raw.open("rb") as handle:
                    if not any(handle.read(frame_bytes)):
                        raise AssertionError("FFmpeg decoded no nonzero image pixels")
                if sdp.read_bytes() != original:
                    raise AssertionError("Original native SDP was changed during decoder acceptance")
                return {"available": True, "input": "original native-generated SDP, unmodified",
                        "source_frames_stepped": sent_frames, "decoded_frames": size // frame_bytes,
                        "decoded_bytes": size, "decoded_width": width, "decoded_height": height,
                        "decoder": "local FFmpeg software H264 -> raw RGB24", "sdp_sha256": hashlib.sha256(original).hexdigest()}
            finally:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                reader.join(timeout=2)
                process.stderr.close()
                if reader.is_alive():
                    raise RuntimeError("FFmpeg log consumer did not stop")
                core.stop()


def audio_comparison():
    completed = subprocess.run([str(PROBE)], cwd=ROOT, capture_output=True, timeout=15)
    if completed.returncode:
        raise RuntimeError("Production AudioVadDetector probe failed")
    result = json.loads(completed.stdout)
    cases = result["cases"]
    noise, speech = cases[:2], cases[2]
    if len(cases) != 3 or any(case["markers"] != 0 for case in noise) or speech["markers"] < 1 or any(
            case["noise_suppressed_windows"] < 1 or case["legacy_energy_markers"] < 1 for case in noise):
        raise AssertionError("Production bandpass/ZCR VAD failed strong 60Hz rejection or AM1k confirmation")
    result["comparison"] = "Identical 48kHz PCM fed to production AudioVadDetector and AV-4 energy/adaptive-floor/debounce detector; compare marker events, not raw diagnostic windows"
    result["limitations"] = "Synthetic tones/envelope only; no microphone, speech recognition, real clinical noise corpus, or hardware timing validation"
    return result


def browser_event_counts(events, offline=False):
    network = sum(event["method"] == "Network.requestWillBeSent" and
                  urlsplit(event["params"]["request"]["url"]).scheme in ("http", "https", "ws", "wss") and
                  (offline or urlsplit(event["params"]["request"]["url"]).hostname not in ("127.0.0.1", "localhost"))
                  for event in events)
    errors = sum(event["method"] == "Runtime.exceptionThrown" or
                 event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                 event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"
                 for event in events)
    return network, errors


def browser_acceptance(directory, model, executable=None, screenshot=None):
    try:
        chromium = chrome_executable(executable)
    except FileNotFoundError:
        if executable is not None:
            raise
        return {"available": False, "limitation": "No local Chromium/Edge executable; browser and offline report were not exercised"}
    port, debug = free_port(), free_port()
    origin = f"http://127.0.0.1:{port}"
    command = [CLI, "--serve", "--port", port, "--web-dir", "web", "--model", model,
               "--ep", "cpu", "--threads", 2, "--burn-osd", "--audio-source", "auto"]
    browser_command = [chromium, "--headless=new", "--no-first-run", "--disable-background-networking",
                       "--disable-component-update", "--disable-sync", "--disable-extensions", "--disable-default-apps",
                       "--metrics-recording-only", "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
                       "--no-default-browser-check", f"--remote-debugging-port={debug}",
                       f"--user-data-dir={directory / 'browser-profile'}", "about:blank"]
    with child(command) as server:
        idle_health = json.loads(wait_http(origin + "/api/health", server))
        with child(browser_command, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug}/json/list", process))
            cdp = CDP(next(page["webSocketDebuggerUrl"] for page in pages if page["type"] == "page"))
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                downloads = directory / "downloads"
                downloads.mkdir()
                cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(downloads)})
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("document.getElementById('startBtn') && !document.getElementById('startBtn').disabled")
                cdp.evaluate("(() => {const s=document.getElementById('videoSelect');s.value='102.mp4';"
                             "s.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
                click(cdp, "startBtn")
                cdp.until("window.av1Performance && window.av1Performance().renderedVideoFrames >= 3", timeout=45)
                fields = json.dumps(DOM_FIELDS)
                details = cdp.until("(() => {const ids=" + fields + ";const out={};for(const id of ids){"
                                    "const e=document.getElementById(id);if(!e || !e.textContent.trim() || e.textContent.includes('--'))return false;"
                                    "out[id]=e.textContent.trim()}return out.pipState==='PiP ON' && out})()", timeout=30)
                health = cdp.evaluate("fetch('/api/health').then(r=>{if(!r.ok)throw Error('health HTTP');return r.json()})")
                if health.get("schema_version") != 12 or not isinstance(health.get("working_set_mb"), (int, float)) or (
                        not health.get("pip_enabled") or not all(key in health for key in ("queues", "stages_ms", "rtp", "vad"))):
                    raise AssertionError("Browser /api/health did not expose actual native P12 metrics")
                pixels = cdp.evaluate("(() => {const c=document.getElementById('rightFrameCanvas');return c && "
                                      "c.getContext('2d').getImageData(0,0,c.width,c.height).data.some(x=>x>0)})()")
                if not pixels:
                    raise AssertionError("Browser never rendered native video pixels")
                if screenshot is not None:
                    cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1400,
                             "deviceScaleFactor": 1, "mobile": False})
                    image = cdp.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
                    screenshot.write_bytes(base64.b64decode(image["data"]))
                click(cdp, "exportBtn")
                report = downloads / "endoscope-summary.html"
                deadline = time.monotonic() + 10
                while not report.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Browser offline report download did not complete")
                    cdp.evaluate("document.readyState")
                    time.sleep(.05)
                text = report.read_text(encoding="utf8")
                if "Native Resources / PiP / VAD" not in text or "PiP ON" not in text or "Working set: --" in text:
                    raise AssertionError("Offline report omitted measured P12 resource details")
                click(cdp, "resetBtn")
                cdp.until("document.getElementById('statePill').textContent.includes('IDLE')")
                external, errors = browser_event_counts(cdp.events)
                if external or errors:
                    raise AssertionError("Live browser made external requests or emitted errors")
                start = len(cdp.events)
                cdp.call("Network.setBlockedURLs", {"urls": ["http://*", "https://*", "ws://*", "wss://*"]})
                cdp.call("Page.navigate", {"url": report.as_uri()})
                cdp.until("!!window.echarts && !!document.getElementById('offlineTelemetry')")
                # innerText applies CSS text-transform to headings; textContent
                # checks the downloaded document independently of presentation.
                report_text = cdp.evaluate("document.body.textContent")
                if "Native Resources / PiP / VAD" not in report_text or "PiP ON" not in report_text:
                    raise AssertionError("Loaded offline report lost its P12 summary")
                offline = cdp.evaluate("(() => {const d=JSON.parse(document.getElementById('offlineTelemetry').textContent);"
                                       "return {samples:d.samples.length,charts:!!window.echarts,"
                                       "hasMeasuredMemory:/Working set: [0-9.]+ MB/.test(document.body.innerText)}})()")
                report_network, report_errors = browser_event_counts(cdp.events[start:], offline=True)
                if report_network or report_errors or not offline["samples"] or not offline["hasMeasuredMemory"]:
                    raise AssertionError("Offline P12 report lost numeric observations or attempted network/raised errors")
                return {"available": True, "p12_details": details, "health_schema_version": health["schema_version"],
                        "idle_health_state": idle_health.get("state"), "live_health": health,
                        "canvas_pixels": True, "external_requests": external, "console_errors": errors,
                        "offline_report": offline, "offline_network_requests": report_network,
                        "offline_errors": report_errors}
            finally:
                try:
                    cdp.call("Browser.close")
                except (OSError, TimeoutError):
                    pass
                cdp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--limit", type=int, choices=range(1, 243), default=242)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path, help="Optional local visual proof, never embedded in the JSON archive")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="av5_") as temporary:
        directory = Path(temporary)
        pipeline = pipeline_pass(args.video, args.model, args.limit, directory)
        ffmpeg = ffmpeg_sdp_smoke(args.video, args.model, directory)
        audio = audio_comparison()
        browser = browser_acceptance(directory, args.model, args.browser_executable, args.screenshot)
        result = {"schema_version": 1, "experiment": "av5", "source_clip": "102" if args.video == VIDEO else "custom local source",
                  "utc": datetime.now(timezone.utc).isoformat(), "requested_frames": args.limit,
                  "pipeline": pipeline, "ffmpeg_sdp": ffmpeg, "audio": audio, "browser": browser,
                  "limitations": [
                      "Historical OSD ratios are not a controlled paired speedup; current PiP workload and host conditions may differ.",
                      "PiP frame count is a renderer-predicate inference, not actual compositor-visible telemetry; actual PiP pixels are covered separately by native compositor tests.",
                      "Local UDP loopback delivery and eight FFmpeg-decoded frames do not establish remote-network, RTCP, jitter resilience, or clinical interoperability.",
                      "Single-frame smoke has no multi-frame receive FPS or representative latency distribution; missing receive FPS is null, not zero.",
                      "Synthetic VAD does not establish speech accuracy, hardware drift or acoustic output latency.",
                      "FILE_PTS playback, process-resource snapshots and local browser only; not clinical validation.",
                  ]}
    output = ROOT / "experiments" / ("av5_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    brief = {**result, "pipeline": {key: value for key, value in pipeline.items() if key != "samples"},
             "audio": {**audio, "cases": [{key: value for key, value in case.items() if key != "windows"} for case in audio["cases"]]}}
    print(json.dumps({"archive": output.name, **brief}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
