"""AV9: production-DLL RTAV/WebCodecs, RTSP NACK/expiry and Windows SHM.

Default 242-frame 102.mp4 experiment creates one compact, exclusive JSON archive.
--frames 4..241 is a development smoke and NEVER writes a formal archive. Uses
installed local Chromium and the repository's CDP workflow; no downloads/CDN.
Build rt_core, rt_engine_cli and av9_probe first. This script does not build.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import re
import socket
import statistics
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
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av1 import CDP, CLI, child, chrome_executable, free_port, wait_http
from experiments.benchmark_av7 import extract_sei
from experiments.benchmark_av8 import percentile

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
PROBE = ROOT / "cpp_engine/build/av9_probe.exe"


def packet_parts(packet):
    if packet[:4] != b"RTAV":
        raise AssertionError("Production DLL fell back from RTAV to another protocol")
    length = struct.unpack_from("<I", packet, 4)[0]
    header = json.loads(packet[8:8 + length])
    payload = packet[8 + length:]
    size = header["video_bytes"]
    if header["payload_bytes"] != len(payload) or size + header["audio_bytes"] != len(payload):
        raise AssertionError("RTAV payload lengths disagree")
    sei = extract_sei(payload[:size])
    if len(sei) != 1 or any(sei[0][key] != header[key] for key in
                            ("frame_index", "pts_us", "tracks", "flow_vectors")):
        raise AssertionError("Actual production H264 SEI and envelope disagree")
    return header, sei[0]


@contextmanager
def udp_pair():
    for _ in range(64):
        first, second = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            first.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            if port == 65535:
                raise OSError("No adjacent RTCP port")
            second.bind(("127.0.0.1", port + 1))
        except OSError:
            first.close()
            second.close()
            continue
        try:
            first.settimeout(2)
            second.settimeout(2)
            yield first, second
            return
        finally:
            first.close()
            second.close()
    raise RuntimeError("Cannot reserve negotiated UDP pair")


class RtspClient:
    """Independent TCP control / UDP video receiver; no FFmpeg recovery proxy."""
    def __init__(self, port, rtp, rtcp):
        self.rtp, self.rtcp = rtp, rtcp
        self.control = socket.create_connection(("127.0.0.1", port), timeout=2)
        self.control.settimeout(2)
        self.input, self.cseq, self.session = b"", 0, None
        self.url = f"rtsp://127.0.0.1:{port}/live"
        self.original_packets, self.original_bytes = 0, 0
        self.discarded, self.recovered, self.nacks = 0, 0, 0
        self.original_digest = hashlib.sha256()
        self.recovered_digest = hashlib.sha256()
        self.last_seq = None

    def request(self, method, suffix="", headers=None):
        self.cseq += 1
        fields = {"CSeq": str(self.cseq), **(headers or {})}
        if self.session:
            fields["Session"] = self.session
        text = f"{method} {self.url}{suffix} RTSP/1.0\r\n" + "".join(f"{k}: {v}\r\n" for k, v in fields.items()) + "\r\n"
        self.last_request_sent = time.perf_counter()
        self.control.sendall(text.encode("ascii"))
        while b"\r\n\r\n" not in self.input:
            block = self.control.recv(65536)
            if not block:
                raise RuntimeError("RTSP control unexpectedly closed")
            self.input += block
        raw, body = self.input.split(b"\r\n\r\n", 1)
        lines = raw.decode("ascii").split("\r\n")
        values = dict(line.split(":", 1) for line in lines[1:])
        values = {k.lower(): v.strip() for k, v in values.items()}
        length = int(values.get("content-length", "0"))
        while len(body) < length:
            block = self.control.recv(65536)
            if not block:
                raise RuntimeError("RTSP response body truncated")
            body += block
        self.input = body[length:]
        self.last_response = time.perf_counter()
        if not lines[0].startswith("RTSP/1.0 200 ") or values.get("cseq") != str(self.cseq):
            raise AssertionError("RTSP request rejected or response CSeq mismatched")
        return values, body[:length]

    def play(self):
        _, sdp = self.request("DESCRIBE", headers={"Accept": "application/sdp"})
        if b"sprop-parameter-sets=" not in sdp:
            raise AssertionError("Native DESCRIBE omitted actual encoder SPS/PPS")
        port = self.rtp.getsockname()[1]
        values, _ = self.request("SETUP", "/trackID=0", {"Transport": f"RTP/AVP;unicast;client_port={port}-{port + 1}"})
        session, *parameters = values["session"].split(";")
        if "timeout=1" not in parameters:
            raise AssertionError("Native SETUP did not advertise requested timeout1")
        self.session = session
        match = re.search(r"(?:^|;)server_port=(\d+)-(\d+)(?:;|$)", values["transport"])
        if not match or int(match[2]) != int(match[1]) + 1:
            raise AssertionError("SETUP did not return an adjacent server RTP/RTCP pair")
        self.feedback_port = int(match[2])
        self.request("PLAY")

    def receive_frame(self, pts_us, lose=False):
        packets = []
        timestamp = ssrc = None
        deadline = time.monotonic() + 2
        while True:
            self.rtp.settimeout(max(.001, deadline - time.monotonic()))
            packet, _ = self.rtp.recvfrom(65536)
            if len(packet) < 13 or packet[0] >> 6 != 2 or packet[1] & 127 != 96:
                raise AssertionError("Unexpected video RTP packet")
            sequence, current_timestamp, current_ssrc = struct.unpack_from("!HII", packet, 2)
            if self.last_seq is not None and sequence != (self.last_seq + 1) & 65535:
                raise AssertionError("Unintentional original RTP loss/reordering on localhost")
            self.last_seq = sequence
            if timestamp is not None and (timestamp != current_timestamp or ssrc != current_ssrc):
                raise AssertionError("RTP access unit changed timestamp/SSRC before marker")
            timestamp, ssrc = current_timestamp, current_ssrc
            packets.append((sequence, packet))
            self.original_packets += 1
            self.original_bytes += len(packet)
            if packet[1] & 128:
                break
        if timestamp != (pts_us // 1000000 * 90000 + pts_us % 1000000 * 9 // 100) & 0xffffffff:
            raise AssertionError("Received RTP access unit does not match this real source PTS")
        if not lose:
            return
        # Test both PID and at least one BLP bit in every deliberately lossy AU.
        if len(packets) < 3:
            raise AssertionError("Source access unit too small to test PID+BLP packet loss")
        selected = [packets[index] for index in (0, 1, min(4, len(packets) - 1))]
        pid = selected[0][0]
        blp = 0
        expected = {}
        for sequence, original in selected:
            delta = (sequence - pid) & 65535
            if delta:
                if delta > 16:
                    raise AssertionError("Selected loss outside Generic NACK BLP range")
                blp |= 1 << (delta - 1)
            # Keep reference bytes only for the oracle, not in the receive path.
            expected[sequence] = original
        self.discarded += len(expected)
        for _, original in sorted(expected.items()):
            self.original_digest.update(struct.pack("!I", len(original)) + original)
        feedback = struct.pack("!BBHIIHH", 0x81, 205, 3, 0x41563931, ssrc, pid, blp)
        self.rtcp.sendto(feedback, ("127.0.0.1", self.feedback_port))
        self.nacks += 1
        recovered = {}
        deadline = time.monotonic() + 2
        while len(recovered) < len(expected):
            self.rtp.settimeout(max(.001, deadline - time.monotonic()))
            packet, _ = self.rtp.recvfrom(65536)
            sequence = struct.unpack_from("!H", packet, 2)[0]
            if sequence not in expected or sequence in recovered or packet != expected[sequence]:
                raise AssertionError("NACK response is not the exact discarded original RTP datagram")
            recovered[sequence] = packet
        for _, packet in sorted(recovered.items()):
            self.recovered_digest.update(struct.pack("!I", len(packet)) + packet)
        self.recovered += len(recovered)

    def close(self):
        self.control.close()


def native_pass(frames, directory):
    capture = cv2.VideoCapture(str(VIDEO))
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open real source clip")
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    name = "Local\\endoscope-av9-engine-" + directory.name
    packets, indices, pts_values, step_ms = [], [], [], []
    snapshot_count = retries = 0
    snapshot_us, ack_ms = [], []
    pixel_digest, packet_digest = hashlib.sha256(), hashlib.sha256()
    reader = receiver = reader_thread = None
    reader_lines = queue.Queue()
    def consume_reader_lines(stream):
        try:
            for line in iter(stream.readline, b""):
                reader_lines.put(json.loads(line))
        except (OSError, ValueError) as error:
            reader_lines.put(error)
        finally:
            reader_lines.put(EOFError("Independent native SHM reader closed its output"))
    def reader_response():
        try:
            response = reader_lines.get(timeout=5)
        except queue.Empty:
            raise TimeoutError("Independent native SHM reader response deadline exceeded") from None
        if isinstance(response, BaseException):
            raise RuntimeError("Independent native SHM reader failed") from response
        return response
    reader_log = tempfile.TemporaryFile()
    with udp_pair() as (rtp, rtcp):
        with CppCoreEngine(MODEL, width, height, ep="cpu", threads=2, stream_codec="h264",
                           audio_source="off", clock_domain="file", burn_osd=True, pip_zoom=True,
                           rtsp_port=free_port(), rtsp_timeout_sec=1, shm_sink=name,
                           clip_dir=directory / "clips", latency_target_ms=1000000.) as core:
            try:
                core.start(VIDEO)
                for source_index in range(frames):
                    if receiver:
                        receiver.request("OPTIONS")
                    tick = time.perf_counter()
                    if core.step() != RT_RC_OK:
                        raise AssertionError("Real source ended before requested frame count")
                    step_ms.append((time.perf_counter() - tick) * 1000)
                    view, borrowed = core.poll_latest_view(), core.poll_latest_packet()
                    if view is None or borrowed is None:
                        raise AssertionError("Production step did not publish view and RTAV")
                    packet = bytes(borrowed)
                    header, _ = packet_parts(packet)
                    telemetry = core.telemetry()
                    frame_id, pts = int(telemetry.frame_index), int(telemetry.pts_us)
                    if (frame_id, pts) != (header["frame_index"], header["pts_us"]):
                        raise AssertionError("Production view/RTAV frame and timestamp mismatch")
                    if not re.fullmatch(r"avc1\.[0-9a-fA-F]{6}", header.get("avc_codec_string", "")):
                        raise AssertionError("Production RTAV omitted explicit AVC codec declaration")
                    if source_index == 0:
                        reader = subprocess.Popen([str(PROBE), "--read", name], cwd=ROOT,
                                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=reader_log)
                        reader_thread = threading.Thread(target=consume_reader_lines, args=(reader.stdout,),
                                                         name="av9-native-shm-reader", daemon=True)
                        reader_thread.start()
                        ready = reader_response()
                        if ready != {"ready": True, "width": width, "height": height, "frame_bytes": width * height * 3}:
                            raise AssertionError("Independent native reader geometry mismatch")
                    pixels = view.readonly_bytes()
                    ack_started = time.perf_counter()
                    reader.stdin.write(struct.pack("<Qq", frame_id, pts))
                    reader.stdin.write(pixels)
                    reader.stdin.flush()
                    snapshot = reader_response()
                    if not snapshot["exact"] or snapshot["sequence"] != 2 * (source_index + 1):
                        raise AssertionError("Independent SHM reader did not match this exact source frame")
                    ack_ms.append((time.perf_counter() - ack_started) * 1000)
                    snapshot_us.append(snapshot["snapshot_us"])
                    retries += snapshot["retries"]
                    snapshot_count += 1
                    pixel_digest.update(pixels)
                    packet_digest.update(struct.pack("<I", len(packet)) + packet)
                    packets.append(packet)
                    indices.append(frame_id)
                    pts_values.append(pts)
                    if source_index == 0:
                        receiver = RtspClient(core.health()["rtsp_port"], rtp, rtcp)
                        receiver.play()
                    else:
                        receiver.receive_frame(pts, lose=source_index in {1, frames // 2, frames - 1})
                reader.stdin.close()
                reader.wait(timeout=5)
                if reader.returncode:
                    raise AssertionError("Independent shared-memory reader exited unsuccessfully")
                receiver.request("OPTIONS")
                last_sent, last_response = receiver.last_request_sent, receiver.last_response
                before = core.health()
                deadline = time.monotonic() + 4
                while True:
                    final = core.health()
                    if final["rtsp_sessions_reaped"] > before["rtsp_sessions_reaped"]:
                        observed_reap = time.perf_counter()
                        break
                    if time.monotonic() >= deadline:
                        raise TimeoutError("timeout1 session was not reaped while the producer was idle")
                    time.sleep(.005)
                reap_ms = (observed_reap - last_response) * 1000
                if not 800 <= reap_ms <= 3000 or final["rtsp_active_sessions"] != 0:
                    raise AssertionError("Observed session expiry did not honor idle timeout1")
                if final["shm_frames_published"] != frames or final["encode_dropped_frames"] != 0:
                    raise AssertionError("SHM frame count or native encoder drops mismatch")
                if (final["rtcp_nack_received"] < receiver.nacks or
                        final["rtp_retransmitted_packets"] != receiver.recovered):
                    raise AssertionError("Native NACK counters disagree with exact UDP recovery")
                codec = final["avc_codec_string"]
                core.stop()
            finally:
                if receiver:
                    receiver.close()
                if reader:
                    if reader.poll() is None:
                        reader.kill()
                    reader.wait(timeout=5)
                    if reader.stdin and not reader.stdin.closed:
                        reader.stdin.close()
                    reader.stdout.close()
                    reader_thread.join(timeout=2)
                reader_log.close()
    if indices != list(range(indices[0], indices[0] + frames)) or pts_values != sorted(set(pts_values)):
        raise AssertionError("Native source frame indices/PTS are not strictly sequential")
    return packets, {"frames": frames, "width": width, "height": height,
        "first_frame_index": indices[0], "last_frame_index": indices[-1],
        "first_pts_us": pts_values[0], "last_pts_us": pts_values[-1], "avc_codec_string": codec,
        "rtav_sha256_length_prefixed": packet_digest.hexdigest(),
        "step_mean_ms": statistics.mean(step_ms), "step_p95_ms": percentile(step_ms),
        "encode_dropped_frames": final["encode_dropped_frames"],
        "shm": {"independent_process_snapshots": snapshot_count, "byte_exact_frames": snapshot_count,
                "stable_sequence_retries": retries, "published_frames": final["shm_frames_published"],
                "snapshot_mean_us": statistics.mean(snapshot_us), "snapshot_p95_us": percentile(snapshot_us),
                "snapshot_max_us": max(snapshot_us),
                "read_payload_mib_per_second": width * height * 3 * frames / (sum(snapshot_us) * 1e-6) / 1048576,
                "oracle_pipe_ack_mean_ms": statistics.mean(ack_ms), "oracle_pipe_ack_p95_ms": percentile(ack_ms),
                "oracle_pipe_ack_fps": frames * 1000 / sum(ack_ms),
                "bgr_sha256": pixel_digest.hexdigest(), "protocol": "ENSC_SHM v1, 128B header, two aligned slots; native interlocked acquire/copy/full-fence/recheck"},
        "rtsp": {"transport": "RTSP TCP control; independently negotiated video RTP/RTCP UDP pair",
                 "source_frames_after_play": frames - 1, "original_packets_received": receiver.original_packets,
                 "original_bytes_received": receiver.original_bytes, "deliberately_discarded_packets": receiver.discarded,
                 "nack_pid_blp_messages": receiver.nacks, "byte_exact_recovered_packets": receiver.recovered,
                 "exact_recovery_rate": receiver.recovered / receiver.discarded,
                 "discarded_datagrams_sha256": receiver.original_digest.hexdigest(),
                 "recovered_datagrams_sha256": receiver.recovered_digest.hexdigest(),
                 "rtcp_nack_received": final["rtcp_nack_received"],
                 "rtp_retransmitted_packets": final["rtp_retransmitted_packets"],
                 "timeout_config_sec": 1, "idle_response_to_reap_ms": reap_ms,
                 "idle_request_to_reap_ms": (observed_reap - last_sent) * 1000,
                 "timeout_poll_interval_ms": 5, "sessions_reaped": final["rtsp_sessions_reaped"],
                 "active_sessions_after_reap": final["rtsp_active_sessions"]}}


@contextmanager
def packet_server(packets):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            match = re.fullmatch(r"/packet/(\d+)", self.path)
            if not match or int(match[1]) >= len(packets):
                self.send_error(404)
                return
            value = packets[int(match[1])]
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(value)))
            self.end_headers()
            self.wfile.write(value)

        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, name="av9-local-packets")
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


BROWSER_DECODE = r"""
(async () => {
  const count = __COUNT__, packetOrigin = __PACKET_ORIGIN__;
  const submitted = new Map(), samples = [], fallbacks = [];
  const canvas = new OffscreenCanvas(1, 1), context = canvas.getContext('2d', {willReadFrequently:true});
  let pixelObserved = false, failure = null;
  const decoder = new window.av2.Av2StreamDecoder({
    onFrame(frame, metadata, packet) {
      const record = submitted.get(frame.timestamp);
      if (!record) { failure = 'Unmatched output timestamp'; return; }
      const elapsed = performance.now() - record.at;
      const same = metadata.frame_index === record.header.frame_index && metadata.pts_us === frame.timestamp &&
        metadata.pts_us === record.header.pts_us && ['tracks','flow_vectors'].every(
          key => JSON.stringify(metadata[key]) === JSON.stringify(record.header[key]));
      canvas.width = frame.displayWidth; canvas.height = frame.displayHeight;
      context.drawImage(frame, 0, 0);
      if (!pixelObserved) {
        const data = context.getImageData(0, 0, canvas.width, canvas.height).data;
        pixelObserved = data.some((value, index) => index % 4 !== 3 && value !== 0);
      }
      samples.push({frame_index:metadata.frame_index, pts_us:frame.timestamp,
        submission_to_output_ms:elapsed, exact_frame_sei_match:same});
      submitted.delete(frame.timestamp);
    },
    onFallback(reason) { fallbacks.push(reason); },
    onKeyframe() { failure = 'Unexpected recovery/keyframe request'; }
  });
  try {
    for (let index = 0; index < count; ++index) {
      const response = await fetch(`${packetOrigin}/packet/${index}`, {cache:'no-store'});
      if (!response.ok) throw Error('Local production packet fetch failed');
      const packet = window.av2.parseStreamEnvelope(await response.arrayBuffer());
      if (packet.protocol !== 'RTAV') throw Error('Non-H264 fallback packet');
      const started = performance.now();
      submitted.set(packet.header.pts_us, {header:packet.header,at:started});
      decoder.accept({header:packet.header,payload:packet.video,packetBytes:packet.packetBytes});
      if (failure || fallbacks.length) throw Error(failure || fallbacks.join(';'));
      // Never flush midstream: WebCodecs requires a new key chunk after flush.
      // Yield to actual output callbacks before the shipped decoder's queue cap.
      const deadline = performance.now() + 5000;
      while (submitted.size >= 4) {
        if (failure || fallbacks.length) throw Error(failure || fallbacks.join(';'));
        if (performance.now() > deadline) throw Error('Output stalled at bounded pending-frame limit');
        await new Promise(resolve => setTimeout(resolve, 1));
      }
    }
    if (decoder.decoder?.state === 'configured') await decoder.decoder.flush();
    const stats = decoder.snapshot();
    return {samples,stats,pixel_observed:pixelObserved,fallback_reasons:fallbacks,pending:submitted.size};
  } finally { decoder.close(); }
})()
"""


def browser_pass(packets, directory, executable=None, screenshot=None):
    origin, debug = f"http://127.0.0.1:{free_port()}", free_port()
    command = [CLI, "--serve", "--port", urlsplit(origin).port, "--web-dir", "web", "--model", MODEL,
               "--ep", "cpu", "--threads", "2", "--stream-codec", "h264", "--audio-source", "off",
               "--clip-dir", directory / "browser-clips"]
    browser_command = [chrome_executable(executable), "--headless=new", "--no-first-run",
        "--disable-background-networking", "--disable-component-update", "--disable-sync",
        "--disable-extensions", "--disable-default-apps", "--metrics-recording-only",
        "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
        "--no-default-browser-check", f"--remote-debugging-port={debug}",
        f"--user-data-dir={directory / 'chromium-profile'}", "about:blank"]
    with packet_server(packets) as packet_origin, child(command) as server:
        wait_http(origin + "/api/videos", server)
        with child(browser_command, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug}/json/list", process))
            cdp = CDP(next(page["webSocketDebuggerUrl"] for page in pages if page["type"] == "page"))
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                browser_version = cdp.call("Browser.getVersion")["product"]
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("window.av2?.Av2StreamDecoder && document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
                expression = BROWSER_DECODE.replace("__COUNT__", str(len(packets))).replace("__PACKET_ORIGIN__", json.dumps(packet_origin))
                # Start asynchronously: CDP's normal 15s reply deadline is not the experiment deadline.
                cdp.evaluate("window.__av9Done=null;window.__av9Failure=null;(" + expression + ").then(r=>window.__av9Done=r).catch(e=>window.__av9Failure=String(e));true")
                observed = cdp.until("window.__av9Failure ? {failure:window.__av9Failure} : window.__av9Done", timeout=60)
                if "failure" in observed:
                    raise AssertionError("Real Chromium production-packet decode failed: " + observed["failure"])
                samples, stats = observed["samples"], observed["stats"]
                expected = [packet_parts(packet)[0] for packet in packets]
                if (len(samples) != len(packets) or
                    [(item["frame_index"], item["pts_us"]) for item in samples] !=
                    [(item["frame_index"], item["pts_us"]) for item in expected] or
                    not all(item["exact_frame_sei_match"] for item in samples) or
                    stats["seiMatched"] != len(packets) or stats["decoded"] != len(packets) or
                    stats["submitted"] != len(packets) or observed["pending"] or not observed["pixel_observed"] or
                    any(stats[key] for key in ("seiErrors", "decoderErrors", "recoveries", "dropped", "fallbackCount"))):
                    raise AssertionError("Browser did not decode every exact production frame/SEI without recovery/fallback")
                # Independent real UI acceptance, through shipped source control and Start/Pause.
                # No counters, state labels or rendering internals are overwritten.
                cdp.evaluate("(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';s.dispatchEvent(new Event('change',{bubbles:true}));document.querySelector('#startBtn').click();return true})()")
                ui = cdp.until("window.av2Performance && window.av1Performance().renderedVideoFrames >= 4 && {media:window.av2Performance(),render:window.av1Performance()}", timeout=45)
                ui_pixels = cdp.evaluate("(() => {const c=document.querySelector('#rightFrameCanvas');const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;return d.some((v,i)=>i%4!==3&&v!==0)})()")
                if ui["media"]["protocol"] != "RTAV" or ui["media"]["fallbackCount"] or not ui_pixels:
                    raise AssertionError("Shipped actual UI did not render RTAV H264 pixels without fallback")
                if screenshot:
                    import base64
                    image = cdp.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
                    screenshot.write_bytes(base64.b64decode(image["data"]))
                cdp.evaluate("document.querySelector('#pauseBtn').click();true")
                errors = [event for event in cdp.events if event["method"] == "Runtime.exceptionThrown" or
                          event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                          event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"]
                external = [event["params"]["request"]["url"] for event in cdp.events
                            if event["method"] == "Network.requestWillBeSent" and
                            urlsplit(event["params"]["request"]["url"]).scheme in ("http", "https", "ws", "wss") and
                            urlsplit(event["params"]["request"]["url"]).hostname not in ("127.0.0.1", "localhost")]
                if errors or external:
                    raise AssertionError("Real browser emitted page/console errors or attempted external requests")
                latency = [item["submission_to_output_ms"] for item in samples]
                return {"browser": browser_version, "decoder_source": "Unmodified shipped web/app.js window.av2.Av2StreamDecoder on actual native CLI page",
                        "frames": len(samples), "exact_frame_sei_matches": sum(item["exact_frame_sei_match"] for item in samples),
                        "submission_to_output_mean_ms": statistics.mean(latency),
                        "submission_to_output_p95_ms": percentile(latency),
                        "submission_to_output_max_ms": max(latency), "stats": stats,
                        "decoded_pixels_observed": observed["pixel_observed"], "console_errors": len(errors),
                        "external_requests": len(external), "actual_ui": {"rendered_frames": ui["render"]["renderedVideoFrames"],
                            "decoded_frames": ui["media"]["decodedFrames"], "sei_verified": ui["media"]["seiVerified"],
                            "protocol": ui["media"]["protocol"], "pixels": ui_pixels},
                        "samples": samples}
            finally:
                try:
                    cdp.call("Browser.close")
                except (OSError, TimeoutError):
                    pass
                cdp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=242)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path, help="Optional actual shipped UI PNG artifact, not embedded in archive")
    args = parser.parse_args()
    if not 4 <= args.frames <= 242:
        parser.error("--frames must be 4..242; only 242 archives a formal experiment")
    with tempfile.TemporaryDirectory(prefix="endoscope_av9_") as temporary:
        directory = Path(temporary)
        completed = subprocess.run([str(PROBE), "--video", str(VIDEO), "--frames", str(args.frames)],
                                   cwd=ROOT, capture_output=True, text=True, check=True, timeout=30)
        publish = json.loads(completed.stdout)
        packets, native = native_pass(args.frames, directory)
        browser = browser_pass(packets, directory, args.browser_executable, args.screenshot)
    checks = {"all_production_frames_decoded_with_exact_sei": browser["exact_frame_sei_matches"] == args.frames,
              "no_browser_fallback_or_decode_errors": all(browser["stats"][key] == 0 for key in
                  ("seiErrors", "decoderErrors", "recoveries", "dropped", "fallbackCount")),
              "actual_ui_h264_pixels": browser["actual_ui"]["protocol"] == "RTAV" and browser["actual_ui"]["pixels"],
              "no_external_requests_or_console_errors": browser["external_requests"] == browser["console_errors"] == 0,
              "nack_exact_original_packet_recovery": native["rtsp"]["exact_recovery_rate"] == 1,
              "timeout1_reaps_open_idle_session": native["rtsp"]["sessions_reaped"] >= 1 and native["rtsp"]["active_sessions_after_reap"] == 0,
              "independent_shm_reader_exact_all_frames": native["shm"]["byte_exact_frames"] == native["shm"]["published_frames"] == args.frames,
              "native_publish_timed_all_requested_frames": publish["timed_publish_calls"] == args.frames,
              "no_production_encode_drops": native["encode_dropped_frames"] == 0}
    provenance = {}
    for label, path in (("video", VIDEO), ("model", MODEL), ("production_dll", ROOT / "cpp_engine/build/rt_core.dll"),
                        ("native_cli", CLI), ("native_probe", PROBE), ("shipped_app_js", ROOT / "web/app.js")):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        provenance[label] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest.hexdigest()}
    result = {"schema_version": 1, "experiment": "av9", "source_clip": "102", "requested_frames": args.frames,
              "artifacts": provenance,
              "measured_at_utc": datetime.now(timezone.utc).isoformat(), "checks": checks,
              "native": native, "browser": browser, "shm_publish": publish,
              "boundaries": {
                  "source": "One CPU2 QDQ production-DLL stepped pass over actual 102.mp4; model/startup excluded. Independent native publish probe decodes the same requested real source frames; extra actual-UI acceptance is a separate short source replay.",
                  "browser": "Every captured RTAV packet is fetched locally into the shipped Av2StreamDecoder. Per-frame performance.now starts immediately before accept (includes AU/SEI parsing/configure/decode and scheduling), ends at VideoFrame output before drawing; excludes HTTP fetch/envelope parsing, inference, compositor/display and physical latency. Bounded pending frames with one terminal WebCodecs flush include output scheduling and terminal flush wait. no-preference does NOT prove GPU/hardware decoding.",
                  "rtsp": "Localhost negotiated UDP client retains deliberately discarded originals solely as a byte oracle; PID+BLP recovery is checked before the 128-packet cache can evict originals. No actual link-loss emulator, congestion/WAN guarantee or decoded damaged-stream claim. First priming frame precedes PLAY. Complete OPTIONS requests keep the session alive during streaming; final idle measurement leaves the TCP socket open, sends no teardown/keepalive and observes native expiry at 5ms polling resolution.",
                  "shm": "Windows x64 independent native process opens existing mapping and uses aligned interlocked sequence reads, private pixel copy, full fence and slot recheck; every byte/frame_id/PTS compared with borrowed native view. Parent waits for each reader acknowledgement, so exact-frame coverage is not an unpaced overwrite stress claim. Write throughput is timed publish payload bytes/s, excluding decode; first two actual-frame buffer/page warmups excluded. Independent reader snapshot timing spans acquire/latest through successful full-fence/slot recheck and includes retry/copy, but excludes oracle pipe transfer, comparison and output. Read throughput divides actual copied payload bytes by summed snapshot time; reader runs in another process with producer waiting. Oracle-pipe acknowledgement timing is separate and includes expected pixel IPC/byte comparison/JSON acknowledgement, not SHM-only throughput. Neither path is zero-copy or an unpaced contention benchmark."}}
    if not all(checks.values()):
        raise AssertionError("AV9 objective checks failed")
    if args.frames != 242:
        print(json.dumps({"smoke_only_no_archive": True, **result}, indent=2, allow_nan=False))
        return
    archive_dir = ROOT / "experiments/results"
    if not archive_dir.is_dir():
        archive_dir = ROOT / "experiments"
    destination = archive_dir / ("av9_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print(json.dumps({"archive": destination.relative_to(ROOT).as_posix(), "checks": checks,
                      "browser_frames": browser["frames"], "browser_decode_mean_ms": browser["submission_to_output_mean_ms"],
                      "browser_decode_p95_ms": browser["submission_to_output_p95_ms"],
                      "rtsp": native["rtsp"], "shm_publish": publish}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
