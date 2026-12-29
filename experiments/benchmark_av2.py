"""Paired AV-2 transport, MP4 SEI and local Chromium acceptance.

Run after the Release build. Uses the real detector once per source frame;
MJPEG is encoded from that exact native BGR view, not a second inference run.
Only numeric/whitelisted observations are archived; temporary media and child
processes are owned by this invocation. No external network assets are used.
"""
import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av1 import (BUILD, CLI, VIDEO, CDP, child, chrome_executable,
                                       decoded_count, free_port, wait_http)

PROBE = BUILD / "av2_probe.exe"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"


def native_probe(directory, video=VIDEO, model=MODEL, limit=0):
    output = directory / "paired.json"
    recording = directory / "annotated.mp4"
    command = [PROBE, "--video", video, "--model", model, "--record-mp4", recording,
               "--json", output, "--limit", limit]
    # Keep device-probe diagnostics out of portable/public experiment archives.
    result = subprocess.run(list(map(str, command)), cwd=ROOT, capture_output=True, timeout=180)
    if result.returncode:
        detail = result.stderr.decode("utf8", errors="replace").splitlines()
        safe = next((line for line in reversed(detail) if line.startswith("av2_probe:")), "native failure")
        raise RuntimeError(f"AV-2 probe failed ({result.returncode}): {safe}")
    return json.loads(output.read_text(encoding="utf8")), recording


def analyze(result, expected_frames):
    samples, recorded = result["samples"], result["recorded"]
    if len(samples) != expected_frames or len(recorded) != expected_frames:
        raise AssertionError("Missing source or recorded frames")
    if result["rtp_packets_sent"] != 0:
        raise AssertionError("WebSocket transport must not count loopback RTP as sent")
    origin = samples[0]["pts_us"]
    matched = 0
    previous = -1
    identities = {}
    frames_with_tracks = 0
    for index, sample in enumerate(samples):
        embedded, header = sample["sei"], sample["header"]
        pts = sample["pts_us"]
        if sample["frame_index"] != index or pts <= previous:
            raise AssertionError("Source frame order/PTS mismatch")
        previous = pts
        if header["frame_index"] != index or embedded["frame_index"] != index:
            raise AssertionError("RTAV/SEI frame identity differs")
        if embedded["telemetry"]["pts_us"] != pts or header["telemetry"]["pts_us"] != pts:
            raise AssertionError("RTAV/SEI timestamp differs")
        # Coordinates, contour and physical-size values come from the embedded
        # snapshot itself. Compare against the native packet, not reconstructed JSON.
        for key in ("tracks", "fov", "flow_vectors"):
            if embedded[key] != header[key]:
                raise AssertionError("RTAV outer and in-band annotation disagree")
        for key in ("contour", "physical_diameter_mm", "physical_area_mm2"):
            if embedded["telemetry"][key] != header["telemetry"][key]:
                raise AssertionError("RTAV outer and in-band measurement disagree")
        frames_with_tracks += bool(embedded["tracks"])
        identities[index] = embedded
    for packet in recorded:
        if len(packet["sei"]) != 1:
            raise AssertionError("fMP4 packet lost or duplicated project SEI")
        embedded = packet["sei"][0]
        index = embedded["frame_index"]
        expected = identities.pop(index, None)
        if expected is None or embedded != expected:
            raise AssertionError("Recorded SEI must preserve the entire admitted annotation verbatim")
        if packet["pts_us"] != embedded["telemetry"]["pts_us"] - origin:
            raise AssertionError("Demuxed MP4 PTS is not aligned to its embedded source frame")
        matched += 1
    if identities:
        raise AssertionError("Unmatched annotated source frames")
    fps = result["fps"]
    streams = []
    for key, label in (("rtfr", "RTFR MJPEG"), ("rtav", "RTAV H.264 + SEI")):
        message_bytes = fmean(s[key + "_bytes"] for s in samples)
        wire_bytes = fmean(s[key + "_ws_bytes"] for s in samples)
        encode_ms = fmean(s["rtfr_pack_ms"] if key == "rtfr" else s["header"]["pack_ms"] for s in samples)
        streams.append({"protocol": label, "encoder": "WIC JPEG" if key == "rtfr" else result["stream_encoder"],
                        "mean_message_bytes": message_bytes, "mean_ws_bytes": wire_bytes,
                        "equivalent_kbps": wire_bytes * fps * 8 / 1000,
                        "mean_encode_pack_ms": encode_ms})
    au_bytes = sum(s["au_bytes"] for s in samples)
    rtp_bytes = sum(s["rtp_bytes"] for s in samples)
    return {"frames": expected_frames, "source_fps": fps, "streams": streams,
            "bandwidth_saved_pct": 100 * (1 - streams[1]["mean_ws_bytes"] / streams[0]["mean_ws_bytes"]),
            "keyframes": sum(s["keyframe"] for s in samples),
            "recording": {"encoder": result["record_encoder"], "bytes": result["record_bytes"],
                          "sei_aligned_frames": matched, "alignment_pct": 100 * matched / expected_frames,
                          "frames_with_tracks": frames_with_tracks},
            "rtp": {"mtu": 1200, "packets_packetized": sum(s["rtp_packets"] for s in samples),
                    "annexb_bytes": au_bytes, "rtp_bytes": rtp_bytes,
                    "overhead_pct": 100 * (rtp_bytes / au_bytes - 1), "network_packets_sent": 0,
                    "loopback_frames": expected_frames},
            "timing_boundary": "native same-frame JPEG/H264 encode plus SEI/envelope pack; excludes inference, socket and browser",
            "bandwidth_boundary": "message plus unmasked WebSocket frame header at source FPS; excludes TCP/IP, control and handshake",
            "rtp_boundary": "RFC6184 loopback only; bytes replace Annex-B start codes with RTP/FU-A headers; not RTP network media",
            "frame_alignment": [{"frame_index": s["frame_index"], "pts_us": s["pts_us"],
                                 "recorded_pts_us": p["pts_us"], "keyframe": s["keyframe"]}
                                for s, p in zip(samples, recorded)]}


def browser_benchmark(directory, executable=None, missing_decoder=False, screenshot=None):
    port, debug_port = free_port(), free_port()
    origin = f"http://127.0.0.1:{port}"
    command = [CLI, "--serve", "--port", port, "--web-dir", "web", "--model", MODEL,
               "--ep", "cpu", "--threads", "2", "--stream-codec", "h264"]
    browser_command = [chrome_executable(executable), "--headless=new", "--no-first-run",
                       "--disable-background-networking", "--disable-component-update", "--disable-sync",
                       "--disable-extensions", "--disable-default-apps", "--metrics-recording-only",
                       "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
                       "--no-default-browser-check", "--remote-debugging-port=" + str(debug_port),
                       "--user-data-dir=" + str(directory / "profile"), "about:blank"]
    with child(command) as server:
        wait_http(origin + "/api/videos", server)
        with child(browser_command, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug_port}/json/list", process))
            endpoint = next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page")
            cdp = CDP(endpoint)
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                if missing_decoder:
                    cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source":
                        "Object.defineProperty(window,'VideoDecoder',{value:undefined,configurable:true});"})
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
                cdp.evaluate("(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';"
                             "s.dispatchEvent(new Event('change',{bubbles:true}));document.querySelector('#startBtn').click();return true})()")
                try:
                    cdp.until("window.av1Performance && window.av1Performance().renderedVideoFrames >= 5", timeout=45)
                except TimeoutError:
                    diagnostic = cdp.evaluate("({stream:window.av2Performance?.(),performance:window.av1Performance?.(),state:document.querySelector('#statePill')?.textContent,notice:document.querySelector('#notice')?.textContent})")
                    raise AssertionError(f"Browser video did not render: {diagnostic}") from None
                observations = cdp.evaluate("window.av2Performance()")
                if missing_decoder:
                    if observations["protocol"] != "RTFR" or observations["fallbackCount"] < 1:
                        raise AssertionError("Missing VideoDecoder did not switch the live native stream to MJPEG")
                elif observations["protocol"] == "RTAV":
                    if observations["decodedFrames"] < 1 or observations["seiVerified"] != observations["decodedFrames"] or observations["seiErrors"]:
                        raise AssertionError("Decoded VideoFrame/SEI timestamp alignment failed")
                elif observations["fallbackCount"] < 1:
                    raise AssertionError("H.264 unavailable without an observed decoder fallback")
                # A visible native canvas, not counters alone, proves rendering.
                canvas = cdp.evaluate("(() => {const e=document.querySelector('#rightFrameCanvas');"
                                      "return e && e.getContext('2d').getImageData(0,0,e.width,e.height).data.some(x=>x>0)})()")
                errors = [event for event in cdp.events if event["method"] == "Runtime.exceptionThrown" or
                          event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                          event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"]
                requests = [event["params"]["request"]["url"] for event in cdp.events
                            if event["method"] == "Network.requestWillBeSent"]
                external = sum(urlsplit(url).scheme in ("http", "https", "ws", "wss") and
                               urlsplit(url).hostname not in ("127.0.0.1", "localhost") for url in requests)
                if errors or external or not canvas:
                    raise AssertionError("AV-2 browser emitted errors, external requests or no pixels")
                downloads = directory / "downloads"
                downloads.mkdir()
                cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(downloads)})
                cdp.evaluate("document.querySelector('#exportBtn').click()")
                report = downloads / "endoscope-summary.html"
                deadline = time.monotonic() + 10
                while not report.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("AV-2 summary did not download")
                    cdp.evaluate("document.readyState")
                    time.sleep(.05)
                text = report.read_text(encoding="utf8")
                if "SEI" not in text or "kbps" not in text:
                    raise AssertionError("Offline summary omitted AV-2 observations")
                if screenshot is not None:
                    image = cdp.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
                    screenshot.write_bytes(base64.b64decode(image["data"]))
                cdp.evaluate("document.querySelector('#resetBtn').click()")
                return {"missing_decoder": missing_decoder, "observations": observations,
                        "canvas_pixels": canvas, "console_errors": len(errors), "external_requests": external,
                        "offline_stream_summary": True}
            finally:
                # Ask the real browser to shut down its profile cleanly before
                # the owned process-tree fallback and TemporaryDirectory cleanup.
                try:
                    cdp.call("Browser.close")
                except (OSError, TimeoutError):
                    pass
                cdp.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path, help="Optional local visual proof; not included in the archive")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="endoscope_av2_") as temporary:
        directory = Path(temporary)
        raw, recording = native_probe(directory)
        result = analyze(raw, 242)
        result["recording"]["standard_decoded_frames"] = decoded_count(recording)
        if result["recording"]["standard_decoded_frames"] != 242:
            raise AssertionError("Standard decoder cannot decode every annotated recorded frame")
        result["browser"] = []
        for missing in (False, True):
            case = directory / ("fallback" if missing else "webcodecs")
            case.mkdir()
            result["browser"].append(browser_benchmark(case, args.browser_executable, missing,
                                                       args.screenshot if not missing else None))
        result.update(schema_version=1, experiment="av2", source_clip="102",
                      utc=datetime.now(timezone.utc).isoformat())
    output = args.output or ROOT / ("experiments/av2_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"archive": output.name, **{k: v for k, v in result.items() if k != "frame_alignment"}}, indent=2))


if __name__ == "__main__":
    main()
