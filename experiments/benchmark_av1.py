"""AV-1 native media and real headless-browser measurements; local assets only.

Run after the Release build. Temporary recordings, profiles and processes are
owned by this invocation; the timestamped numeric JSON archive is retained.
"""
import argparse
import contextlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

import cv2
from websockets.sync.client import connect

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "cpp_engine/build"
PROBE = BUILD / "media_io_probe.exe"
CLI = BUILD / "rt_engine_cli.exe"
VIDEO = ROOT / "data/test_videos/102.mp4"


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def browser_directory(prefix):
    directory = tempfile.TemporaryDirectory(prefix=prefix)
    try:
        yield Path(directory.name)
    finally:
        # Windows utility processes can hold profile files briefly after Chrome exits.
        deadline = time.monotonic() + 10
        while True:
            try:
                directory.cleanup()
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) != 32 or time.monotonic() >= deadline:
                    raise
                time.sleep(.1)


@contextlib.contextmanager
def child(command, process_tree=False):
    # Libraries may log device-probe failures; keep them away from public JSON.
    playwright = process_tree and os.environ.get("RT_TEST_PLAYWRIGHT") == "1"
    if playwright:
        command = ["node", ROOT / "experiments/playwright_browser.cjs", *command]
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen([str(x) for x in command], cwd=ROOT, stderr=log,
                                   stdin=subprocess.PIPE if playwright else None,
                                   stdout=subprocess.PIPE if playwright else log)
        try:
            if playwright and process.stdout.readline().strip() != b"ready":
                log.seek(0)
                raise RuntimeError("Playwright launch failed: " + log.read().decode(errors="replace")[-1000:])
            yield process
        finally:
            if playwright:
                process.stdin.close()
                process.stdout.close()
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=10)
            if process.poll() is None:
                if process_tree and os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                   capture_output=True, timeout=10)
                else:
                    process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def wait_http(url, process, timeout=15):
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urlopen(url, timeout=1) as response:
                return response.read()
        except (OSError, TimeoutError):
            if process.poll() is not None:
                raise RuntimeError("Local service exited during startup") from None
            if time.monotonic() >= deadline:
                raise TimeoutError("Local service did not become ready") from None
            time.sleep(.05)


def native_probe(directory, backend, record=False, video=VIDEO):
    output = directory / f"{backend}.json"
    command = [PROBE, "--video", video, "--backend", backend, "--json", output]
    if record:
        command += ["--record-mp4", directory / "record.mp4", "--record-rtrec", directory / "record.rtrec"]
    result = subprocess.run([str(x) for x in command], cwd=ROOT, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f"Media probe failed ({backend}, exit {result.returncode})")
    return json.loads(output.read_text(encoding="utf8"))


def decoded_count(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Standard OpenCV decoder cannot open recording")
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                raise ValueError("Decoded empty frame")
            count += 1
        return count
    finally:
        capture.release()


def mp4_boxes(data):
    position = 0
    while position + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, position)
        header = 8
        if size == 1:
            if position + 16 > len(data):
                break
            size = struct.unpack_from(">Q", data, position + 8)[0]
            header = 16
        if size == 0:
            size = len(data) - position
        if size < header or position + size > len(data):
            break
        yield position, size, kind
        position += size


def truncate_recording(source, destination):
    data = source.read_bytes()
    boxes = list(mp4_boxes(data))
    kinds = [kind for _, _, kind in boxes]
    if b"moov" not in kinds or kinds.count(b"moof") < 2:
        raise ValueError("Expected an initialization movie and multiple fragments")
    # Cut inside the final media payload, preserving earlier complete moof/mdat
    # pairs. This deliberately does not claim arbitrary-byte or power-loss safety.
    position, size, _ = [box for box in boxes if box[2] == b"mdat"][-1]
    cut = position + max(8, size // 2)
    destination.write_bytes(data[:cut])
    return {"original_bytes": len(data), "cut_bytes": cut,
            "complete_fragments_before_cut": sum(kind == b"moof" and start < position
                for start, _, kind in boxes) - 1}


def chrome_executable(explicit=None):
    if explicit:
        candidate = Path(explicit)
        if candidate.is_file():
            return candidate
        raise FileNotFoundError("Requested Chromium executable does not exist")
    candidates = [shutil.which(name) for name in ("chrome", "msedge", "chromium", "chromium-browser")]
    for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        base = os.environ.get(variable)
        if base:
            candidates += [str(Path(base) / part) for part in
                           ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise FileNotFoundError("Install Chromium/Edge or pass --browser-executable")


class CDP:
    """Small synchronous CDP client; events are retained while waiting for replies."""
    def __init__(self, endpoint):
        self.socket = connect(endpoint, max_size=32 << 20, compression=None, open_timeout=10)
        self.sequence = 0
        self.events = []

    def close(self):
        self.socket.close()

    def call(self, method, params=None):
        self.sequence += 1
        sequence = self.sequence
        self.socket.send(json.dumps({"id": sequence, "method": method, "params": params or {}}))
        deadline = time.monotonic() + 15
        while True:
            message = json.loads(self.socket.recv(timeout=max(.01, deadline - time.monotonic())))
            if message.get("id") == sequence:
                if "error" in message:
                    raise RuntimeError(f"CDP {method} failed: {message['error']['message']}")
                return message.get("result", {})
            if "method" in message:
                self.events.append(message)

    def evaluate(self, expression):
        result = self.call("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
        if "exceptionDetails" in result:
            raise RuntimeError("Browser script exception")
        return result.get("result", {}).get("value")

    def until(self, expression, timeout=15):
        deadline = time.monotonic() + timeout
        while True:
            result = self.evaluate(expression)
            if result:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError("Browser condition was not reached")
            time.sleep(.05)


def zoom_chart(cdp, identifier):
    element = json.dumps(identifier)
    lookup = f"echarts.getInstanceByDom(document.getElementById({element}))"
    cdp.until(f"window.echarts && {lookup} && {lookup}.getZr().storage.getDisplayList(true).length > 0")
    before = cdp.evaluate(f"JSON.stringify({lookup}.getOption().dataZoom.map(z=>[z.start,z.end]))")
    box = cdp.evaluate(f"(() => {{const e=document.getElementById({element});e.scrollIntoView({{block:'center'}});"
                       "const r=e.getBoundingClientRect();return {x:r.x+r.width*.5,y:r.y+r.height*.4}})()")
    cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", **box})
    cdp.call("Input.dispatchMouseEvent", {"type": "mouseWheel", **box, "deltaX": 0, "deltaY": -240})
    cdp.until(f"JSON.stringify({lookup}.getOption().dataZoom.map(z=>[z.start,z.end])) !== {json.dumps(before)}")
    return True


def browser_benchmark(directory, executable=None):
    port, debug_port = free_port(), free_port()
    origin = f"http://127.0.0.1:{port}"
    model = ROOT / "models/polyp_best_int8_qdq.onnx"
    command = [CLI, "--serve", "--port", port, "--web-dir", "web", "--model", model,
               "--ep", "cpu", "--threads", "2", "--clip-dir", directory / "clips"]
    chromium = chrome_executable(executable)
    with child(command) as server:
        wait_http(origin + "/api/videos", server)
        browser_command = [chromium, "--headless=new", "--disable-gpu", "--no-first-run",
                           "--disable-background-networking", "--disable-component-update", "--disable-sync",
                           "--disable-extensions", "--disable-default-apps", "--metrics-recording-only",
                           "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
                           "--no-default-browser-check", "--remote-debugging-port=" + str(debug_port),
                           "--user-data-dir=" + str(directory / "browser-profile"), "about:blank"]
        with child(browser_command, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug_port}/json/list", process))
            endpoint = next(page["webSocketDebuggerUrl"] for page in pages if page["type"] == "page")
            cdp = CDP(endpoint)
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
                # Select source through its native control, then invoke the button.
                startup = time.monotonic()
                cdp.evaluate("(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';"
                             "s.dispatchEvent(new Event('change',{bubbles:true}));document.querySelector('#startBtn').click();return true})()")
                cdp.until("window.av1Performance && window.av1Performance().videoFrames >= 8", timeout=30)
                first_eight_seconds = time.monotonic() - startup
                cdp.until("!document.querySelector('#confidenceInput').disabled && !document.querySelector('#saveClipBtn').disabled")
                cdp.evaluate("(() => {const e=document.querySelector('#confidenceInput');e.value='0.10';"
                             "e.dispatchEvent(new Event('input',{bubbles:true}));return true})()")
                cdp.until("document.querySelector('#runtimeConfigStatus').textContent.includes('Confidence accepted: 0.10') && "
                          "document.querySelector('#activeConfidence').textContent === '0.10'")
                cdp.evaluate("document.querySelector('#saveClipBtn').click()")
                cdp.until("document.querySelector('#runtimeConfigStatus').textContent.includes('Event clip queued')")
                baseline = cdp.evaluate("window.av1Performance()")
                # Sample four seconds in the real browser, not a fabricated FPS or
                # a sleep standing in for a playback assertion.
                end = cdp.until(f"window.av1Performance().elapsedMs >= {baseline['elapsedMs'] + 4000} && window.av1Performance()", timeout=15)
                elapsed = (end["elapsedMs"] - baseline["elapsedMs"]) / 1000
                result = {"first_eight_seconds": first_eight_seconds,
                          "confidence_applied": True, "manual_clip_queued": True,
                          "observation_seconds": elapsed, "raf_frames": end["rafFrames"] - baseline["rafFrames"],
                          "video_frames": end["videoFrames"] - baseline["videoFrames"],
                          "chart_refreshes": end["chartRefreshes"] - baseline["chartRefreshes"]}
                for field, count in (("raf_fps", "raf_frames"), ("video_fps", "video_frames"), ("chart_hz", "chart_refreshes")):
                    result[field] = result[count] / elapsed
                result["echarts_version"] = cdp.evaluate("window.echarts && window.echarts.version")
                result["decoder_label"] = cdp.evaluate("document.querySelector('#mediaBackendBadge')?.textContent || ''")
                result["av16_fields"] = cdp.until("""(() => {
                    const fields = ['glareRatio','artifactSuppressedFrames','fecRecoveredPackets','currentTargetBitrateKbps']
                        .map(id => document.getElementById(id)?.textContent);
                    return fields.every(value => value && /[0-9]/.test(value)) && fields;
                })()""")
                result["live_interactive"] = zoom_chart(cdp, "latencyChartEcharts")
                cdp.until("Number(document.querySelector('#clipsSavedCount').textContent) > 0 && "
                          "document.querySelector('#latestClipPath').textContent.endsWith('.mp4')", timeout=30)
                cdp.until("document.querySelector('#statePill').textContent.includes('FINISHED')", timeout=60)
                result["clips_saved_count"] = cdp.evaluate("Number(document.querySelector('#clipsSavedCount').textContent)")
                cdp.until("document.querySelector('#photodocGallery img')?.naturalWidth > 0")
                cdp.evaluate("document.querySelector('#photodocGallery button').click()")
                cdp.until("document.querySelector('#photodocPreview').open && document.querySelector('#photodocImage').naturalWidth > 0")
                cdp.evaluate("document.querySelector('#photodocPreview').close()")
                if result["clips_saved_count"] != len(list((directory / "clips").glob("*.mp4"))):
                    raise AssertionError("Displayed final clip count differs from completed files")
                result["responsive_widths"] = []
                for width in (390, 1280):
                    cdp.call("Emulation.setDeviceMetricsOverride", {"width": width, "height": 900,
                             "deviceScaleFactor": 1, "mobile": False})
                    cdp.until("document.documentElement.scrollWidth <= innerWidth")
                    result["responsive_widths"].append(width)
                cdp.call("Emulation.clearDeviceMetricsOverride")
                errors = [event for event in cdp.events if event["method"] == "Runtime.exceptionThrown" or
                          event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                          event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"]
                requests = [event["params"]["request"]["url"] for event in cdp.events if event["method"] == "Network.requestWillBeSent"]
                result["external_requests"] = sum(urlsplit(url).scheme in ("http", "https", "ws", "wss") and
                                                  urlsplit(url).hostname not in ("127.0.0.1", "localhost") for url in requests)
                result["console_errors"] = len(errors)
                if not result["echarts_version"] or errors or result["external_requests"] or result["video_frames"] < 1:
                    raise AssertionError(f"Browser acceptance failed: {result}")
                if result["chart_hz"] > 5.3:
                    raise AssertionError("Chart rendering exceeded 5 Hz throttle")
                downloads = directory / "downloads"
                downloads.mkdir()
                cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(downloads)})
                cdp.evaluate("document.querySelector('#exportBtn').click()")
                report = downloads / "endoscope-summary.html"
                deadline = time.monotonic() + 10
                while not report.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Summary download did not complete")
                    # Drain CDP events and let the browser finish its own download.
                    cdp.evaluate("document.readyState")
                    time.sleep(.05)
                net = cdp.evaluate("document.querySelector('#withdrawalTimer').textContent")
                cdp.evaluate("document.querySelector('#photodocReset').click()")
                cdp.until("document.querySelector('#autodocCount').textContent === '0 / 24' && !document.querySelector('#photodocGallery img')")
                if net == "--:--.--" or net != cdp.evaluate("document.querySelector('#withdrawalTimer').textContent"):
                    raise AssertionError("Photo reset affected withdrawal clock")
                cdp.evaluate("document.querySelector('#resetBtn').click()")
                cdp.until("document.querySelector('#statePill').textContent.includes('IDLE')")
                # IDLE still polls localhost. Unload the live document before
                # blocking and counting requests from the exported document.
                cdp.call("Page.navigate", {"url": "about:blank"})
                cdp.until("location.href==='about:blank' && document.readyState==='complete'")
                event_start = len(cdp.events)
                cdp.call("Network.setBlockedURLs", {"urls": ["http://*", "https://*", "ws://*", "wss://*"]})
                cdp.call("Page.navigate", {"url": report.as_uri()})
                cdp.until("!!window.echarts && !!document.getElementById('offlineTelemetry')")
                cdp.until("document.body.textContent.includes('Image artifacts and RTP recovery')")
                cdp.until("document.querySelector('.photo-grid img')?.naturalWidth > 0")
                result["report_interactive"] = zoom_chart(cdp, "offlineLatency")
                offline_events = cdp.events[event_start:]
                result["report_external_requests"] = sum(
                    event["method"] == "Network.requestWillBeSent" and
                    urlsplit(event["params"]["request"]["url"]).scheme in ("http", "https", "ws", "wss")
                    for event in offline_events)
                result["report_script_errors"] = sum(event["method"] == "Runtime.exceptionThrown"
                                                      for event in offline_events)
                if result["report_external_requests"] or result["report_script_errors"]:
                    raise AssertionError("Offline report tried network access or raised a script exception")
                cdp.call("Network.setBlockedURLs", {"urls": ["*echarts.min.js*"]})
                cdp.call("Network.setCacheDisabled", {"cacheDisabled": True})
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("window.av1Performance && !document.querySelector('#startBtn').disabled")
                cdp.evaluate("document.querySelector('#startBtn').click()")
                cdp.until("window.av1Performance().renderedVideoFrames > 0", timeout=30)
                result["canvas_fallback"] = cdp.evaluate(
                    "!window.echarts && getComputedStyle(document.getElementById('latencyChart')).display !== 'none' && "
                    "document.getElementById('latencyChart').getContext('2d').getImageData(0,0,80,40).data.some(x=>x>0)")
                if not result["canvas_fallback"]:
                    raise AssertionError("Missing ECharts did not retain the Canvas fallback")
                cdp.evaluate("document.querySelector('#resetBtn').click()")
                return result
            finally:
                cdp.close()
                # Keep the root alive until the owning context terminates its whole
                # temporary-profile tree. Closing only the root can orphan Windows
                # utility processes holding profile files during directory cleanup.


def benchmark(directory, executable=None, with_browser=True):
    runs = [native_probe(directory, name) for name in ("opencv", "cpu", "ffmpeg")]
    for result in runs:
        frames = result["frames"]
        if result["total_frames"] != 242 or len(frames) != 242:
            raise AssertionError("102.mp4 must decode exactly 242 frames through every backend")
        if any(b["pts_us"] <= a["pts_us"] for a, b in zip(frames, frames[1:])):
            raise AssertionError("Media timestamps are not strictly monotonic")
        for frame in frames:
            if frame["hw_decode_active"] != (frame["demuxer_backend"] == "D3D11VA"):
                raise AssertionError("Actual hardware frame and label disagree")
    recording = native_probe(directory, "ffmpeg", record=True)
    if recording["dropped"] or recording["encoded"] != 242 or recording["rtrec_frames"] != 242:
        raise AssertionError("Recording benchmark lost accepted frames")
    standard = decoded_count(directory / "record.mp4")
    if standard != 242:
        raise AssertionError("Standard decoder frame count differs")
    truncation = truncate_recording(directory / "record.mp4", directory / "truncated.mp4")
    truncation["decoded_frames"] = decoded_count(directory / "truncated.mp4")
    if not 0 < truncation["decoded_frames"] <= standard:
        raise AssertionError("No complete fragment survived truncation")
    return {"schema_version": 1, "experiment": "av1", "source_clip": "102", "expected_frames": 242,
            "utc": datetime.now(timezone.utc).isoformat(), "media": runs, "recording_probe": recording,
            "recording": {"standard_decoded_frames": standard, "truncation": truncation,
                          "compression_ratio": recording["rtrec_bytes"] / recording["record_bytes"],
                          "mean_encode_ms": recording["encode_ms"] / recording["encoded"],
                          "mean_rtrec_append_ms": recording["rtrec_append_ms"] / recording["rtrec_frames"],
                          "encode_boundary": "encoder send/receive wall time; excludes BGR conversion, queue wait and mux/disk"},
            "browser": browser_benchmark(directory, executable) if with_browser else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--media-only", action="store_true", help="Diagnostic only; does not satisfy browser acceptance")
    args = parser.parse_args()
    with browser_directory("endoscope_av1_") as directory:
        result = benchmark(directory, args.browser_executable, not args.media_only)
    output = args.output or ROOT / ("experiments/av1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with output.open("x", encoding="utf8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"archive": output.name, "frames": [run["total_frames"] for run in result["media"]],
                      "recording": result["recording"], "browser": result["browser"]}, indent=2))


if __name__ == "__main__":
    main()
