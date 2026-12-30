"""AV-4 paired production-pipeline measurements and local browser acceptance."""
import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from statistics import fmean
import struct
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_ENDED
from experiments.benchmark_av1 import CLI, CDP, child, chrome_executable, free_port, wait_http
from experiments.run_ablation import percentile

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"


def dicom_elements(data):
    """Strictly walk this writer's finite Explicit VR LE elements, including Pixel Data."""
    if len(data) < 144 or data[:128] != bytes(128) or data[128:132] != b"DICM":
        raise ValueError("Missing Part 10 preamble")
    result = {}
    offset = 132
    long_vr = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"UC", b"UN", b"UR", b"UT"}
    while offset < len(data):
        start = offset
        group, element, vr = struct.unpack_from("<HH2s", data, offset)
        if vr in long_vr:
            reserved, length = struct.unpack_from("<HI", data, offset + 6)
            if reserved:
                raise ValueError("Nonzero reserved VR bytes")
            offset += 12
        else:
            length, = struct.unpack_from("<H", data, offset + 6)
            offset += 8
        if not vr.isalpha() or length & 1 or length > len(data) - offset:
            raise ValueError("Invalid Explicit VR element length")
        tag = group, element
        if tag in result:
            raise ValueError("Duplicate DICOM tag")
        result[tag] = (vr, memoryview(data)[offset:offset + length], start, offset + length)
        offset += length
    return result


def inspect_dicom(data):
    tags = dicom_elements(data)
    text = lambda tag: bytes(tags[tag][1]).rstrip(b"\0 ").decode("ascii")
    us = lambda tag: struct.unpack("<H", tags[tag][1])[0]
    if text((2, 0x10)) != "1.2.840.10008.1.2.1":
        raise ValueError("Unexpected transfer syntax")
    if text((8, 0x16)) != "1.2.840.10008.5.1.4.1.1.7":
        raise ValueError("Not Secondary Capture")
    if text((2, 3)) != text((8, 0x18)):
        raise ValueError("SOP instance does not match meta header")
    group_length, = struct.unpack("<I", tags[(2, 0)][1])
    meta_end = max(value[3] for tag, value in tags.items() if tag[0] == 2)
    if tags[(2, 0)][3] + group_length != meta_end:
        raise ValueError("Incorrect File Meta Information group length")
    width, height = us((0x28, 0x11)), us((0x28, 0x10))
    if (us((0x28, 2)), text((0x28, 4)), us((0x28, 6)), us((0x28, 0x100)),
            us((0x28, 0x101)), us((0x28, 0x102)), us((0x28, 0x103))) != (3, "RGB", 0, 8, 8, 7, 0):
        raise ValueError("Incorrect RGB pixel representation")
    pixel_bytes = len(tags[(0x7fe0, 0x10)][1])
    if pixel_bytes != (width * height * 3 + 1) // 2 * 2:
        raise ValueError("Incomplete RGB pixel matrix")
    pydicom_validated = False
    try:
        import pydicom
    except ImportError:
        pass
    else:
        ds = pydicom.dcmread(io.BytesIO(data))
        if ds.pixel_array.shape != (height, width, 3):
            raise ValueError("pydicom RGB shape mismatch")
        pydicom_validated = True
    return {"bytes": len(data), "width": width, "height": height,
            "pixel_bytes": pixel_bytes, "pydicom_validated": pydicom_validated}


def unpack_packet(packet):
    size, = struct.unpack_from("<I", packet, 4)
    header = json.loads(bytes(packet[8:8 + size]))
    payload = packet[8 + size:]
    audio_bytes = header.get("audio_bytes", 0)
    video_bytes = header.get("video_bytes", len(payload) - audio_bytes)
    if header["payload_bytes"] != len(payload) or video_bytes + audio_bytes != len(payload) or audio_bytes % 2:
        raise ValueError("RTAV payload boundaries do not round-trip")
    return header, payload[:video_bytes], payload[video_bytes:]


def pipeline_pass(video, model, burn_osd, limit, directory):
    capture = cv2.VideoCapture(str(video))
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    samples, observations = [], []
    record = directory / ("osd_on.mp4" if burn_osd else "osd_off.mp4")
    with CppCoreEngine(model, width, height, render_annotations=False, ep="cpu", threads=2,
                       audio_source="auto", stream_codec="h264", clock_domain="auto",
                       burn_osd=burn_osd, record_mp4_path=record, latency_target_ms=1000000.0) as core:
        core.start(video)
        start = time.perf_counter()
        for _ in range(limit):
            if core.step() == RT_RC_ENDED:
                break
            frame = core.poll_latest_view()
            packet = core.poll_latest_packet()
            if frame is None or packet is None:
                raise AssertionError("Step did not publish a same-frame result")
            header, video_data, audio = unpack_packet(packet)
            telemetry = core.telemetry()
            if header["telemetry"]["clock_domain"] != "FILE_PTS" or telemetry.clock_domain != 0:
                raise AssertionError("Local auto input did not select FILE_PTS")
            if not audio or header.get("audio_sample_rate") != 48000:
                raise AssertionError("Missing real-time synthesized PCM16")
            samples.append({"frame_index": int(telemetry.frame_index), "pts_us": int(telemetry.pts_us),
                            "offset_ms": float(telemetry.av_sync_offset_ms),
                            "osd_ms": float(telemetry.osd_compose_ms), "audio_bytes": len(audio),
                            "video_bytes": len(video_data), "packet_bytes": len(packet)})
            # Compare only upstream detector/tracker results; the asynchronous ROI
            # and wall-clock timing are intentionally not deterministic contracts.
            tracks = [[int(t.id), int(t.state), float(t.x1), float(t.y1), float(t.x2),
                       float(t.y2), float(t.confidence)] for t in core.tracks()]
            observations.append({"frame": int(telemetry.frame_index), "tracks": tracks,
                                 "bgr_sha256": hashlib.sha256(frame.readonly_bytes()).hexdigest()})
        dicom = core.export_dicom_sc()
        core.stop()
        wall_ms = (time.perf_counter() - start) * 1000
    if len(samples) != limit:
        raise AssertionError("Input ended before the requested frame count")
    offsets = [s["offset_ms"] for s in samples]
    if max(map(abs, offsets)) > 20:
        raise AssertionError("FILE_PTS exceeded the clinical synchronization window")
    # Standard decoder, not the browser overlay, observes actual burned pixels.
    decoded = cv2.VideoCapture(str(record))
    try:
        ok, first = decoded.read()
        if not ok:
            raise AssertionError("Standard decoder cannot open fMP4 output")
        pixel_hash = hashlib.sha256(first.tobytes()).hexdigest()
    finally:
        decoded.release()
    return {"osd_enabled": burn_osd, "frames": len(samples), "clock_domain": "FILE_PTS",
            "audio_backend": header["telemetry"]["audio_backend_label"],
            "offset_mean_ms": fmean(offsets), "offset_p95_abs_ms": percentile(list(map(abs, offsets)), 95),
            "offset_max_abs_ms": max(map(abs, offsets)),
            "osd_compose_mean_ms": fmean(s["osd_ms"] for s in samples),
            "osd_compose_p95_ms": percentile([s["osd_ms"] for s in samples], 95),
            "audio_bytes": sum(s["audio_bytes"] for s in samples),
            "audio_overhead_pct": 100 * sum(s["audio_bytes"] for s in samples) /
                sum(s["packet_bytes"] - s["audio_bytes"] for s in samples),
            "record_bytes": record.stat().st_size, "pipeline_wall_ms": wall_ms,
            "dicom": inspect_dicom(dicom), "samples": samples}, observations, pixel_hash


def click(cdp, identifier):
    cdp.until("(() => {const e=document.getElementById(" + json.dumps(identifier) +
              ");return e && !e.disabled})()")
    box = cdp.evaluate("(() => {const e=document.getElementById(" + json.dumps(identifier) +
                       ");e.scrollIntoView({block:'center'});const r=e.getBoundingClientRect();"
                       "return {x:r.x+r.width/2,y:r.y+r.height/2}})()")
    for kind in ("mousePressed", "mouseReleased"):
        cdp.call("Input.dispatchMouseEvent", {"type": kind, "button": "left", "clickCount": 1, **box})


def browser_acceptance(directory, model, executable=None, screenshot_path=None):
    port, debug = free_port(), free_port()
    origin = f"http://127.0.0.1:{port}"
    server_command = [CLI, "--serve", "--port", port, "--model", model, "--ep", "cpu",
                      "--threads", 2, "--burn-osd", "--audio-source", "auto"]
    chrome_command = [chrome_executable(executable), "--headless=new", "--no-first-run",
                      "--disable-background-networking", "--disable-component-update", "--disable-sync",
                      "--disable-extensions", "--disable-default-apps", "--metrics-recording-only",
                      "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
                      "--no-default-browser-check", f"--remote-debugging-port={debug}",
                      f"--user-data-dir={directory / 'browser-profile'}", "about:blank"]
    with child(server_command) as server:
        wait_http(origin + "/api/videos", server)
        with child(chrome_command, process_tree=True) as browser_process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug}/json/list", browser_process))
            cdp = CDP(next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page"))
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                downloads = directory / "downloads"
                downloads.mkdir()
                cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(downloads)})
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("window.av4AudioState && !document.getElementById('startBtn').disabled")
                click(cdp, "audioMuteBtn")
                cdp.until("window.av4AudioState().initialized && window.av4AudioState().enabled")
                cdp.evaluate("(() => {const s=document.getElementById('videoSelect');s.value='102.mp4';"
                             "s.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
                click(cdp, "startBtn")
                audio = cdp.until("window.av4AudioState().scheduledSamples > 0 && window.av4AudioState()", timeout=30)
                cdp.until("!document.getElementById('dicomExportBtn').disabled")
                click(cdp, "dicomExportBtn")
                path = downloads / "endoscope_keyframe_sc.dcm"
                deadline = time.monotonic() + 10
                while not path.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Browser DICOM download did not finish")
                    cdp.evaluate("document.readyState")
                    time.sleep(.05)
                dicom = inspect_dicom(path.read_bytes())
                click(cdp, "audioMuteBtn")
                muted = cdp.until("!window.av4AudioState().enabled && window.av4AudioState()")
                if muted.get("queuedSources", 0):
                    raise AssertionError("Mute retained scheduled audio sources")
                cdp.call("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 1100,
                         "deviceScaleFactor": 1, "mobile": False})
                cdp.evaluate("window.scrollTo(0,0)")
                screenshot = cdp.call("Page.captureScreenshot", {"format": "png"})
                if screenshot_path is not None:
                    screenshot_path.write_bytes(base64.b64decode(screenshot["data"]))
                external = sum(event["method"] == "Network.requestWillBeSent" and
                    urlsplit(event["params"]["request"]["url"]).scheme in ("http", "https", "ws", "wss") and
                    urlsplit(event["params"]["request"]["url"]).hostname not in ("127.0.0.1", "localhost")
                    for event in cdp.events)
                errors = sum(event["method"] == "Runtime.exceptionThrown" or
                    event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                    event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"
                    for event in cdp.events)
                if external or errors:
                    raise AssertionError("Browser made external requests or raised errors")
                click(cdp, "resetBtn")
                return {"audio_initialized": bool(audio["initialized"]),
                        "scheduled_samples": audio["scheduledSamples"], "muted_queue_empty": True,
                        "dicom_download": True, "dicom": dicom,
                        "external_requests": external, "console_errors": errors}
            finally:
                cdp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=VIDEO)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--limit", type=int, default=242, choices=range(1, 243))
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path, help="Optional local visual proof; not part of the archive")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="av4_") as temporary:
        directory = Path(temporary)
        off, reference, off_pixels = pipeline_pass(args.video, args.model, False, args.limit, directory)
        on, annotated, on_pixels = pipeline_pass(args.video, args.model, True, args.limit, directory)
        if reference != annotated:
            raise AssertionError("Output compositor changed upstream BGR or detector/tracker observations")
        if off_pixels == on_pixels:
            raise AssertionError("OSD did not survive standard fMP4 decoding")
        browser = browser_acceptance(directory, args.model, args.browser_executable, args.screenshot)
        result = {"experiment": "av4", "frames": args.limit, "passes": [off, on],
                  "detection_identical": True, "recorded_pixels_differ": True, "browser": browser,
                  "limitations": "Research SC and source-PTS alignment; not PACS conformance certification, hardware drift or speaker latency."}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "experiments" / f"av4_{stamp}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(json.dumps({"archive": output.name, **{k: v for k, v in result.items() if k != "passes"},
                      "passes": [{k: v for k, v in p.items() if k != "samples"} for p in result["passes"]]},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
