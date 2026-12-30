"""AV-12: paired native tensors, authenticated feedback, P19 EQI and local browser exports."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import CppCoreEngine, DEFAULT_DLL_PATH, RT_RC_OK
from experiments.benchmark_av1 import CDP, CLI, child, chrome_executable, free_port, wait_http
from experiments.benchmark_av4 import click, dicom_elements, inspect_dicom, unpack_packet
from experiments.benchmark_av5 import browser_event_counts
from experiments.benchmark_av10 import digest_file
from experiments.run_ablation import AV12_SCORES, validate_av12

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
PROBE = ROOT / "cpp_engine/build/av12_probe.exe"


def native_probe():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    completed = subprocess.run([PROBE, VIDEO, str(port)], cwd=ROOT, capture_output=True, timeout=120)
    if completed.returncode:
        message = completed.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(f"AV12 native probe failed: {message[-1] if message else completed.returncode}")
    return json.loads(completed.stdout)


def quality_pass(native):
    curve = []
    with CppCoreEngine(MODEL, native["width"], native["height"], ep="cpu", threads=2,
                       gpu_preprocess="d3d11", audio_source="off", stream_codec="h264",
                       clock_domain="file", async_media=False, render_annotations=False) as core:
        core.start(VIDEO)
        for index in range(242):
            if core.step() != RT_RC_OK or core.poll_latest_view() is None:
                raise AssertionError(f"Missing native observation at frame {index}")
            header, _, _ = unpack_packet(core.poll_latest_packet())
            telemetry = core.telemetry()
            if not telemetry.gpu_preprocess_active or header["frame_index"] != telemetry.frame_index:
                raise AssertionError("Native GPU route or paired frame identity lost")
            sample = {key: getattr(telemetry, key) for key in (*AV12_SCORES, "eqi_effective_seconds")}
            if any(not math.isclose(header[key], value, abs_tol=1e-6) for key, value in sample.items()):
                raise AssertionError("RTAV and P19 disagree on EQI")
            curve.append({"frame_index": telemetry.frame_index, "pts_us": telemetry.pts_us, **sample})
        health = core.health()
        if health["schema_version"] != 19 or not math.isclose(health["eqi_score"], curve[-1]["eqi_score"], abs_tol=1e-6):
            raise AssertionError("Final health and P19 disagree")
        data = core.export_dicom_sc()
        inspect_dicom(data)
        tags = dicom_elements(data)
        if bytes(tags[0x11, 0x10][1]).strip() != b"RT_RESEARCH_EQI":
            raise AssertionError("Missing private EQI creator")
        private = json.loads(bytes(tags[0x11, 0x1001][1]))
        if private["validated_clinical_index"] or not private["heuristic"]:
            raise AssertionError("Missing research qualification")
        core.stop()
    return curve, private["eqi_score"]


def cockpit(directory, executable, screenshot):
    port, debug = free_port(), free_port()
    origin = f"http://127.0.0.1:{port}"
    command = [CLI, "--serve", "--port", port, "--web-dir", "web", "--model", MODEL,
               "--ep", "cpu", "--threads", 2, "--gpu-preprocess", "d3d11", "--audio-source", "off"]
    browser = [chrome_executable(executable), "--headless=new", "--no-first-run", "--disable-background-networking",
               "--disable-component-update", "--disable-sync", "--disable-extensions", "--disable-default-apps",
               "--metrics-recording-only", "--no-default-browser-check", "--window-size=1440,1100",
               "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
               f"--remote-debugging-port={debug}", f"--user-data-dir={directory / 'profile'}", "about:blank"]
    with child(command) as server:
        wait_http(origin + "/api/videos", server)
        with child(browser, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug}/json/list", process))
            cdp = CDP(next(page["webSocketDebuggerUrl"] for page in pages if page["type"] == "page"))
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(directory)})
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
                cdp.evaluate("""(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';
                    s.dispatchEvent(new Event('change',{bubbles:true}));return true})()""")
                click(cdp, "startBtn")
                cdp.until("document.querySelector('#statePill').textContent==='FINISHED'", timeout=60)
                fields = cdp.until("""(() => {const text=id=>document.getElementById(id)?.textContent.trim();
                    const score=parseFloat(text('eqiScore'));return Number.isFinite(score) &&
                    {score, backend:text('gpuPreprocess'), adapter:text('gpuAdapterName'), control:text('srtcpStatus')}})()""")
                if "D3D11" not in fields["backend"] or not fields["adapter"] or fields["control"] != "OFF":
                    raise AssertionError(f"Unexpected actual cockpit status: {fields}")
                if screenshot:
                    cdp.evaluate("document.querySelector('#eqiScore').scrollIntoView({block:'center'})")
                    image = cdp.call("Page.captureScreenshot", {"format": "png"})
                    screenshot.write_bytes(base64.b64decode(image["data"]))
                click(cdp, "dicomSrBtn")
                click(cdp, "exportBtn")
                sr, report = directory / "research-dicom-sr.json", directory / "endoscope-summary.html"
                deadline = time.monotonic() + 15
                while not sr.is_file() or not report.is_file():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Cockpit downloads did not finish")
                    time.sleep(.05)
                record = json.loads(sr.read_text(encoding="utf-8"))
                if (not math.isclose(record["eqi_score"], fields["score"], abs_tol=.051)
                        or not record["EQI"]["heuristic"] or record["EQI"]["validated_clinical_index"]
                        or record["srtcp_auth_failures"] != 0 or record["srtcp_protected_packets"] != 0):
                    raise AssertionError("Research JSON and rendered P19 observations differ")
                # Unload the live document first. Its periodic localhost health
                # polls are not requests made by the downloaded file.
                cdp.call("Page.navigate", {"url": "about:blank"})
                cdp.until("location.href==='about:blank' && document.readyState==='complete'")
                external, errors = browser_event_counts(cdp.events)
                start = len(cdp.events)
                cdp.call("Network.setBlockedURLs", {"urls": ["http://*", "https://*", "ws://*", "wss://*"]})
                cdp.call("Page.navigate", {"url": report.as_uri()})
                cdp.until("location.protocol==='file:' && document.readyState==='complete' && !!document.querySelector('#offlineTelemetry')")
                text = cdp.evaluate("document.body.innerText")
                if not all(label in text for label in (f"eqi_score: {fields['score']:.1f}", "srtcp_protected_packets: 0", "srtcp_auth_failures: 0")):
                    raise AssertionError("Offline report omitted observed P19 values")
                attempted, offline_errors = browser_event_counts(cdp.events[start:], offline=True)
                if external or errors or attempted or offline_errors:
                    raise AssertionError(f"Cockpit external/errors={external}/{errors}; "
                                         f"offline requests/errors={attempted}/{offline_errors}")
                return {"browser": cdp.call("Browser.getVersion")["product"], "observed": fields,
                        "gpu_active": bool(record["gpu_preprocess_active"]), "exports_verified": True,
                        "external_requests": external + attempted, "console_errors": errors + offline_errors}
            finally:
                try:
                    cdp.call("Browser.close")
                except (OSError, TimeoutError):
                    pass
                cdp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    if args.screenshot and (args.screenshot.resolve().is_relative_to(ROOT) or not args.screenshot.parent.is_dir()):
        parser.error("Use an existing directory outside the repository for screenshots")
    native = native_probe()
    curve, dicom_eqi = quality_pass(native)
    with tempfile.TemporaryDirectory(prefix="endoscope_av12_") as temporary:
        ui = cockpit(Path(temporary), args.browser_executable, args.screenshot)
    now = datetime.now(timezone.utc)
    result = {"schema_version": 1, "experiment": "av12", "source_clip": "102", "requested_frames": 242,
              "measured_at_utc": now.isoformat(), "native": native, "curve": curve, "dicom_eqi": dicom_eqi, "ui": ui,
              "sha256": {path.relative_to(ROOT).as_posix(): digest_file(path) for path in
                         (VIDEO, MODEL, PROBE, CLI, DEFAULT_DLL_PATH, ROOT / "web/app.js")},
              "boundaries": {
                  "gpu": "Paired packed BGR24 frames; alternate CPU/GPU order, include first allocation, exclude device creation, decode and comparison. Host upload and synchronized readback overlap GPU execution; do not add GPU timestamps to host durations. The existing detector uses RGB/255 with zero mean and unit standard deviation. This is not zero-copy inference.",
                  "control": "Controlled source-linked stress schedule, not natural network traffic: one SR+SDES and one NACK roundtrip per actual encoded frame; one authenticated RR and three rejected RR cases (clear, bad tag, replay) via the production ABR ingress, then two authenticated loss reports. No signaling or WAN security claim.",
                  "eqi": "Sequential native DLL steps on 102.mp4, CPU detector with two threads and D3D11 preprocessing. EQI is a research heuristic, not a validated clinical index. Coverage is an image-motion proxy, not anatomical completeness. A separate local browser run checks live display, research JSON and offline HTML without external requests."}}
    validate_av12(result)
    destination = ROOT / "experiments" / ("av12_" + now.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"archive": destination.relative_to(ROOT).as_posix(), "native": native,
                      "eqi": curve[-1], "dicom_eqi": dicom_eqi, "ui": ui}, ensure_ascii=True, allow_nan=False))


if __name__ == "__main__":
    main()
