"""AV-23 / P30. Lossless DLL replay, native ledger probe and local Chromium exports."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av21 import MODEL, VIDEO, audit, cockpit
from experiments.validate_av23 import METRICS, compare_exports, require, validate_fhir, validate_sr


FRAMES = 242
# 固定的演示参数，不代表拍摄设备的实测内参或逐帧测距。
CAMERA = dict(zip(("camera-fx", "camera-fy", "camera-cx", "camera-cy",
                   "camera-dist-k1", "camera-dist-k2", "working-dist-mm"),
                  (500, 500, 280, 240, -0.08, 0.01, 30)))
FIELDS = [meta[-1] for meta in METRICS.values()]


def summarize(samples):
    result = {}
    for name in FIELDS:
        values = [s[name] for s in samples]
        result[name] = dict(min=min(values), mean=statistics.fmean(values),
                            median=statistics.median(values), max=max(values))
    return result


def replay(directory):
    cap = cv2.VideoCapture(str(VIDEO))
    try:
        require(cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == FRAMES and
                cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 560 and cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == 480,
                "unexpected source video")
    finally:
        cap.release()
    exports, samples = {}, []
    limited = bypass = 0
    with CppCoreEngine.create(MODEL, 560, 480, ep="cpu", threads=2, detect_interval=1,
                              render_annotations=False, gpu_preprocess="cpu", async_media=False,
                              stream_codec="mjpeg", audio_source="off", case_store=directory / "cases.jsonl",
                              camera_intrinsics=tuple(CAMERA.values())) as core:
        core.configure_watchdog(1000)
        core.start(VIDEO)
        for index in range(FRAMES):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == index,
                    f"missing frame {index}")
            t = core.av23_telemetry()
            limited += t["clinical_interlock_active"]
            bypass += core.av22_telemetry()["bypass_active"]
            if t["lesion_area_mm2"] > 0:
                require(math.isclose(math.pi * t["lesion_diameter_mm"]**2 / 4, t["lesion_area_mm2"],
                                     rel_tol=1e-8) and 0 <= t["lesion_irregularity_index"] <= 1,
                        f"invalid morphology at {index}")
                samples.append(dict(frame=index, **{key: t[key] for key in FIELDS}))
                kind = "measured"
            else:
                require(all(t[key] == 0 for key in FIELDS), "inconsistent missing values")
                kind = "lost" if samples else "missing"
            if kind not in exports:
                sr, fhir = core.export_dicom_sr(), core.export_fhir()
                values = compare_exports(sr, fhir, t | core.av24_telemetry() | core.av25_telemetry())
                values = {key: v for key, v in values.items() if key in METRICS}
                report = fhir["entry"][0]["resource"]
                require(f"Frame {index}." in report["conclusion"], "stale structured report")
                exports[kind] = dict(frame=index, sr_bytes=len(sr), fhir_resources=len(fhir["entry"]),
                                     measurements=values)
        chain = core.verify_audit()
        require(chain["valid"] and chain["chain_length"] >= 2 + len(exports)*2, "invalid session ledger")
    return dict(frames_captured=FRAMES, valid_frames=len(samples), missing_frames=FRAMES-len(samples),
                clinical_interlock_frames=limited, bypass_frames=bypass, morphology=summarize(samples),
                samples=samples, exports=exports, session_entries=chain["chain_length"])


def browser_check(directory):
    args = [arg for name, value in CAMERA.items() for arg in ("--" + name, str(value))]
    args.extend(["--watchdog-timeout-ms", "1000"])
    with cockpit(directory, server_args=args) as (cdp, origin):
        cdp.call("Browser.setDownloadBehavior", {"behavior": "allow", "downloadPath": str(directory)})
        cdp.call("Page.navigate", {"url": origin})
        cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
        cdp.evaluate("""(() => {
            const s = document.querySelector('#videoSelect');
            s.value = '102.mp4';
            if (!s.value) throw Error('No test video');
            s.dispatchEvent(new Event('change', {bubbles:true}));
            document.querySelector('#startBtn').click();
        })()""")
        cdp.until("""['lesionArea','lesionDiameter','lesionIrregularity'].every(
            id => document.getElementById(id).textContent !== '--') &&
            !document.getElementById('pauseBtn').disabled""", timeout=40)
        cdp.evaluate("document.getElementById('pauseBtn').click()")
        cdp.until("document.getElementById('pauseBtn').textContent === 'Resume'")
        cdp.until("""['dicomBinaryBtn','fhirBtn','auditVerifyBtn'].every(
            id => !document.getElementById(id).disabled)""")
        for button in ("dicomBinaryBtn", "fhirBtn"):
            cdp.evaluate(f"document.getElementById('{button}').click()")
        sr = directory / "endoscope_dicom_sr_tid1500.dcm"
        fhir = directory / "endoscope_fhir_r4_bundle.json"
        deadline = time.monotonic() + 15
        while not (sr.exists() and fhir.exists() and sr.stat().st_size and fhir.stat().st_size):
            require(time.monotonic() < deadline, "browser download timeout")
            time.sleep(.05)
        numbers = validate_sr(sr.read_bytes())
        require(numbers and numbers == validate_fhir(json.loads(fhir.read_bytes())), "browser measurements")
        cdp.evaluate("document.getElementById('auditVerifyBtn').click()")
        cdp.until("document.getElementById('auditResult').dataset.valid === 'true'")
        requests = [urlsplit(e["params"]["request"]["url"]) for e in cdp.events
                    if e["method"] == "Network.requestWillBeSent"]
        paths = {url.path for url in requests if url.netloc == urlsplit(origin).netloc}
        require({"/api/export/dicom-sr-dcm", "/api/export/fhir", "/api/audit/verify"} <= paths,
                "missing browser route")
        return dict(product=cdp.call("Browser.getVersion")["product"], local_http_requests=sum(
                    url.netloc == urlsplit(origin).netloc for url in requests), sr_bytes=sr.stat().st_size,
                    fhir_bytes=fhir.stat().st_size, audit_verified=True, **audit(cdp))


def validate(data):
    require(data["experiment"] == "av23" and data["schema_version"] == 30 and
            data["video"] == VIDEO.name and data["model"] == MODEL.name and data["camera"] == CAMERA, "profile")
    run, ledger, browser = data["replay"], data["ledger"], data["browser"]
    require(run["frames_captured"] == FRAMES and run["valid_frames"] + run["missing_frames"] == FRAMES and
            run["valid_frames"] == len(run["samples"]) and 0 < run["valid_frames"] < FRAMES and
            0 <= run["bypass_frames"] <= run["clinical_interlock_frames"] <= FRAMES, "frame counts")
    frames = [row["frame"] for row in run["samples"]]
    require(frames == sorted(set(frames)) and 0 <= frames[0] and frames[-1] < FRAMES, "source indices")
    for row in run["samples"]:
        require(all(math.isfinite(row[k]) for k in FIELDS) and row["lesion_diameter_mm"] > 0 and
                math.isclose(row["lesion_area_mm2"], math.pi * row["lesion_diameter_mm"]**2 / 4, rel_tol=1e-8)
                and 0 <= row["lesion_irregularity_index"] <= 1, "sample")
    require(run["morphology"] == summarize(run["samples"]), "statistics")
    require({"missing", "measured"} <= run["exports"].keys() and
            run["session_entries"] >= 2 + 2 * len(run["exports"]), "snapshot coverage")
    for kind, export in run["exports"].items():
        measured = kind == "measured"
        require(export["sr_bytes"] > 132 and export["fhir_resources"] in (5, 6, 9) and
                0 <= export["frame"] < FRAMES and (export["frame"] in frames) == measured and
                set(export["measurements"]) == (set(METRICS) if measured else set()), "exports")
        if measured:
            row = run["samples"][frames.index(export["frame"])]
            require(all(math.isclose(row[meta[-1]], export["measurements"][key], rel_tol=1e-7)
                        for key, meta in METRICS.items()), "export values")
    require(ledger["valid"] is True and ledger["tamper_detected"] is True and ledger["entries"] == 50000 and
            ledger["payload_bytes"] == 256 and all(math.isfinite(ledger[k]) and ledger[k] > 0
            for k in ("append_per_s", "verify_per_s")), "ledger")
    require(browser["audit_verified"] is True and browser["local_http_requests"] >= 3 and
            browser["sr_bytes"] > 132 and browser["fhir_bytes"] > 0 and
            re.fullmatch(r"[\w.-]+/[\d.]+", browser["product"]) and
            browser["external_requests"] == browser["console_errors"] == 0, "browser")


def main():
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="av23-bench-") as temp:
        directory = Path(temp)
        run = replay(directory)
        print(f"replay {run['frames_captured']} frames, {run['valid_frames']} measurements", flush=True)
        probe = ROOT / "cpp_engine/build/av23_audit_probe.exe"
        if not probe.exists():
            probe = probe.parent / "Release" / probe.name
        ledger = json.loads(subprocess.check_output([probe], timeout=60))
        browser = browser_check(directory)
    data = dict(experiment="av23", video=VIDEO.name, model=MODEL.name, schema_version=30, camera=CAMERA,
                replay=run, ledger=ledger, browser=browser)
    validate(data)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av23_%Y%m%dT%H%M%S%fZ.json")
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")
    print(path.relative_to(ROOT).as_posix(), json.dumps({**data, "replay": {**run, "samples": len(run["samples"])}}))


if __name__ == "__main__":
    main()
