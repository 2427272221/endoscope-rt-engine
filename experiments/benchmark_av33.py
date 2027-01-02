"""AV-33 paired CPU replay and in-process HTTP bundle readback."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tempfile
from time import perf_counter_ns
from zipfile import ZipFile, ZIP_STORED

import cv2
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import RT_RC_OK
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av26 import DEFAULT, MODEL, VIDEO_DIR, engine
from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import require, validate_fhir, validate_sr

MEMBERS = {"report_tid1500.dcm", "fhir_bundle.json", "audit_chain.json",
           "photodoc_manifest.json", "clinical_summary.html"}
COLUMNS = ["frame", "x_mm", "y_mm", "radius_mm", "gain", "damped_steps", "compute_ns", "confidence"]
ARMS = ("unconstrained", "constrained")
META = dict(experiment="av33", schema_version=40, model=MODEL.name, threshold=DEFAULT,
            size=[560, 480], fps=25, ep="cpu", threads=2, detect_interval=1, columns=COLUMNS,
            optics_strength=0, radius_mm=12, control="same LCC and P34 measurement, lateral damping off/on",
            bundle_protocol="FastAPI TestClient GET, 1 warmup + 10 reads, last frame 102.mp4, validation excluded")


def verify_bundle(data):
    with ZipFile(BytesIO(data)) as z:
        require(len(z.infolist()) == 5 and set(z.namelist()) == MEMBERS, "ZIP member set")
        require(all(f.compress_type == ZIP_STORED and f.file_size > 0 for f in z.infolist()), "ZIP storage")
        require(z.testzip() is None, "ZIP CRC32")
        contents = {name: z.read(name) for name in MEMBERS}
    sr = contents["report_tid1500.dcm"]
    require(sr[128:132] == b"DICM", "Part 10")
    bundle = json.loads(contents["fhir_bundle.json"])
    sr_phases, fhir_phases = [], []
    sr_multi, fhir_multi = {}, {}
    require(validate_sr(sr, sr_phases, sr_multi) == validate_fhir(bundle, fhir_phases, fhir_multi), "SR/FHIR values")
    require(sr_multi == fhir_multi, "SR/FHIR multi-lesion metadata")
    manifest = json.loads(contents["photodoc_manifest.json"])
    require(sr_phases == fhir_phases, "timeline")
    require(len(manifest["photos"]) == manifest["autodoc_captured_count"] and
            all("thumbnail_png_base64" not in photo and "frame_index" in photo for photo in manifest["photos"]),
            "photodoc metadata")
    html = contents["clinical_summary.html"].decode("utf-8")
    require(all(s in html for s in ("<details", "光度增益", "径向偏心距", "default-src 'none'")), "offline report")
    audit = json.loads(contents.pop("audit_chain.json"))
    require(audit["algorithm"] == "SHA-256" and audit["valid"] is True and
            len(audit["entries"]) == audit["chain_length"] > 0, "audit length")
    previous = "0" * 64
    for entry in audit["entries"]:
        require(entry["prev_hash"] == previous and len(bytes.fromhex(entry["payload_digest"])) == 32, "chain link")
        material = "|".join(str(entry[k]) for k in ("prev_hash", "timestamp_us", "event_type", "payload_digest"))
        previous = sha256(material.encode()).hexdigest()
        require(previous == entry["entry_hash"], "entry hash")
    require(previous == audit["head_hash"], "chain head")
    require({name: sha256(raw).hexdigest() for name, raw in contents.items()} == audit["members"], "member hashes")
    report, = [item["resource"] for item in bundle["entry"] if item["resource"]["resourceType"] == "DiagnosticReport"]
    extensions = {e["url"]: e for e in report["extension"]}
    require(extensions["urn:rt:audit-chain-length"]["valueUnsignedInt"] == audit["chain_length"], "snapshot audit")
    return audit


def measure_bundle(core, directory):
    gateway = CompareEngine(case_store=directory / "gateway.jsonl")
    gateway._ctx.native_engine = core
    gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
    samples = []
    with TestClient(create_app(case_store=directory / "gateway.jsonl")) as client:
        client.app.state.active_engine = gateway
        for i in range(11):
            start = perf_counter_ns()
            response = client.get("/api/export/bundle")
            elapsed = perf_counter_ns() - start
            require(response.status_code == 200 and response.headers["content-type"] == "application/zip", "GET bundle")
            audit = verify_bundle(response.content)
            require(core.health()["clinical_bundle_exports"] == i + 1, "bundle counter")
            if i:
                samples.append([elapsed, len(response.content), audit["chain_length"]])
        client.app.state.active_engine = None
        gateway._ctx.native_engine = None
    return samples


def replay(directory, video, damped):
    frames, bundles = [], []
    directory.mkdir()
    with engine(directory, 0) as core:
        core.configure_odom_damping(damped)
        core.configure_optics(True, 0.)
        core.configure_stage2(latency_target_ms=5000)
        core.configure_watchdog(5000)
        core.update_runtime_config(conf_threshold=DEFAULT)
        core.start(VIDEO_DIR / video)
        for i in range(TEST_FRAMES[video]):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, "frame gap")
            t, h = core.telemetry(), core.health()
            require(h["schema_version"] == 41 and t.pts_us == i * 40000 and h["optics_enabled"], "clock/ABI")
            require(not (t.bypass_active or t.frame_infer_skipped or t.governor_level), "degraded replay")
            require(all(math.isclose(h[k], v, abs_tol=2e-6, rel_tol=1e-6)
                        for k, v in core.av33_telemetry().items()), "poll/health")
            frames.append([i, h["odom_x_mm"], h["odom_y_mm"], h["odom_radial_offset_mm"],
                           h["odom_lcc_gain"], h["odom_damped_steps"], h["odom_compute_ns"], h["lumen_confidence"]])
        if damped and video == "102.mp4":
            bundles = measure_bundle(core, directory)
    return frames, bundles


def summarize(data):
    results = []
    for video in TEST_FRAMES:
        for arm in ARMS:
            samples = data["frames"][video][arm]
            results.append(dict(variant=arm, scope="video", video=video, frames_captured=len(samples),
                                odom_radial_offset_mm=samples[-1][3],
                                odom_max_radial_mm=max(row[3] for row in samples),
                                odom_lcc_gain=round(mean(row[4] for row in samples), 6),
                                odom_damped_steps=samples[-1][5],
                                odom_compute_us=round(mean(row[6] for row in samples) / 1000, 4),
                                odom_lcc_adjusted_frames=sum(row[4] != 1 for row in samples),
                                odom_anchor_frames=sum(row[7] >= .45 for row in samples)))
    samples = data["bundles"]
    results.append(dict(variant="stored", scope="bundle", video="102.mp4", bundle_requests=len(samples),
                        bundle_mean_ms=round(mean(s[0] for s in samples) / 1e6, 5),
                        bundle_mean_bytes=mean(s[1] for s in samples), bundle_min_bytes=min(s[1] for s in samples),
                        bundle_max_bytes=max(s[1] for s in samples), bundle_members=5))
    return results


def validate(data):
    require(all(data.get(k) == v for k, v in META.items()), "AV-33 protocol")
    require(set(data["frames"]) == set(TEST_FRAMES), "sequence set")
    for video, n in TEST_FRAMES.items():
        pair = data["frames"][video]
        require(set(pair) == set(ARMS), "arm set")
        for arm in ARMS:
            require(len(pair[arm]) == n, "frame count")
            last = 0
            for i, row in enumerate(pair[arm]):
                index, x, y, radius, gain, steps, ns, confidence = row
                require(index == i and all(math.isfinite(v) for v in row), "frame data")
                require(math.isclose(radius, math.hypot(x, y), rel_tol=1e-6, abs_tol=1e-6), "radius")
                require(.5 <= gain <= 2 and 0 <= confidence <= 1 and type(ns) is int and ns >= 0, "sampling")
                require(type(steps) is int and steps - last in (0, 1) and steps <= i, "step counter")
                require(steps == 0 if arm == ARMS[0] else radius <= 12.001, "geometry")
                require(gain == pair[ARMS[0]][i][4], "unpaired photometry")
                if not i:
                    require(radius == 0 and gain == 1, "origin")
                last = steps
    samples = data["bundles"]
    require(len(samples) == 10 and all(ns > 0 and size > 0 and chain == samples[0][2] + i
                                      for i, (ns, size, chain) in enumerate(samples)), "bundle samples")
    require(summarize(data) == data["results"], "summary")


def main():
    cv2.setNumThreads(1)
    data = dict(META, frames={}, bundles=[])
    with tempfile.TemporaryDirectory() as tmp:
        for video in TEST_FRAMES:
            pair = data["frames"][video] = {}
            for arm in ARMS:
                pair[arm], samples = replay(Path(tmp) / (video + arm), video, arm == ARMS[1])
                if samples:
                    data["bundles"] = samples
                print(video, arm, len(pair[arm]), pair[arm][-1][3:6], flush=True)
    data["results"] = summarize(data)
    validate(data)
    target = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av33_%Y%m%dT%H%M%S%fZ.json")
    target.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(target.name, data["results"][-1])


if __name__ == "__main__":
    main()
