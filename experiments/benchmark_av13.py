"""AV-13: paired D3D11 transfers, native case recovery and a full FIFO P20 profile."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import CppCoreEngine, DEFAULT_DLL_PATH, RT_RC_OK, cases_json
from experiments.benchmark_av4 import dicom_elements, inspect_dicom
from experiments.benchmark_av8 import MODEL, VIDEO, measure_media
from experiments.benchmark_av10 import digest_file
from experiments.run_ablation import (AV12_SYNC_MS, AV13_BOUNDARIES, CPP_CLI, CPP_COUNTERS,
                                      TEST_FRAMES, run_cpp_case, validate_av13)

PROBE = CPP_CLI.with_name("av13_probe.exe")
FRAMES = TEST_FRAMES[VIDEO.name]
TRIGGER = 155


def native_probe():
    completed = subprocess.run([PROBE, VIDEO], cwd=ROOT, capture_output=True, timeout=120, check=True)
    native = json.loads(completed.stdout)
    native.update(historical_av12_ms=AV12_SYNC_MS,
                  sync_fps=1000 / native["sync_ms"], async_fps=1000 / native["async_ms"],
                  paired_speedup=native["sync_ms"] / native["async_ms"],
                  vs_av12_speedup=AV12_SYNC_MS / native["async_ms"])
    return native


def catalog(store, action="list", value=""):
    status, body = cases_json(store, action, value)
    if status != 200:
        raise RuntimeError(f"Native case {action} returned {status}")
    return json.loads(body)


def record_cases(store):
    """Run in the writer process; its DLL and any in-memory catalog exit before replay."""
    owner = catalog(store, "create", "AV13 media")["active_case_id"]
    other = catalog(store, "create", "AV13 profile")["active_case_id"]
    if owner == other or catalog(store, "select", owner)["active_case_id"] != owner:
        raise AssertionError("Case creation or selection failed")
    with CppCoreEngine(MODEL, 560, 480, ep="cpu", threads=2, stream_codec="h264",
                       clock_domain="file", audio_source="synthetic", burn_osd=True,
                       async_media=False, clip_dir=store.parent / "events", case_store=store) as core:
        core.start(VIDEO)
        for index in range(FRAMES):
            if index == TRIGGER and not core.trigger_event_clip():
                raise AssertionError("Event request was not accepted")
            if core.step() != RT_RC_OK or core.poll_latest_view() is None or core.telemetry().frame_index != index:
                raise AssertionError(f"Missing stepped source frame {index}")
            core.poll_latest_packet()
        health = core.health()
        if health["schema_version"] != 20 or health["active_case_id"] != owner:
            raise AssertionError("P20 health does not identify the recording case")
        dicom = core.export_dicom_sc()
        core.stop()
    before = catalog(store, "select", other)
    if before["active_case_id"] != other or health["total_cases_count"] != len(before["cases"]):
        raise AssertionError("Case switch or native case count mismatch")
    return before, owner, health["eqi_score"], hashlib.sha256(dicom).hexdigest()


def recovered_cases(store):
    with get_context("spawn").Pool(1) as writer:
        before, owner, eqi, dicom_digest = writer.apply_async(record_cases, (store,)).get(timeout=240)
        writer.close()
        writer.join()
    after = catalog(store)
    if before != after:
        raise AssertionError("Case catalog differs after writer process exit")
    cases = {case["id"]: case for case in after["cases"]}
    case, other = cases[owner], cases[after["active_case_id"]]
    if (len(cases) != len(after["cases"]) or case["note"] != "AV13 media" or other["note"] != "AV13 profile"
            or other["clips"] or other["dicoms"] or other["keyframe_count"] or other["eqi_score"]):
        raise AssertionError("Case identity or media isolation failed")

    def asset(name, suffix):
        path = Path(name).resolve(strict=True)
        if not path.is_relative_to(store.parent) or path.suffix.lower() != suffix:
            raise AssertionError("Expected a temporary case asset of the requested type")
        return path

    dicom_path, = case["dicoms"]
    data = asset(dicom_path, ".dcm").read_bytes()
    if hashlib.sha256(data).hexdigest() != dicom_digest:
        raise AssertionError("Recovered DICOM differs from the binary export")
    dicom = inspect_dicom(data)
    details = json.loads(bytes(dicom_elements(data)[0x11, 0x1003][1]))
    if details["active_case_id"] != owner or details["latency_ms"]["encode"]["p50"] <= 0:
        raise AssertionError("Recovered DICOM does not carry the recording case and latency snapshot")
    clips = [measure_media(asset(name, ".mp4")) for name in case["clips"]]
    manual = next((clip for clip in clips if clip["sei_first_frame_index"] < TRIGGER <= clip["sei_last_frame_index"]), None)
    if manual is None:
        raise AssertionError("Recovered clips do not cover the manual event")
    return {"owner_case_id": owner, "active_case_id": other["id"], "total_cases_count": len(cases),
            "restored": True, "clips_saved_count": len(clips), "decoded_h264_frames": manual["decoded_h264_frames"],
            "decoded_audio_samples": manual["decoded_audio_samples"], "keyframe_count": case["keyframe_count"],
            "dicom_bytes": dicom["bytes"], "dicom_sha256": dicom_digest,
            "session_eqi_score": eqi, "eqi_score": case["eqi_score"]}


def fifo_pass(store):
    run = run_cpp_case("cpp_fifo", VIDEO, MODEL, store.parent, (
        "--ep", "cpu", "--threads", "2", "--demuxer", "ffmpeg", "--clock-domain", "file",
        "--gpu-preprocess", "d3d11", "--gpu-async", "on", "--phi-mask", "off", "--case-store", str(store),
        "--stream-codec", "h264", "--clip-dir", str(store.parent / "fifo"), "--audio-source", "synthetic",
        "--async-media", "off", "--burn-osd", "on", "--osd-simd", "on", "--no-governor", "--no-stage2"))
    if (any(run[key] for key in CPP_COUNTERS) or any(
            row["gpu_preprocess_active"] != "1" or row["osd_enabled"] != "1" or float(row["osd_compose_ms"]) <= 0
            or int(row["phi_masked_regions"]) or int(row["encode_dropped_frames"]) for row in run["frames"])):
        raise AssertionError("FIFO pass lost frames, GPU preprocessing or composited output")
    return {**run["av13"], **{key: run[key] for key in ("frames_captured", "frames_inferred", "effective_fps")}}


def main():
    if len(sys.argv) != 1:
        raise SystemExit("Usage: benchmark_av13.py")
    native = native_probe()
    with tempfile.TemporaryDirectory(prefix="endoscope_av13_") as temporary:
        store = Path(temporary).resolve() / "cases.jsonl"
        cases = recovered_cases(store)
        pipeline = fifo_pass(store)
    now = datetime.now(timezone.utc)
    result = {"schema_version": 1, "experiment": "av13", "source_clip": VIDEO.stem, "requested_frames": FRAMES,
              "measured_at_utc": now.isoformat(), "native": native, "cases": cases, "pipeline": pipeline,
              "boundaries": AV13_BOUNDARIES,
              "sha256": {path.relative_to(ROOT).as_posix(): digest_file(path) for path in
                         (VIDEO, MODEL, PROBE, CPP_CLI, DEFAULT_DLL_PATH)}}
    validate_av13(result)
    destination = ROOT / "experiments" / ("av13_" + now.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    with destination.open("x", encoding="utf-8") as handle:
        handle.write(payload + "\n")
    print(json.dumps({"archive": destination.relative_to(ROOT).as_posix(), "native": native,
                      "cases": cases, "pipeline": pipeline}, allow_nan=False))


if __name__ == "__main__":
    main()
