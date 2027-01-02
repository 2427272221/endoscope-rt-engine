"""Paired AV-29 measurement replay and four unmodified LDPolypVideo controls."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import tempfile
from time import perf_counter_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import RT_RC_ENDED, RT_RC_OK
from experiments.benchmark_av26 import DEFAULT, MODEL, VIDEO, VIDEO_DIR, engine, start
from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import require

W, H = 560, 480
CAMERA = (500, 500, 280, 240, 0, 0, 30)
FIRST, STOP, LENGTH = 37, 60, 68
META = dict(experiment="av29", schema_version=36, model=MODEL.name, threshold=DEFAULT, ep="cpu",
            threads=2, fps=25, detect_interval=1, intrinsics=list(CAMERA), video=VIDEO, frames=LENGTH,
            injection=[FIRST, STOP], codec="FFV1", size=[W, H])


def injected_tip(i):
    if FIRST <= i < STOP:
        return min(382, 105 + 17 * (i - FIRST)), 240


def synthetic(path):
    capture = cv2.VideoCapture(str(VIDEO_DIR / VIDEO))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (W, H))
    try:
        require(capture.isOpened() and writer.isOpened(), "FFV1 writer or source unavailable")
        for i in range(LENGTH):
            ok, bgr = capture.read()
            require(ok and bgr.shape == (H, W, 3), "unexpected source")
            if tip := injected_tip(i):
                x, y = tip
                cv2.line(bgr, (0, y), (x - 8, y), (82, 85, 89), 16)
                cv2.line(bgr, (0, y), (x - 6, y), (154, 161, 168), 11)
                cv2.line(bgr, (0, y), (x - 4, y), (236, 240, 244), 4)
                # Darker jaws end at x. The highlight stops two pixels short of the tip.
                cv2.line(bgr, (x - 7, y - 4), (x - 1, y - 1), (160, 164, 166), 2)
                cv2.line(bgr, (x - 7, y + 4), (x - 1, y + 1), (160, 164, 166), 2)
            writer.write(bgr)
    finally:
        writer.release()
        capture.release()


def replay(directory, path, count, enabled, injected):
    samples = []
    with engine(directory, 0) as core:
        core.configure_camera_intrinsics(*CAMERA)
        core.configure_instrument_guard(enabled)
        start(core, path)
        begin = perf_counter_ns()
        for i in range(count):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, "frame gap")
            t, h = core.telemetry(), core.health()
            require(h["schema_version"] == 38 and t.pts_us == i * 40000, "schema or clock")
            require(not (t.bypass_active or t.frame_infer_skipped or t.governor_level), "degraded replay")
            obs = core.av29_telemetry()
            for k, v in obs.items():
                require(h[k] == v or (v is not None and math.isclose(h[k], v, abs_tol=1e-7)), k)
            sample = dict(present=t.tool_present, frozen=t.tool_interaction_active,
                          ns=h["instrument_guard_ns"], phase=t.workflow_phase)
            if injected:
                sample.update(track=t.primary_track_id, measured=t.primary_track_measured,
                              low=t.primary_low_conf, area=t.lesion_area_mm2 or None,
                              irregularity=t.lesion_irregularity_index if t.lesion_area_mm2 else None,
                              vdi=core.av24_telemetry()["vascular_density_index"],
                              tip=[t.tool_tip_x * W, t.tool_tip_y * H] if t.tool_present else None,
                              distance=obs["tool_lesion_distance_mm"])
                if t.contour_count and t.mask_track_id == t.primary_track_id:
                    sample["contour"] = [[t.contour_x[j] * W, t.contour_y[j] * H] for j in range(t.contour_count)]
            samples.append(sample)
        require(core.step() == RT_RC_ENDED and core.poll_latest_view() is None, "bad EOF")
        elapsed_ns = perf_counter_ns() - begin
    return dict(video=VIDEO if injected else path, enabled=enabled, elapsed_ns=elapsed_ns, samples=samples)


def summary(runs, variant):
    frames = [s for run in runs for s in run["samples"]]
    for s in frames:
        require(s["present"] in (0, 1) and s["frozen"] in (0, 1) and s["frozen"] <= s["present"], "flags")
        require(type(s["ns"]) is int and s["ns"] >= 0 and s["phase"] in range(5), "time or phase")
    n = len(frames)
    return dict(variant=variant, video=runs[0]["video"] if len(runs) == 1 else "all_4",
                frames_captured=n, tool_frames=sum(s["present"] for s in frames),
                frozen_frames=sum(s["frozen"] for s in frames),
                intervention_frames=sum(s["phase"] == 4 for s in frames),
                guard_us=round(fmean(s["ns"] for s in frames) / 1000, 4),
                elapsed_s=round(sum(r["elapsed_ns"] for r in runs) / 1e9, 6))


def summarize(pair, controls):
    off, on = (run["samples"] for run in pair)
    require(len(off) == len(on) == LENGTH and not any(s["present"] or s["ns"] for s in off), "off replay")
    contact = [i for i, s in enumerate(on) if s["frozen"]]
    require(contact and all(injected_tip(i) for i in contact), "no contact or stale freeze")
    ref = next(i for i in reversed(range(contact[0])) if on[i]["measured"] and not on[i]["low"]
               and on[i]["area"] and on[i]["vdi"] is not None and on[i]["track"] == on[contact[0]]["track"])
    metrics = ("area", "irregularity", "vdi")
    for i in contact:
        require(on[i]["track"] == off[i]["track"] == on[ref]["track"], "lock changed")
        require(all(on[i][k] == on[ref][k] for k in metrics), "frozen baseline drift")
    require(any(s["phase"] == 4 for s in on) and not on[-1]["frozen"], "intervention or release")
    rows = []
    for run in pair:
        frames = run["samples"]
        row = summary([run], "guard_on" if run["enabled"] else "guard_off")
        row.update(reference_frame=ref, contact_frames=len(contact))
        for k in metrics:
            usable = [frames[i][k] for i in contact if frames[i][k] is not None]
            require(usable, "no " + k + " during contact")
            row[k + "_valid"] = len(usable)
            row[k + "_max_shift"] = round(max(abs(v - on[ref][k]) for v in usable), 8)
            if rows:
                original = rows[0][k + "_max_shift"]
                require(original > 0, "undefined suppression")
                row[k + "_suppression_pct"] = round(100 * (1 - row[k + "_max_shift"] / original), 5)
        rows.append(row)
    tip_error, mm_error = [], []
    for i, s in enumerate(on):
        expected = injected_tip(i)
        require(bool(s["tip"]) == bool(s["present"]), "tip availability")
        if not expected or not s["tip"]:
            require(s["distance"] is None, "distance without injected tool")
            continue
        tip_error.append(math.dist(s["tip"], expected))
        if "contour" in s:
            # Independent point-to-polygon oracle, same observed contour, known injected tip.
            polygon = np.asarray(s["contour"], np.float32)
            factor = CAMERA[-1] / CAMERA[0]
            computed = abs(cv2.pointPolygonTest(polygon, tuple(s["tip"]), True)) * factor
            target = abs(cv2.pointPolygonTest(polygon, expected, True)) * factor
            require(s["distance"] is not None and abs(computed - s["distance"]) < 1e-5, "distance projection")
            mm_error.append(abs(s["distance"] - target))
        else:
            require(s["distance"] is None, "distance without contour")
    require(tip_error and mm_error, "no measurements")
    rows[1].update(injected_frames=STOP-FIRST, detected_frames=len(tip_error), distance_frames=len(mm_error),
                   tip_mae_px=round(fmean(tip_error), 6), tip_max_px=round(max(tip_error), 6),
                   distance_mae_mm=round(fmean(mm_error), 7), distance_max_mm=round(max(mm_error), 7))
    for runs in [[r] for r in controls] + [controls]:
        row = summary(runs, "original")
        row["tool_fpr_pct"] = round(100 * row["tool_frames"] / row["frames_captured"], 5)
        rows.append(row)
    return rows


def validate(data):
    require(all(data[k] == v for k, v in META.items()), "AV-29 metadata")
    controls, pair = data["controls"], data["pair"]
    require([(r["video"], r["enabled"]) for r in pair] == [(VIDEO, False), (VIDEO, True)], "paired replay")
    require([(r["video"], len(r["samples"])) for r in controls] == list(TEST_FRAMES.items()), "controls")
    require(all(r["enabled"] for r in controls) and all(r["elapsed_ns"] > 0 for r in controls + pair), "timing")
    require(data["results"] == summarize(pair, controls), "AV-29 derived metrics")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        directory = Path(tmp)
        source = directory / "av29.avi"
        synthetic(source)
        pair = [replay(directory, source, LENGTH, enabled, True) for enabled in (False, True)]
        controls = [replay(directory, video, n, True, False) for video, n in TEST_FRAMES.items()]
    archive = dict(META, pair=pair, controls=controls, results=summarize(pair, controls))
    validate(archive)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av29_%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps(archive, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(path.name)
    for row in archive["results"]:
        print(row)
