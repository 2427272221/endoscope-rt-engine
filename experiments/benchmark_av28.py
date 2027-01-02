"""AV-28. Validate native phase timing, per-key winners and masked PNGs on four complete videos."""
import base64
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import RT_RC_ENDED
from experiments.benchmark_av26 import DEFAULT, MODEL, RT_RC_OK, engine, start
from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import PHASES, compare_exports, require, validate_sr

COLUMNS = ["phase", "net_sec", "phase_ns", "quality", "lesion_scores"]
META = dict(experiment="av28", schema_version=35, phases=list(PHASES), columns=COLUMNS,
            model=MODEL.name, ep="cpu", threads=2, detect_interval=1, threshold=DEFAULT, fps=25)


def scores(core):
    # 独立使用轮询值重算所有源帧和病灶分数，允许 float 坐标与原生 double 的舍入误差。
    t = core.telemetry()
    base = .45 * t.blur_score / (t.blur_score + 100) + .25 * (1 - t.glare_ratio)
    links = {x["track_id"]: x["unique_lesion_id"] for x in core.av25_telemetry()["lesion_links"]}
    lesions = []
    for track in core.tracks():
        if track.id not in links or not track.observed:
            continue
        radius = math.hypot((track.x1 + track.x2) / 560 - 1, (track.y1 + track.y2) / 480 - 1)
        value = base + .15 * (max(0, 1 - radius) + track.confidence)
        lesions.append([links[track.id], round(value, 8)])
    return max((value for _, value in lesions), default=round(base, 8)), lesions


def replay(video, count):
    with tempfile.TemporaryDirectory(dir=ROOT) as temp, engine(Path(temp), 0) as core:
        start(core, video)
        samples = []
        for i in range(count):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, "missing frame")
            t, h = core.telemetry(), core.health()
            require(h["schema_version"] == 37 and h["workflow_phase"] == t.workflow_phase and
                    h["effective_withdrawal_sec"] == t.effective_withdrawal_sec, "P35 mismatch")
            require(not (t.bypass_active or t.frame_infer_skipped or t.governor_level), "degraded inference")
            require(t.pts_us == i * 40000, "unexpected source clock")
            samples.append([t.workflow_phase, round(t.effective_withdrawal_sec, 6), h["workflow_phase_ns"],
                            *scores(core)])
        require(core.step() == RT_RC_ENDED and core.poll_latest_view() is None, "expected EOF")
        doc = core.photodoc()
        require(doc["dropped_frames"] == 0 and doc["evaluated_frames"] == count, "async queue loss")
        require(doc["autodoc_captured_count"] == core.telemetry().autodoc_captured_count == len(doc["photos"]),
                "EOF count")
        sr, fhir = core.export_dicom_sr(), core.export_fhir()
        compare_exports(sr, fhir, core.av23_telemetry() | core.av24_telemetry() |
                        core.av25_telemetry() | core.av28_telemetry())
        timeline = [(e["phase_name"], e["frame_index"], e["pts_us"]) for e in doc["timeline"]]
        starts = []
        validate_sr(sr, starts)
        require(timeline == starts, "SR timeline differs from gallery")
        photos = []
        for p in doc["photos"]:
            raw = base64.b64decode(p["thumbnail_png_base64"], validate=True)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            require(raw.startswith(b"\x89PNG\r\n\x1a\n") and image.shape == (192, 224, 3), "invalid PNG")
            require(p["pts_us"] == p["frame_index"] * 40000, "photo PTS")
            photos.append(dict(frame=p["frame_index"], phase=p["workflow_phase"], phase_best=p["phase_best"],
                               quality=p["quality_score"], lesions=p["lesions"]))
        return dict(video=video, samples=samples, photos=photos, timeline=doc["timeline"],
                    mean_quality=doc["mean_quality"], dropped=doc["dropped_frames"])


def verify_run(run):
    frames, photos = run["samples"], run["photos"]
    require(len(frames) == TEST_FRAMES[run["video"]] and run["dropped"] == 0, "frame count")
    require(len({p["frame"] for p in photos}) == len(photos) <= 24, "capacity or duplicate photo")
    previous, elapsed = None, 0.0
    phases, lesions, starts = {}, {}, []
    for i, (phase, net, ns, q, targets) in enumerate(frames):
        require(type(phase) is int and 0 <= phase < 5 and type(ns) is int and ns >= 0 and 0 <= q <= 1,
                "frame values")
        require(0 <= net - elapsed <= .040001 and (phase == 1 or net == elapsed), "net time")
        elapsed = net
        if previous != phase:
            starts.append(dict(frame_index=i, pts_us=i * 40000, workflow_phase=phase, phase_name=PHASES[phase]))
        previous = phase
        phases[phase] = max(phases.get(phase, 0), q)
        for uid, value in targets:
            require(type(uid) is int and uid > 0 and 0 <= value <= q, "target")
            lesions[uid] = max(lesions.get(uid, 0), value)
    require(run["timeline"] == starts and math.isclose(run["mean_quality"], fmean(s[3] for s in frames),
                                                       abs_tol=1e-6), "timeline or mean")
    for p in photos:
        require(0 <= p["frame"] < len(frames) and (p["phase_best"] or p["lesions"]), "unassigned frame")
        phase, _, _, score, targets = frames[p["frame"]]
        require(p["phase"] == phase and abs(score - p["quality"]) < 1e-6, "frame score")
        if p["phase_best"]:
            require(abs(phases.pop(phase, -1) - score) < 1e-6, "phase winner")
        for target in p["lesions"]:
            uid, value = target["unique_lesion_id"], target["quality_score"]
            require(abs(lesions.pop(uid, -1) - value) < 1e-6 and
                    abs(dict(targets).get(uid, -1) - value) < 1e-6, "lesion winner")
    require(not phases and not lesions, "missing winners")


def summarize(runs):
    rows = []
    for group in [[run] for run in runs] + [runs]:
        samples = [s for run in group for s in run["samples"]]
        photos = [p for run in group for p in run["photos"]]
        avg = sum(r["mean_quality"] * len(r["samples"]) for r in group) / len(samples)
        best = fmean(p["quality"] for p in photos)
        rows.append(dict(variant="causal", video=group[0]["video"] if len(group) == 1 else "all_4",
                         frames_captured=len(samples), phase_transitions=sum(len(r["timeline"]) - 1 for r in group),
                         **{name.lower() + "_pct": round(100 * sum(s[0] == i for s in samples) / len(samples), 4)
                            for i, name in enumerate(PHASES)},
                         effective_withdrawal_sec=round(sum(r["samples"][-1][1] for r in group), 6),
                         autodoc_captured_count=len(photos), autodoc_dropped_frames=sum(r["dropped"] for r in group),
                         frame_quality_mean=round(avg, 6), autodoc_quality_mean=round(best, 6),
                         autodoc_gain_pct=round((best / avg - 1) * 100, 4),
                         workflow_phase_us=round(fmean(s[2] for s in samples) / 1000, 5)))
    return rows


def validate(data):
    require(all(data[k] == v for k, v in META.items()), "AV-28 metadata")
    require([r["video"] for r in data["runs"]] == list(TEST_FRAMES), "sequence set")
    for run in data["runs"]:
        verify_run(run)
    require(data["results"] == summarize(data["runs"]), "derived metrics")


if __name__ == "__main__":
    runs = [replay(video, count) for video, count in TEST_FRAMES.items()]
    archive = dict(META, runs=runs, results=summarize(runs))
    validate(archive)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av28_%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps(archive, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")
    print(path.name)
    for row in archive["results"]:
        print(row)
