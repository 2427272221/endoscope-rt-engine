"""AV-30 paired replay. Only the native mosaic exposure gate changes."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import RT_RC_ENDED, RT_RC_OK
from experiments.benchmark_av26 import DEFAULT, MODEL, engine, start
from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import require

COLUMNS = ["frame", "pts_us", "lumen_keyframes_count", "lumen_coverage_pct",
           "paris_class_code", "nice_class_code", "lumen_mosaic_ns"]
META = dict(experiment="av30", schema_version=37, model=MODEL.name, threshold=DEFAULT,
            ep="cpu", threads=2, fps=25, detect_interval=1, sectors=36, layers=24,
            depth_step_mm=3, flow_step_fraction=.05, columns=COLUMNS)


def replay(directory, video, count, enabled):
    samples, grids = [], []
    with engine(directory, 0) as core:
        core.configure_lumen_mt(enabled)
        start(core, video)
        for i in range(count):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, "frame gap")
            t, h = core.telemetry(), core.health()
            require(h["schema_version"] == 37 and h["lumen_mt_enabled"] is enabled, "wrong engine or Mt")
            require(not (t.bypass_active or t.frame_infer_skipped or t.governor_level), "degraded replay")
            a = core.av30_telemetry()
            require(math.isclose(a["lumen_coverage_pct"], h["lumen_coverage_pct"], abs_tol=.00001), "coverage")
            require(all(a[k] == h[k] for k in ("paris_class_code", "nice_class_code",
                                               "lumen_keyframes_count")), "health mismatch")
            if t.lumen_keyframes_count != len(grids):
                grids.append(h["lumen_grid"])
            require(h["lumen_grid"] == (grids[-1] if grids else [0] * 24), "non-keyframe grid change")
            samples.append([i, t.pts_us, t.lumen_keyframes_count, t.lumen_coverage_pct,
                            a["paris_class_code"], a["nice_class_code"], h["lumen_mosaic_ns"]])
        require(core.step() == RT_RC_ENDED and core.poll_latest_view() is None, "EOF")
    return dict(video=video, mt=enabled, samples=samples, grids=grids)


def check_run(run):
    grid = [0] * 24
    count = 0
    require(len(run["samples"]) == TEST_FRAMES[run["video"]], "frame count")
    for i, (frame, pts, k, pct, paris, nice, ns) in enumerate(run["samples"]):
        require(frame == i and pts == i * 40000, "source clock")
        require(type(k) is int and k in (count, count + 1) and k <= len(run["grids"]), "keyframe count")
        if count < k:
            updated = run["grids"][count]
            require(len(updated) == 24 and all(type(x) is int and 0 <= x < 2**36 and x | old == x
                    for x, old in zip(updated, grid)), "grid regression")
            require(sum(x != old for x, old in zip(updated, grid)) <= 1, "multiple layers per keyframe")
            require(run["mt"] or all(x in (0, 2**36-1) for x in updated), "Mt off partial ring")
            grid, count = updated, k
        expected = 100 * sum(x.bit_count() for x in grid) / (24 * 36)
        require(0 <= pct <= 100 and abs(expected - pct) < .00001, "coverage vs grid")
        require((paris is None and nice is None) or
                (type(paris) is int and paris in (1, 2) and type(nice) is int and nice in (1, 2, 3)),
                "phenotype or missingness")
        require(type(ns) is int and ns >= 0, "mosaic timing")
    require(count == len(run["grids"]) and sum(row[-1] for row in run["samples"]) > 0, "grid count or clock")


def summary(runs):
    frames = [s for r in runs for s in r["samples"]]
    paris = [s[4] for s in frames]
    nice = [s[5] for s in frames]
    return dict(variant="mt_on" if runs[0]["mt"] else "mt_off",
                video="all_4" if len(runs) > 1 else runs[0]["video"], frames_captured=len(frames),
                lumen_keyframes_count=sum(r["samples"][-1][2] for r in runs),
                lumen_coverage_pct=round(fmean(r["samples"][-1][3] for r in runs), 5),
                paris_1_frames=paris.count(1), paris_2_frames=paris.count(2),
                nice_1_frames=nice.count(1), nice_2_frames=nice.count(2), nice_3_frames=nice.count(3),
                phenotype_missing_frames=paris.count(None),
                lumen_mosaic_us=round(fmean(s[6] for s in frames) / 1000, 4))


def summarize(runs):
    return [summary([r]) for r in runs] + [summary([r for r in runs if r["mt"] is flag]) for flag in (False, True)]


def validate(data):
    require(all(data[k] == v for k, v in META.items()), "AV-30 metadata")
    runs = data["runs"]
    require([(r["video"], r["mt"]) for r in runs] ==
            [(video, flag) for video in TEST_FRAMES for flag in (False, True)], "paired sources")
    for r in runs:
        require(type(r["mt"]) is bool, "Mt flag")
        check_run(r)
    require(data["results"] == summarize(runs), "AV-30 derived metrics")


if __name__ == "__main__":
    runs = []
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for video, count in TEST_FRAMES.items():
            for enabled in (False, True):
                run = replay(Path(tmp), video, count, enabled)
                check_run(run)
                print(summary([run]), flush=True)
                runs.append(run)
    archive = dict(META, runs=runs, results=summarize(runs))
    validate(archive)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av30_%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps(archive, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    for row in archive["results"][-2:]:
        print(row)
    print(path.name)
