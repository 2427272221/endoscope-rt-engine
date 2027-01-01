"""AV-25. Paired stepped replay of lock episodes with and without ghost recall."""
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

from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av24 import DEFAULT, FPS, IOU, MODEL, TEST_FRAMES, VIDEO_DIR, profile, valid_box
from experiments.benchmark_av17 import LABEL_COUNTS
from experiments.tracking_metrics import iou
from experiments.validate_av23 import require

LOST = 8
MODES = ("off", "on")


def classify(frames, labels):
    """有标注帧按 IoU 一对一分配。整个事件没有标注交集时保留为未知。"""
    matched, evaluated, seen = set(), set(), set()
    for i, frame in enumerate(frames):
        tracks = frame["observations"]
        seen.update(uid for _, uid, _ in tracks)
        if i not in labels:
            continue
        evaluated.update(uid for _, uid, _ in tracks)
        if labels[i] is not None and tracks:
            overlap, uid = max((iou(box, labels[i]), -uid) for _, uid, box in tracks)
            if overlap >= IOU:
                matched.add(-uid)
    return dict(matched_events=len(matched), false_positive_events=len(evaluated - matched),
                unknown_events=len(seen - evaluated))


def replay(name, mode, directory):
    frames = []
    with CppCoreEngine.create(MODEL, 560, 480, ep="cpu", threads=2, detect_interval=1,
                              render_annotations=False, gpu_preprocess="cpu", async_media=False,
                              latency_target_ms=1000, stream_codec="mjpeg", audio_source="off",
                              case_store=directory / "cases.jsonl") as core:
        core.configure_polyp_memory(mode == "on", LOST)
        core.configure_watchdog(1000)
        core.update_runtime_config(conf_threshold=DEFAULT)
        core.start(VIDEO_DIR / name)
        for i in range(TEST_FRAMES[name]):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, f"gap {name}/{i}")
            t = core.telemetry()
            require(math.isclose(t.active_conf_threshold, DEFAULT, abs_tol=1e-6)
                    and not t.bypass_active and not t.frame_infer_skipped and not t.governor_level, f"invalid {name}/{i}")
            e = core.av25_telemetry()
            links = {a["track_id"]: a["unique_lesion_id"] for a in e["lesion_links"]}
            observed = [[a.id, links[a.id], [a.x1, a.y1, a.x2, a.y2]]
                        for a in core.tracks() if a.observed and a.state == 1]
            require(len(links) == len(observed), "unpaired lesion")
            frames.append(dict(frame=i, observations=observed, unique=e["unique_lesion_count"],
                               recalls=e["reid_recall_count"], bbps=e["bbps_score"],
                               ghosts=[a["unique_lesion_id"] for a in e["ghost_anchors"]]))
    return frames


def metrics(frames, counts):
    minutes = len(frames) / FPS / 60
    return dict(**counts, frames_captured=len(frames), bbps_score_mean=fmean(f["bbps"] for f in frames),
                low_cleanliness_frames=sum(f["bbps"] < 1.5 for f in frames),
                event_fp_per_min=counts["false_positive_events"] / minutes)


def summarize(data):
    require(data["experiment"] == "av25" and data["schema_version"] == 32 and data["fps"] == FPS
            and data["iou"] == IOU and data["threshold"] == DEFAULT and data["lost_frames"] == LOST
            and data["model"] == MODEL.name and set(data["clips"]) == set(TEST_FRAMES)
            and data["runtime"] == dict(ep="cpu", threads=2, detect_interval=1, watchdog_ms=1000, latency_target_ms=1000),
            "profile")
    runs = {(r["mode"], r["video"]): r["frames"] for r in data["runs"]}
    require(len(runs) == len(data["runs"]) and set(runs) == {(m, n) for m in MODES for n in TEST_FRAMES},
            "incomplete or duplicate paired run")
    results = []
    for mode in MODES:
        combined, totals = [], {}
        for name, count in TEST_FRAMES.items():
            frames = runs[mode, name]
            labels = {int(k): v for k, v in data["clips"][name]["labels"].items()}
            require(len(frames) == count and set(labels) == set(range(0, count, 8)) and
                    all(v is None or valid_box(v) for v in labels.values()), "truncated clip or invalid labels")
            pos = sum(v is not None for v in labels.values())
            require((pos, len(labels) - pos) == LABEL_COUNTS[name], "label coverage")
            seen, last, recalled = set(), {}, 0
            for i, f in enumerate(frames):
                ref = runs["off", name][i]
                obs = f["observations"]
                require(f["frame"] == i and 0 <= f["bbps"] <= 3 and f["bbps"] == ref["bbps"] and
                        [(a, b) for a, _, b in obs] == [(a, b) for a, _, b in ref["observations"]],
                        "unpaired or invalid frame")
                require(type(f["unique"]) is int and 0 <= f["unique"] <= len(seen) + len(obs)
                        and type(f["recalls"]) is int, "invalid counters")
                ids = {uid for _, uid, _ in obs}
                require(len(ids) == len(obs) == len({tid for tid, _, _ in obs}) and
                        all(type(uid) is int and uid > 0 and type(tid) is int and tid > 0 and valid_box(b)
                            for tid, uid, b in obs), "invalid lesion links")
                for tid, uid, _ in obs:
                    if uid not in seen:
                        require(uid <= len(seen) + len(ids), "invalid identity")
                    if uid in seen:
                        prev, old_tid = last[uid]
                        if prev + LOST < i:
                            require(mode == "on" and uid in frames[i - 1]["ghosts"], "recall without anchor")
                            recalled += 1
                        else:
                            require(old_tid == tid, "unexpected reassignment")
                    last[uid] = i, tid
                seen.update(ids)
                ghosts = set(f["ghosts"])
                require(len(ghosts) == len(f["ghosts"]) <= 16 and not ids & ghosts and ghosts <= seen and
                        all(LOST <= i - last[uid][0] <= 15 * FPS for uid in ghosts) and
                        (mode == "on" or not ghosts) and f["recalls"] == recalled and
                        seen == set(range(1, f["unique"] + 1)), "event history mismatch")
            counts = dict(unique_lesion_count=len(seen), reid_recall_count=recalled,
                          raw_track_ids=len({tid for f in frames for tid, _, _ in f["observations"]}),
                          **classify(frames, labels))
            require(len(seen) + recalled == runs["off", name][-1]["unique"], "different lock episodes")
            results.append(dict(video=name, variant=mode, **metrics(frames, counts)))
            combined.extend(frames)
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
        results.append(dict(video="all_4", variant=mode, **metrics(combined, totals)))
    return results


def validate(data):
    require(data["results"] == summarize(data), "AV-25 statistics mismatch")
    for digest in [data["model_sha256"], *(c["sha256"] for c in data["clips"].values())]:
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "invalid source digest")


def main():
    data = profile()
    del data["thresholds"], data["lock_frames"]
    data.update(experiment="av25", schema_version=32, lost_frames=LOST, threshold=DEFAULT)
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="av25-bench-") as temp:
        for index, name in enumerate(TEST_FRAMES):
            for mode in MODES[::1 if index % 2 == 0 else -1]:
                frames = replay(name, mode, Path(temp))
                data["runs"].append(dict(video=name, mode=mode, frames=frames))
            print("paired", name, flush=True)
    data["results"] = summarize(data)
    validate(data)
    dest = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av25_%Y%m%dT%H%M%S%fZ.json")
    with dest.open("x", encoding="utf-8") as out:
        json.dump(data, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    print(dest.relative_to(ROOT).as_posix())
    for r in data["results"]:
        print(r["video"], r["variant"], r["unique_lesion_count"], r["reid_recall_count"],
              r["bbps_score_mean"], r["false_positive_events"], r["unknown_events"], r["event_fp_per_min"])


if __name__ == "__main__":
    main()
