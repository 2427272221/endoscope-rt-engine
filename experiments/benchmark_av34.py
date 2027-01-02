"""AV-34. CPU 原片成对回放，另在 102 的检测框流上注入已知微小目标。"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av26 import DEFAULT, MODEL, VIDEO_DIR, RT_RC_OK, engine
from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import require

ARMS = ("off", "on")
INJECT = "102.mp4"
META = dict(experiment="av34", schema_version=41, model=MODEL.name, confidence_floor=DEFAULT,
            high=.45, low=.25, small_fraction=.04, ep="cpu", threads=2, detect_interval=1,
            size=[560, 480], fps=25, frame_columns=["index", "compute_ns", "rescued_total",
            "matches", "mean_iou", "fov_xyxy", "observations"],
            observation_columns=["id", "x1", "y1", "x2", "y2", "score", "primary", "rescued"],
            injection_columns=["index", "score", "target_id_or_zero", "rescued_total", "active_count"],
            injection="102 high-score boxes plus a moving 16x16 box, 5 high then 7 low per 12 frames")


def replay(directory, video, enabled):
    directory.mkdir()
    frames = []
    with engine(directory, 0) as core:
        core.configure_stage2(latency_target_ms=5000)
        core.configure_watchdog(5000)
        core.configure_safety_first(enabled)
        core.update_runtime_config(conf_threshold=DEFAULT)
        core.start(VIDEO_DIR / video)
        for i in range(TEST_FRAMES[video]):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, "frame gap")
            t, h = core.telemetry(), core.health()
            p = unpack_packet(core.poll_latest_packet())[0]
            require(h["schema_version"] == p["schema_version"] == 41 and t.pts_us == i * 40000, "clock/ABI")
            require(not (t.bypass_active or t.frame_infer_skipped or t.governor_level), "degraded replay")
            require(h["safety_first_active"] is enabled and not t.tracker_reserved, "mode")
            require(all(h[k] == p[k] == v for k, v in core.av34_telemetry().items()), "poll mismatch")
            require(all(h[k] == p[k] for k in ("multi_tracker_ns", "multi_tracker_mean_iou",
                                               "multi_tracker_matches", "active_lesions")), "packet mismatch")
            obs = [[a["id"], *a["box"], a["conf"], a["primary"], a["rescued"]] for a in p["active_lesions"]]
            require(t.active_lesion_count == len(obs), "active count")
            f = p["fov"]
            bounds = [f["x"], f["y"], f["x"] + f["width"], f["y"] + f["height"]]
            frames.append([i, h["multi_tracker_ns"], t.small_lesion_rescued_count,
                           h["multi_tracker_matches"], h["multi_tracker_mean_iou"], bounds, obs])
    return frames


def target(i):
    x, y = 100 + abs(i % 60 - 30), 120 + abs(i % 40 - 20)
    return [x, y, x + 16, y + 16, .83 if i % 12 < 5 else .32]


def overlap(a, b):
    common = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return common / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - common)


def small_rescues(data):
    small = 0
    for pair in data["frames"].values():
        for _, _, _, _, _, (left, top, right, bottom), obs in pair["on"]:
            for _, x, y, x2, y2, _, _, rescued in obs:
                if rescued:
                    area = max(0, min(right, x2) - max(left, x)) * max(0, min(bottom, y2) - max(top, y))
                    small += int(25 * area < (right - left) * (bottom - top))
    return small


def inject(frames):
    lines = []
    for i, _, _, _, _, fov, obs in frames:
        boxes = [a[1:6] for a in obs] + [target(i)]
        lines.append(" ".join(map(str, [len(boxes), *fov, *(v for box in boxes for v in box)])))
    exe = ROOT / "cpp_engine/build/av34_probe.exe"
    output = subprocess.run([exe], input="\n".join(lines) + "\n", capture_output=True,
                            text=True, check=True, timeout=30).stdout
    pair = {arm: [] for arm in ARMS}
    for line in output.splitlines():
        index, mode, n, total, _, _, *tracks = line.split()
        i, count = int(index), int(n)
        require(len(tracks) == count * 6, "probe record")
        hit = 0
        for k in range(0, len(tracks), 6):
            box = list(map(float, tracks[k+1:k+5]))
            if overlap(target(i), box) >= .5:
                require(not hit and int(tracks[k+5]) == (target(i)[4] < .45), "injection match")
                hit = int(tracks[k])
        pair[ARMS[int(mode)]].append([i, target(i)[4], hit, int(total), count])
    return pair


def summarize(data):
    rows = []
    for arm in ARMS:
        samples = data["injected"][arm]
        ids = [r[2] for r in samples if r[2]]
        switches = sum(a != b for a, b in zip(ids, ids[1:]))
        rows.append(dict(scope="injected", video=INJECT, variant=arm, frames_captured=len(samples),
                         tracked_frames=len(ids), track_coverage_pct=round(100 * len(ids) / len(samples), 4),
                         injected_id_switches=switches, small_lesion_rescued_count=samples[-1][3],
                         multi_lesion_frames=sum(r[4] >= 2 for r in samples)))
    for video in [*TEST_FRAMES, "all_4"]:
        for arm in ARMS:
            groups = [pair[arm] for name, pair in data["frames"].items() if name == video or video == "all_4"]
            samples = [r for group in groups for r in group]
            n = len(samples)
            valid = sum(bool(r[6]) for r in samples)
            matches = sum(r[3] for r in samples)
            rows.append(dict(scope="video" if video != "all_4" else "aggregate", video=video, variant=arm,
                             frames_captured=n, tracked_frames=valid, track_coverage_pct=round(100 * valid / n, 4),
                             multi_lesion_frames=sum(len(r[6]) >= 2 for r in samples),
                             observed_target_frames=sum(len(r[6]) for r in samples),
                             small_lesion_rescued_count=sum(group[-1][2] for group in groups),
                             multi_tracker_us=round(sum(r[1] for r in samples) / (1000 * n), 4),
                             multi_tracker_mean_iou=round(sum(r[3]*r[4] for r in samples) / matches, 6) if matches else ""))
    return rows


def validate(data):
    require(all(data[k] == v for k, v in META.items()), "protocol")
    require(set(data["frames"]) == set(TEST_FRAMES) and set(data["injected"]) == set(ARMS), "sources")
    require(set(data["digests"]) == {*TEST_FRAMES, MODEL.name} and
            all(len(bytes.fromhex(v)) == 32 for v in data["digests"].values()), "SHA-256")
    for video, count in TEST_FRAMES.items():
        pair = data["frames"][video]
        require(set(pair) == set(ARMS), "arms")
        for arm in ARMS:
            require(len(pair[arm]) == count, "sample count")
            cumulative = 0
            previous = {}
            for i, row in enumerate(pair[arm]):
                index, ns, total, matches, iou, fov, obs = row
                require(i == index and type(ns) is int and ns >= 0 and 0 <= matches <= len(obs) <= 8, "frame")
                require(0 <= iou <= 1 and bool(matches) == bool(iou), "association")
                require(len({a[0] for a in obs}) == len(obs) and sum(a[6] for a in obs) <= 1, "unique tracks")
                require(fov == pair["off"][i][5] and [a[1:6] for a in pair["off"][i][6]] ==
                        [a[1:6] for a in obs if not a[-1]], "unpaired detections")
                overlaps = []
                for ident, x, y, right, bottom, score, primary, weak in obs:
                    require(type(ident) is int and ident > 0 and type(primary) is type(weak) is bool and
                            all(map(math.isfinite, [x, y, right, bottom, score])) and x < right and y < bottom and
                            .25 <= score <= 1 and weak == (score < .45) and (not weak or arm == "on"), "box")
                    current = [x, y, right, bottom]
                    if ident in previous:
                        last, box = previous[ident]
                        similarity = overlap(box, current)
                        require(1 <= i - last <= 3 and similarity + 1e-5 >= (.30 if weak else .20), "match gate")
                        overlaps.append(similarity)
                    else:
                        require(not weak, "low-score birth")
                    previous[ident] = i, current
                    cumulative += weak
                require(matches == len(overlaps) and
                        math.isclose(iou, sum(overlaps) / max(1, matches), abs_tol=1e-5), "matched IoU")
                require(total == cumulative, "rescue count")
    for arm in ARMS:
        samples = data["injected"][arm]
        require(len(samples) == TEST_FRAMES[INJECT], "injection frames")
        cumulative = 0
        last_id, last_index = None, None
        for i, (index, score, ident, total, count) in enumerate(samples):
            fov, obs = data["frames"][INJECT]["off"][i][5:]
            box = target(i)
            require(fov[0] <= box[0] < box[2] <= fov[2] and fov[1] <= box[1] < box[3] <= fov[3] and
                    256 < .04 * (fov[2]-fov[0]) * (fov[3]-fov[1]) and
                    all(overlap(box, a[1:5]) < .2 for a in obs), "injection geometry")
            require(i == index and score == box[4] and type(ident) is int and ident >= 0 and
                    bool(ident) == (score >= .45 or arm == "on") and count == len(obs) + bool(ident), "injection")
            if ident:
                if last_id is not None:
                    require((last_id == ident) == (i - last_index <= 3), "injected identity")
                last_id, last_index = ident, i
            cumulative += int(score < .45 and ident > 0)
            require(total == cumulative, "injection rescue")
    require(data["results"] == summarize(data), "summary")


def main():
    cv2.setNumThreads(1)
    paths = [MODEL, *(VIDEO_DIR / name for name in TEST_FRAMES)]
    data = dict(META, frames={}, digests={p.name: sha256(p.read_bytes()).hexdigest() for p in paths})
    with tempfile.TemporaryDirectory() as tmp:
        for j, video in enumerate(TEST_FRAMES):
            pair = data["frames"][video] = {}
            for arm in (ARMS if j % 2 == 0 else reversed(ARMS)):
                pair[arm] = replay(Path(tmp) / (video + arm), video, arm == "on")
                print(video, arm, len(pair[arm]), pair[arm][-1][2], flush=True)
    data["injected"] = inject(data["frames"][INJECT]["off"])
    data["results"] = summarize(data)
    validate(data)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av34_%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(path.name)
    for row in data["results"]:
        print(*row.values())


if __name__ == "__main__":
    main()
