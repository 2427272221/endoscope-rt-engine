"""AV-24. Stepped native CADe replay with sparse, single-lesion reference boxes."""
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av17 import LABEL_COUNTS, MODEL
from experiments.run_ablation import TEST_FRAMES, VIDEO_DIR
from experiments.tracking_metrics import iou, read_labels
from experiments.validate_av23 import require

THRESHOLDS = (.05, .15, .30, .45, .60, .75, .90)
DEFAULT = .15
FPS = 25
LOCK = 3
IOU = .5


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def score(frames, labels, fps=FPS):
    """每个阳性帧至多一个 TP。未知帧只为同一 ID 的连续性提供证据。"""
    positives = [i for i, box in labels.items() if box is not None]
    first = min(positives, default=None)
    runs = {}
    hits = false_positives = 0
    locked = None
    for i, frame in enumerate(frames):
        # 这里仅接收真实观测。轨迹外推和历史框不得算作新检出。
        tracks = frame["tracks"]
        eligible = {tid for tid, confirmed, _ in tracks if confirmed}
        if i in labels:
            gt = labels[i]
            matched = {tid for tid, _, box in tracks if gt is not None and iou(box, gt) >= IOU}
            hits += bool(matched)
            false_positives += len(tracks) - bool(matched)
            eligible &= matched
        if first is None or i < first:
            continue
        runs = {tid: runs.get(tid, 0) + 1 for tid in eligible}
        # 锁定终点必须有阳性标注，且最后一帧实测框的 IoU 达标。
        if locked is None and i in labels and max(runs.values(), default=0) >= LOCK:
            locked = i
    return dict(labeled_frames=len(labels), positive_frames=len(positives),
                negative_frames=len(labels) - len(positives), matched_frames=hits,
                false_positives=false_positives, sensitivity=hits / len(positives) if positives else None,
                fp_per_frame=false_positives / len(labels) if labels else None,
                onset_frame=first, lock_frame=locked, ttfd_videos=int(locked is not None),
                ttfd_ms=None if locked is None else 1000 * (locked - first) / fps)


def vessel_stats(frames):
    measured = [f for f in frames if f["vdi"] is not None]
    ms = sorted(f["ms"] for f in measured)
    return dict(frames_captured=len(frames), valid_vdi_frames=len(ms), missing_vdi_frames=len(frames) - len(ms),
                vascular_density_index_mean=fmean(f["vdi"] for f in measured) if ms else None,
                frangi_roi_ms_mean=fmean(ms) if ms else None,
                frangi_roi_ms_p95=ms[math.ceil(.95 * len(ms)) - 1] if ms else None)


def pooled(rows, frames):
    totals = {k: sum(r[k] for r in rows) for k in
              ("labeled_frames", "positive_frames", "negative_frames", "matched_frames",
               "false_positives", "ttfd_videos")}
    times = [r["ttfd_ms"] for r in rows if r["ttfd_ms"] is not None]
    return dict(**totals, **vessel_stats(frames),
                sensitivity=totals["matched_frames"] / totals["positive_frames"],
                fp_per_frame=totals["false_positives"] / totals["labeled_frames"],
                ttfd_ms=fmean(times) if times else None)


def replay(video, count, threshold, directory):
    frames = []
    with CppCoreEngine.create(MODEL, 560, 480, ep="cpu", threads=2, detect_interval=1,
                              render_annotations=False, gpu_preprocess="cpu", async_media=False, latency_target_ms=1000,
                              stream_codec="mjpeg", audio_source="off", case_store=directory / "cases.jsonl") as core:
        core.configure_watchdog(1000)
        core.update_runtime_config(conf_threshold=threshold)
        core.start(video)
        for i in range(count):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, f"gap {video.name}/{i}")
            sample = core.telemetry()
            require(math.isclose(sample.active_conf_threshold, threshold, abs_tol=1e-6)
                    and not sample.bypass_active and not sample.frame_infer_skipped and sample.governor_level == 0, f"invalid replay {i}")
            v = core.av24_telemetry()
            tracks = [[t.id, t.state == 1, [t.x1, t.y1, t.x2, t.y2]] for t in core.tracks() if t.observed]
            frames.append(dict(frame=i, tracks=tracks, vdi=v["vascular_density_index"], ms=v["frangi_roi_ms"]))
    return frames


def profile():
    clips = {}
    for name, count in TEST_FRAMES.items():
        video = VIDEO_DIR / name
        cap = cv2.VideoCapture(str(video))
        try:
            require(cap.isOpened() and all(cap.get(k) == v for k, v in (
                (cv2.CAP_PROP_FRAME_WIDTH, 560), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                (cv2.CAP_PROP_FPS, FPS), (cv2.CAP_PROP_FRAME_COUNT, count))), f"unexpected video {name}")
        finally:
            cap.release()
        labels = read_labels(video, 560, 480, count)
        clips[name] = dict(sha256=sha256(video), labels={str(i): box for i, box in labels.items()})
    return dict(experiment="av24", schema_version=31, model=MODEL.name, model_sha256=sha256(MODEL),
                clips=clips, fps=FPS, iou=IOU, lock_frames=LOCK, thresholds=list(THRESHOLDS),
                runtime=dict(ep="cpu", threads=2, detect_interval=1, watchdog_ms=1000, latency_target_ms=1000), runs=[])


def valid_box(box):
    return len(box) == 4 and all(math.isfinite(x) for x in box) and box[0] < box[2] and box[1] < box[3]


def summarize(data):
    """从存档逐帧重算统计，拒绝重复或缺少任一工作点。"""
    require(data["experiment"] == "av24" and data["model"] == MODEL.name and data["schema_version"] == 31
            and data["fps"] == FPS and data["iou"] == IOU and data["lock_frames"] == LOCK
            and data["thresholds"] == list(THRESHOLDS) and set(data["clips"]) == set(TEST_FRAMES)
            and data["runtime"] == dict(ep="cpu", threads=2, detect_interval=1, watchdog_ms=1000, latency_target_ms=1000), "profile")
    labels = {}
    for name, clip in data["clips"].items():
        gt = {int(i): box for i, box in clip["labels"].items()}
        require(set(gt) == set(range(0, TEST_FRAMES[name], 8)) and
                all(b is None or valid_box(b) for b in gt.values()), "invalid validation labels")
        pos = sum(b is not None for b in gt.values())
        require((pos, len(gt) - pos) == LABEL_COUNTS[name], "label coverage")
        labels[name] = gt
    runs = {(r["threshold"], r["video"]): r["frames"] for r in data["runs"]}
    require(len(runs) == len(data["runs"]) and set(runs) ==
            {(t, n) for t in THRESHOLDS for n in TEST_FRAMES}, "missing or duplicate run")
    results = []
    for threshold in THRESHOLDS:
        rows, all_frames = [], []
        for name, count in TEST_FRAMES.items():
            frames = runs[threshold, name]
            require(len(frames) == count, "truncated clip")
            for i, frame in enumerate(frames):
                vdi, ms = frame["vdi"], frame["ms"]
                require(frame["frame"] == i and ((vdi is None and ms is None) or
                        (vdi is not None and ms is not None and 0 <= vdi <= 1 and 0 < ms < math.inf)), "ROI")
                tracks = frame["tracks"]
                require(len({t[0] for t in tracks}) == len(tracks) and
                        all(type(tid) is int and type(c) is bool and valid_box(b) for tid, c, b in tracks),
                        "invalid observation")
            rows.append(dict(video=name, threshold=threshold, **score(frames, labels[name]), **vessel_stats(frames)))
            all_frames.extend(frames)
        results.extend(rows)
        results.append(dict(video="all_4", threshold=threshold, **pooled(rows, all_frames)))
    return results


def validate(data):
    require(data["results"] == summarize(data), "statistics mismatch")
    for digest in [data["model_sha256"], *(c["sha256"] for c in data["clips"].values())]:
        require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "invalid source digest")


def main():
    data = profile()
    with tempfile.TemporaryDirectory(dir=ROOT, prefix="av24-bench-") as temp:
        for threshold in THRESHOLDS:
            for name, count in TEST_FRAMES.items():
                frames = replay(VIDEO_DIR / name, count, threshold, Path(temp))
                data["runs"].append(dict(video=name, threshold=threshold, frames=frames))
            print(f"completed {threshold:.2f}", flush=True)
    data["results"] = summarize(data)
    validate(data)
    dest = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av24_%Y%m%dT%H%M%S%fZ.json")
    with dest.open("x", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    print(dest.relative_to(ROOT).as_posix())
    for row in data["results"]:
        if row["video"] == "all_4" or row["threshold"] == DEFAULT:
            print(row["video"], row["threshold"], row["matched_frames"], row["false_positives"],
                  row["ttfd_ms"], row["valid_vdi_frames"], row["vascular_density_index_mean"],
                  row["frangi_roi_ms_mean"], row["frangi_roi_ms_p95"])


if __name__ == "__main__":
    main()
