"""Sequential native tracker replay and single-lesion video metrics."""

import json
import subprocess
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
REPLAY = ROOT / "cpp_engine/build/tracker_replay.exe"
LABELS = ROOT / "data/ldpolyp_yolo/labels/val"
MODES = {"raw": "Detection only", "2d": "C++ translation", "p1": "C++ 4-DoF + Re-ID"}


def read_labels(video, width, height, count, directory=LABELS):
    """Missing files are unknown; only an explicitly empty file is negative."""
    labels = {}
    for path in sorted(directory.glob(f"val_seq_{video.stem}_*.txt")):
        index = int(path.stem.rsplit("_", 1)[1]) - 1
        if index in labels or not 0 <= index < count:
            raise ValueError(f"Invalid frame number: {path}")
        values = path.read_text(encoding="utf-8").split()
        if not values:
            labels[index] = None
            continue
        if len(values) != 5 or values[0] != "0":
            raise ValueError(f"Expected a single polyp label: {path}")
        x, y, w, h = map(float, values[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"Invalid normalized box: {path}")
        labels[index] = ((x - w / 2) * width, (y - h / 2) * height,
                         (x + w / 2) * width, (y + h / 2) * height)
    if not labels:
        raise FileNotFoundError(f"No validation labels for {video.name} in {directory}")
    return labels


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return overlap / (area - overlap) if area > overlap else 0.0


def measure_video(rows, labels, fps, mode):
    """Use source time, not inference time. Never credit a prediction as a detection."""
    first_positive = first_hit = last_match = None
    fragments = matched_switches = hits = negatives = false_events = 0
    previous_false = None
    hit_in_segment = interrupted = False
    for i, box in sorted(labels.items()):
        observed = [t for t in rows[i]["tracks"] if t["observed"]]
        if box is None:
            negatives += 1
            if observed:
                false_events += previous_false != i - 1
                previous_false = i
            hit_in_segment = interrupted = False
            continue
        if first_positive is None:
            first_positive = i
        match = max(observed, key=lambda t: iou(t["box"], box), default=None)
        if not match or iou(match["box"], box) < 0.5:
            interrupted = hit_in_segment
            continue
        hit_in_segment = True
        if first_hit is None:
            first_hit = i
        hits += 1
        fragments += interrupted
        interrupted = False
        matched_switches += last_match is not None and match["id"] != last_match
        last_match = match["id"]
    last = rows[-1]
    result = {
        "frames_captured": len(rows), "frames_inferred": len(rows),
        "id_switches": last["switches"], "reid_recoveries": last["recoveries"],
        "gallery_recoveries": last.get("gallery", 0),
        "track_fragmentation": fragments, "matched_id_switches": matched_switches,
        "primary_frames": sum(bool(r["primary"]) for r in rows) if mode != "raw" else 0,
        "positive_frames": len(labels) - negatives, "matched_frames": hits,
        "negative_frames": negatives, "negative_seconds": negatives / fps,
        "false_events": false_events,
        "ttfd_ms": (first_hit - first_positive) * 1000 / fps if first_hit is not None else None,
        "ttfd_videos": int(first_hit is not None),
    }
    if mode != "raw":
        states = [r["status"] for r in rows]
        result.update(
            tracker_confirmed_tracks=last["confirmed"], filtered_transient_noise=last["noise"],
            caution_frames=states.count(1), rapid_frames=states.count(2),
            rapid_events=sum(s == 2 and (i == 0 or states[i-1] != 2) for i, s in enumerate(states)),
            avg_sweep_px_s=fmean(r["sweep"] for r in rows),
        )
    if mode == "p1":
        timings = [r["reid_ms"] for r in rows]
        result.update(avg_reid_ms=fmean(timings), max_reid_ms=max(timings),
                      reid_over_budget_frames=sum(t > 0.5 for t in timings))
    return result


def aggregate(items):
    items = list(items)
    total = {}
    for key in items[0]:
        if key == "ttfd_ms":
            times = [r[key] for r in items if r[key] is not None]
            total[key] = fmean(times) if times else None
        elif key.startswith("avg_"):
            total[key] = sum(r[key] * r["frames_inferred"] for r in items) / sum(
                r["frames_inferred"] for r in items
            )
        elif key.startswith("max_"):
            total[key] = max(r[key] for r in items)
        else:
            total[key] = sum(r[key] for r in items)
    return total


def rates(item):
    return {
        "valid_trajectory_coverage_pct": 100 * item["primary_frames"] / item["frames_inferred"],
        "matched_coverage_pct": (100 * item["matched_frames"] / item["positive_frames"]
                                 if item["positive_frames"] else None),
        "fpm": (60 * item["false_events"] / item["negative_seconds"]
                if item["negative_seconds"] else None),
    }


def replay(video, detections, mode):
    if mode == "raw":
        rows = []
        nonempty = 0
        for i, boxes in enumerate(detections):
            nonempty += bool(boxes)
            tracks = [{"id": i, "observed": True, "box": b[:4]} for b in boxes]
            rows.append({"tracks": tracks, "switches": max(0, nonempty - 1), "recoveries": 0})
        return rows
    lines = [f"{i} {len(boxes)} " + " ".join(str(x) for box in boxes for x in box)
             for i, boxes in enumerate(detections)]
    run = subprocess.run([str(REPLAY), str(video), mode], input="\n".join(lines) + "\n",
                         text=True, capture_output=True, timeout=300)
    if run.returncode:
        raise RuntimeError(f"{video.name} {mode}: {run.stderr}")
    rows = [json.loads(line) for line in run.stdout.splitlines()]
    if [r["frame"] for r in rows] != list(range(len(detections))):
        raise RuntimeError(f"Incomplete replay: {video.name} {mode}")
    return rows


def synthetic_negatives(path):
    """One- and two-frame highlights on a moving, folded pink background."""
    import cv2
    import numpy as np

    y, x = np.mgrid[:480, :560]
    folds = 20 * np.sin(x / 42 + np.cos(y / 51)) + 13 * np.cos(y / 37 + x / 50)
    texture = cv2.GaussianBlur(np.random.default_rng(17).normal(0, 19, x.shape), (5, 5), 1)
    base = (np.array([93, 105, 182]) + (folds + texture)[..., None]).clip(0, 255).astype('uint8')
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (560, 480))
    if not writer.isOpened():
        raise RuntimeError("Cannot create lossless negative stream")
    pulses = []
    try:
        for i in range(250):
            frame = np.roll(base, i, axis=1)
            pulse, offset = divmod(i, 25)
            cx, cy = 100 + 37 * pulse, 150 + (pulse * 43) % 180
            flash = 5 <= offset < 6 + pulse % 2
            if flash:
                cv2.circle(frame, (cx, cy), 16, (231, 223, 243), 2, cv2.LINE_AA)
                cv2.ellipse(frame, (cx - 6, cy - 7), (7, 4), -30, 0, 360, (255, 255, 255), -1)
            writer.write(frame)
            pulses.append([[cx - 18, cy - 18, cx + 18, cy + 18, 0.9]] if flash else [])
    finally:
        writer.release()
    return pulses


def detect(video, session, count):
    import cv2
    from engine.pipeline import prepare_frame, decode_detections

    model_input = session.get_inputs()[0]
    size = int(model_input.shape[2])
    capture = cv2.VideoCapture(str(video))
    detections = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            tensor = prepare_frame(frame, size)
            output = session.run(None, {model_input.name: tensor})[0]
            boxes = decode_detections(output, size, frame.shape[1], frame.shape[0])
            detections.append(boxes.tolist())
    finally:
        capture.release()
    if len(detections) != count:
        raise RuntimeError(f"Expected {count} frames, got {len(detections)}: {video}")
    return detections


def run_cases(videos, model, lengths, temp_dir):
    import cv2
    from engine.pipeline import create_session, probe_video

    cv2.setNumThreads(1)
    if not REPLAY.is_file():
        raise FileNotFoundError(f"Build tracker_replay first: {REPLAY}")
    synthetic = Path(temp_dir) / "reflections.avi"
    pulses = synthetic_negatives(synthetic)
    cases = []
    session = create_session(model, 4)
    for video in videos:
        fps, width, height, _ = probe_video(video)
        count = lengths[video.name]
        labels = read_labels(video, width, height, count)
        print(f"[tracking] FP32 {video.name}: {count} frames, {len(labels)} labels", flush=True)
        cases.append((video.name, video, detect(video, session, count), labels, fps))
    negative = dict.fromkeys(range(len(pulses)))
    cases.append(("synthetic", synthetic, detect(synthetic, session, len(pulses)), negative, 25))
    cases.append(("injected", synthetic, pulses, negative, 25))
    del session  # No active ORT thread pool during replay.
    results = []
    for mode, label in MODES.items():
        real = []
        for name, video, detections, labels, fps in cases:
            rows = replay(video, detections, mode)
            stats = measure_video(rows, labels, fps, mode)
            if video != synthetic:
                real.append(stats)
            results.append({"variant": label, "video": name,
                            "scope": "negative" if video == synthetic else "video",
                            **stats, **rates(stats)})
        total = aggregate(real)
        results.append({"variant": label, "video": "all_4", "scope": "aggregate",
                        **total, **rates(total)})
    for item in results:
        item["experiment"] = "tracking"
        item["source"] = "experiments/run_ablation.py" if item["variant"] == MODES["raw"] else "cpp_engine/build/tracker_replay.exe"
    return results
