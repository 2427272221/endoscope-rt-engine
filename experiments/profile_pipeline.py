import argparse
import cProfile
import io
import os
import pstats
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_VIDEO = PROJECT_ROOT / "data/test_videos/102.mp4"
DEFAULT_MODEL = PROJECT_ROOT / "models/polyp_best.onnx"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments/profile_report.txt"


class SessionRunProxy:
    """Delegate to InferenceSession.run so cProfile retains ORT cumulative time."""

    def __init__(self, session):
        self._session = session

    def run(self, output_names, input_feed, run_options=None):
        return self._session.run(output_names, input_feed, run_options)


class SequentialRingFeed:
    """Feed decoded frames through the real OverwriteRingBuffer in order."""

    def __init__(self, frames, capacity=4):
        from engine.ring_buffer import OverwriteRingBuffer

        self._frames = frames
        self._ring = OverwriteRingBuffer(capacity=capacity)
        self._index = 0

    @property
    def overwritten_count(self):
        return self._ring.overwritten_count

    def next_item(self):
        if self._index >= len(self._frames):
            self._ring.close()
            return None
        capture_ns = time.perf_counter_ns()
        frame_index = self._index
        frame = self._frames[frame_index]
        self._index += 1
        self._ring.put((frame_index, capture_ns, frame))
        return self._ring.get_latest(timeout=0.0)

    def close(self):
        self._ring.close()


def load_decoded_frames(video_path):
    import cv2

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from video: {video_path}")
    return frames


def run_frame_step(
    frame,
    frame_index,
    capture_ns,
    session,
    input_name,
    image_size,
    tracker,
    frame_width,
    frame_height,
    keep_frames=False,
):
    from engine import pipeline

    infer_start_ns = time.perf_counter_ns()
    tensor = pipeline.prepare_frame(frame, image_size)
    preprocess_done_ns = time.perf_counter_ns()
    outputs = session.run(None, {input_name: tensor})
    infer_done_ns = time.perf_counter_ns()
    decode_start_ns = time.perf_counter_ns()
    detections = pipeline.decode_detections(
        outputs[0], image_size, frame_width, frame_height
    )
    decode_done_ns = time.perf_counter_ns()
    snapshot = tracker.update(detections, frame_index, frame_width, frame_height)
    track_done_ns = time.perf_counter_ns()
    row = {
        "frame_index": frame_index,
        "capture_ns": capture_ns,
        "infer_start_ns": infer_start_ns,
        "preprocess_done_ns": preprocess_done_ns,
        "infer_done_ns": infer_done_ns,
        "queue_wait_ms": (infer_start_ns - capture_ns) / 1_000_000,
        "preprocess_ms": (preprocess_done_ns - infer_start_ns) / 1_000_000,
        "infer_ms": (infer_done_ns - preprocess_done_ns) / 1_000_000,
        "e2e_freshness_ms": (infer_done_ns - capture_ns) / 1_000_000,
        "active_tracks": snapshot["active_tracks"],
        "confirmed_tracks": snapshot["confirmed_tracks"],
        "primary_track_id": snapshot["primary_track_id"],
        "norm_area_pct": snapshot["primary_norm_area_pct"],
        "track_duration_sec": snapshot["primary_track_duration_sec"],
        "id_switches": snapshot["id_switches"],
        "primary_track_measured": snapshot["primary_track_measured"],
        "decode_ms": (decode_done_ns - decode_start_ns) / 1_000_000,
        "track_ms": (track_done_ns - decode_done_ns) / 1_000_000,
        "snapshot": snapshot,
    }
    if keep_frames:
        row["frame"] = frame.copy()
    return row


def replay_ring_frames(
    frames,
    session,
    input_name,
    image_size,
    tracker,
    frame_width,
    frame_height,
    capacity,
):
    feed = SequentialRingFeed(frames, capacity=capacity)
    rows = []
    try:
        while True:
            item = feed.next_item()
            if item is None:
                break
            frame_index, capture_ns, frame = item
            rows.append(
                run_frame_step(
                    frame,
                    frame_index,
                    capture_ns,
                    session,
                    input_name,
                    image_size,
                    tracker,
                    frame_width,
                    frame_height,
                )
            )
    finally:
        feed.close()
    return rows, feed.overwritten_count


def run_profiled_pipeline(video_path, model_path, warmup=3, capacity=4):
    import numpy as np

    from engine import pipeline
    from engine.tracker_analyzer import PolypTrackerAnalyzer

    frames = load_decoded_frames(video_path)
    fps, width, height, _ = pipeline.probe_video(video_path)
    roi_box = pipeline.detect_roi_box(video_path, width, height)
    tracker = PolypTrackerAnalyzer(roi_box=roi_box, fps=fps)

    cpu_count = os.cpu_count() or 4
    intra_threads = max(1, cpu_count - 2)
    session = pipeline.create_session(model_path, intra_threads)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    image_size = (
        int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 416
    )

    dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    for _ in range(warmup):
        session.run(None, {input_name: dummy})

    profiler = cProfile.Profile()
    started = time.perf_counter()
    rows, overwritten = profiler.runcall(
        replay_ring_frames,
        frames,
        SessionRunProxy(session),
        input_name,
        image_size,
        tracker,
        width,
        height,
        capacity,
    )
    wall_s = time.perf_counter() - started
    if not rows:
        raise RuntimeError("Profiled ring replay produced no frames")

    details = {
        "frames": len(rows),
        "width": width,
        "height": height,
        "intra_threads": intra_threads,
        "capacity": capacity,
        "warmup": warmup,
        "overwritten": int(overwritten),
    }
    return wall_s, profiler, details


def path_is(filename, suffix):
    normalized = str(filename).replace("\\", "/")
    return normalized == suffix or normalized.endswith("/" + suffix)


def sum_cumtime(stats, predicate):
    total = 0.0
    calls = 0
    entries = []
    for entry, value in stats.stats.items():
        filename, line, func = entry
        if not predicate(filename, func):
            continue
        total += value[3]
        calls += value[1]
        entries.append((entry, value))
    return total, calls, entries


def infer_run_value(stats):
    candidates = []
    for entry, value in stats.stats.items():
        filename, line, func = entry
        if "onnxruntime" not in str(filename).lower():
            continue
        if "run" not in str(func).lower():
            continue
        candidates.append(value[3])
    return max(candidates) if candidates else None


def report_sections(stats, top):
    total_tt = float(stats.total_tt)
    if total_tt <= 0:
        raise RuntimeError("Profile total time is non-positive")

    run_cumtime = infer_run_value(stats)
    if run_cumtime is None:
        raise RuntimeError("InferenceSession.run not found in profile")
    run_pct = run_cumtime / total_tt * 100.0

    def sync_predicate(filename, func):
        return path_is(filename, "threading.py") and func in (
            "wait",
            "notify",
            "notify_all",
        )

    sync_time, sync_calls, sync_entries = sum_cumtime(stats, sync_predicate)

    ring_self_time = 0.0
    ring_calls = 0
    ring_entries = []
    for entry, value in stats.stats.items():
        filename, line, func = entry
        if not path_is(filename, "ring_buffer.py"):
            continue
        if func not in ("put", "get_latest", "close"):
            continue
        ring_self_time += value[2]
        ring_calls += value[1]
        ring_entries.append((entry, value))

    sync_pct = sync_time / total_tt * 100.0
    ring_pct = ring_self_time / total_tt * 100.0

    stats.strip_dirs().sort_stats("cumulative")
    buffer = io.StringIO()
    stats.stream = buffer
    stats.print_stats(top)
    table = buffer.getvalue()

    return (
        table,
        total_tt,
        run_cumtime,
        run_pct,
        sync_time,
        sync_calls,
        sync_entries,
        sync_pct,
        ring_self_time,
        ring_calls,
        ring_entries,
        ring_pct,
    )


def format_report(
    wall_s,
    total_tt,
    table,
    top,
    run_cumtime,
    run_pct,
    sync_time,
    sync_calls,
    sync_entries,
    sync_pct,
    ring_self_time,
    ring_calls,
    ring_entries,
    ring_pct,
    video_relative,
    model_path,
    details,
):
    lines = [
        "Endoscope RT Engine - cProfile Report",
        "Command: python experiments/profile_pipeline.py",
        "Target: engine/pipeline.py ring-mode inference path, capacity=4",
        f"Video: {video_relative}",
        f"Model: {model_path}",
        f"Frames profiled: {details['frames']}",
        f"Frame size: {details['width']}x{details['height']}",
        f"ORT intra_op_num_threads: {details['intra_threads']}",
        f"ORT warmup calls before profiling: {details['warmup']}",
        f"Ring buffer overwritten frames: {details['overwritten']}",
        "Profile scope: deterministic single-thread replay of the ring-mode frame path.",
        "Each frame is put into and taken from the real OverwriteRingBuffer before",
        "prepare_frame, InferenceSession.run, decode_detections and PolypTrackerAnalyzer.",
        "The decoder and result threads are not active because cProfile in this",
        "Python 3.12 runtime records events from every live thread into one caller",
        "tree and corrupts InferenceSession.run attribution.",
        "Session.run is called through a thin forwarding proxy, and each frame runs",
        "through a fresh helper frame, so cProfile retains ORT cumulative time.",
        "",
        f"Replay wall time: {wall_s:.3f} s",
        f"Profiled time: {total_tt:.3f} s",
        "",
        f"InferenceSession.run cumulative time: {run_cumtime:.3f} s ({run_pct:.2f}% of profiled time)",
        f"Threading synchronization (Condition.wait/notify) cumulative time: {sync_time:.3f} s ({sync_calls} calls, {sync_pct:.2f}% of profiled time)",
        f"Ring buffer method self time (put/get_latest/close): {ring_self_time:.3f} s ({ring_calls} calls, {ring_pct:.2f}% of profiled time)",
        f"Threshold check: InferenceSession.run >= 80%: {'yes' if run_pct >= 80.0 else 'no'}",
        "",
        "Threading synchronization entries:",
    ]
    if sync_entries:
        for entry, value in sorted(
            sync_entries, key=lambda item: item[1][3], reverse=True
        ):
            filename, line, func = entry
            lines.append(
                f"- {func} at {filename}:{line}: calls={value[1]}, cumtime={value[3]:.4f} s"
            )
    else:
        lines.append("- none above profiler call cutoff")

    lines.append("Ring buffer entries:")
    if ring_entries:
        for entry, value in sorted(
            ring_entries, key=lambda item: item[1][2], reverse=True
        ):
            filename, line, func = entry
            lines.append(
                f"- {func} at {filename}:{line}: calls={value[1]}, "
                f"tottime={value[2]:.4f} s, cumtime={value[3]:.4f} s"
            )
    else:
        lines.append("- none")

    lines.extend(
        [
            "",
            f"Top {top} functions by cumulative time:",
            table.rstrip(),
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()

    if not args.video.is_file():
        raise FileNotFoundError(f"Video not found: {args.video}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Model not found: {args.model}")

    try:
        video_relative = args.video.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        video_relative = str(args.video)

    wall_s, profiler, details = run_profiled_pipeline(
        args.video,
        args.model,
        warmup=args.warmup,
        capacity=args.capacity,
    )
    stats = pstats.Stats(profiler)
    sections = report_sections(stats, args.top)
    report = format_report(
        wall_s,
        sections[1],
        sections[0],
        args.top,
        *sections[2:],
        video_relative,
        args.model,
        details,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")

    (
        _,
        total_tt,
        run_cumtime,
        run_pct,
        sync_time,
        sync_calls,
        _,
        sync_pct,
        ring_self_time,
        ring_calls,
        _,
        ring_pct,
    ) = sections
    print(f"Replay wall time: {wall_s:.3f} s")
    print(f"Profiled time: {total_tt:.3f} s")
    print(
        f"InferenceSession.run: {run_cumtime:.3f} s ({run_pct:.2f}% of profiled time)"
    )
    print(
        f"Condition.wait/notify: {sync_time:.3f} s ({sync_calls} calls, {sync_pct:.2f}%)"
    )
    print(
        f"Ring buffer method self time: {ring_self_time:.3f} s ({ring_calls} calls, {ring_pct:.2f}%)"
    )
    print(f"Report written to: {args.output}")


if __name__ == "__main__":
    main()
