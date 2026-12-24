import csv
import gc
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPERIMENTS = PROJECT_ROOT / "experiments"
VIDEO_DIR = PROJECT_ROOT / "data/test_videos"
DEFAULT_MODEL = PROJECT_ROOT / "models/polyp_best.onnx"
SUMMARY_PATH = EXPERIMENTS / "ablation_summary.csv"
REPORT_PATH = EXPERIMENTS / "ablation_report.md"
ONNX_BENCHMARK_PATH = EXPERIMENTS / "onnx_benchmark.csv"
SERIAL_REFERENCE_PATH = EXPERIMENTS / "serial_metrics.csv"

SCHEDULE_VARIANTS = (
    ("serial", "Serial Baseline"),
    ("queue", "Multi-Thread FIFO Queue"),
    ("ring", "Multi-Thread Overwrite Ring"),
)

SUMMARY_FIELDS = (
    "experiment",
    "variant",
    "scope",
    "video",
    "frames_captured",
    "frames_inferred",
    "effective_fps",
    "avg_e2e_ms",
    "p95_e2e_ms",
    "p99_e2e_ms",
    "max_e2e_ms",
    "stale_drop_pct",
    "peak_mem_increment_mb",
    "val_map50",
    "id_switches",
    "filtered_transient_noise",
    "valid_trajectory_coverage_pct",
    "tracker_allocated_ids",
    "tracker_confirmed_tracks",
    "source",
)


def natural_key(path):
    stem = path.stem
    if stem.isdigit():
        return (0, int(stem), path.name)
    return (1, 0, path.name)


def percentile(values, percent):
    data = sorted(float(value) for value in values)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    position = (len(data) - 1) * float(percent) / 100.0
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return data[low]
    weight = position - low
    return data[low] + (data[high] - data[low]) * weight


def format_value(value, digits=3):
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.{digits}f}"


def format_summary_row(row):
    formatted = {}
    for field in SUMMARY_FIELDS:
        value = row.get(field)
        if field in (
            "frames_captured",
            "frames_inferred",
            "tracker_allocated_ids",
            "tracker_confirmed_tracks",
        ):
            formatted[field] = format_value(value, 0)
        elif field == "val_map50":
            formatted[field] = format_value(value, 6)
        elif field in (
            "effective_fps",
            "avg_e2e_ms",
            "p95_e2e_ms",
            "p99_e2e_ms",
            "max_e2e_ms",
            "stale_drop_pct",
            "peak_mem_increment_mb",
            "valid_trajectory_coverage_pct",
        ):
            formatted[field] = format_value(value, 3)
        else:
            formatted[field] = "" if value is None else str(value)
    return formatted


def video_frame_count(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {path}")
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if count <= 0:
        raise RuntimeError(f"Unable to determine frame count: {path}")
    return count


def serial_worker(video_path, model_path):
    import cv2
    import numpy as np

    from engine.pipeline import (
        create_session,
        decode_detections,
        detect_roi_box,
        prepare_frame,
        probe_video,
    )
    from engine.tracker_analyzer import PolypTrackerAnalyzer

    cpu_count = os.cpu_count() or 4
    intra_threads = max(1, cpu_count - 2)
    session = create_session(model_path, intra_threads)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    image_size = (
        int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 416
    )

    fps, width, height, _ = probe_video(video_path)
    roi_box = detect_roi_box(video_path, width, height)
    tracker = PolypTrackerAnalyzer(roi_box=roi_box, fps=fps)

    dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    for _ in range(3):
        session.run(None, {input_name: dummy})

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    gc.collect()
    tracemalloc.start()
    baseline_bytes, _ = tracemalloc.get_traced_memory()
    latencies = []
    captured = 0
    first_capture_ns = None
    last_infer_done_ns = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            capture_ns = time.perf_counter_ns()
            if first_capture_ns is None:
                first_capture_ns = capture_ns
            tensor = prepare_frame(frame, image_size)
            outputs = session.run(None, {input_name: tensor})
            infer_done_ns = time.perf_counter_ns()
            latencies.append((infer_done_ns - capture_ns) / 1_000_000.0)
            detections = decode_detections(outputs[0], image_size, width, height)
            tracker.update(detections, captured, width, height)
            last_infer_done_ns = infer_done_ns
            captured += 1
    finally:
        capture.release()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    span_s = (
        (last_infer_done_ns - first_capture_ns) / 1e9
        if first_capture_ns is not None and last_infer_done_ns is not None
        else 0.0
    )
    inferred = len(latencies)
    return {
        "mode": "serial",
        "video": Path(video_path).name,
        "frames_captured": captured,
        "frames_inferred": inferred,
        "effective_fps": inferred / span_s if span_s > 0 else 0.0,
        "span_s": span_s,
        "avg_e2e_ms": sum(latencies) / inferred if inferred else None,
        "p95_e2e_ms": percentile(latencies, 95),
        "p99_e2e_ms": percentile(latencies, 99),
        "max_e2e_ms": max(latencies) if latencies else None,
        "stale_drop_pct": 0.0,
        "peak_mem_increment_mb": (peak_bytes - baseline_bytes) / (1024.0 * 1024.0),
        "e2e_ms": latencies,
        "tracker_confirmed_tracks": int(tracker.confirmed_tracks),
        "tracker_id_switches": int(tracker.id_switches),
    }


def pipeline_worker(mode, video_path, model_path, metrics_path):
    from argparse import Namespace
    from contextlib import redirect_stdout

    from engine.pipeline import run_pipeline

    args = Namespace(
        mode=mode,
        video=Path(video_path),
        model=Path(model_path),
        metrics=Path(metrics_path),
        capacity=4,
        warmup=3,
        intra_threads=None,
        join_timeout=300.0,
        save_video=None,
    )

    gc.collect()
    tracemalloc.start()
    baseline_bytes, _ = tracemalloc.get_traced_memory()
    try:
        with open(os.devnull, "w", encoding="utf-8") as sink, redirect_stdout(sink):
            run_pipeline(args)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "status": "ok",
        "mode": mode,
        "peak_mem_increment_mb": (peak_bytes - baseline_bytes) / (1024.0 * 1024.0),
    }


def run_serial_case(video_path, model_path):
    completed = subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            "serial",
            str(video_path),
            str(model_path),
            "",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=900.0,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Serial benchmark failed for {video_path.name}: "
            f"{completed.stderr.strip()[-2000:]}"
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Serial benchmark returned no result for {video_path.name}")
    return json.loads(lines[-1])


def read_csv_rows(path):
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize_pipeline_run(mode, video_path, metrics_path, peak_mem_increment_mb):
    rows = read_csv_rows(metrics_path)
    if not rows:
        raise RuntimeError(f"Pipeline produced no rows: {metrics_path}")
    latencies = [float(row["e2e_freshness_ms"]) for row in rows]
    capture_values = [int(row["capture_ns"]) for row in rows]
    infer_done_values = [int(row["infer_done_ns"]) for row in rows]
    span_s = (max(infer_done_values) - min(capture_values)) / 1e9
    captured = video_frame_count(video_path)
    inferred = len(rows)
    if span_s <= 0:
        raise RuntimeError(f"Non-positive measured span: {metrics_path}")
    return {
        "mode": mode,
        "video": video_path.name,
        "frames_captured": captured,
        "frames_inferred": inferred,
        "effective_fps": inferred / span_s,
        "span_s": span_s,
        "avg_e2e_ms": sum(latencies) / inferred,
        "p95_e2e_ms": percentile(latencies, 95),
        "p99_e2e_ms": percentile(latencies, 99),
        "max_e2e_ms": max(latencies),
        "stale_drop_pct": (captured - inferred) / captured * 100.0 if captured else 0.0,
        "peak_mem_increment_mb": peak_mem_increment_mb,
        "e2e_ms": latencies,
    }


def run_pipeline_case(mode, video_path, model_path, workdir):
    metrics_path = Path(workdir) / f"{video_path.stem}_{mode}_metrics.csv"
    completed = subprocess.run(
        [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            mode,
            str(video_path),
            str(model_path),
            str(metrics_path),
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=900.0,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"{mode} benchmark failed for {video_path.name}: "
            f"{completed.stderr.strip()[-2000:]}"
        )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{mode} benchmark returned no result for {video_path.name}")
    worker_result = json.loads(lines[-1])
    return summarize_pipeline_run(
        mode,
        video_path,
        metrics_path,
        float(worker_result["peak_mem_increment_mb"]),
    )


def aggregate_schedule(per_video):
    runs = list(per_video.values())
    latencies = [value for run in runs for value in run["e2e_ms"]]
    captured = sum(run["frames_captured"] for run in runs)
    inferred = sum(run["frames_inferred"] for run in runs)
    span_s = sum(run["span_s"] for run in runs)
    return {
        "frames_captured": captured,
        "frames_inferred": inferred,
        "effective_fps": inferred / span_s if span_s > 0 else 0.0,
        "avg_e2e_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_e2e_ms": percentile(latencies, 95),
        "p99_e2e_ms": percentile(latencies, 99),
        "max_e2e_ms": max(latencies) if latencies else None,
        "stale_drop_pct": (captured - inferred) / captured * 100.0 if captured else 0.0,
        "peak_mem_increment_mb": max(run["peak_mem_increment_mb"] for run in runs)
        if runs
        else None,
    }


def load_legacy_serial_reference(path):
    rows = read_csv_rows(path)
    if not rows:
        raise RuntimeError(f"No rows in legacy serial reference: {path}")
    total = [float(row["total_ms"]) for row in rows]
    average = sum(total) / len(total)
    return {
        "variant": "Stage-1 Serial Reference (RT-DETR-L)",
        "scope": "recorded_run",
        "video": "117.mp4",
        "frames_captured": len(total),
        "frames_inferred": len(total),
        "effective_fps": 1000.0 / average if average > 0 else None,
        "avg_e2e_ms": average,
        "p95_e2e_ms": percentile(total, 95),
        "p99_e2e_ms": percentile(total, 99),
        "max_e2e_ms": max(total),
        "stale_drop_pct": 0.0,
        "peak_mem_increment_mb": None,
        "source": "experiments/serial_metrics.csv",
    }


def load_engine_benchmark(path):
    rows = read_csv_rows(path)
    results = []
    for row in rows:
        results.append(
            {
                "experiment": "engine_quantization",
                "variant": row["Model Variant"],
                "scope": "recorded_run",
                "video": "117.mp4",
                "frames_captured": None,
                "frames_inferred": int(row["Frames"]),
                "effective_fps": float(row["FPS"]),
                "avg_e2e_ms": float(row["Avg Latency ms"]),
                "p95_e2e_ms": None,
                "p99_e2e_ms": float(row["P99 Latency ms"]),
                "max_e2e_ms": None,
                "stale_drop_pct": None,
                "peak_mem_increment_mb": None,
                "val_map50": float(row["Val mAP50"]),
                "id_switches": None,
                "filtered_transient_noise": None,
                "valid_trajectory_coverage_pct": None,
                "source": "experiments/onnx_benchmark.csv",
            }
        )
    return results


def run_tracking_ablation(videos, model_path):
    import cv2

    from engine.pipeline import (
        create_session,
        decode_detections,
        detect_roi_box,
        prepare_frame,
        probe_video,
    )
    from engine.tracker_analyzer import PolypTrackerAnalyzer

    cpu_count = os.cpu_count() or 4
    intra_threads = max(1, cpu_count - 2)
    session = create_session(model_path, intra_threads)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    image_size = (
        int(input_meta.shape[2]) if isinstance(input_meta.shape[2], int) else 416
    )

    results = {}
    for video_path in videos:
        fps, width, height, _ = probe_video(video_path)
        roi_box = detect_roi_box(video_path, width, height)
        tracker = PolypTrackerAnalyzer(roi_box=roi_box, fps=fps)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")
        frame_index = 0
        detection_frames = 0
        tracker_present_frames = 0
        tracker_measured_frames = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                tensor = prepare_frame(frame, image_size)
                outputs = session.run(None, {input_name: tensor})
                detections = decode_detections(outputs[0], image_size, width, height)
                if len(detections):
                    detection_frames += 1
                snapshot = tracker.update(detections, frame_index, width, height)
                if snapshot["primary_track_id"] is not None:
                    tracker_present_frames += 1
                if snapshot["primary_track_measured"]:
                    tracker_measured_frames += 1
                frame_index += 1
        finally:
            capture.release()

        allocated_ids = int(tracker._next_id - 1)
        confirmed_tracks = int(tracker.confirmed_tracks)
        filtered_noise = max(0, allocated_ids - confirmed_tracks)
        raw_id_switches = max(0, detection_frames - 1)
        tracker_switches = int(tracker.id_switches)
        coverage = tracker_present_frames / frame_index * 100.0 if frame_index else 0.0
        measured_coverage = (
            tracker_measured_frames / frame_index * 100.0 if frame_index else 0.0
        )
        results[video_path.name] = {
            "total_frames": frame_index,
            "detection_frames": detection_frames,
            "raw_id_switches": raw_id_switches,
            "tracker_id_switches": tracker_switches,
            "tracker_allocated_ids": allocated_ids,
            "tracker_confirmed_tracks": confirmed_tracks,
            "filtered_transient_noise": filtered_noise,
            "tracker_present_frames": tracker_present_frames,
            "tracker_measured_frames": tracker_measured_frames,
            "valid_trajectory_coverage_pct": coverage,
            "tracker_measured_coverage_pct": measured_coverage,
            "raw_detection_coverage_pct": (
                detection_frames / frame_index * 100.0 if frame_index else 0.0
            ),
        }
    return results


def aggregate_tracking(per_video):
    total_frames = sum(item["total_frames"] for item in per_video.values())
    detection_frames = sum(item["detection_frames"] for item in per_video.values())
    present_frames = sum(item["tracker_present_frames"] for item in per_video.values())
    measured_frames = sum(
        item["tracker_measured_frames"] for item in per_video.values()
    )
    return {
        "total_frames": total_frames,
        "detection_frames": detection_frames,
        "raw_id_switches": sum(item["raw_id_switches"] for item in per_video.values()),
        "tracker_id_switches": sum(
            item["tracker_id_switches"] for item in per_video.values()
        ),
        "tracker_allocated_ids": sum(
            item["tracker_allocated_ids"] for item in per_video.values()
        ),
        "tracker_confirmed_tracks": sum(
            item["tracker_confirmed_tracks"] for item in per_video.values()
        ),
        "filtered_transient_noise": sum(
            item["filtered_transient_noise"] for item in per_video.values()
        ),
        "tracker_present_frames": present_frames,
        "tracker_measured_frames": measured_frames,
        "valid_trajectory_coverage_pct": present_frames / total_frames * 100.0
        if total_frames
        else 0.0,
        "tracker_measured_coverage_pct": measured_frames / total_frames * 100.0
        if total_frames
        else 0.0,
        "raw_detection_coverage_pct": detection_frames / total_frames * 100.0
        if total_frames
        else 0.0,
    }


def write_summary_rows(rows):
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(format_summary_row(row))


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_report(
    videos,
    schedule_per_video,
    schedule_aggregates,
    legacy,
    engine_rows,
    tracking_per_video,
    tracking_aggregate,
):
    serial = schedule_aggregates["serial"]
    queue = schedule_aggregates["queue"]
    ring = schedule_aggregates["ring"]

    table1_rows = []
    for mode, label, aggregate in (
        ("serial", "Serial Baseline (same model, single-thread)", serial),
        ("queue", "Multi-Thread FIFO Queue", queue),
        ("ring", "Multi-Thread Overwrite Ring (capacity=4)", ring),
    ):
        table1_rows.append(
            [
                label,
                f"{aggregate['frames_captured']} / {aggregate['frames_inferred']}",
                f"{aggregate['effective_fps']:.3f}",
                f"{aggregate['avg_e2e_ms']:.3f}",
                f"{aggregate['p95_e2e_ms']:.3f}",
                f"{aggregate['p99_e2e_ms']:.3f}",
                f"{aggregate['max_e2e_ms']:.3f}",
                f"{aggregate['stale_drop_pct']:.3f}",
                f"{aggregate['peak_mem_increment_mb']:.3f}",
            ]
        )
    table1_rows.append(
        [
            "Stage-1 serial reference (RT-DETR-L, 117.mp4 only)",
            f"{legacy['frames_captured']} / {legacy['frames_inferred']}",
            f"{legacy['effective_fps']:.3f}",
            f"{legacy['avg_e2e_ms']:.3f}",
            f"{legacy['p95_e2e_ms']:.3f}",
            f"{legacy['p99_e2e_ms']:.3f}",
            f"{legacy['max_e2e_ms']:.3f}",
            f"{legacy['stale_drop_pct']:.3f}",
            "not recorded",
        ]
    )

    table2_rows = []
    for row in engine_rows:
        table2_rows.append(
            [
                row["variant"],
                row["frames_inferred"],
                f"{row['avg_e2e_ms']:.3f}",
                f"{row['p99_e2e_ms']:.3f}",
                f"{row['effective_fps']:.3f}",
                f"{row['val_map50']:.6f}",
            ]
        )

    table3_rows = [
        [
            "Detection only (frame-local temporary IDs)",
            tracking_aggregate["total_frames"],
            tracking_aggregate["raw_id_switches"],
            0,
            "0.000",
        ],
        [
            "Detection + PolypTrackerAnalyzer (ByteTrack)",
            tracking_aggregate["total_frames"],
            tracking_aggregate["tracker_id_switches"],
            tracking_aggregate["filtered_transient_noise"],
            f"{tracking_aggregate['valid_trajectory_coverage_pct']:.3f}",
        ],
    ]

    queue_latency_drop = (
        (queue["avg_e2e_ms"] - ring["avg_e2e_ms"]) / queue["avg_e2e_ms"] * 100.0
        if queue["avg_e2e_ms"]
        else 0.0
    )
    queue_p99_drop = (
        (queue["p99_e2e_ms"] - ring["p99_e2e_ms"]) / queue["p99_e2e_ms"] * 100.0
        if queue["p99_e2e_ms"]
        else 0.0
    )

    engine_by_variant = {row["variant"]: row for row in engine_rows}
    pytorch = engine_by_variant.get("PyTorch FP32")
    onnx = engine_by_variant.get("ONNX FP32")
    int8 = engine_by_variant.get("ONNX INT8")

    engine_analysis = []
    if pytorch and onnx and int8:
        onnx_latency_drop = (1.0 - onnx["avg_e2e_ms"] / pytorch["avg_e2e_ms"]) * 100.0
        onnx_speedup = onnx["effective_fps"] / pytorch["effective_fps"]
        int8_ratio = int8["avg_e2e_ms"] / onnx["avg_e2e_ms"]
        int8_map_drop = onnx["val_map50"] - int8["val_map50"]
        onnx_map_delta = onnx["val_map50"] - pytorch["val_map50"]
        engine_analysis = [
            (
                f"- ONNX Runtime FP32 的平均延迟 {onnx['avg_e2e_ms']:.3f} ms 相对 PyTorch FP32 "
                f"{pytorch['avg_e2e_ms']:.3f} ms 下降 {onnx_latency_drop:.2f}%，"
                f"吞吐 {onnx['effective_fps']:.3f} FPS 为 PyTorch 的 {onnx_speedup:.2f} 倍，"
                f"Val mAP@50 差值为 {onnx_map_delta:+.6f}。"
            ),
            (
                f"- 动态 INT8 的平均延迟 {int8['avg_e2e_ms']:.3f} ms 是 ONNX FP32 的 "
                f"{int8_ratio:.2f} 倍，吞吐降至 {int8['effective_fps']:.3f} FPS，"
                f"Val mAP@50 相对 ONNX FP32 下降 {int8_map_drop:.6f}。"
            ),
        ]

    report = f"""# Endoscope RT Engine Ablation Report

Generated by `python experiments/run_ablation.py` on {len(videos)} test videos: {
        ", ".join(video.name for video in videos)
    }.

All values are derived from measured outputs. Scheduling rows are collected in this run; engine rows are read from `experiments/onnx_benchmark.csv`; the legacy row is read from `experiments/serial_metrics.csv`.

## 1. Scheduling Architecture Ablation

{
        table1_rows
        and markdown_table(
            [
                "Architecture",
                "Captured / Inferred",
                "Effective FPS",
                "Avg E2E (ms)",
                "P95 (ms)",
                "P99 (ms)",
                "Max (ms)",
                "Stale drop (%)",
                "Peak memory increment (MB)",
            ],
            table1_rows,
        )
    }

Definitions:
- Effective FPS = inferred frames divided by the summed per-video time span from first capture to last inference completion.
- E2E freshness latency = capture timestamp to inference completion timestamp. It does not include offline annotation or visualization.
- Stale drop rate = `(captured - inferred) / captured * 100`; FIFO and serial do not drop frames internally.
- Peak memory increment is the maximum single-process `tracemalloc` peak minus its post-warmup baseline in MiB. It measures Python allocations and excludes native ONNX Runtime arena and process RSS.
- The Stage-1 reference uses a different detector (RT-DETR-L) on one video; it documents provenance and is not a controlled comparator for the ONNX rows.

Scheduling observations:
- Serial baseline throughput was {
        serial["effective_fps"]:.3f} FPS; FIFO queue throughput was {
        queue["effective_fps"]:.3f} FPS; overwrite ring throughput was {
        ring["effective_fps"]:.3f} FPS.
- FIFO queue average E2E was {queue["avg_e2e_ms"]:.3f} ms (P99 {
        queue["p99_e2e_ms"]:.3f} ms, max {
        queue["max_e2e_ms"]:.3f} ms). Ring average E2E was {
        ring["avg_e2e_ms"]:.3f} ms (P99 {ring["p99_e2e_ms"]:.3f} ms, max {
        ring["max_e2e_ms"]:.3f} ms), a reduction of {
        queue_latency_drop:.2f}% in average and {queue_p99_drop:.2f}% in P99.
- Ring discarded {
        ring[
            "stale_drop_pct"
        ]:.3f}% of captured frames as stale. This is the explicit trade-off: bounded freshness under producer rate above consumer service rate.
- FIFO peak Python allocation increment was {
        queue["peak_mem_increment_mb"]:.3f} MiB; ring was {
        ring["peak_mem_increment_mb"]:.3f} MiB; serial was {
        serial[
            "peak_mem_increment_mb"
        ]:.3f} MiB. The growth in FIFO is consistent with queued frame objects accumulating behind a slower inference consumer.

## 2. Inference Engine and Quantization Ablation

{
        markdown_table(
            [
                "Model Variant",
                "Frames",
                "Avg Latency (ms)",
                "P99 Latency (ms)",
                "FPS",
                "Val mAP@50",
            ],
            table2_rows,
        )
    }

Source: `experiments/onnx_benchmark.csv`. All runs use CPU execution, 416 input size, and 10 discarded warmup frames.

{chr(10).join(engine_analysis)}
- Dynamic INT8 regression is attributable to the dynamic quantization path inserting `DynamicQuantizeLinear` and dequantization work around convolution-heavy operators. Dynamic activation scale computation and added memory traffic can outweigh the reduced weight bandwidth on this YOLO-style network. Static QDQ calibration, FP16, or hardware-native INT8 execution should be evaluated instead of assuming dynamic INT8 helps convolutional detectors.

## 3. Cross-Frame Tracking Ablation

{
        markdown_table(
            [
                "Strategy",
                "Frames",
                "ID Switches",
                "Filtered transient noise (<3 frames)",
                "Valid trajectory coverage (%)",
            ],
            table3_rows,
        )
    }

Definitions:
- Detection-only outputs receive frame-local temporary IDs. A new nonempty frame therefore starts a distinct ID; ID switches equal nonempty transitions minus one, and no cross-frame trajectory exists, so valid trajectory coverage is 0%.
- Tracking rows use `PolypTrackerAnalyzer` with `HIGH_CONF=0.45`, `LOW_CONF=0.15`, `MIN_HITS=3`, and `MAX_AGE=15`, evaluated sequentially on every source frame without ring-buffer frame dropping.
- Filtered transient noise is the number of allocated tracker IDs that never reached confirmation at `MIN_HITS=3`. These IDs never enter confirmed outputs.
- Valid trajectory coverage is the percentage of source frames where a confirmed primary track exists, including short held states. Measured-only primary coverage was {
        tracking_aggregate[
            "tracker_measured_coverage_pct"
        ]:.3f}%; raw single-frame detection coverage was {
        tracking_aggregate["raw_detection_coverage_pct"]:.3f}%.
- Aggregate totals: {tracking_aggregate["tracker_allocated_ids"]} allocated track IDs, {
        tracking_aggregate["tracker_confirmed_tracks"]
    } confirmed tracks, {
        tracking_aggregate["filtered_transient_noise"]
    } filtered short-lived IDs.

Tracking observations:
- Replacing frame-local detection IDs with ByteTrack association reduced ID switches from {
        tracking_aggregate["raw_id_switches"]
    } to {tracking_aggregate["tracker_id_switches"]}.
- The tracker removed {
        tracking_aggregate["filtered_transient_noise"]
    } transient track IDs before confirmation while establishing a confirmed primary trajectory on {
        tracking_aggregate[
            "valid_trajectory_coverage_pct"
        ]:.3f}% of source frames in this measurement.

## 4. Engineering Limits

- Absolute latency results are host-dependent workstation measurements and were not collected under a hard real-time scheduler.
- Tracking coverage is a full-sequence sequential evaluation; the ring scheduling run intentionally processes fewer frames, so those counters answer different questions.
- The legacy Stage-1 row has different detector, model size, and video coverage.
- `tracemalloc` does not measure native library allocations. Process RSS and pinned-memory behavior need separate profiling.
- Only four short test videos were used; the report does not establish clinical validity or generalization.
"""
    return report


def build_summary_rows(
    videos,
    schedule_per_video,
    schedule_aggregates,
    legacy_row,
    engine_rows,
    tracking_per_video,
    tracking_aggregate,
):
    rows = []
    for mode, label in SCHEDULE_VARIANTS:
        for video in videos:
            run = schedule_per_video[mode][video.name]
            rows.append(
                {
                    "experiment": "schedule",
                    "variant": label,
                    "scope": "video",
                    "video": video.name,
                    "frames_captured": run["frames_captured"],
                    "frames_inferred": run["frames_inferred"],
                    "effective_fps": run["effective_fps"],
                    "avg_e2e_ms": run["avg_e2e_ms"],
                    "p95_e2e_ms": run["p95_e2e_ms"],
                    "p99_e2e_ms": run["p99_e2e_ms"],
                    "max_e2e_ms": run["max_e2e_ms"],
                    "stale_drop_pct": run["stale_drop_pct"],
                    "peak_mem_increment_mb": run["peak_mem_increment_mb"],
                    "source": "experiments/run_ablation.py",
                }
            )
        aggregate = schedule_aggregates[mode]
        rows.append(
            {
                "experiment": "schedule",
                "variant": label,
                "scope": "aggregate",
                "video": "all_4",
                "frames_captured": aggregate["frames_captured"],
                "frames_inferred": aggregate["frames_inferred"],
                "effective_fps": aggregate["effective_fps"],
                "avg_e2e_ms": aggregate["avg_e2e_ms"],
                "p95_e2e_ms": aggregate["p95_e2e_ms"],
                "p99_e2e_ms": aggregate["p99_e2e_ms"],
                "max_e2e_ms": aggregate["max_e2e_ms"],
                "stale_drop_pct": aggregate["stale_drop_pct"],
                "peak_mem_increment_mb": aggregate["peak_mem_increment_mb"],
                "source": "experiments/run_ablation.py",
            }
        )

    rows.append(
        {
            "experiment": "legacy_serial_reference",
            "source": legacy_row["source"],
            **{key: value for key, value in legacy_row.items() if key != "source"},
        }
    )

    rows.extend(engine_rows)

    for video in videos:
        item = tracking_per_video[video.name]
        rows.append(
            {
                "experiment": "tracking",
                "variant": "Detection only",
                "scope": "video",
                "video": video.name,
                "frames_captured": item["total_frames"],
                "frames_inferred": item["total_frames"],
                "id_switches": item["raw_id_switches"],
                "filtered_transient_noise": 0,
                "valid_trajectory_coverage_pct": 0.0,
                "source": "experiments/run_ablation.py",
            }
        )
        rows.append(
            {
                "experiment": "tracking",
                "variant": "Detection + PolypTrackerAnalyzer",
                "scope": "video",
                "video": video.name,
                "frames_captured": item["total_frames"],
                "frames_inferred": item["total_frames"],
                "id_switches": item["tracker_id_switches"],
                "filtered_transient_noise": item["filtered_transient_noise"],
                "valid_trajectory_coverage_pct": item["valid_trajectory_coverage_pct"],
                "tracker_allocated_ids": item["tracker_allocated_ids"],
                "tracker_confirmed_tracks": item["tracker_confirmed_tracks"],
                "source": "experiments/run_ablation.py",
            }
        )

    rows.append(
        {
            "experiment": "tracking",
            "variant": "Detection only",
            "scope": "aggregate",
            "video": "all_4",
            "frames_captured": tracking_aggregate["total_frames"],
            "frames_inferred": tracking_aggregate["total_frames"],
            "id_switches": tracking_aggregate["raw_id_switches"],
            "filtered_transient_noise": 0,
            "valid_trajectory_coverage_pct": 0.0,
            "source": "experiments/run_ablation.py",
        }
    )
    rows.append(
        {
            "experiment": "tracking",
            "variant": "Detection + PolypTrackerAnalyzer",
            "scope": "aggregate",
            "video": "all_4",
            "frames_captured": tracking_aggregate["total_frames"],
            "frames_inferred": tracking_aggregate["total_frames"],
            "id_switches": tracking_aggregate["tracker_id_switches"],
            "filtered_transient_noise": tracking_aggregate["filtered_transient_noise"],
            "valid_trajectory_coverage_pct": tracking_aggregate[
                "valid_trajectory_coverage_pct"
            ],
            "tracker_allocated_ids": tracking_aggregate["tracker_allocated_ids"],
            "tracker_confirmed_tracks": tracking_aggregate["tracker_confirmed_tracks"],
            "source": "experiments/run_ablation.py",
        }
    )
    return rows


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        mode = sys.argv[2]
        video_path = Path(sys.argv[3])
        model_path = Path(sys.argv[4])
        metrics_path = Path(sys.argv[5]) if sys.argv[5] else None
        if mode == "serial":
            result = serial_worker(video_path, model_path)
        elif mode in ("queue", "ring"):
            result = pipeline_worker(mode, video_path, model_path, metrics_path)
        else:
            raise ValueError(f"Unknown worker mode: {mode}")
        print(json.dumps(result, ensure_ascii=False))
        return

    videos = sorted(VIDEO_DIR.glob("*.mp4"), key=natural_key)
    if not videos:
        raise RuntimeError(f"No mp4 videos found in {VIDEO_DIR}")
    if not DEFAULT_MODEL.is_file():
        raise FileNotFoundError(f"Model not found: {DEFAULT_MODEL}")
    missing = [
        path.name
        for path in (ONNX_BENCHMARK_PATH, SERIAL_REFERENCE_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing required recorded CSV files: {missing}")

    schedule_per_video = {mode: {} for mode, _ in SCHEDULE_VARIANTS}
    with tempfile.TemporaryDirectory(prefix="endoscope_ablation_") as temp_dir:
        for mode, label in SCHEDULE_VARIANTS:
            for video_path in videos:
                print(
                    f"[ablation] running {mode} on {video_path.name}",
                    flush=True,
                )
                if mode == "serial":
                    run = run_serial_case(video_path, DEFAULT_MODEL)
                else:
                    run = run_pipeline_case(mode, video_path, DEFAULT_MODEL, temp_dir)
                schedule_per_video[mode][video_path.name] = run
                print(
                    f"[ablation] {mode:6s} {video_path.name}: "
                    f"captured={run['frames_captured']} inferred={run['frames_inferred']} "
                    f"avg_e2e_ms={run['avg_e2e_ms']:.3f} "
                    f"p99_ms={run['p99_e2e_ms']:.3f} "
                    f"fps={run['effective_fps']:.3f} "
                    f"peak_mem_mb={run['peak_mem_increment_mb']:.3f}",
                    flush=True,
                )

    schedule_aggregates = {
        mode: aggregate_schedule(schedule_per_video[mode])
        for mode, _ in SCHEDULE_VARIANTS
    }

    print("[ablation] running tracking strategy comparison", flush=True)
    tracking_per_video = run_tracking_ablation(videos, DEFAULT_MODEL)
    tracking_aggregate = aggregate_tracking(tracking_per_video)
    for name, item in tracking_per_video.items():
        print(
            f"[ablation] tracking {name}: frames={item['total_frames']} "
            f"raw_switches={item['raw_id_switches']} "
            f"tracker_switches={item['tracker_id_switches']} "
            f"allocated={item['tracker_allocated_ids']} "
            f"confirmed={item['tracker_confirmed_tracks']} "
            f"filtered_noise={item['filtered_transient_noise']} "
            f"coverage_pct={item['valid_trajectory_coverage_pct']:.3f}",
            flush=True,
        )

    legacy_row = load_legacy_serial_reference(SERIAL_REFERENCE_PATH)
    engine_rows = load_engine_benchmark(ONNX_BENCHMARK_PATH)
    summary_rows = build_summary_rows(
        videos,
        schedule_per_video,
        schedule_aggregates,
        legacy_row,
        engine_rows,
        tracking_per_video,
        tracking_aggregate,
    )
    write_summary_rows(summary_rows)
    report = render_report(
        videos,
        schedule_per_video,
        schedule_aggregates,
        legacy_row,
        engine_rows,
        tracking_per_video,
        tracking_aggregate,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"ablation summary csv: {SUMMARY_PATH}")
    print(f"ablation report md: {REPORT_PATH}")
    print(
        f"[ablation] serial/queue/ring avg_e2e_ms: "
        f"{schedule_aggregates['serial']['avg_e2e_ms']:.3f} / "
        f"{schedule_aggregates['queue']['avg_e2e_ms']:.3f} / "
        f"{schedule_aggregates['ring']['avg_e2e_ms']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
