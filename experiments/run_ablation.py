import csv
import gc
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from statistics import fmean


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.tracking_metrics import MODES, run_cases

EXPERIMENTS = PROJECT_ROOT / "experiments"
VIDEO_DIR = PROJECT_ROOT / "data/test_videos"
DEFAULT_MODEL = PROJECT_ROOT / "models/polyp_best.onnx"
SUMMARY_PATH = EXPERIMENTS / "ablation_summary.csv"
REPORT_PATH = EXPERIMENTS / "ablation_report.md"
ONNX_BENCHMARK_PATH = EXPERIMENTS / "onnx_benchmark.csv"
SERIAL_REFERENCE_PATH = EXPERIMENTS / "serial_metrics.csv"
CPP_CLI = PROJECT_ROOT / "cpp_engine" / "build" / "rt_engine_cli.exe"
TEST_FRAMES = {"101.mp4": 181, "102.mp4": 242, "103.mp4": 132, "117.mp4": 59}
CPP_COUNTERS = ("overwritten", "skipped", "result_overwritten", "result_skipped")

SCHEDULE_VARIANTS = (
    ("serial", "Serial Baseline"),
    ("queue", "Multi-Thread FIFO Queue"),
    ("ring", "Multi-Thread Overwrite Ring"),
    ("cpp_fifo", "C++20 Bounded FIFO"),
    ("cpp_ring", "C++20 Lock-Free Ring"),
)

P2_VARIANTS = {
    "Stage 2 off": ("--no-governor", "--no-stage2"),
    "Stage 2 async": ("--no-governor",),
    "PID 120 ms": ("--inject-infer-ms", "200"),
    "PID 240 ms": ("--latency-target-ms", "240", "--inject-infer-ms", "400"),
    "Mask replay": ("--no-governor",),
}
MASK_FIELDS = ("mask_bbox_area_pct", "mask_raw_area_pct", "mask_area_pct",
               "mask_eq_diameter_pct", "bbox_overestimation_pct", "circularity")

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
    "avg_e2e_result_ms",
    "active_ep",
    "avg_infer_ms",
    "p95_infer_ms",
    "p99_infer_ms",
    "io_binding",
    "io_binding_fallback",
    *CPP_COUNTERS,
    "reid_recoveries", "gallery_recoveries", "track_fragmentation", "primary_frames",
    "matched_id_switches", "matched_frames", "positive_frames", "matched_coverage_pct",
    "ttfd_ms", "ttfd_videos", "negative_frames", "negative_seconds", "false_events", "fpm",
    "avg_sweep_px_s", "caution_frames", "rapid_frames", "rapid_events",
    "avg_reid_ms", "max_reid_ms", "reid_over_budget_frames",
    "avg_pack_ms", "avg_message_bytes", "avg_ws_bytes",
    "avg_dispatch_ms", "p95_dispatch_ms",
    "stage2_runs", "mask_samples", *(f"avg_{key}" for key in MASK_FIELDS),
    "full_frames", "balanced_frames", "degraded_frames", "peak_window_ms", "governor_trace",
    "dice", "foreground_miou", "boundary_iou", "calibration_trials", "forceps_span_mm", "scale_mape_pct",
    "diameter_mae_mm", "area_mae_mm2", "dispatch_delta_ms", "avg_worker_ms", "calibrated_frames",
    "ep_requested", "ep_device_label", "ep_fallback", "depth_backend", "avg_relative_depth",
    "avg_calibrated_sweep_speed", "avg_axial_motion_score", "avg_depth_ms", "p95_depth_ms",
    "max_depth_ms", "depth_over_budget_frames", "rapid_frame_pct",
    "chaos_kind", "chaos_strength", "window_start", "window_end", "window_frames",
    "quality_bad_frames", "observed_frames", "window_positive_frames", "window_matched_frames",
    "window_filtered_noise", "window_negative_seconds", "window_false_events", "window_fpm",
    "synthetic_negative_seconds", "synthetic_false_events", "synthetic_fpm",
    "observed_recovery_frames", "same_id_recovery_frames", "gallery_recovery_frames", "quality_recovery_frames",
    "governor_pre", "governor_peak", "governor_final", "governor_recovery_frames",
    "core_p50_ms", "core_p95_ms", "core_p99_ms", "core_max_ms",
    "phi_p50_ms", "phi_p95_ms", "phi_p99_ms", "phi_max_ms", "phi_over_budget_frames",
    "phi_masked_regions", "hard_cases_mined", "hard_cases_dropped", "hard_case_errors",
    "cpu_pre_pct", "cpu_window_pct", "cpu_post_pct",
    "phase", "capability", "evidence", "limitations",
    "demuxer_backend", "hw_decode_active", "avg_demux_ms", "avg_media_decode_ms", "avg_sws_ms",
    "media_wall_ms", "video_encoder_backend", "record_bytes", "raw_record_bytes", "compression_ratio",
    "avg_encode_ms", "record_decoded_frames", "truncated_decoded_frames",
    "browser_raf_fps", "browser_video_fps", "browser_chart_hz", "browser_console_errors",
    "stream_codec_label", "stream_bitrate_kbps", "bandwidth_saved_pct", "sei_aligned_frames",
    "sei_alignment_pct", "rtp_packets_packetized", "rtp_overhead_pct", "stream_keyframes",
    "audio_backend_label", "audio_encoder_backend", "audio_sample_rate", "audio_samples",
    "audio_padding_samples", "audio_packets", "audio_decoded_samples", "audio_encode_ms",
    "av_sync_offset_mean_ms", "av_sync_abs_p95_ms", "av_sync_abs_max_ms",
    "cue_response_latency_ms", "acoustic_alerts_played", "voice_markers_count",
    "record_size_delta_bytes", "record_size_delta_pct", "mux_wall_ms",
    "clock_domain", "osd_enabled", "osd_compose_mean_ms", "osd_compose_p95_ms",
    "rtav_audio_bytes", "rtav_audio_overhead_pct", "detection_identical",
    "dicom_bytes", "dicom_width", "dicom_height", "browser_audio_initialized", "browser_dicom_download",
    "confirmed_frames", "confirmed_frame_coverage_pct", "pip_enabled", "pip_predicate_frames",
    "pip_predicate_coverage_pct", "coverage_basis", "osd_historical_mean_ms", "osd_historical_p95_ms",
    "osd_historical_mean_ratio", "osd_historical_p95_ratio", "stream_encode_mean_ms",
    "stream_encode_p95_ms", "rtp_packets_sent", "rtp_bytes_sent", "rtp_packets_received",
    "rtp_bytes_received", "rtp_packets_dropped", "rtp_send_errors", "rtp_sequence_gaps",
    "rtp_sequence_duplicates", "rtp_sequence_reordered", "rtp_loss_pct", "rtp_completed_frames",
    "rtp_payload_matched_frames", "rtp_receive_fps", "rtp_sei_frames", "ffmpeg_rtp_decoded_frames",
    "vad_noise_markers", "vad_speech_markers", "vad_legacy_energy_markers", "vad_false_marker_reduction_pct",
    "vad_noise_suppressed", "bandpass_rms_dbfs",
    "zero_crossing_rate", "working_set_mb", "worker_queue_high_water", "audio_capture_high_water",
    "audio_cue_high_water", "audio_marker_high_water", "browser_p12_details", "browser_health",
    "browser_offline_p12",
    "osd_simd_active", "osd_different_pixels", "osd_different_channels", "osd_max_channel_error",
    "osd_mean_absolute_channel_error", "osd_mean_speedup", "osd_p95_speedup", "pip_visible_frames",
    "async_media", "inference_publication_fps", "drained_input_fps", "publication_wall_ms",
    "drain_wall_ms", "drained_wall_ms", "inference_publication_speedup", "drained_input_speedup",
    "encode_queue_depth", "encode_queue_depth_peak_observed", "encode_dropped_frames", "async_encode_ms",
    "rtcp_sender_reports", "rtcp_receiver_reports", "rtcp_fraction_lost", "rtcp_jitter_ms",
    "abr_target_bitrate_kbps", "abr_minimum_bitrate_kbps", "abr_loss_triggered_down",
    "abr_zero_loss_triggered_up", "abr_fully_recovered", "rtcp_application_discarded_packets",
    "rtcp_impaired_phase_loss_pct", "rtcp_physical_udp_missing_packets",
)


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
    experiment = row.get("experiment", "")
    archived = experiment in {"p6", "p7", "architecture"} or re.fullmatch(r"av[0-9]+", experiment)
    for field in SUMMARY_FIELDS:
        value = row.get(field)
        # Keep separately archived measurements and qualitative evidence unchanged.
        if isinstance(value, str) or archived:
            formatted[field] = "" if value is None else str(value)
        elif field in (
            "frames_captured",
            "frames_inferred",
            "tracker_allocated_ids",
            "tracker_confirmed_tracks",
        ):
            formatted[field] = format_value(value, 0)
        elif field in ("val_map50", "avg_reid_ms", "max_reid_ms", "avg_dispatch_ms", "p95_dispatch_ms"):
            formatted[field] = format_value(value, 6)
        elif field in (
            "effective_fps",
            "avg_e2e_ms",
            "avg_e2e_result_ms",
            "p95_e2e_ms",
            "p99_e2e_ms",
            "max_e2e_ms",
            "stale_drop_pct",
            "peak_mem_increment_mb",
            "valid_trajectory_coverage_pct",
            "matched_coverage_pct", "ttfd_ms", "negative_seconds", "fpm", "avg_sweep_px_s",
            "avg_infer_ms",
            "p95_infer_ms",
            "p99_infer_ms", "peak_window_ms", *(f"avg_{key}" for key in MASK_FIELDS),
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
        summary = io.StringIO()
        with redirect_stdout(summary):
            run_pipeline(args)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    counts = re.search(
        rf"^\| {mode} \| (\d+) \| (\d+) \|", summary.getvalue(), re.MULTILINE
    )
    if not counts:
        raise RuntimeError(f"Missing Python pipeline counts: {summary.getvalue()}")
    return {
        "frames_captured": int(counts[1]),
        "frames_inferred": int(counts[2]),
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


def summarize_pipeline_run(
    mode, video_path, metrics_path, peak_mem_increment_mb, captured
):
    rows = read_csv_rows(metrics_path)
    if not rows:
        raise RuntimeError(f"Pipeline produced no rows: {metrics_path}")
    latencies = [float(row["e2e_freshness_ms"]) for row in rows]
    capture_values = [int(row["capture_ns"]) for row in rows]
    infer_done_values = [int(row["infer_done_ns"]) for row in rows]
    span_s = (max(infer_done_values) - min(capture_values)) / 1e9
    indices = [int(row["frame_index"]) for row in rows]
    if indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= captured:
        raise RuntimeError(f"Invalid result frame sequence: {metrics_path}")
    if not all(math.isfinite(value) and value >= 0 for value in latencies):
        raise RuntimeError(f"Invalid freshness latency: {metrics_path}")
    inferred = len(rows)
    if span_s <= 0:
        raise RuntimeError(f"Non-positive measured span: {metrics_path}")
    run = {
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
    if mode.startswith("cpp_"):
        result_ms = [float(row["e2e_result_ms"]) for row in rows]
        if any(
            not math.isfinite(end) or end < start
            for start, end in zip(latencies, result_ms)
        ):
            raise RuntimeError(f"Invalid result latency: {metrics_path}")
        run["avg_e2e_result_ms"] = sum(result_ms) / inferred
    return run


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
    run = summarize_pipeline_run(
        mode,
        video_path,
        metrics_path,
        float(worker_result["peak_mem_increment_mb"]),
        worker_result["frames_captured"],
    )
    if run["frames_inferred"] != worker_result["frames_inferred"]:
        raise RuntimeError(f"Python and CSV counts differ for {mode} {video_path.name}")
    return run


def run_cpp_case(mode, video_path, model_path, workdir, extra_args=()):
    prefix = Path(workdir) / f"{video_path.stem}_{mode}"
    metrics = prefix.with_suffix(".csv")
    completed = subprocess.run(
        [
            str(CPP_CLI),
            "--mode",
            mode.removeprefix("cpp_"),
            "--model",
            str(model_path),
            "--video",
            str(video_path),
            "--capacity",
            "4",
            "--warmup",
            "3",
            "--metrics",
            str(metrics),
            "--trace",
            str(prefix.with_suffix(".json")),
            *(() if "--case-store" in extra_args else ("--case-store", str(prefix.with_suffix(".jsonl")))),
            *extra_args,
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if completed.returncode:
        raise RuntimeError(
            f"{mode} {video_path.name} exited {completed.returncode}: {completed.stderr}"
        )
    if "Stage 2:" in completed.stderr:
        raise RuntimeError(completed.stderr)
    counts = {
        key: int(value)
        for key, value in re.findall(r"\b(\w+)=(\d+)(?=\s|$)", completed.stdout)
    }
    if not {"captured", "inferred", *CPP_COUNTERS}.issubset(counts):
        raise RuntimeError(
            f"Missing CLI counters for {prefix.name}: {completed.stdout}"
        )
    run = summarize_pipeline_run(mode, video_path, metrics, None, counts["captured"])
    if counts["inferred"] != run["frames_inferred"]:
        raise RuntimeError(f"CLI and CSV result counts differ for {prefix.name}")
    run.update({key: counts[key] for key in CPP_COUNTERS})
    if extra_args:
        run["frames"] = read_csv_rows(metrics)
        for line in completed.stdout.splitlines():
            if line.startswith(("AV13 ", "AV14 ", "AV15 ", "AV16 ", "AV17 ", "AV18 ", "AV19 ")):
                run[line[:4].lower()] = json.loads(line[5:])
        if "av15" in run:
            run["pipeline_wall_s"] = float(re.search(r"\bpipeline_wall_s=([\d.]+)", completed.stdout)[1])
        # The CLI includes a possible dropped prefix before the first result.
        run["effective_fps"] = float(re.search(r"effective_fps=([\d.]+)", completed.stdout)[1])
        run["span_s"] = run["frames_inferred"] / run["effective_fps"]
    return run


def aggregate_schedule(per_video):
    runs = list(per_video.values())
    latencies = [value for run in runs for value in run["e2e_ms"]]
    captured = sum(run["frames_captured"] for run in runs)
    inferred = sum(run["frames_inferred"] for run in runs)
    span_s = sum(run["span_s"] for run in runs)
    result = {
        "frames_captured": captured,
        "frames_inferred": inferred,
        "effective_fps": inferred / span_s if span_s > 0 else 0.0,
        "avg_e2e_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_e2e_ms": percentile(latencies, 95),
        "p99_e2e_ms": percentile(latencies, 99),
        "max_e2e_ms": max(latencies) if latencies else None,
        "stale_drop_pct": (captured - inferred) / captured * 100.0 if captured else 0.0,
        "peak_mem_increment_mb": max(
            (
                run["peak_mem_increment_mb"]
                for run in runs
                if run["peak_mem_increment_mb"] is not None
            ),
            default=None,
        ),
    }
    if runs and "avg_e2e_result_ms" in runs[0]:
        result["avg_e2e_result_ms"] = (
            sum(run["avg_e2e_result_ms"] * run["frames_inferred"] for run in runs)
            / inferred
        )
        result.update({key: sum(run[key] for run in runs) for key in CPP_COUNTERS})
    return result


def p2_stats(clips):
    samples = {}
    levels = []
    transitions = []
    runs = 0
    peak = 0.0
    for video, frames in clips.items():
        previous = None
        runs += int(frames[-1]["stage2_runs"])
        for frame in frames:
            level = int(frame["governor_level"])
            levels.append(level)
            peak = max(peak, float(frame["window_ms"]))
            if level != previous:
                transitions.append(f"{level}@{frame['frame_index']}")
                previous = level
            if frame["mask_frame_index"]:
                if frame["mask_track_id"] != frame["primary_track_id"] or level == 2:
                    raise RuntimeError(f"Mismatched mask: {video} frame {frame['frame_index']}")
                samples[video, frame["mask_track_id"], frame["mask_frame_index"]] = frame
    return {
        "stage2_runs": runs, "mask_samples": len(samples),
        "full_frames": levels.count(0), "balanced_frames": levels.count(1),
        "degraded_frames": levels.count(2), "peak_window_ms": peak,
        "governor_trace": " ".join(transitions) if len(clips) == 1 else None,
        **{f"avg_{key}": fmean(float(r[key]) for r in samples.values()) if samples else None
           for key in MASK_FIELDS},
    }


def run_p2(videos, variants=P2_VARIANTS):
    model = DEFAULT_MODEL.with_name("polyp_best_int8_qdq.onnx")
    trials = {variant: {} for variant in variants}
    with tempfile.TemporaryDirectory(prefix="endoscope_p2_") as work:
        for i, video in enumerate(videos):
            order = list(trials)
            if i % 2:
                order[:2] = reversed(order[:2])
            for variant in order:
                print(f"[P2] {video.name}: {variant}", flush=True)
                args = ("--ep", "cpu", "--threads", "4", *P2_VARIANTS[variant])
                mode = "cpp_fifo" if variant == "Mask replay" else "cpp_ring"
                run = run_cpp_case(mode, video, model, work, args)
                if mode == "cpp_fifo" and run["frames_inferred"] != TEST_FRAMES[video.name]:
                    raise RuntimeError(f"Incomplete mask replay: {video.name}")
                if run["frames_captured"] != TEST_FRAMES[video.name] or any(
                    r["io_binding"] != "1" or r["active_ep"] != "CPUExecutionProvider"
                    for r in run["frames"]
                ):
                    raise RuntimeError(f"Invalid P2 run: {video.name} {variant}")
                print(f"  results={run['frames_inferred']} E2E={run['avg_e2e_result_ms']:.3f} "
                      f"runs={run['frames'][-1]['stage2_runs']}", flush=True)
                trials[variant][video.name] = run
    rows = []
    for variant, cases in trials.items():
        for name, run in [*cases.items(), ("all_4", aggregate_schedule(cases))]:
            clips = {k: v["frames"] for k, v in cases.items() if name in ("all_4", k)}
            if variant == "Mask replay":
                times = [float(frame["stage2_dispatch_ms"]) for frames in clips.values() for frame in frames]
                run.update(avg_dispatch_ms=fmean(times), p95_dispatch_ms=percentile(times, 95))
            # Frame dictionaries and latency vectors are aggregation inputs, not CSV cells.
            metrics = {key: value for key, value in run.items() if key in SUMMARY_FIELDS}
            rows.append({**metrics, **p2_stats(clips), "experiment": "p2", "variant": variant,
                         "video": name, "scope": "aggregate" if name == "all_4" else "video",
                         "active_ep": "CPUExecutionProvider", "io_binding": 1, "io_binding_fallback": 0,
                         "source": "rt_engine_cli / Static QDQ INT8"})
    if not any(r["mask_samples"] for r in rows if r["variant"] in ("Stage 2 async", "Mask replay")):
        raise RuntimeError("No valid P2 masks returned")
    return rows


def mask_table(rows, variant):
    return markdown_table(
        ["Video", "Samples", "Box %", "Mask %", "Mask EMA %", "Diameter %", "Excess %", "Circularity"],
        [[r["video"], r["mask_samples"], *(format_value(r[f"avg_{k}"]) or "N/A" for k in MASK_FIELDS)]
         for r in rows if r["variant"] == variant],
    )


def replay_report(rows):
    replay = next(r for r in rows if r["variant"] == "Mask replay" and r["scope"] == "aggregate")
    return f"""### 7.1 No-drop mask replay

Use `--mode fifo --no-governor` with the same detector and thread count. All {replay['frames_inferred']} frames reach the tracker. This run measures morphology and dispatch, not ring latency. The worker completed {replay['stage2_runs']} refinements by final publication. Stage 1 spent a mean of {replay['avg_dispatch_ms']:.6f} ms (P95 {replay['p95_dispatch_ms']:.6f} ms) per result in the refiner call, including non-trigger frames. This covers lookup, any crop copy and submission, not background computation or its CPU contention.

{mask_table(rows, 'Mask replay')}"""


def p2_report(rows):
    totals = [r for r in rows if r["scope"] == "aggregate" and r["variant"] != "Mask replay"]
    off, on = totals[:2]
    performance = markdown_table(
        ["Variant", "Source / results", "Freshness ms", "Result E2E ms", "Effective FPS",
         "Stage 2 runs", "Full / balanced / degraded"],
        [[r["variant"], f"{r['frames_captured']} / {r['frames_inferred']}", format_value(r["avg_e2e_ms"]),
          format_value(r["avg_e2e_result_ms"]), format_value(r["effective_fps"]), r["stage2_runs"],
          f"{r['full_frames']} / {r['balanced_frames']} / {r['degraded_frames']}"] for r in totals],
    )
    masks = mask_table(rows, on["variant"])
    stress = markdown_table(
        ["Target", "Video", "Peak window ms", "Level @ source frame"],
        [[r["variant"], r["video"], format_value(r["peak_window_ms"]), r["governor_trace"]]
         for r in rows if r["scope"] == "video" and r["variant"].startswith("PID")],
    )
    return f"""## 7. P2 asynchronous ROI and load control

`python experiments/run_ablation.py --p2-only` runs each clip sequentially using the CPU ring, four ORT threads, Static QDQ INT8 and IoBinding. Off and async alternate order by video. Both lock the flow budget at 80 points with `--no-governor`. Only off sets `--no-stage2`.

{performance}

Async minus off: {on['avg_e2e_result_ms'] - off['avg_e2e_result_ms']:+.3f} ms result E2E, {on['effective_fps'] - off['effective_fps']:+.3f} FPS. Result time includes tracking, ROI copy and result lookup, not waiting for segmentation. FPS uses summed first-capture to last-inference spans. Ring drops can change the frame mix. One pass per condition cannot establish zero overhead or a speedup.

{masks}

Deduplicate by video, track and mask source frame. Count only valid masks merged before the last publication. Runs also include completed attempts with no valid component. Box and raw mask use the same clipped pixel box and FOV; excess averages 100 × (box - mask) / box per pair, not the ratio of means. Area EMA uses alpha 0.3. Diameter is relative to the FOV diagonal. Circularity uses the full external perimeter. The built-in color estimate is not a pixel annotation or a clinical measurement.

{stress}

Sleep inside inference calls 4 through 8 (one-based): 200 ms at the default 120 ms target, 400 ms at 240 ms to test recovery with extra headroom. This models delayed service, not extra CPU work. Trace entries are level changes at zero-based source frames. Levels 0/1/2 use strides 3/8/paused and 80/40/40 flow points. Decisions apply to the next result. Recovery needs six consecutive window means below 80% of target per step without excess drops. A clip ending above zero did not fully recover by EOF.

{replay_report(rows)}"""


def refresh_p2(rows):
    report = REPORT_PATH.read_text(encoding="utf-8")
    end = report.index("## 8. P4") if "## 8. P4" in report else report.index("## Engineering Limits")
    start = report.find("## 7. P2")
    section = p2_report(rows)
    report = report[:end if start < 0 else start] + section + "\n\n" + report[end:]
    _append_measurements(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(section, flush=True)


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
                "val_map50": (
                    float(row["Val mAP50"])
                    if row.get("Val mAP50", "").strip()
                    else None
                ),
                "id_switches": None,
                "filtered_transient_noise": None,
                "valid_trajectory_coverage_pct": None,
                "active_ep": row.get("ONNX Runtime Provider") or None,
                "avg_infer_ms": (
                    float(row["Pure Avg Latency ms"])
                    if row.get("Pure Avg Latency ms", "").strip()
                    else None
                ),
                "p95_infer_ms": None,
                "p99_infer_ms": (
                    float(row["Pure P99 Latency ms"])
                    if row.get("Pure P99 Latency ms", "").strip()
                    else None
                ),
                "io_binding": None,
                "io_binding_fallback": None,
                "source": "experiments/onnx_benchmark.csv",
            }
        )
    return results


def run_tracking_ablation(videos, model_path):
    with tempfile.TemporaryDirectory(prefix="endoscope_replay_") as temp_dir:
        rows = run_cases(videos, model_path, TEST_FRAMES, temp_dir)
    print(tracking_report(rows), flush=True)
    return rows


def refresh_tracking(rows):
    report = REPORT_PATH.read_text(encoding="utf-8")
    start = report.index("## 3. Cross-Frame Tracking")
    end = report.index("## 4.", start)
    report = report[:start] + tracking_report(rows) + "\n\n" + report[end:]
    _append_measurements(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")


def write_summary_rows(rows):
    rows = list(rows)
    # A later independently measured experiment may add columns before this
    # runner knows about them. Never silently discard archived measurements.
    fields = list(SUMMARY_FIELDS)
    known = set(fields)
    for row in rows:
        for field in row:
            if field not in known:
                fields.append(field)
                known.add(field)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **format_summary_row(row)})


def _append_measurements(rows, *, archive=False):
    """Compare reruns at CSV precision and AV publications by source."""
    prior = read_csv_rows(SUMMARY_PATH) if SUMMARY_PATH.exists() else []
    experiments = {row["experiment"] for row in rows}

    def identity(row):
        if archive:
            fields = ("experiment", "source", "scope")
            if row["experiment"] != "av12":
                fields += ("variant", "video")
            if row["experiment"] == "av17":
                fields += ("scene", "trial")
            return tuple(row.get(field, "") for field in fields)
        return frozenset((key, str(value)) for key, value in row.items() if value not in (None, ""))

    seen = {identity(row) for row in prior if row["experiment"] in experiments}
    additions = []
    for row in rows:
        formatted = {**row, **format_summary_row(row)}
        key = identity(formatted)
        if key not in seen:
            additions.append(formatted)
            seen.add(key)
    if not additions:
        return len(prior)
    if not prior or any(not row.keys() <= prior[0].keys() for row in additions):
        # Only a schema extension needs a new header and empty cells for older rows.
        write_summary_rows(prior + additions)
    else:
        with SUMMARY_PATH.open("a+b") as handle:
            handle.seek(-1, os.SEEK_END)
            separator = "" if handle.read(1) in (b"\n", b"\r") else "\n"
            with io.TextIOWrapper(handle, encoding="utf-8", newline="") as text:
                text.write(separator)
                csv.DictWriter(text, fieldnames=list(prior[0]), lineterminator="\n").writerows(additions)
    return len(prior) + len(additions)


def _av_section(document, number, marker):
    """Locate one AV section even when intermediate publications are absent."""
    end = document.index(marker)
    start = None
    for heading in re.finditer(r"^#{2,3} [\d.]+ AV-(\d+)\b", document, re.MULTILINE):
        if heading.start() >= end:
            break
        current = int(heading[1])
        if current == number:
            start = heading.start()
        elif current > number:
            end = heading.start()
            break
    return end if start is None else start, end


def refresh_av6(archive_path):
    """Publish only completed, successful formal observations; never rerun work."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    if (result.get("experiment") != "av6" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or not result.get("checks")
            or any(value is not True for value in result["checks"].values())):
        raise ValueError("AV6 publication requires the successful formal 242-frame archive")
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    osd, inference, rtcp = result["osd"], result["inference"], result["rtcp"]
    common = {"experiment": "av6", "video": "102.mp4", "frames_captured": 242,
              "frames_inferred": 242, "source": source, "phase": "AV6"}
    rows = []
    for variant, prefix, active in (("Scalar HUD + PiP", "scalar", False),
                                    ("SIMD HUD + PiP", "simd", bool(osd["simd_active"]))):
        rows.append({**common, "variant": variant, "scope": "paired-osd",
                     "osd_simd_active": active, "osd_compose_mean_ms": osd[prefix + "_mean_ms"],
                     "osd_compose_p95_ms": osd[prefix + "_p95_ms"], "pip_visible_frames": osd["pip_visible_frames"],
                     "osd_different_pixels": osd["different_pixels"], "osd_different_channels": osd["different_channels"],
                     "osd_max_channel_error": osd["max_channel_error"],
                     "osd_mean_absolute_channel_error": osd["mean_absolute_channel_error"],
                     "osd_mean_speedup": osd["mean_speedup"], "osd_p95_speedup": osd["p95_speedup"],
                     "coverage_basis": "Actual native PiP diagnostics, visible on both paired paths",
                     "limitations": "Real decoded source pixels, deterministic diagnostic overlays; no detection accuracy claim. Alternating order, single paired pass, clone/cache construction included."})
    for name, run in inference.items():
        rows.append({**common, "variant": name + " real inference + H264", "scope": "inference-throughput",
                     "effective_fps": run["inference_publication_fps"], "avg_infer_ms": run["infer_mean_ms"],
                     "async_media": run["async_media"], "stream_codec_label": run["final_stream"]["stream_codec_label"],
                     **{key: run[key] for key in ("inference_publication_fps", "drained_input_fps", "publication_wall_ms",
                                                 "drain_wall_ms", "drained_wall_ms")},
                     "encode_queue_depth_peak_observed": run["queue_depth_peak_observed"],
                     **{key: run["final_p13"][key] for key in ("encode_queue_depth", "encode_dropped_frames", "async_encode_ms")},
                     "inference_publication_speedup": result["inference_publication_speedup"],
                     "drained_input_speedup": result["drained_input_speedup"],
                     "limitations": "One sync then async CPU2 QDQ run; publication FPS is not delivered encoded FPS. Startup excluded, media drain/drops reported separately."})
    last = rtcp["timeline"][-1]
    loss_sample = next(sample for sample in rtcp["timeline"]
                       if sample["abr_target_bitrate_kbps"] == rtcp["minimum_target_kbps"])
    for variant, sample in (("Receiver application discard nominal 15%", loss_sample),
                            ("Receiver accepts all, ABR recovery", last)):
        rows.append({**common, "variant": variant, "scope": "rtcp-loopback",
                     "rtcp_sender_reports": rtcp["sender_reports_received"],
                     "rtcp_receiver_reports": sample["rtcp_rr_received"],
                     "rtcp_fraction_lost": sample["rtcp_fraction_lost"], "rtcp_jitter_ms": sample["rtcp_jitter_ms"],
                     "abr_target_bitrate_kbps": sample["abr_target_bitrate_kbps"],
                     "abr_minimum_bitrate_kbps": rtcp["minimum_target_kbps"],
                     "abr_loss_triggered_down": rtcp["loss_triggered_down"],
                     "abr_zero_loss_triggered_up": rtcp["zero_loss_triggered_up"],
                     "abr_fully_recovered": rtcp["fully_recovered_to_1200"],
                     "rtcp_application_discarded_packets": rtcp["application_discarded_packets"],
                     "rtcp_impaired_phase_loss_pct": rtcp["impaired_phase_loss_pct"],
                     "rtcp_physical_udp_missing_packets": rtcp["physical_udp_missing_packets"],
                     "rtp_packets_sent": last["rtp_packets_sent"], "rtp_packets_received": rtcp["udp_packets_received"],
                     "limitations": "Real SR/RR UDP, real H264 encoder; deterministic receiver discard, not physical network loss. Full per-frame targets and every RR retained in JSON."})
    _append_measurements(rows, archive=True)

    def number(value):
        return f"{value:.6f}"
    sync, asynchronous = inference["sync"], inference["async"]
    changes, previous = [], 1200
    for sample in rtcp["timeline"]:
        target = sample["abr_target_bitrate_kbps"]
        if target != previous:
            changes.append(f"f{sample['frame_index']}@{sample['elapsed_ms']:.1f}ms: {previous}→{target}")
            previous = target
    section = f"""## 18. AV-6 / P13 paired SIMD OSD, asynchronous media and RTCP ABR

Source: [`{archive_path.name}`]({archive_path.relative_to(EXPERIMENTS).as_posix()}). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av6.py`; use `--frames N` only for narrow checks. The formal pass uses all 242 frames of `102.mp4` at {osd['width']} × {osd['height']}. Both OSD paths receive identical real decoded BGR and deterministic diagnostic tracks/telemetry, with full HUD, contour, radar and PiP actually visible on {osd['pip_visible_frames']} frames. These overlays are explicitly not detector predictions. Scalar/SIMD order alternates per frame; timing includes independent output cloning and first-use cache construction, excludes decode, comparison and encoding. No historical timing is treated as a paired baseline.

| Paired OSD measurement | Scalar | SIMD |
|---|---:|---:|
| Mean, ms/frame | {number(osd['scalar_mean_ms'])} | {number(osd['simd_mean_ms'])} |
| P95, ms/frame | {number(osd['scalar_p95_ms'])} | {number(osd['simd_p95_ms'])} |
| Scalar/SIMD time ratio, mean / P95 | — | {number(osd['mean_speedup'])} / {number(osd['p95_speedup'])} |

Different pixels / channels: **{osd['different_pixels']} / {osd['different_channels']}** across {osd['compared_channels']} compared channels; maximum channel error **{osd['max_channel_error']}**, mean absolute channel error **{number(osd['mean_absolute_channel_error'])}**. Actual SIMD dispatch: **{bool(osd['simd_active'])}**. SIMD mean below 1 ms: **{osd['simd_mean_ms'] < 1}**. This is a measured host result, not a worst-case deadline.

| Actual QDQ inference + H264, CPU two threads, HUD/PiP | Synchronous | Asynchronous |
|---|---:|---:|
| Frames inferred | {sync['frames_inferred']} | {asynchronous['frames_inferred']} |
| Inference publication FPS | {number(sync['inference_publication_fps'])} | {number(asynchronous['inference_publication_fps'])} |
| Input FPS including media drain | {number(sync['drained_input_fps'])} | {number(asynchronous['drained_input_fps'])} |
| Publication wall / stop-drain wall, ms | {number(sync['publication_wall_ms'])} / {number(sync['drain_wall_ms'])} | {number(asynchronous['publication_wall_ms'])} / {number(asynchronous['drain_wall_ms'])} |
| Final pending queue / overwritten media frames | {sync['final_p13']['encode_queue_depth']} / {sync['final_p13']['encode_dropped_frames']} | {asynchronous['final_p13']['encode_queue_depth']} / {asynchronous['final_p13']['encode_dropped_frames']} |
| Actual encoder | {sync['final_stream']['stream_codec_label']} | {asynchronous['final_stream']['stream_codec_label']} |

Async/sync publication throughput ratio **{number(result['inference_publication_speedup'])}**, drained input throughput ratio **{number(result['drained_input_speedup'])}**. Model construction/startup excluded. `step()` preserves output-drained legacy behavior; `step_async()` waits for inference publication only. Media jobs own cloned pixels and same-frame metadata; a fixed four-pending-job overwrite queue favors freshness and stop/EOF drains accepted work. Publication FPS is not delivered encode FPS; discarded media is not silently counted as output. One sync-then-async sequential pair cannot isolate host-load/order effects or prove a statistical speedup.

The separate network pass uses actual production H264 encoding and localhost UDP SR + SDES/CNAME / RR + SDES/CNAME. First eight AUs deliberately discard three of every twenty arriving RTP packets at the receiver; later AUs accept every datagram. RR loss and RFC3550 arrival jitter are computed from the actual receiver, not injected statistics. Measured impaired-phase application loss: **{number(rtcp['impaired_phase_loss_pct'])}%**. Physical UDP missing packets: **{rtcp['physical_udp_missing_packets']}**; application-discarded packets: **{rtcp['application_discarded_packets']}**. Sender reports received / receiver reports sent / consumed: **{rtcp['sender_reports_received']} / {rtcp['receiver_reports_sent']} / {last['rtcp_rr_received']}**. Production target: **1200 → {rtcp['minimum_target_kbps']} → {last['abr_target_bitrate_kbps']} kbps**; full recovery: **{rtcp['fully_recovered_to_1200']}**. RR loss is quantized to 1/256. Every per-frame applied/target bitrate, report loss/jitter, SR NTP/RTP mapping and RR is archived.

Observed target-change timeline: {'; '.join(changes)}.

The encoder applies each changed target to the next frame using a safe zero-delay reopen/IDR. This is local application-level controlled impairment, not WAN congestion-control validation or physical network-loss emulation. Objective acceptance flags are retained in JSON; no browser, medical-device, clinical, remote capacity or hard-real-time claim follows from these timings. All 173 pre-AV6 CSV rows remain unchanged; each new archive adds six independent AV6 rows and republishing the same archive is idempotent.
"""
    report = REPORT_PATH.read_text(encoding="utf-8")
    start, end = _av_section(report, 6, "## Engineering Limits")
    report = report[:start] + section + "\n" + report[end:]
    REPORT_PATH.write_text(report, encoding="utf-8")
    readme_path = PROJECT_ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    start, end = _av_section(readme, 6, "## 3. 消融实验与传输实测")
    readme_section = f"""### 2.11 AV-6 / P13 SIMD OSD、异步媒体与 RTCP 自适应码率

OSD 按 CPU 与操作系统实际 AVX2 能力选择向量混合和 PiP 纵向插值；`--osd-simd off` 保留标量对照。`--async-media on|off` 控制有界媒体工作线程，默认开启；四个待处理槽位满时覆盖最旧任务，`encode_dropped_frames` 如实累计，停止/EOF 排空。任务拥有独立 BGR、音频及同帧追踪/遥测，不借用可复用推理 arena。旧 `step()` 保持编码完成语义，新增 `step_async()` 只等待推理结果发布；发布 FPS 不等于编码交付 FPS。

`--rtcp-port N` 是本地 RTCP 绑定端口，0 默认 RTP 目标端口加一；SR 发送到远端 RTP 端口加一，同机接收器需显式使用不同本地端口。真实 SR/SDES 和 RR 驱动码率：连续两份高丢包/抖动报告降档，连续八份低丢包低抖动报告增加 50 kbps，范围 450–1200 kbps。编码器下一帧安全重开并发 IDR。P13 独立追加 SIMD、RTCP/ABR 与媒体队列遥测，旧 ABI 不变。

实测归档：[{archive_path.name}]({source})。同一 `102.mp4` 全 242 帧配对、诊断 HUD/轮廓/雷达与实际可见 PiP：标量 OSD 均值/P95 **{number(osd['scalar_mean_ms'])} / {number(osd['scalar_p95_ms'])} ms**，SIMD **{number(osd['simd_mean_ms'])} / {number(osd['simd_p95_ms'])} ms**，配对耗时比 **{number(osd['mean_speedup'])} / {number(osd['p95_speedup'])}**；差异像素 **{osd['different_pixels']}**，最大通道误差 **{osd['max_channel_error']}**。这组叠加是显式诊断输入，不是检测结果准确性评估；实际 CPU 两线程 QDQ 推理另测。

真实同步/异步推理发布吞吐 **{number(sync['inference_publication_fps'])} / {number(asynchronous['inference_publication_fps'])} FPS**，含媒体排空的输入吞吐 **{number(sync['drained_input_fps'])} / {number(asynchronous['drained_input_fps'])} FPS**，最终媒体丢弃 **{sync['final_p13']['encode_dropped_frames']} / {asynchronous['final_p13']['encode_dropped_frames']} 帧**。单次顺序对照，不能当作统计性加速保证。

独立真实 UDP 接收器在前八个 AU 按每二十包丢弃三包，随后全部接受：实测应用层丢弃 **{number(rtcp['impaired_phase_loss_pct'])}%**、非主动 UDP 缺失 **{rtcp['physical_udp_missing_packets']} 包**，SR/RR **{rtcp['sender_reports_received']} / {rtcp['receiver_reports_sent']}**，生产码率目标 **1200 → {rtcp['minimum_target_kbps']} → {last['abr_target_bitrate_kbps']} kbps**。完整逐帧码率/丢包/抖动时间线与每份 SR/RR 均在归档；这是本机应用层受控丢弃，不是 WAN 网络或临床验证。

```bash
.venv/Scripts/python.exe experiments/benchmark_av6.py --frames 4
.venv/Scripts/python.exe experiments/benchmark_av6.py --publish
```

默认全 242 帧只在构建与测试结束后运行；`--frames` 用于短检查。实验自动清理临时 JSON/SDP、UDP socket 与接收线程，沿用 `experiments/av6_<UTC>.json` 独占归档约定。已有 `experiments/results/` 时归档到该目录。`--publish` 仅在正式观测全部通过时追加六条 CSV 并刷新本节和报告，原 173 条历史记录及原始精度保留；也可用 `run_ablation.py --av6-archive PATH` 从既有成功归档发布而不重跑。

"""
    readme_path.write_text(readme[:start] + readme_section + readme[end:], encoding="utf-8")
    print(f"Published AV6 observations from {source}", flush=True)


def refresh_av7(archive_path):
    """Append measured AV7 rows idempotently; preserve all historical field strings."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    if (result.get("experiment") != "av7" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or not result.get("checks")
            or any(value is not True for value in result["checks"].values())):
        raise ValueError("AV7 publication requires the successful formal 242-frame archive")
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    kernels, network = result["kernels"], result["rtsp"]
    common = {"experiment": "av7", "video": "102.mp4", "frames_captured": 242,
              "frames_inferred": 242, "phase": "AV7", "source": source}
    rows = []
    for variant, prefix in (("Reusable HUD + lesion PiP", "osd"),
                            ("Reusable HUD + lesion + auxiliary PiP", "dual_osd")):
        rows.append({**common, "variant": variant, "scope": "warmed-osd",
                     "osd_compose_mean_ms": kernels[prefix + "_mean_ms"],
                     "osd_compose_p95_ms": kernels[prefix + "_p95_ms"],
                     "limitations": result["osd_boundary"]})
    for variant, key in (("BT601 scalar", "scalar"), ("BT601 AVX2", "avx2"), ("FFmpeg swscale", "sws")):
        rows.append({**common, "variant": variant, "scope": "paired-yuv420p-bgr24",
                     "color_convert_mean_ms": kernels[key + "_mean_ms"],
                     "color_scalar_avx2_speedup": kernels["scalar_avx2_speedup"],
                     "color_sws_avx2_speedup": kernels["sws_avx2_speedup"],
                     "color_max_channel_error": kernels["max_channel_error"],
                     "yuv_simd_active": kernels["yuv_simd_active"],
                     "limitations": "Identical decoded YUV420P planes; scalar/AVX2 exact fixed-point reference. swscale may use different rounding; performance advantage is not assumed."})
    rows.append({**common, "variant": "FFmpeg RTSP UDP H264 + SEI", "scope": "rtsp-loopback",
                 **{key: network[key] for key in ("decoded_h264_frames", "sei_frames", "received_bytes",
                    "aux_stream_observed", "log_entries", "log_dropped_entries", "log_queue_high_water")},
                 "limitations": network["boundary"]})
    _append_measurements(rows, archive=True)
    table = markdown_table(["Measurement", "AV7 observed"], [
        ["Warmed HUD + lesion PiP mean / P95, ms", f"{kernels['osd_mean_ms']:.6f} / {kernels['osd_p95_ms']:.6f}"],
        ["Warmed HUD + dual PiP mean / P95, ms", f"{kernels['dual_osd_mean_ms']:.6f} / {kernels['dual_osd_p95_ms']:.6f}"],
        ["YUV420P scalar / swscale / AVX2 mean, ms", f"{kernels['scalar_mean_ms']:.6f} / {kernels['sws_mean_ms']:.6f} / {kernels['avx2_mean_ms']:.6f}"],
        ["Scalar / AVX2 and swscale / AVX2 time ratio", f"{kernels['scalar_avx2_speedup']:.6f} / {kernels['sws_avx2_speedup']:.6f}"],
        ["Scalar / AVX2 max channel error, LSB", kernels['max_channel_error']],
        ["RTSP client decoded H264 / UUID SEI frames", f"{network['decoded_h264_frames']} / {network['sei_frames']}"],
        ["Async log records / dropped / high-water", f"{network['log_entries']} / {network['log_dropped_entries']} / {network['log_queue_high_water']}"],
    ])
    status = result["targets"]
    section = f"""## 19. AV-7 / P14 embedded RTSP, reusable OSD, AVX2 color and auxiliary PiP

Source: [{archive_path.name}]({archive_path.relative_to(EXPERIMENTS).as_posix()}). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av7.py --publish`; `--frames 4` is only a narrow check.

{table}

{result['osd_boundary']}

Mean / P95 below 1 ms: **{status['osd_mean_below_1ms']} / {status['osd_p95_below_1ms']}**. P95 below historical AV6 1.111 ms: **{status['p95_below_historical_av6_1_111ms']}**. AV6 included independent output allocation and first-use cache construction; AV7 uses warmed `render_into`, so the historical difference is not a paired speedup or hard-real-time deadline. Native tests separately count warmed OpenCV allocations. All color timings are paired on actual decoded planes; swscale is an optimized reference, not assumed slower.

RTSP uses bounded nonblocking TCP control and client-specific RTP/RTCP UDP sockets. The independent local FFmpeg client negotiates OPTIONS/DESCRIBE/SETUP/PLAY and exits through TEARDOWN; ffprobe decodes the received H264 while UUID SEI frame order and P14 fields are checked. Initial SPS/PPS priming and client bootstrap are excluded from the requested {network['requested_client_frames']} received frames. Auxiliary stream actually observed: **{network['aux_stream_observed']}**. {network['boundary']}

`RtTelemetryP14` is 1176 bytes with the unchanged 1136-byte P13 prefix. Native/Python health and online/offline HTML/SR JSON expose RTSP, auxiliary, color dispatch and log counters. JSON SR remains research semantics, not a clinical DICOM-SR conformance claim. MiniDump tests write diagnostics on demand and check MDMP without crashing. Crash dumps may contain process memory: keep them local, access-controlled and out of version control. No WAN, clinical, crash recovery, zero-allocation encoder or full-pipeline allocation claim follows from this experiment. All 179 pre-AV7 CSV rows and original field precision are preserved; each unique formal archive adds six rows idempotently.
"""
    report = REPORT_PATH.read_text(encoding="utf-8")
    start, end = _av_section(report, 7, "## Engineering Limits")
    REPORT_PATH.write_text(report[:start] + section + "\n" + report[end:], encoding="utf-8")
    readme_path = PROJECT_ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    start, end = _av_section(readme, 7, "## 3. 消融实验与传输实测")
    introduction = f"""### 2.12 AV-7 / P14 RTSP 拉流、零分配 OSD、AVX2 色彩与双路 PiP

`--rtsp-port 8554` 开启默认关闭的 `/live` RTSP/1.0 服务，支持 OPTIONS、DESCRIBE、SETUP、PLAY、TEARDOWN；SDP 使用最新真实 SPS/PPS。每个客户端协商独立 RTP/RTCP UDP 端口，首帧等待新 IDR；断连释放会话。最多 16 个客户端、有界请求/响应和非阻塞发送。仅 IPv4 单播 UDP 媒体，不实现 RTP-over-RTSP/TCP、认证、TLS、音频或公网防护；仅在可信网络/本机使用。没有播放器按需鉴权，不能直接暴露至公网。

`--yuv-simd on|off` 控制 BT.601 limited-range YUV420P 的 16 像素 AVX2 定点内核；未标记矩阵/范围沿用 swscale 的 BT.601 limited 默认，检查 CPU/OS 能力后分派，非匹配色彩矩阵/范围/像素格式保留 swscale 回退。标量尾部支持奇数尺寸与独立步长。`OsdCompositor::render_into` 在尺寸预热后复用输出、裁剪和扫描缓冲；旧 `render` 仍返回独立所有权图像。零分配范围是预热的 OSD 渲染，不包含解码、编码和媒体任务快照。

`--aux-video <path|url>` 打开独立 FFmpeg 辅助源，按主源 PTS 采样、有限文件循环，左侧安全区显示 AUX FEED，和右侧病灶放大窗口错开；不是硬件 genlock 或跨设备同步保证。`--log-file <path>` 开启 1024 槽无锁 MPSC JSONL 后台日志，满队列丢弃并暴露计数，热路径无文件 I/O。Windows CLI 注册异常过滤器，致命 SEH 边界先尝试 MiniDump 再终止，不恢复损坏状态；按需快照接口供非崩溃测试。`.dmp` 含进程内存，须本地受控保存，禁止提交或随报告上传。

新增 1176 B `RtTelemetryP14`、`rt_engine_configure_p14` 和 `rt_engine_poll_latest_view_p14`，旧 ABI 尺寸不变。两套健康接口、详情面板、离线 HTML 和研究 SR JSON 同步 RTSP、双流、色彩分派与日志水位；未知值不伪造为零。

```bash
cpp_engine/build/rt_engine_cli.exe --video data/test_videos/102.mp4 --rtsp-port 8554 --aux-video data/test_videos/102.mp4 --burn-osd --yuv-simd on --log-file runtime.log
third_party/ffmpeg/bin/ffplay.exe -rtsp_transport udp rtsp://127.0.0.1:8554/live
.venv/Scripts/python.exe experiments/benchmark_av7.py --publish
```

实测归档：[{archive_path.name}]({source})；`102.mp4` 全 242 帧，OSD 预热后复用输出，合成诊断图层不是检测准确性评估。

{table}

均值/P95 <1 ms：**{status['osd_mean_below_1ms']} / {status['osd_p95_below_1ms']}**。较 AV6 历史 P95 1.111 ms 降低：**{status['p95_below_historical_av6_1_111ms']}**；历史 AV6 含首次缓存及独立输出分配，不作为配对加速比。swscale 是优化过的对照，不假设手写内核必然更快。真实本地 FFmpeg 拉流、ffprobe 解码、逐帧 UUID SEI 与辅助流闭环均单独校验，临时文件/进程自动清理。保留全部 179 条历史 CSV，每个新正式归档追加 6 条；详见实验报告第 19 节。

"""
    readme_path.write_text(readme[:start] + introduction + readme[end:], encoding="utf-8")
    print(f"Published AV7 observations from {source}", flush=True)


def refresh_av8(archive_path):
    """Publish verified AV8 observations without changing historical values."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    if (result.get("experiment") != "av8" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or not result.get("checks")
            or any(value is not True for value in result["checks"].values())):
        raise ValueError("AV8 publication requires the successful formal 242-frame archive")
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    run = result["rtsp_dvr"]
    common = {"experiment": "av8", "video": "102.mp4", "frames_captured": 242,
              "frames_inferred": 242, "phase": "AV8", "source": source,
              "limitations": run["boundary"]}
    rows = [{**common, "variant": "FFmpeg RTSP " + transport.upper() + " H264 + SEI + AAC",
             "scope": "concurrent-dual-track-loopback", **client,
             "rtsp_tcp_sessions": run["max_tcp_sessions"],
             "rtsp_udp_sessions": run["max_udp_sessions"],
             "rtsp_audio_packets_sent": run["rtsp_audio_packets_sent"]}
            for transport, client in run["clients"].items()]
    # Keep frame arrays in the numeric JSON archive, not stringified CSV cells.
    for row in rows:
        row.pop("sei_frame_indices", None)
    rows.append({**common, "variant": "Compressed GOP pre-trigger fMP4", "scope": "event-dvr",
                 **{key: run[key] for key in ("clips_saved_count", "trigger_call_ms", "pre_seconds",
                                            "post_seconds", "step_mean_ms", "step_p95_ms",
                                            "step_max_ms", "encode_dropped_frames")},
                 **{key: value for key, value in run["manual_clip"].items() if key != "sei_frame_indices"}})
    _append_measurements(rows, archive=True)
    tcp, udp = run["clients"]["tcp"], run["clients"]["udp"]
    table = markdown_table(["Measurement", "TCP client", "UDP client"], [
        ["Decoded H264 / ordered UUID SEI frames", f"{tcp['decoded_h264_frames']} / {tcp['sei_frames']}",
         f"{udp['decoded_h264_frames']} / {udp['sei_frames']}"],
        ["Decoded mono48k AAC samples", tcp["decoded_audio_samples"], udp["decoded_audio_samples"]],
        ["Receive FPS over common source-send window", f"{tcp['receive_fps_over_send_window']:.6f}",
         f"{udp['receive_fps_over_send_window']:.6f}"],
        ["Received container bytes", tcp["file_bytes"], udp["file_bytes"]],
    ])
    clip = run["manual_clip"]
    detail = (f"Concurrent H264 and SEI equality: **{run['video_and_sei_equal']}**; "
              f"decoded audio payload equality: **{run['audio_sample_payload_equal']}**. "
              f"Saved clips **{run['clips_saved_count']}**; manual clip decoded video / SEI "
              f"**{clip['decoded_h264_frames']} / {clip['sei_frames']}**, AAC samples "
              f"**{clip['decoded_audio_samples']}**. Pre/post history "
              f"**{run['pre_seconds']:.3f} / {run['post_seconds']:.3f} s**; trigger acceptance "
              f"**{run['trigger_call_ms']:.6f} ms**. Full inference+media step mean / P95 / max "
              f"**{run['step_mean_ms']:.6f} / {run['step_p95_ms']:.6f} / {run['step_max_ms']:.6f} ms**; "
              f"media drops **{run['encode_dropped_frames']}**. {run['boundary']}")
    protocol = """`--rtsp-port` now accepts independent TCP interleaved or UDP transports per track and up to 16 clients. Audio-enabled sessions advertise H264/90000 and MPEG4-GENERIC/48000/1 AAC-hbr with the actual AudioSpecificConfig. `--rtsp-auth <user:pass>` optionally challenges DESCRIBE/SETUP/PLAY with Basic realm EndoscopeRTSP. Basic is reversible encoding, not encryption: use an isolated trusted network or an authenticated encrypted tunnel; TCP traverses single-port policies, not arbitrary NAT routing or hospital security controls.

`--clip-dir` enables compressed H264+SEI/AAC GOP retention, first-confirmation and manual event triggers, pre5s plus post2s asynchronous remux. A manual event overlapping an active clip extends its post-roll without allocating another job; repeated automatic triggers remain rejected while collecting. The first retained frame is an IDR; history can extend to the preceding GOP, and startup/EOF cannot invent missing history. Retention and pending output are bounded; a slow disk can reject work and errors remain observable. No raw BGR history or video re-encoding is used for clips. Accepted jobs drain on stop; this is not fsync, crash recovery, clinical validation or a hard-real-time guarantee.

P15 appends a new telemetry structure without resizing P14 or older layouts. Both HTTP servers expose POST `/api/config` for confidence, ABR min/max, burn OSD and PiP, and POST `/api/clip/trigger`. Runtime changes are validated as one update and apply at frame/media boundaries without replacing the model or restarting the engine. The local cockpit preserves old IDs, adds Save Event Clip, event count and confidence controls; health and offline reports expose TCP/UDP and DVR counters. No new CDN dependency is introduced.
"""
    section = (f"## 20. AV-8 / P15 interleaved dual-track RTSP, GOP DVR and live configuration\n\n"
               f"Source: [{archive_path.name}]({archive_path.relative_to(EXPERIMENTS).as_posix()}). "
               "Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av8.py --publish`.\n\n"
               + table + "\n\n" + detail + "\n\n" + protocol +
               "\nAll 185 pre-AV8 CSV rows and original field strings are preserved; each unique formal archive adds three rows idempotently.\n")
    report = REPORT_PATH.read_text(encoding="utf-8")
    start, end = _av_section(report, 8, "## Engineering Limits")
    REPORT_PATH.write_text(report[:start] + section + "\n" + report[end:], encoding="utf-8")
    path = PROJECT_ROOT / "README.md"
    readme = path.read_text(encoding="utf-8")
    start, end = _av_section(readme, 8, "## 3. 消融实验与传输实测")
    introduction = ("### 2.13 AV-8 / P15 双轨 RTSP、预触发事件录像与运行时控制\n\n" + protocol +
                    f"\n实测归档：[{archive_path.name}]({source})。`102.mp4` 全 242 帧，真实生产 DLL 与两个独立 FFmpeg 客户端。\n\n" +
                    table + "\n\n" + detail + "\n\n" +
                    "```bash\ncpp_engine/build/rt_engine_cli.exe --serve --rtsp-port 8554 --audio-source synthetic --clip-dir clips\n"
                    "third_party/ffmpeg/bin/ffplay.exe -rtsp_transport tcp rtsp://127.0.0.1:8554/live\n"
                    ".venv/Scripts/python.exe experiments/benchmark_av8.py --publish\n```\n\n"
                    "CSV 原有 185 条记录逐字段保留，新增三条 AV-8 实测记录；重复发布同一归档不增行。\n\n")
    path.write_text(readme[:start] + introduction + readme[end:], encoding="utf-8")
    print(f"Published AV8 observations from {source}", flush=True)


def refresh_av9(archive_path):
    """Append successful P16 observations; leave every historical field unchanged."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    if (result.get("experiment") != "av9" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or not result.get("checks")
            or any(value is not True for value in result["checks"].values())):
        raise ValueError("AV9 publication requires a successful formal 242-frame archive")
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    browser, native, publish = result["browser"], result["native"], result["shm_publish"]
    rtsp, shm = native["rtsp"], native["shm"]
    common = {"experiment": "av9", "phase": "AV9", "video": "102.mp4",
              "frames_captured": 242, "frames_inferred": 242, "source": source}
    rows = [
        {**common, "variant": "Chromium native WebCodecs H264 + SEI", "scope": "browser-native-decoder",
         **{key: browser[key] for key in ("frames", "exact_frame_sei_matches", "submission_to_output_mean_ms",
             "submission_to_output_p95_ms", "console_errors", "external_requests")},
         "avc_codec_string": native["avc_codec_string"], "fallback_count": browser["stats"]["fallbackCount"],
         "decoder_errors": browser["stats"]["decoderErrors"], "limitations": result["boundaries"]["browser"]},
        {**common, "variant": "RTSP UDP PID+BLP NACK and timeout", "scope": "udp-recovery-and-watchdog",
         **rtsp, "limitations": result["boundaries"]["rtsp"]},
        {**common, "variant": "Shared memory independent process reader", "scope": "cross-process-bgr24",
         **shm, "limitations": result["boundaries"]["shm"]},
        {**common, "variant": "Shared memory double-buffer publication", "scope": "native-publish-microbenchmark",
         **publish, "limitations": result["boundaries"]["shm"]},
    ]
    _append_measurements(rows, archive=True)
    table = markdown_table(["Measurement", "AV-9 observed result"], [
        ["Chromium / codec", browser["browser"] + " / " + native["avc_codec_string"]],
        ["Native WebCodecs decoded / exact SEI frames", f"{browser['frames']} / {browser['exact_frame_sei_matches']}"],
        ["MJPEG fallback / decoder / console errors", f"{browser['stats']['fallbackCount']} / {browser['stats']['decoderErrors']} / {browser['console_errors']}"],
        ["Accept-to-output mean / P95, ms", f"{browser['submission_to_output_mean_ms']:.6f} / {browser['submission_to_output_p95_ms']:.6f}"],
        ["Accept-to-output maximum including cold start, ms", f"{browser['submission_to_output_max_ms']:.6f}"],
        ["Discarded / byte-exact retransmitted UDP packets", f"{rtsp['deliberately_discarded_packets']} / {rtsp['byte_exact_recovered_packets']}"],
        ["NACK exact recovery rate", f"{rtsp['exact_recovery_rate'] * 100:.2f}%"],
        ["Timeout setting / observed idle reap, ms", f"{rtsp['timeout_config_sec'] * 1000} / {rtsp['idle_response_to_reap_ms']:.3f}"],
        ["SHM published / independent exact snapshots", f"{shm['published_frames']} / {shm['byte_exact_frames']}"],
        ["SHM publish mean / P95, us", f"{publish['publish_mean_us']:.6f} / {publish['publish_p95_us']:.6f}"],
        ["SHM timed publish payload, MiB/s", f"{publish['publish_payload_mib_per_second']:.3f}"],
        ["SHM stable-read mean / P95, us", f"{shm['snapshot_mean_us']:.6f} / {shm['snapshot_p95_us']:.6f}"],
        ["SHM timed independent-read payload, MiB/s", f"{shm['read_payload_mib_per_second']:.3f}"],
    ])
    protocol = """AV-8 browser acceptance used MJPEG fallback; its source already derived the codec from SPS, so a hardcoded codec was not the demonstrated root cause. AV-9 advertises the exact SPS-derived `avc_codec_string` and `is_keyframe`, ensures SPS/PPS before each IDR, uses `hardwareAcceleration: \"no-preference\"`, and submits the initial complete keyframe immediately. Only unavailable WebCodecs or repeated decoder exceptions switch to MJPEG. The active cockpit path follows actual decoded/rendered output. Native WebCodecs success does not prove GPU decoding.

`--rtsp-timeout-sec 15` applies to both UDP and interleaved TCP sessions. Complete RTSP commands and valid track-matching RTCP RR refresh the steady-clock watchdog; outgoing media and NACK-only packets do not keep zombies alive. Each client retains 128 original video RTP packets; validated RFC 4585 PT205/FMT1 feedback selects PID and BLP packets, preserving original bytes and sequence numbers. Feedback must match the negotiated peer and media SSRC. Cache eviction is a recovery limit, not an unbounded reliability promise.

`--shm-sink Local\\EndoscopeVideo` enables the Windows-x64 BGR24 bus after OSD composition, published by the media worker. Its version-1 128-byte `ENSC_SHM` header and two 64-byte-aligned pixel slots are documented in `cpp_engine/include/shm_video_sink.hpp`. A reader must acquire-load latest and slot sequence, read/copy the selected slot, issue a full fence, and recheck the same even sequence. A borrowed pixel view is speculative and not indefinitely stable; retained snapshots require copy/retry. Publication copies pixels once into shared pages; this is not end-to-end zero-copy. Existing mappings reject a second publisher, and handles close on stop/destruction. This is an interprocess feed for a purpose-built consumer, not a registered DirectShow/OBS virtual-camera driver.

P16 appends 48 bytes to the unchanged 1720-byte P15 prefix (new size 1768). Older polling entry points retain their original write sizes. The Python bridge negotiates the newest available ABI and rejects explicit unsupported P16 configuration. Both health servers, cockpit telemetry and offline HTML / research DICOM-SR JSON expose codec, reclaimed sessions, NACKs, retransmissions and shared frames. No CDN is used; SR JSON remains research semantics, not a clinical DICOM-SR conformance claim.
"""
    boundaries = "\n\n".join(result["boundaries"].values())
    samples = browser.get("samples", [])
    if samples:
        boundaries += (f"\n\nCold-start outputs for the first {min(4, len(samples))} frames span "
                       f"{min(item['submission_to_output_ms'] for item in samples[:4]):.3f} to "
                       f"{max(item['submission_to_output_ms'] for item in samples[:4]):.3f} ms. "
                       "They remain included in the mean, percentiles and maximum; no steady-state-only latency claim is made.")
    reproduction = ("```bash\n.venv/Scripts/python.exe experiments/benchmark_av9.py\n"
                    ".venv/Scripts/python.exe experiments/run_ablation.py --av9-archive " + source + "\n"
                    "cpp_engine/build/rt_engine_cli.exe --serve --rtsp-port 8554 --rtsp-timeout-sec 15 "
                    "--burn-osd on --shm-sink Local\\EndoscopeVideo\n```\n")
    for path, heading, marker in (
            (REPORT_PATH, "## 21. AV-9 / P16 native WebCodecs, RTSP recovery and shared memory", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.14 AV-9 / P16 原生 WebCodecs、RTSP 恢复与共享内存", "## 3. 消融实验与传输实测")):
        document = path.read_text(encoding="utf-8")
        start, end = _av_section(document, 9, marker)
        section = (heading + "\n\nSource: [" + archive_path.name + "](" +
                   (archive_path.relative_to(EXPERIMENTS).as_posix() if path == REPORT_PATH else source) +
                   "). One actual 242-frame source pass; separate short actual-UI acceptance.\n\n" +
                   table + "\n\n" + protocol + "\n" + boundaries + "\n\n" + reproduction +
                   "\nAll 188 pre-AV9 CSV rows and original field strings remain preserved; "
                   "each unique successful formal AV9 archive appends four rows idempotently.\n\n")
        path.write_text(document[:start] + section + document[end:], encoding="utf-8")
    print(f"Published AV9 observations from {source}", flush=True)


AV10_REQUIRED_CHECKS = (
    "all_production_frames_decoded_exact_sei", "first_four_and_all_cold_latencies_retained",
    "no_decoder_fallback_errors", "no_external_requests_or_browser_errors", "actual_ui_h264_pixels",
    "independent_http_hls_all_frames_continuous", "exact_native_clip_http_ranges",
    "native_drawer_seek_and_play", "paired_enhancement_measured",
)


def refresh_av10(archive_path):
    """Publish completed P17 measurements once; preserve every prior field string."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    checks = result.get("checks", {})
    if (result.get("experiment") != "av10" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or result.get("smoke_only_no_archive")
            or not checks or any(checks.get(key) is not True for key in AV10_REQUIRED_CHECKS)
            or any(value is not True for value in checks.values())):
        raise ValueError("AV10 publication requires a successful formal 242-frame archive")
    browser, enhancement = result["browser"], result["enhancement"]
    hls, clips, drawer = browser["hls"], browser["clips"], browser["drawer"]
    if (browser["frames"] != 242 or len(browser["samples"]) != 242
            or len(browser["first_four_ms"]) != 4 or hls["decoded_frames"] != 242
            or any(enhancement["modes"][mode]["frames"] != 242 for mode in ("off", "on"))):
        raise ValueError("AV10 archive is missing full-frame measured observations")
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    common = {"experiment": "av10", "phase": "AV10", "video": "102.mp4",
              "frames_captured": 242, "frames_inferred": 242, "source": source}
    encode = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    boundaries = result["boundaries"]
    rows = [
        {**common, "variant": "Production WebCodecs paced cold-inclusive H264 + SEI", "scope": "browser-native-decoder",
         **{key: browser[key] for key in ("frames", "exact_frame_sei_matches", "submission_to_output_mean_ms",
                "submission_to_output_p95_ms", "submission_to_output_max_ms", "first_frame_ms", "first_four_max_ms",
                "av9_historical_cold_max_ms", "max_minus_av9_historical_ms", "console_errors", "external_requests")},
         "first_four_ms": encode(browser["first_four_ms"]), "all_frame_samples": encode(browser["samples"]),
         "fallback_count": browser["stats"]["fallbackCount"], "decoder_errors": browser["stats"]["decoderErrors"],
         "delivery": browser["delivery"],
         "native_cold_start_first_frame_ms": result["native"]["cold_start_first_frame_ms"],
         "actual_ui_first_frame_output_ms": browser["actual_ui"]["first_frame_output_ms"],
         "actual_ui_first_four_output_max_ms": browser["actual_ui"]["first_four_output_max_ms"],
         "limitations": boundaries["browser"] + " " + browser["actual_ui"]["boundary"]},
        {**common, "variant": "Independent FFmpeg native HTTP CMAF HLS", "scope": "live-http-segment-continuity",
         "hls_decoded_frames": hls["decoded_frames"], "hls_segments": len(hls["segments"]),
         "hls_continuous_pts": hls["continuous_pts"],
         "hls_exact_assembled_decode": hls["assembled_byte_exact_decode_match"],
         "hls_wall_ms": hls["wall_ms"], "hls_segment_observations": encode(hls["segments"]),
         "limitations": boundaries["hls"]},
        {**common, "variant": "Native event clip exact HTTP Range", "scope": "dvr-download-and-traversal",
         "clip_filename": clips["filename"], "record_bytes": clips["full_bytes"],
         "clip_full_elapsed_ms": clips["full_elapsed_ms"], "clip_sha256": clips["full_sha256"],
         "clip_exact_native_file": clips["exact_native_file"], "range_observations": encode(clips["ranges"]),
         "traversal_observations": encode(clips["traversals"]), "clip_metadata": encode(clips["metadata"]),
         "limitations": boundaries["clips"]},
        {**common, "variant": "Actual clip drawer native video seek and playback", "scope": "browser-native-clip-review",
         "clip_seek_seconds": drawer["seek_target_seconds"],
         "clip_playback_start_seconds": drawer["playback_start_seconds"],
         "clip_playback_end_seconds": drawer["playback_end_seconds"],
         "clip_decoded_frames_before": drawer["decoded_frames_before"],
         "clip_decoded_frames_after": drawer["decoded_frames_after"],
         "clip_drawer_metadata": drawer["metadata_text"], "clip_media_error": drawer["media_error"],
         "limitations": boundaries["clips"]},
        {**common, "variant": "Vascular enhancement paired actual frames", "scope": "production-on-off-observation",
         "enhance_off_step_mean_ms": enhancement["modes"]["off"]["step"]["mean_ms"],
         "enhance_on_step_mean_ms": enhancement["modes"]["on"]["step"]["mean_ms"],
         "enhance_on_minus_off_step_mean_ms": enhancement["on_minus_off_step_mean_ms"],
         "enhance_off_over_on_step_mean_ratio": enhancement["off_over_on_step_mean_ratio"],
         "enhance_paired_pixel_observations": encode(enhancement["paired_pixel_samples"]),
         "limitations": boundaries["enhancement"]},
    ]
    _append_measurements(rows, archive=True)
    table = markdown_table(["Measurement", "AV-10 observed result"], [
        ["Chromium / exact production frames", f"{browser['browser']} / {browser['exact_frame_sei_matches']}"],
        ["First output / first-four maximum, ms", f"{browser['first_frame_ms']:.6f} / {browser['first_four_max_ms']:.6f}"],
        ["First four output delays, ms", ", ".join(f"{value:.6f}" for value in browser["first_four_ms"])],
        ["All-frame mean / P95 / maximum, ms", f"{browser['submission_to_output_mean_ms']:.6f} / {browser['submission_to_output_p95_ms']:.6f} / {browser['submission_to_output_max_ms']:.6f}"],
        ["Historical AV9 cold maximum, ms (not paired)", f"{browser['av9_historical_cold_max_ms']:.3f}"],
        ["Actual WebSocket UI first / first-four max, ms (second decoder)", f"{browser['actual_ui']['first_frame_output_ms']:.6f} / {browser['actual_ui']['first_four_output_max_ms']:.6f}"],
        ["Native health first-frame pipeline time, ms (not decoder)", f"{result['native']['cold_start_first_frame_ms']:.6f}"],
        ["Independent HTTP HLS decoded frames / segments", f"{hls['decoded_frames']} / {len(hls['segments'])}"],
        ["Actual clip bytes / exact Range cases", f"{clips['full_bytes']} / {sum(item.get('exact_bytes') is True for item in clips['ranges'])}"],
        ["Native video seek / playback end, seconds", f"{drawer['seek_target_seconds']:.6f} / {drawer['playback_end_seconds']:.6f}"],
        ["Enhancement off / on production step mean, ms", f"{enhancement['modes']['off']['step']['mean_ms']:.6f} / {enhancement['modes']['on']['step']['mean_ms']:.6f}"],
        ["Console errors / external browser requests", f"{browser['console_errors']} / {browser['external_requests']}"],
    ])
    quality = markdown_table(["Actual frame", "Mean absolute channel difference", "Changed pixels, %", "PSNR, dB", "Red-minus-green stddev off / on"], [
        [item["frame_index"], f"{item['mean_absolute_channel_error']:.6f}", f"{item['changed_pixel_pct']:.6f}",
         "identical" if item["psnr_db"] is None else f"{item['psnr_db']:.6f}",
         f"{item['red_minus_green_stddev_off']:.6f} / {item['red_minus_green_stddev_on']:.6f}"]
        for item in enhancement["paired_pixel_samples"]])
    usage = (
        "Start the native cockpit with `rt_engine_cli.exe --serve --port 2002 --clip-dir clips --enhance-vascular auto`, "
        "then select a source and press Start. H264 output publishes `/live/stream.m3u8`, `/live/init.mp4` and `/live/seg_<seq>.m4s` "
        "from memory. Complete short GOPs are grouped to at least one source second before an IDR boundary; the last six segments are retained, "
        "with a fixed two-second target duration and a shorter EOF tail. This prevents recovery IDRs from collapsing the live window to six frames. "
        "Readiness is HTTP503; invalid or evicted segments are404. Standard FFmpeg can read the playlist directly; native HLS support in a browser video element is browser-dependent.\n\n"
        "`GET /api/clips` lists completed MP4 clips and actual saved-SEI lesion statistics. Saved Clips Review opens the local native-video drawer. "
        "`GET /api/clips/<filename>` returns HTTP 206 for a satisfiable single closed, open-ended or suffix byte range. "
        "Malformed or unsatisfiable single `bytes=` ranges return HTTP 416. Unknown units and multiple ranges are ignored (full HTTP 200 response). "
        "Clip downloads use bounded chunks and do not block native WebSocket polling.\n\n"
        "`--enhance-vascular auto|on|off` defaults to output-only NBI enhancement; WLI-auto and off preserve the input pixels. "
        "`POST /api/config` with `{\"enhance_vascular\":\"on\"}` changes the next frame's output without altering inference input. "
        "P17 adds a separate1800-byte telemetry poll while the1768-byte P16 and earlier ABIs remain unchanged; "
        "health, cockpit and offline exports include HLS counts, enhancement state and native first-packet timing.\n\n")
    reproduction = ("```bash\n.venv/Scripts/python.exe experiments/benchmark_av10.py\n"
                    ".venv/Scripts/python.exe experiments/run_ablation.py --av10-archive " + source + "\n```\n")
    protocol = ("Uses the project's established AV9/AV1 CDP workflow and the shipped decoder, not an external browser service. "
                "Binary HTTP preload completes before decoder creation, followed by source-PTS paced submissions (at most four pending) and one terminal flush. "
                "This differs from AV9's interleaved local HTTP fetching; the archived 814.900 ms maximum is not an apples-to-apples controlled baseline. "
                "Every cold frame stays in the mean, percentiles and maximum. Existing streaming x264 zerolatency/lookahead0/bframes0 settings are not a newly demonstrated cold-start fix. "
                "`hardwareAcceleration: no-preference` does not establish GPU use. "
                "HLS is decoded live by the repository's independent ffmpeg executable and compared frame-for-frame against exact HTTP-collected fragments. "
                "The drawer uses real local native-video seeking and decoding. Enhancement figures describe whole-pipeline on/off timing and uncalibrated image differences, not clinical benefit.\n\n")
    for path, heading, marker in (
            (REPORT_PATH, "## 22. AV-10 / P17 cold-inclusive decoding, HTTP HLS and clip review", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.15 AV-10 / P17 冷启动实测、HTTP HLS 与病例回看", "## 3. 消融实验与传输实测")):
        document = path.read_text(encoding="utf-8")
        start, end = _av_section(document, 10, marker)
        link = archive_path.relative_to(EXPERIMENTS).as_posix() if path == REPORT_PATH else source
        section = (heading + "\n\nSource: [" + archive_path.name + "](" + link + "). "
                   "Actual 242-frame source, separate full-source browser / HTTP acceptance.\n\n" + usage + table + "\n\n" + quality +
                   "\n\n" + protocol + "\n\n".join(boundaries.values()) + "\n\n" + reproduction +
                   "\nAll 192 pre-AV10 CSV rows and their original field strings remain preserved; "
                   "each unique successful formal AV10 archive appends five rows idempotently.\n\n")
        path.write_text(document[:start] + section + document[end:], encoding="utf-8")
    print(f"Published AV10 observations from {source}", flush=True)


AV11_REQUIRED_CHECKS = (
    "actual_source_242", "srtp_all_packets_exact", "both_variants_decode_242",
    "low_bitrate_below_high", "saved_clip_sei_pts_exact", "native_drawer_seek_overlay_play",
    "no_browser_errors_external_requests",
)


def refresh_av11(archive_path):
    """Append three measured P18 rows idempotently; preserve all historical strings."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    checks = result.get("checks", {})
    if (result.get("experiment") != "av11" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or result.get("smoke_only_no_archive")
            or any(checks.get(name) is not True for name in AV11_REQUIRED_CHECKS)
            or any(value is not True for value in checks.values())):
        raise ValueError("AV11 publication requires successful full242-frame observations")
    native, variants, review = result["native"], result["variants"], result["review"]
    if (native["frames"] != 242 or native["packets"] <= 0 or not native["roundtrip_exact"]
            or any(variants[name]["decoded_frames"] != 242 for name in ("high", "low"))
            or variants["low"]["average_cmaf_kbps"] >= variants["high"]["average_cmaf_kbps"]
            or review["sei_frames"] != review["decoded_frames"] or review["decoded_frames"] <= 0
            or review["alignment_pct"] != 100 or review["console_errors"] or review["external_requests"]
            or len(review["seek_observations"]) < 2
            or any(item["nontransparent_pixels"] <= 0 for item in review["seek_observations"])):
        raise ValueError("AV11 archive is missing independent full-source or visible overlay evidence")
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    encode = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    common = {"experiment": "av11", "phase": "P18", "video": "102.mp4",
              "frames_captured": 242, "frames_inferred": 242, "source": source}
    boundaries = result["boundaries"]
    rows = [
        {**common, "variant": "CNG AES-CM-128 HMAC-SHA1-80 actual RTP", "scope": "serialized-packet-service",
         **{name: native[name] for name in ("packets", "plain_bytes", "protected_bytes", "plain_header_check_mean_us",
             "protect_mean_us", "unprotect_mean_us", "protect_payload_mbps", "unprotect_payload_mbps")},
         "srtp_tag_overhead_pct": (native["protected_bytes"] / native["plain_bytes"] - 1) * 100,
         "limitations": boundaries["srtp"]},
        {**common, "variant": "Independent dual CMAF variants full-source HTTP decode", "scope": "collected-native-cmaf-http",
         "hls_high_kbps": variants["high"]["average_cmaf_kbps"],
         "hls_low_kbps": variants["low"]["average_cmaf_kbps"],
         "bandwidth_saved_pct": (1 - variants["low"]["average_cmaf_kbps"] / variants["high"]["average_cmaf_kbps"]) * 100,
         "hls_variant_observations": encode(variants), "limitations": boundaries["hls"]},
        {**common, "variant": "Native DVR SEI endpoint and synchronized canvas", "scope": "saved-clip-frame-alignment",
         "sei_aligned_frames": review["sei_frames"], "sei_alignment_pct": review["alignment_pct"],
         "record_decoded_frames": review["decoded_frames"], "clip_sei_endpoint_ms": review["endpoint_ms"],
         "clip_sei_endpoint_bytes": review["endpoint_bytes"], "overlay_seek_observations": encode(review["seek_observations"]),
         "overlay_playback": encode(review["playback"]), "limitations": boundaries["review"]},
    ]
    _append_measurements(rows, archive=True)
    table = markdown_table(["Measurement", "AV-11 observed result"], [
        ["Actual source / encrypted RTP packets", f"242 frames / {native['packets']}"],
        ["Plain header validation only, us/packet", f"{native['plain_header_check_mean_us']:.6f}"],
        ["SRTP protect / unprotect, us/packet", f"{native['protect_mean_us']:.6f} / {native['unprotect_mean_us']:.6f}"],
        ["Protect / unprotect serialized capacity, Mbit/s", f"{native['protect_payload_mbps']:.6f} / {native['unprotect_payload_mbps']:.6f}"],
        ["Authentication tag wire overhead, %", f"{rows[0]['srtp_tag_overhead_pct']:.6f}"],
        ["High / low average CMAF, kbit/s", f"{variants['high']['average_cmaf_kbps']:.6f} / {variants['low']['average_cmaf_kbps']:.6f}"],
        ["High / low independently decoded frames", "242 / 242"],
        ["Saved clip SEI / video frames", f"{review['sei_frames']} / {review['decoded_frames']}"],
        ["Saved clip PTS alignment, %", f"{review['alignment_pct']:.6f}"],
        ["SEI endpoint elapsed, ms", f"{review['endpoint_ms']:.6f}"],
        ["Actual overlay seeks / browser errors / external requests", f"{len(review['seek_observations'])} / {review['console_errors']} / {review['external_requests']}"],
    ])
    usage = (
        "`--srtp-key` accepts exactly16-byte master key plus14-byte master salt encoded as60 hex or40 base64 characters. "
        "Native CNG (`bcrypt.lib`) implements RFC3711 AES-CM/HMAC-SHA1-80, per-SSRC ROC and64-packet replay windows. "
        "RTP UDP SDP and RTSP use `RTP/SAVP` plus SDES `a=crypto`. Protect the SDP/signaling and provisioning; "
        "SRTP is not DTLS, RTSP TLS or SRTCP, and keys must not be committed or logged.\n\n"
        "`/live/master.m3u8` advertises independently encoded `high/stream.m3u8` and `low/stream.m3u8`; "
        "low uses even-rounded half dimensions and300kbps target. Both six-segment windows publish together on aligned IDRs. "
        "The existing `/live/stream.m3u8`, init and segment routes remain high aliases.\n\n"
        "`GET /api/clips/<filename>.mp4/sei` demuxes embedded saved SEI without pixel decoding; frames expose "
        "clip-relative `pts_sec` and original metadata. Saved Clips Review renders historical boxes, contours, NICE and calibrated mm "
        "on a transparent, letterbox-aligned canvas while seeking or playing. Missing calibration is not invented. "
        "P18 adds a separate1824-byte poll, retaining1800-byte P17 and older layouts; health and offline exports expose "
        "SRTP activity/counters and HLS variant count.\n\n")
    reproduction = ("```bash\n.venv/Scripts/python.exe experiments/benchmark_av11.py\n"
                    ".venv/Scripts/python.exe experiments/run_ablation.py --av11-archive " + source + "\n```\n")
    for path, heading, marker in (
            (REPORT_PATH, "## 23. AV-11 / P18 secure media, adaptive HLS and saved SEI review", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.16 AV-11 / P18 SRTP、多码率 HLS 与录像 SEI 同步回放", "## 3. 消融实验与传输实测")):
        document = path.read_text(encoding="utf-8")
        start, end = _av_section(document, 11, marker)
        link = archive_path.relative_to(EXPERIMENTS).as_posix() if path == REPORT_PATH else source
        section = (heading + "\n\nSource: [" + archive_path.name + "](" + link + ").\n\n" + usage + table + "\n\n" +
                   "\n\n".join(boundaries.values()) + "\n\n" + reproduction +
                   "\nAll197 pre-AV11 CSV rows and original field strings remain preserved; each unique formal archive appends three rows idempotently.\n\n")
        path.write_text(document[:start] + section + document[end:], encoding="utf-8")
    print(f"Published AV11 observations from {source}", flush=True)


AV12_SCORES = ("eqi_score", "eqi_stability_score", "eqi_coverage_score", "eqi_duration_score",
               "eqi_modality_score", "eqi_measurement_score")


def validate_av12(result):
    """Reject partial passes, CPU fallback and inconsistent numeric observations."""
    n, curve = result["native"], result["curve"]
    if (result.get("experiment") != "av12" or result.get("source_clip") != "102"
            or result.get("requested_frames") != 242 or n["frames"] != 242 or len(curve) != 242
            or result.get("smoke_only_no_archive") or not n["adapter"] or n["adapter"].lower() == "cpu"
            or not 0 <= n["max_abs_error"] < 1e-3
            or not all(math.isfinite(n[key]) and n[key] > 0 for key in
                       ("cpu_ms", "gpu_ms", "upload_ms", "compute_ms", "readback_ms"))):
        raise ValueError("AV12 requires a complete GPU/CPU comparison on 242 actual frames")
    if (n["sr"] != 242 or n["nack"] != 242 or n["rr"] != 244
            or n["rejected"] != 726 or n["srtcp_auth_failures"] != n["rejected"]
            or n["abr_initial"] != n["abr_after_invalid"] or not 0 < n["abr_after_valid_loss"] < n["abr_initial"]):
        raise ValueError("AV12 SRTCP negative or authenticated positive control failed")
    previous_pts, effective = -1, 0
    for index, sample in enumerate(curve):
        if (sample["frame_index"] != index or sample["pts_us"] <= previous_pts
                or not all(0 <= sample[key] <= 100 for key in AV12_SCORES)
                or not math.isfinite(sample["eqi_effective_seconds"])
                or sample["eqi_effective_seconds"] < effective):
            raise ValueError("AV12 EQI trajectory is incomplete or invalid")
        previous_pts, effective = sample["pts_us"], sample["eqi_effective_seconds"]
    if (not math.isclose(result["dicom_eqi"], curve[-1]["eqi_score"], abs_tol=0.001)
            or result["ui"]["external_requests"] or result["ui"]["console_errors"]
            or not result["ui"]["exports_verified"] or not result["ui"]["gpu_active"]):
        raise ValueError("AV12 requires matching Part 10 and verified local cockpit exports")


def refresh_av12(archive_path):
    """Publish paired observations and the full source-time EQI curve, preserving old fields."""
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    validate_av12(result)
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    n, curve = result["native"], result["curve"]
    final = curve[-1]
    common = {"experiment": "av12", "phase": "P19", "video": "102.mp4", "source": source,
              "frames_captured": 242, "frames_inferred": 242}
    limits = result["boundaries"]
    rows = [
        {**common, "variant": "Paired AVX2 / D3D11 cs_5_0", "scope": "packed-bgr-to-host-nchw",
         "gpu_adapter_name": n["adapter"], **{key: n[key] for key in
             ("cpu_ms", "gpu_ms", "upload_ms", "compute_ms", "readback_ms", "max_abs_error")},
         "limitations": limits["gpu"]},
        {**common, "variant": "SRTCP SR RR NACK and ABR controls", "scope": "controlled-feedback",
         **{key: n[key] for key in ("sr", "rr", "nack", "rejected", "srtcp_auth_failures",
                                   "abr_initial", "abr_after_invalid", "abr_after_valid_loss")},
         "srtcp_protected_packets": n["sr"] + n["rr"] + n["nack"], "limitations": limits["control"]},
        {**common, "variant": "Endoscopy Quality Index", "scope": "stepped-native-source-pts",
         **{key: final[key] for key in (*AV12_SCORES, "eqi_effective_seconds")},
         "eqi_curve": json.dumps([[s["pts_us"], s["eqi_score"]] for s in curve], separators=(",", ":")),
         "dicom_eqi": result["dicom_eqi"], "limitations": limits["eqi"]},
    ]
    table = markdown_table(["Measurement", "AV-12 / P19"], [
        ["Adapter / source / RGB NCHW FP32", f"{n['adapter']} / {n['width']} x {n['height']} / 3 x {n['side']} x {n['side']}"],
        ["CPU AVX2 / D3D11 mean wall, ms/frame", f"{n['cpu_ms']:.6f} / {n['gpu_ms']:.6f}"],
        ["Upload host / dispatch GPU / readback host, ms", f"{n['upload_ms']:.6f} / {n['compute_ms']:.6f} / {n['readback_ms']:.6f}"],
        ["Maximum absolute tensor error", f"{n['max_abs_error']:.9g}"],
        ["Protected SR / RR / NACK; rejected clear, tampered or replayed RR", f"{n['sr']} / {n['rr']} / {n['nack']}; {n['rejected']}"],
        ["ABR initial / after invalid / after authenticated loss, kbit/s", f"{n['abr_initial']} / {n['abr_after_invalid']} / {n['abr_after_valid_loss']}"],
        ["EQI at frames 1 / 61 / 121 / 181 / 242", " / ".join(f"{curve[i]['eqi_score']:.3f}" for i in (0, 60, 120, 180, 241))],
        ["Stability / coverage / duration / modality / measurement", " / ".join(f"{final[k]:.3f}" for k in AV12_SCORES[1:])],
        ["Effective observation, s / DICOM SC EQI", f"{final['eqi_effective_seconds']:.3f} / {result['dicom_eqi']:.3f}"],
    ])
    usage = ("`--srtp-key` now requires encrypted, authenticated SRTCP for feedback. RFC 3711 labels 03/04/05 "
             "select encryption/authentication/salt. SR, RR and NACK retain eight clear bytes, then ciphertext, "
             "E + 31-bit index and HMAC-SHA1-80. This profile requires E=1 and strictly increasing indices per SSRC; "
             "`srtcp_auth_failures` counts all rejected control packets including replays. Use fresh key material for each session; "
             "never reuse an SSRC/index under the same key. SDES signaling is not confidential by itself.\n\n"
             "`--gpu-preprocess auto|d3d11|cpu` defaults to `auto`: CPU inference uses CPU preprocessing. "
             "Explicit `d3d11` requests GPU preprocessing even for CPU inference, with CPU fallback if unavailable; "
             "`cpu` forces CPU preprocessing. The AV-12 GPU comparison explicitly requests `d3d11`. "
             "`rt_engine_poll_latest_view_p19` returns 2032 bytes including the unchanged 1824-byte P18 prefix; `/api/health`, the local cockpit, "
             "research DICOM-SR JSON and offline HTML expose the new fields. Binary Part 10 remains Secondary Capture; "
             "private creator `(0011,0010)` is `RT_RESEARCH_EQI` and `(0011,1001)` contains the session EQI JSON, "
             "which can be newer than the cached lesion image.\n\n"
             "EQI weights: non-RAPID stability 30, four-quadrant coverage 25, effective duration 25, WLI/NBI 10, "
             "confirmed-lesion measurement completeness 10. Without confirmed lesions the measurement weight is excluded. "
             "Duration saturates at 360 s; modality targets are 5 s WLI and 2 s NBI. These are demonstration parameters, not clinical thresholds.\n\n")
    documents = []
    for path, heading, marker in (
            (REPORT_PATH, "## 24. AV-12 / P19 control protection, GPU preprocessing and EQI", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.17 AV-12 / P19 控制面保护、GPU 预处理与 EQI", "## 3. 消融实验与传输实测")):
        document = path.read_text(encoding="utf-8")
        start, end = _av_section(document, 12, marker)
        link = archive_path.relative_to(EXPERIMENTS).as_posix() if path == REPORT_PATH else source
        section = (f"{heading}\n\n[242-frame archive and EQI curve]({link})\n\n" + usage + table + "\n\n" +
                   "\n\n".join(limits.values()) + "\n\n```bash\n.venv/Scripts/python.exe experiments/benchmark_av12.py\n"
                   f".venv/Scripts/python.exe experiments/run_ablation.py --av12-archive {source}\n```\n\n"
                   "The 200 pre-AV12 rows are retained. Each distinct AV12 archive adds three rows once.\n\n")
        documents.append((path, document[:start] + section + document[end:]))
    count = _append_measurements(rows, archive=True)
    for path, text in documents:
        path.write_text(text, encoding="utf-8")
    print(f"Published AV12 observations from {source}; {count} rows", flush=True)


AV12_SYNC_MS = 4.202
AV13_STAGES = ("decode", "preprocess", "infer", "track", "osd", "encode", "e2e")
AV13_PERCENTILES = ("p50", "p95", "p99")
AV13_BOUNDARIES = {
    "gpu": "Paired preprocessing wall time per frame on 102.mp4, including host transfer and drain. "
           "After warmup the order alternates by batch (up to 16 frames). Decode, inference and the "
           "elementwise CPU tensor check are excluded. The speedup compares synchronous BGR "
           "with asynchronous YUV, not buffering alone. The rounded AV-12 reference is historical, not paired. "
           "Throughput is for preprocessing alone, not application FPS or DirectML zero-readback.",
    "cases": "A separate 242-frame stepped DLL run records a manual event and exports binary Secondary Capture. "
             "After the writer process exits, a fresh reader compares both cases, decodes H.264/AAC with SEI, "
             "and verifies the DICOM bytes and session EQI. Temporary media and the ledger are removed. "
             "EQI is a research heuristic, not a clinical index.",
    "pipeline": "Final rolling P20 percentiles from a 242-frame FIFO pass, not a sum of stage quantiles. "
                "CPU detector (two threads), D3D11 YUV ping-pong, FFmpeg file clock, PHI masking off for this "
                "public test clip, SIMD OSD, H.264 event encoder and synthetic audio; asynchronous media, "
                "stage 2 and governor disabled. Stages can overlap.",
}


def validate_av13(result):
    """Do not publish partial passes, fallbacks, invalid quantiles or missing case evidence."""
    native, pipeline, cases = (result.get(key, {}) for key in ("native", "pipeline", "cases"))
    frames = TEST_FRAMES["102.mp4"]

    def positive(value):
        return type(value) in (float, int) and math.isfinite(value) and value > 0

    if (result.get("experiment") != "av13" or result.get("source_clip") != "102" or result.get("smoke_only_no_archive")
            or result.get("requested_frames") != frames or native.get("frames") != frames
            or pipeline.get("frames_captured") != frames or pipeline.get("frames_inferred") != frames
            or pipeline.get("schema_version") != 20 or not positive(pipeline.get("effective_fps"))):
        raise ValueError("AV13 requires 242 paired frames and a complete FIFO P20 pass")
    adapter = native.get("adapter")
    error = native.get("max_abs_error")
    if (not isinstance(adapter, str) or adapter.strip().lower() in ("", "cpu", "cpu-avx2", "warp")
            or native.get("gpu_transfer_mode") != "D3D11-AsyncPingPong"
            or pipeline.get("gpu_transfer_mode") != native["gpu_transfer_mode"]
            or type(error) not in (int, float) or not 0 <= error < 1e-3
            or not positive(native.get("sync_ms")) or not positive(native.get("async_ms"))
            or native.get("historical_av12_ms") != AV12_SYNC_MS):
        raise ValueError("AV13 requires paired hardware D3D11 preprocessing and tensor error below 1e-3")
    expected = {"sync_fps": 1000 / native["sync_ms"], "async_fps": 1000 / native["async_ms"],
                "paired_speedup": native["sync_ms"] / native["async_ms"], "vs_av12_speedup": AV12_SYNC_MS / native["async_ms"]}
    for name, value in expected.items():
        if not positive(native.get(name)) or not math.isclose(native[name], value):
            raise ValueError(f"Invalid AV13 throughput comparison: {name}")
    matrix = pipeline.get("latency_ms")
    if not isinstance(matrix, dict) or set(matrix) != set(AV13_STAGES):
        raise ValueError("AV13 requires all seven P20 stages")
    for stage, sample in matrix.items():
        if (not isinstance(sample, dict) or set(sample) != set(AV13_PERCENTILES)
                or not all(positive(value) for value in sample.values())
                or not sample["p50"] <= sample["p95"] <= sample["p99"]):
            raise ValueError(f"Invalid AV13 latency percentiles for {stage}")
    owner, active = cases.get("owner_case_id"), cases.get("active_case_id")
    if (not all(isinstance(case, str) and case.strip() for case in (owner, active)) or owner == active
            or active != pipeline.get("active_case_id") or cases.get("restored") is not True
            or not all(type(cases.get(key)) is int and cases[key] > 0 for key in
                       ("total_cases_count", "clips_saved_count", "decoded_h264_frames", "decoded_audio_samples", "dicom_bytes"))
            or cases["total_cases_count"] < 2 or cases["total_cases_count"] != pipeline.get("total_cases_count")
            or cases["decoded_h264_frames"] > frames or cases.get("keyframe_count") != 1
            or cases["dicom_bytes"] <= 132 or not re.fullmatch(r"[0-9a-f]{64}", cases.get("dicom_sha256", ""))
            or not all(positive(cases.get(key)) and cases[key] <= 100 for key in ("eqi_score", "session_eqi_score"))
            or not math.isclose(cases["eqi_score"], cases["session_eqi_score"], abs_tol=.001)):
        raise ValueError("AV13 requires two distinct restored cases with matching media, keyframe and EQI evidence")


def refresh_av13(archive_path):
    archive_path = Path(archive_path).resolve()
    result = json.loads(archive_path.read_text(encoding="utf-8"))
    validate_av13(result)
    source = archive_path.relative_to(PROJECT_ROOT).as_posix()
    gpu, pipeline, cases = result["native"], result["pipeline"], result["cases"]
    matrix = pipeline["latency_ms"]
    common = {"experiment": "av13", "phase": "P20", "source": source, "video": "102.mp4", "frames_captured": gpu["frames"]}
    rows = [
        {**common, "variant": "D3D11 BGR sync / YUV async", "scope": "paired-preprocessing",
         "gpu_adapter_name": gpu["adapter"], **{key: gpu[key] for key in
             ("gpu_transfer_mode", "historical_av12_ms", "sync_ms", "async_ms", "sync_fps", "async_fps",
              "paired_speedup", "vs_av12_speedup", "max_abs_error")}, "limitations": AV13_BOUNDARIES["gpu"]},
        {**common, "variant": "Case catalog restart", "scope": "native-case-recovery", "frames_inferred": gpu["frames"],
         **{key: cases[key] for key in ("owner_case_id", "active_case_id", "total_cases_count", "restored", "clips_saved_count",
             "decoded_h264_frames", "decoded_audio_samples", "keyframe_count", "dicom_bytes", "dicom_sha256",
             "session_eqi_score", "eqi_score")}, "limitations": AV13_BOUNDARIES["cases"]},
        {**common, "variant": "FIFO latency matrix", "scope": "rolling-p20",
         **{key: pipeline[key] for key in ("frames_inferred", "effective_fps", "gpu_transfer_mode", "active_case_id", "total_cases_count")},
         **{f"{p}_{stage}_ms": matrix[stage][p] for stage in AV13_STAGES for p in AV13_PERCENTILES},
         "limitations": AV13_BOUNDARIES["pipeline"]},
    ]
    table = markdown_table(["Measurement", "AV-13 / P20"], [
        ["Adapter / transfer", f"{gpu['adapter']} / {gpu['gpu_transfer_mode']}"],
        ["Historical AV-12 BGR sync / current BGR sync / YUV async, ms/frame",
         f"{AV12_SYNC_MS:.3f} / {gpu['sync_ms']:.6f} / {gpu['async_ms']:.6f}"],
        ["Preprocessing throughput, sync / async, frames/s", f"{gpu['sync_fps']:.3f} / {gpu['async_fps']:.3f}"],
        ["Async throughput ratio vs current sync / historical AV-12",
         f"{gpu['paired_speedup']:.4f}x ({(gpu['paired_speedup'] - 1) * 100:+.2f}%) / {gpu['vs_av12_speedup']:.4f}x"],
        ["Maximum absolute error vs CPU YUV reference", f"{gpu['max_abs_error']:.9g}"],
        ["Recovered cases / media owner / selected case", f"{cases['total_cases_count']} / {cases['owner_case_id']} / {cases['active_case_id']}"],
        ["Recovered MP4 clips / manual clip decoded frames / audio samples",
         f"{cases['clips_saved_count']} / {cases['decoded_h264_frames']} / {cases['decoded_audio_samples']}"],
        ["DICOM SC keyframes / bytes / restored EQI", f"{cases['keyframe_count']} / {cases['dicom_bytes']} / {cases['eqi_score']:.4f}"],
        ["FIFO captured / inferred / effective FPS", f"{pipeline['frames_captured']} / {pipeline['frames_inferred']} / {pipeline['effective_fps']:.3f}"],
    ])
    latencies = markdown_table(["P20 stage", "P50 (ms)", "P95 (ms)", "P99 (ms)"], [
        [stage, *(f"{matrix[stage][p]:.6f}" for p in AV13_PERCENTILES)] for stage in AV13_STAGES])
    documents = []
    for path, heading, marker in (
            (REPORT_PATH, "## 25. AV-13 / P20 YUV transfers, case recovery and FIFO latency", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.18 AV-13 / P20 YUV 异步回读、病例恢复与全链路延迟", "## 3. 消融实验与传输实测")):
        document = path.read_text(encoding="utf-8")
        start, end = _av_section(document, 13, marker)
        link = archive_path.relative_to(EXPERIMENTS).as_posix() if path == REPORT_PATH else source
        usage = (
            "`--gpu-async on` (default) lets `auto` use D3D11 on eligible FFmpeg BT.601 limited-range "
            "YUV420P/NV12 frames even with CPU inference. `--gpu-preprocess d3d11 --gpu-async off` "
            "selects synchronous transfer. Tracking and OSD still need BGR. Masked frames use the redacted "
            "BGR image. DirectML needs a GPU input, a shareable D3D12 buffer opened on D3D11 and successful "
            "ORT IoBinding; only that path reports `D3D11-DirectML-IoBinding`.\n\n"
            "Use Active Case or `GET /api/cases`, `POST /api/cases` (`{\"note\":\"demo\"}`), "
            "`POST /api/cases/select` (`{\"id\":\"...\"}`). `--case-store` defaults to `data/cases_catalog.jsonl`. "
            "Use one writer process per ledger, no identifying notes. CRC32 detects accidental corruption, "
            "not tampering. Keep the associated files: paths, not media bytes, are journaled. Set `--clip-dir` "
            "to enable event recording. EQI is saved at a case boundary or clean shutdown.\n\n"
            "`rt_engine_poll_latest_view_p20` returns 2272 bytes with the unchanged 2032-byte P19 prefix. "
            "Schema 20 `latency_ms` uses nearest ranks over the last 256 samples per stage (zero when empty). "
            "Decode is decoder time; preprocess counts host submission and retrieval, not overlapped waiting. "
            "The offline HTML and research SR JSON carry the case ID and matrix. Binary DICOM remains Secondary "
            "Capture with private JSON at `(0011,1003)`.\n\n"
        )
        section = (f"{heading}\n\n[102.mp4: 242-frame archive]({link})\n\n{usage}{table}\n\n{latencies}\n\n" +
                   "\n\n".join(AV13_BOUNDARIES.values()) + "\n\n```bash\n.venv/Scripts/python.exe experiments/benchmark_av13.py\n"
                   f".venv/Scripts/python.exe experiments/run_ablation.py --av13-archive {source}\n```\n\n"
                   "The 203 pre-AV13 rows are retained. Each distinct AV13 archive adds three rows once.\n\n")
        documents.append((path, document[:start] + section + document[end:]))
    count = _append_measurements(rows, archive=True)
    for path, text in documents:
        path.write_text(text, encoding="utf-8")
    print(f"Published AV13 observations from {source}; {count} rows", flush=True)


def validate_av14(result):
    n = TEST_FRAMES['102.mp4']
    native = result['native']
    if (result['experiment'] != 'av14' or result['source_clip'] != '102' or result['requested_frames'] != n or
            native['frames'] != n or native['avx2'] is not True or not 0 < native['mean_ms'] < math.inf or
            not 0 <= native['max_error'] < 1e-6):
        raise ValueError('AV14 requires the full paired AVX2/scalar tensor probe')
    pair_key = 'adjacent_primary_pairs' if result.get('schedule') == 'association-handoff' else 'adjacent_matches'
    for key, mode in (('baseline', 'D3D11-AsyncPingPong'), ('accelerated', 'CPU-YUV-AVX2')):
        sample = result[key]
        fast = key == 'accelerated'
        skips = sample['infer_skipped_frames']
        if (sample['schema_version'] != 21 or sample['frames_captured'] != n or sample['frames_processed'] != n or
                sample['frames_inferred'] + skips != n or sample['gpu_transfer_mode'] != mode or
                sample['yuv_direct_preprocess_active'] is not fast or sample['reuse_features'] is not fast or
                sample['flow_scale'] != (.5 if fast else 1) or sample['hsv_stride'] != (2 if fast else 1) or
                sample['detect_interval'] != ('auto' if fast else 1) or not 0 < sample['effective_fps'] < math.inf or
                not 0 <= skips <= n * 2 // 3 or len(set(sample['skipped_indices'])) != skips or
                not 0 <= sample['track_feature_reused_frames'] < n or
                (not fast and (skips or sample['track_feature_reused_frames'])) or
                not 0 <= sample['observed_frames'] <= sample['matched_frames'] <= sample['positive_frames'] <= n or
                not 0 <= sample['same_id_pairs'] <= sample[pair_key] < n or
                len(sample['centers']) != sample['primary_frames'] or set(sample['latency_ms']) != set(AV13_STAGES)):
            raise ValueError(f'Incomplete AV14 {key} observations')
        for stage, values in sample['latency_ms'].items():
            if (set(values) != set(AV13_PERCENTILES) or not 0 <= values['p50'] <= values['p95'] <= values['p99'] < math.inf or
                    (values['p50'] == 0) != (stage in ('preprocess', 'infer') and skips * 2 >= n)):
                raise ValueError(f'Invalid AV14 {key} {stage} percentiles')
    a, b = result['baseline'], result['accelerated']
    comparison = result['comparison']
    if (a['positive_frames'] != b['positive_frames'] or not comparison['paired_frames'] or
            comparison['paired_frames'] != len(a['centers'].keys() & b['centers'].keys()) or
            not 0 <= comparison['center_mean_px'] <= comparison['center_max_px'] < math.inf or
            not 0 <= comparison['center_p95_px'] <= comparison['center_max_px']):
        raise ValueError('Missing or inconsistent paired tracking observations')


def refresh_av14(archive_path):
    path = Path(archive_path).resolve()
    result = json.loads(path.read_text(encoding='utf-8'))
    validate_av14(result)
    source = path.relative_to(PROJECT_ROOT).as_posix()
    native, paired = result['native'], result['comparison']
    a, b = result['baseline'], result['accelerated']
    gain = (b['effective_fps'] / a['effective_fps'] - 1) * 100
    common = dict(experiment='av14', phase='P21', source=source, video='102.mp4')
    handoff = result.get('schedule') == 'association-handoff'
    common['schedule'] = 'association-handoff' if handoff else 'serialized pilot'
    limits = ('Single sequential pair, not a clinical sensitivity or real-time guarantee. '
              'IoU >= 0.5 on labeled positive frames, primary track only; predictions are not observations.')
    rows = []
    for name, sample in (('AV13 controls', a), ('AV14 auto', b)):
        rows.append({**common, 'scope': 'rolling-p21', 'variant': name, 'limitations': limits,
                     **{k: v for k, v in sample.items() if k not in ('latency_ms', 'centers', 'skipped_indices')},
                     **{f'{p}_{stage}_ms': sample['latency_ms'][stage][p] for stage in AV13_STAGES for p in AV13_PERCENTILES},
                     **({**paired, 'fps_gain_pct': gain} if sample is b else {})})
    rows.append({**common, 'scope': 'direct-tensor', 'variant': 'YUV420P AVX2 vs scalar',
                 'frames_captured': native['frames'], 'mean_ms': native['mean_ms'], 'max_abs_error': native['max_error'],
                 'limitations': 'AVX2 kernel only, excluding decode and scalar verification.'})
    matrix = markdown_table(['Stage (ms)', 'AV13 P50', 'P95', 'P99', 'AV14 P50', 'P95', 'P99'], [
        [stage, *(f"{sample['latency_ms'][stage][p]:.4f}" for sample in (a, b) for p in AV13_PERCENTILES)]
        for stage in AV13_STAGES])
    def show(sample, key):
        value = sample[key]
        return 'N/A' if value is None else f'{value:.3f}' if isinstance(value, float) else str(value)
    metrics = markdown_table(['102.mp4', 'AV13 controls', 'AV14 auto'], [
        [label, show(a, key), show(b, key)] for key, label in (
            ('decoder', 'Decoder'), ('effective_fps', 'Effective FPS'), ('frames_inferred', 'CNN calls'),
            ('infer_skipped_frames', 'Predictions'), ('track_feature_reused_frames', 'Reused background frames'),
            ('positive_frames', 'Labeled positives'), ('observed_coverage_pct', 'Measured primary coverage (%)'),
            ('matched_coverage_pct', 'Coverage including predictions (%)'),
            (('adjacent_primary_pairs', 'Adjacent primary pairs') if handoff else ('adjacent_matches', 'Adjacent matched pairs')),
            ('id_retention_pct', 'Same ID on adjacent pairs (%)'), ('id_switches', 'Primary ID switches'))])
    if not handoff:
        print(f'Published AV14 serialized pilot from {source}; {_append_measurements(rows, archive=True)} rows')
        return
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 26. AV-14 / P21 motion-aware detection and direct CPU tensors', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.19 AV-14 / P21 运动感知调度与 CPU 直通张量', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 14, marker)
        link = path.name if target == REPORT_PATH else source
        pilot = 'av14_20261231T040418404384Z.json'
        pilot_link = pilot if target == REPORT_PATH else 'experiments/' + pilot
        section = f'''{heading}

[242-frame paired measurements]({link}) · effective FPS change **{gain:+.2f}%**.

{matrix}

{metrics}

Primary centers on {paired['paired_frames']} common frames: mean / P95 / max distance **{paired['center_mean_px']:.3f} / {paired['center_p95_px']:.3f} / {paired['center_max_px']:.3f} px** at 560×480. {limits} Coasting can keep a box visible after the lesion leaves. Missing labels are excluded. ID retention compares consecutive frames with a primary output, including predictions, not ground-truth identities. The sparse positive labels have no adjacent matched pairs.

The [serialized pilot]({pilot_link}) regressed from 6.666 to 5.629 FPS. The final scheduler hands the tracker back after association so that the next flow decision and inference can overlap OSD and encoding. The CLI uses one OpenCV thread for half-scale LK to avoid nested worker contention. These are combined changes, not isolated effects. Compare tails as well as medians; host load and order are uncontrolled.

The AV13 column is a fresh control run, not the historical 11.42 FPS archive. Both use FIFO capacity 4, three warmups, two CPU threads, QDQ INT8, FFmpeg file clock, synthetic audio, SIMD OSD and synchronous H.264 event output; no governor, stage 2 or PHI masking on this public clip. Control: `--detect-interval 1 --flow-scale 1 --flow-reuse off --hsv-stride 1 --gpu-preprocess d3d11 --gpu-async on`. AV14: `--detect-interval auto` with half-scale LK, cached background points, 2×2 HSV sampling and CPU YUV input. Effective FPS uses processed frames from first capture through last inference decision, not display FPS. E2E includes encode completion. Percentiles are independent nearest ranks over the last 256 samples; skipped CPU preprocessing and inference contribute zero. Tracking includes the motion gate. The median does not measure the cost of a CNN call when most frames skip it.

416×416 AVX2 YUV420P → RGB NCHW FP32: **{native['mean_ms']:.6f} ms/frame**, maximum absolute difference from scalar **{native['max_error']:.9g}** across all 242 tensors. This excludes decode and verification. CPU inference prefers software planar decoding; BGR remains necessary for quality, display and appearance. Redacted images use masked BGR. An explicit D3D11 selection retains the GPU route.

`--detect-interval 1` remains the default. Fixed `2`/`3` are periodic controls. `auto` requires confident confirmed tracks, stable current flow and no rapid withdrawal, and skips at most twice. A new lesion cannot be discovered by CNN until the next keyframe. `POST /api/config` accepts `{{"detect_interval":"auto"}}` or 1–3. Schema 21 and the offline HTML / research SR JSON report skipped frames, reused points per processed frame and the last tensor path. `rt_engine_poll_latest_view_p21` returns 2296 bytes with the original 2272-byte P20 prefix.

```bash
.venv/Scripts/python.exe experiments/benchmark_av14.py
.venv/Scripts/python.exe experiments/run_ablation.py --av14-archive {source}
```

All 206 historical rows are retained. Each distinct AV14 archive adds three rows once.

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV14 from {source}; {count} rows')


AV15_VARIANTS = {'A': (1, 1), 'B': (1, 0), 'C': ('auto', 0)}  # detect interval, ORT spin


def av15_ranks(samples):
    """Match the native 256-sample nearest-rank window, not linear interpolation."""
    ordered = sorted(samples)
    if not ordered or not 0 <= ordered[0] <= ordered[-1] < math.inf:
        raise ValueError('Invalid AV15 timing samples')
    return {f'p{p}': ordered[(len(ordered) * p - 1) // 100] for p in (50, 95, 99)}


def av15_comparisons(runs):
    from experiments.benchmark_av14 import compare

    return {f'{arm}_vs_{ref}': compare(runs[ref]['centers'], runs[arm]['centers'])
            for arm, ref in (('B', 'A'), ('C', 'A'), ('C', 'B'))}


def _validate_av15_run(arm, sample):
    n = TEST_FRAMES['102.mp4']
    interval, spin = AV15_VARIANTS[arm]
    fast = interval == 'auto'
    if (sample['schema_version'] != 22 or sample['frames_captured'] != n or sample['frames_processed'] != n or
            sample['frame_indices'] != list(range(n)) or any(sample[k] != 0 for k in (*CPP_COUNTERS, 'encode_dropped_frames')) or
            sample['active_ep'] != 'CPUExecutionProvider' or sample['decoder'] not in ('FFmpeg-CPU', 'D3D11VA') or
            sample['detect_interval'] != interval or sample['ort_spinning_enabled'] is not bool(spin) or
            sample['gpu_transfer_mode'] != ('CPU-YUV-AVX2' if fast else 'D3D11-AsyncPingPong') or
            sample['yuv_direct_preprocess_active'] is not fast or sample['reuse_features'] is not fast or
            sample['flow_scale'] != (.5 if fast else 1) or sample['hsv_stride'] != (2 if fast else 1)):
        raise ValueError(f'AV15 {arm}: unexpected settings, fallback or lost frames')
    span = sample['decision_span_ns'] / 1e9
    wall = sample['pipeline_wall_s']
    # The CLI prints FPS, pipeline seconds and frame timing columns to three decimals.
    if (not 0 < span <= wall + .000501 < math.inf or not 0 < wall or not 0 < sample['effective_fps'] < math.inf or
            not math.isclose(n / span, sample['effective_fps'], abs_tol=.000501) or
            not math.isclose(n / wall, sample['pipeline_wall_fps'])):
        raise ValueError(f'AV15 {arm}: invalid throughput')
    for indices, counter in (('skipped_indices', 'infer_skipped_frames'), ('aborted_indices', 'extrapolation_aborted_frames'),
                             ('reused_indices', 'track_feature_reused_frames')):
        frames = sample[indices]
        if (len(frames) != sample[counter] or frames != sorted(set(frames)) or (frames and not fast) or
                any(type(i) is not int or not 0 < i < n for i in frames)):
            raise ValueError(f'AV15 {arm}: inconsistent {counter}')
    skipped = set(sample['skipped_indices'])
    if (sample['frames_inferred'] != n - len(skipped) or skipped.intersection(sample['aborted_indices']) or
            any(i - 1 in skipped and i - 2 in skipped for i in skipped)):
        raise ValueError(f'AV15 {arm}: invalid prediction or abort sequence')
    infer, wait = sample['infer_ms'], sample['queue_wait_ms']
    if (len(infer) != n or len(wait) != n or any(not 0 <= ms < math.inf for ms in wait) or
            any(not 0 <= ms < math.inf or (ms == 0) != (i in skipped) for i, ms in enumerate(infer)) or
            sample['cnn_infer_ms'] != av15_ranks(ms for ms in infer if ms > 0)):
        raise ValueError(f'AV15 {arm}: invalid frame or CNN timing')
    stages = sample['latency_ms']
    if set(stages) != set(AV13_STAGES):
        raise ValueError(f'AV15 {arm}: incomplete stage matrix')
    for stage, values in stages.items():
        if (set(values) != set(AV13_PERCENTILES) or not 0 <= values['p50'] <= values['p95'] <= values['p99'] < math.inf or
                (values['p50'] == 0) != (stage in ('preprocess', 'infer') and len(skipped) * 2 >= n)):
            raise ValueError(f'AV15 {arm}: invalid {stage} percentiles')
    queue = {'p50': sample['queue_wait_p50_ms'], 'p95': sample['queue_wait_p95_ms']}
    if not 0 <= queue['p50'] <= queue['p95'] < math.inf:
        raise ValueError(f'AV15 {arm}: invalid queue wait')
    for raw, summary in ((infer, stages['infer']), (wait, queue)):
        ranks = av15_ranks(raw)
        if any(not math.isclose(ms, ranks[p], abs_tol=.000501) for p, ms in summary.items()):
            raise ValueError(f'AV15 {arm}: P22 and frame percentiles disagree')
    centers = sample['centers']
    primary = {int(key) for key in centers}
    adjacent = sum(i - 1 in primary for i in primary)
    matched, observed = sample['matched_frames'], sample['observed_frames']
    if (len(centers) != len(primary) or len(primary) != sample['primary_frames'] or not skipped <= primary or
            any(i < 0 or i >= n for i in primary) or any(len(xy) != 2 or not all(map(math.isfinite, xy)) for xy in centers.values()) or
            sample['positive_frames'] != 29 or not 0 <= observed <= matched <= min(29, len(primary)) or
            not math.isclose(sample['matched_coverage_pct'], 100 * matched / 29) or
            not math.isclose(sample['observed_coverage_pct'], 100 * observed / 29) or
            adjacent != sample['adjacent_primary_pairs'] or not 0 <= sample['same_id_pairs'] <= adjacent or
            not 0 <= sample['id_switches'] < n or
            sample['id_retention_pct'] != (100 * sample['same_id_pairs'] / adjacent if adjacent else None)):
        raise ValueError(f'AV15 {arm}: invalid primary coverage or continuity')


def validate_av15(result):
    """Validate archived measurements before changing any publication target."""
    try:
        runs = result['runs']
        if (result['experiment'] != 'av15' or result['source_clip'] != '102' or result['requested_frames'] != TEST_FRAMES['102.mp4'] or
                set(runs) != set(AV15_VARIANTS)):
            raise ValueError('AV15 requires all three full 102.mp4 runs')
        for arm in AV15_VARIANTS:
            _validate_av15_run(arm, runs[arm])
        if runs['A']['decoder'] != runs['B']['decoder'] or result['comparisons'] != av15_comparisons(runs):
            raise ValueError('AV15 requires matching controls and consistent paired center distances')
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError('Malformed AV15 observations') from error


def refresh_av15(archive_path):
    path = Path(archive_path).resolve()
    result = json.loads(path.read_text(encoding='utf-8'))
    validate_av15(result)
    source = path.relative_to(PROJECT_ROOT).as_posix()
    runs, pairs = result['runs'], result['comparisons']
    limits = ('Single sequential A/B/C round. Only A vs B isolates spinning; C changes scheduling, flow, HSV and '
              'tensor path too. Primary-only localization on sparse labels, not clinical sensitivity or a real-time guarantee.')
    rows = []
    for arm in AV15_VARIANTS:
        sample = runs[arm]
        row = {key: value for key, value in sample.items() if not isinstance(value, (dict, list))}
        row.update(experiment='av15', phase='P22', source=source, video='102.mp4', variant=arm,
                   scope='rolling-p22', limitations=limits)
        for stage, values in {**sample['latency_ms'], 'cnn_infer': sample['cnn_infer_ms']}.items():
            row.update({f'{p}_{stage}_ms': ms for p, ms in values.items()})
        for ref in ('A', 'B'):
            if arm > ref:
                row.update({f'{key}_vs_{ref.lower()}': value for key, value in pairs[f'{arm}_vs_{ref}'].items()})
        rows.append(row)

    # Separate executed predictions from full CNN decisions, which can still
    # publish a coasting track. These are paired output distances, not GT errors.
    reference, candidate = runs['A']['centers'], runs['C']['centers']
    skipped = set(runs['C']['skipped_indices'])
    offsets = []
    for prediction, label in ((True, 'skip'), (False, 'cnn')):
        distances = [math.dist(reference[i], candidate[i]) for i in reference.keys() & candidate.keys()
                     if (int(i) in skipped) == prediction]
        p95 = av15_ranks(distances)['p95'] if distances else None
        rows[-1][f'{label}_paired_frames_vs_a'] = len(distances)
        rows[-1][f'{label}_center_p95_px_vs_a'] = p95
        offsets.append(f"{label}: {len(distances)} frames, P95 {p95:.3f} px" if distances else f"{label}: no pairs")

    samples = [runs[arm] for arm in AV15_VARIANTS]
    def triplet(values):
        return ' / '.join(f'{values[p]:.4f}' for p in AV13_PERCENTILES)

    timing = [[stage, *(triplet(s['latency_ms'][stage]) for s in samples)] for stage in AV13_STAGES]
    timing.append(['Queue Wait (P50 / P95)', *(f"{s['queue_wait_p50_ms']:.4f} / {s['queue_wait_p95_ms']:.4f}" for s in samples)])
    timing.append(['Infer (CNN calls only)', *(triplet(s['cnn_infer_ms']) for s in samples)])
    matrix = markdown_table(['ms: P50 / P95 / P99', 'A: 1, spin 1', 'B: 1, spin 0', 'C: auto, spin 0'], timing)
    metrics = markdown_table(['102.mp4', 'A', 'B', 'C'], [
        ['Decoder', *(s['decoder'] for s in samples)],
        ['Effective FPS', *(f"{s['effective_fps']:.3f}" for s in samples)],
        ['Pipeline wall FPS', *(f"{s['pipeline_wall_fps']:.3f}" for s in samples)],
        ['CNN / skipped / aborted', *(f"{s['frames_inferred']} / {s['infer_skipped_frames']} / {s['extrapolation_aborted_frames']}" for s in samples)],
        ['Reused feature frames', *(s['track_feature_reused_frames'] for s in samples)],
        ['Matched incl. predictions', *(f"{s['matched_frames']}/29 ({s['matched_coverage_pct']:.2f}%)" for s in samples)],
        ['Matched and measured', *(f"{s['observed_frames']}/29 ({s['observed_coverage_pct']:.2f}%)" for s in samples)],
        ['Primary frames / ID switches', *(f"{s['primary_frames']} / {s['id_switches']}" for s in samples)]])
    paired = markdown_table(['Comparison', 'Common frames', 'Mean px', 'P95 px', 'Max px', 'Effective FPS change', 'Wall FPS change'], [
        [name.replace('_', ' '), pair['paired_frames'], *(f"{pair[key]:.3f}" for key in ('center_mean_px', 'center_p95_px', 'center_max_px')),
         *(f"{100 * (runs[name[0]][key] / runs[name[-1]][key] - 1):+.2f}%" for key in ('effective_fps', 'pipeline_wall_fps'))]
        for name, pair in pairs.items()])
    ta, tb = (s['latency_ms']['infer'] for s in samples[:2])
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 27. AV-15 / P22 ORT spinning, queue wait and guarded extrapolation', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.20 AV-15 / P22 ORT 自旋、队列等待与外推回退', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 15, marker)
        link = path.relative_to(EXPERIMENTS).as_posix() if target == REPORT_PATH else source
        section = f'''{heading}

[Paired 102.mp4 measurements]({link}) · A → B → C, 242 consecutive outputs each, no FIFO or encoder drops. With full detection, disabling ORT spinning changed Infer P95 by **{tb['p95'] - ta['p95']:+.3f} ms** and P99 by **{tb['p99'] - ta['p99']:+.3f} ms** (B − A). {limits}

{matrix}

{metrics}

{paired}

C vs A center distance by C decision ({'; '.join(offsets)}). A CNN call can still yield a coasting track. Guarding skipped frames does not bound differences on all frames. Matched coverage including predictions and coverage from fresh CNN observations are distinct.

All runs: requested FIFO capacity 4, three warmups, QDQ INT8 CPU, ORT 2 threads, OpenCV and codec 1 each, FFmpeg file clock, synthetic audio, SIMD OSD and synchronous H.264 event encoding. Governor, stage 2 and PHI masking off for this public clip. A and B use `--detect-interval 1`, D3D11 async preprocessing, full-scale LK, no reuse and HSV stride 1. Only `--ort-spin` changes (1 → 0, default 0). A reproduces the AV-14 control settings on the new build, not its historical timings. Order and host load are uncontrolled.

C uses `--detect-interval auto --ort-spin 0`, half-scale LK, background point reuse, HSV stride 2 and direct CPU YUV. Auto admits at most one prepared successor, applying backpressure before capture. A rejected extrapolation runs the CNN on that frame: aborts are a subset of calls, not skips. Target LK rejects round trips over 3.5 source pixels, insufficient support, area ratios outside 0.8–1.25, excessive displacement or decayed confidence. These are research thresholds, not validated safety bounds. This comparison cannot isolate individual checks. The detector cannot discover a new target on a skipped frame.

`rt_engine_poll_latest_view_p22` returns 2328 bytes including the unchanged 2296-byte P21 prefix. Schema 22 `/api/health`, the cockpit, offline Summary HTML and research DICOM-SR JSON expose `queue_wait_p50_ms`, `queue_wait_p95_ms`, `extrapolation_aborted_frames` and `ort_spinning_enabled`. The DLL runs inference and tracking inline, so only the media handoff contributes to queue wait there. Older DLLs do not supply these fields.

Nearest ranks over the final 256-sample window (242 frames here). Skips contribute zero to preprocess and Infer. CNN-only ranks use non-skipped CSV samples rounded to 0.001 ms. Queue Wait sums post-capture handoffs including blocked enqueue and media dispatch, excluding decoder read-ahead, pre-capture pacing and operator work. Stages overlap; percentiles cannot be added. E2E includes encoding. Effective FPS counts all outputs through the last inference decision from first capture; wall FPS is 242 / CLI `pipeline_wall_s` including media setup and drain, not display cadence or process startup.

Coverage uses the primary box at IoU ≥ 0.5 on the 29 LDPolypVideo labeled positives; unknown labels are excluded. Predictions can sustain coverage without new observations. Center distance compares 560×480 primary outputs on common frames, including predictions; it is not error against annotations. The 212 historical CSV rows are retained. Each distinct AV-15 archive adds three rows once.

```bash
.venv/Scripts/python.exe experiments/benchmark_av15.py
.venv/Scripts/python.exe experiments/run_ablation.py --av15-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV15 from {source}; {count} rows')


def refresh_av16(archive_path):
    from experiments.benchmark_av16 import summarize, TAIL

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    result = json.loads(path.read_text(encoding='utf-8'))
    samples = summarize(result)
    net, cases = result['network'], result['injection']
    limits = ('Single sequential round; sparse single-lesion annotations; primary predictions are not detections. '
              'Synthetic artifacts and local loss injection are not clinical or WAN validation.')
    policy = result.get('tracking_policy', 'fixed-process-noise')
    stripes = result.get('artifact_stripes', 1)
    base = dict(experiment='av16', phase='P23', source=source, limitations=limits,
                tracking_policy=policy, artifact_stripes=stripes)
    rows = [dict(base, video='102.mp4', variant=arm, scope='localization', **sample)
            for arm, sample in samples.items()]
    rows.extend(dict(base, video='synthetic', variant=name, scope='artifact', **sample)
                for name, sample in cases.items())
    rows.append(dict(base, video='102.mp4', variant='UDP', scope='transport',
                     **{k: json.dumps(v, separators=(',', ':')) if isinstance(v, list) else v for k, v in net.items()}))

    def px(sample, field):
        value = sample[field]
        return 'N/A' if value is None else f'{value:.3f}'

    gt = markdown_table(['Arm', 'CNN', 'GT pairs / 29', 'GT mean px', 'GT P95 px', 'mIoU / 29', 'IoU ≥ 0.5',
                         'Artifact mean / P95 / max ms', 'Flagged / penalized', 'Clear %', 'EQI'], [
        [arm, s['frames_inferred'], s['gt_pairs'], px(s, 'gt_center_mean_px'), px(s, 'gt_center_p95_px'),
         f"{s['gt_miou']:.4f}", s['matched_frames'],
         ' / '.join(f"{s['artifact_' + rank + '_ms']:.4f}" for rank in ('mean', 'p95', 'max')),
         f"{s['artifact_flagged_frames']} / {s['artifact_suppressed_frames']}",
         f"{100*s['clear_frame_ratio']:.2f}", f"{s['eqi_score']:.2f}"] for arm, s in samples.items()])
    pairs = markdown_table(['C vs A', 'All n / P95 px', 'C ran CNN n / P95 px', '131–152 n / P95 px',
                            'Tail C measured / skipped', 'C vs fixed A0 P95 px'], [
        [f'C{k} vs A{k}', *(f"{s[t + '_pairs']} / {px(s, t + '_p95_px')}" for t in ('all', 'cnn', 'tail')),
         f"{s['tail_measured']} / {s['tail_skipped']}", px(s, 'fixed_a0_p95_px')]
        for k, s in [('0', samples['C0']), ('1', samples['C1'])]])
    tail = markdown_table(['Arm', '131–152 GT pairs', 'GT mean px', 'GT P95 px', 'mIoU'], [
        [arm, s['tail_gt_pairs'], px(s, 'tail_gt_center_mean_px'), px(s, 'tail_gt_center_p95_px'),
         f"{s['tail_gt_miou']:.4f}"] for arm, s in samples.items() if 'tail_gt_pairs' in s])
    injected = markdown_table(['Injection', 'Glare %', 'Laplacian variance', 'Confidence scale', 'Output score'], [
        [k, f"{s['glare_ratio']*100:.2f}", f"{s['sharpness_score']:.3f}",
         f"{s['confidence_scale']:.4f}", f"{s['top_polyp_score']:.4f}"] for k, s in cases.items()])
    burst = ''
    isolated = ''
    if 'burst_nack_retransmissions' in net:
        burst = (f" A separate two-loss burst took {net['burst_nack_retransmissions']} authenticated UDP retransmission "
                 "plus one XOR repair. Call `pending_nack` after the reordering deadline, before the next repair, "
                 "and send the returned SRTCP to the feedback endpoint. The sender caches 64 protected packets. "
                 "A missing repair or an expired cache entry cannot be repaired by this pending-group mechanism.")
        isolated = (' Without concurrent CNN work, the same detector in the 242-frame UDP probe took '
                    + ' / '.join(f"{net['probe_artifact_' + rank + '_ms']:.4f}" for rank in ('mean', 'p50', 'p95', 'max'))
                    + ' ms (mean / P50 / P95 / max).')
    curve = net['abr_curve_kbps']
    checkpoints = sorted({1, 2, 5, 10, net['congestion_reports'], net['congestion_reports'] + 1, 40, 80, len(curve)})
    response = markdown_table(['Authenticated RR', '0', *map(str, checkpoints)],
                              [['Target kbps', net['abr_initial_kbps'], *(curve[n-1] for n in checkpoints)]])
    tail_gt = sum(str(i) in result['positive_boxes'] for i in TAIL)
    history = read_csv_rows(SUMMARY_PATH) if SUMMARY_PATH.exists() else []
    earlier = next((r for r in history if r['experiment'] == 'av16' and r['variant'] == 'C1' and
                    r.get('tracking_policy') == 'fixed-process-noise' and r['source'] != source), None)
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 28. AV-16 / P23 tracking, artifact control and protected transport', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.21 AV-16 / P23 轨迹、伪影与抗丢包实测', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 16, marker)
        prior_note = ''
        if earlier:
            prior_link = Path(earlier['source']).name if target == REPORT_PATH else earlier['source']
            prior_note = (f"[Earlier C1 trial]({prior_link}): fixed process noise, one stripe, "
                          f"tail P95 {float(earlier['tail_p95_px']):.3f} px, "
                          f"artifact mean {float(earlier['artifact_mean_ms']):.4f} ms. "
                          "The revised filter adds bounded position uncertainty for camera sweep, larger for rejected warps. "
                          "The detector splits large tracker frames into four independent row ranges and joins their seams. "
                          "This is same-clip tuning, not held-out validation.\n\n")
        link = path.relative_to(EXPERIMENTS).as_posix() if target == REPORT_PATH else source
        section = f'''{heading}

[102.mp4 observations]({link}) · A0 → C0 → A1 → C1, 242 consecutive FIFO outputs each. A and C reuse the AV-15 settings above. `--kalman-track 0` keeps the prior tracker, `1` (default) enables the four-state constant-velocity center filter. Both use the same artifact policy. {limits}

{gt}

{pairs}

{tail}

This round: `{policy}`, {stripes} AVX2 stripe(s). Source indices are zero-based and inclusive. LDPolypVideo has 29 labeled positives ({tail_gt} in 131–152). GT center distance uses every available primary on these positives, even zero overlap; absent boxes have no center and count as zero IoU. Unknown frames are not negatives. Configuration distances use common primary boxes at 560×480, nearest-rank P95. A CNN invocation can still publish a prediction. Changing both trackers changes the reference; the fixed A0 column keeps it constant. The AV-15 29.800 px was an all-pair P95, not an annotation error.

{prior_note}The new filter compensates coherent camera motion, predicts residual velocity with source-frame gaps and gates high/weak associations by IoU or bounded reacquisition plus squared Mahalanobis distance ≤13.816. Reciprocal LK on skipped frames is a noisy measurement, not a detector hit. Abrupt motion may fragment tracks; long coasts may drift.

{injected}

The AVX2 pass includes grayscale output, glare (max channel ≥240, spread ≤25% of max) and interior Laplacian variance. Over 15% glare or variance below 40 reduces lesion confidence down to 0.5× before reapplying the detection threshold. Penalized frames require a candidate. The FFV1 controls hold the input score at 0.97 to isolate this effect. They do not measure false-positive reduction. Unusable frames earn no effective observation time. EQI scales by `0.9 + 0.1 × clear fraction`. Timings include cold frames, not the BGR copy or CNN; 0.3 ms is a target, not a deadline guarantee.{isolated}

`--fec-group 0` disables parity (default); `2..32` sends one XOR repair per complete group on the UDP video path. The receiver must use the same group size and media SSRC. Feed PT 96 and PT 127 to `RtpFecReceiver::receive`, enqueue both returned media spans by sequence and return `receiver_report` (RR + FEC1) to the sender. With SRTP, authenticate both streams and protect feedback. A final partial group has no repair. This is a project format, not an interoperable RFC 5109 implementation. With 4+1 and seeded 5% independent drops after loopback UDP receipt, **{net['fec_recovered_packets']}/{net['lost_packets']}** lost media packets recovered ({100*net['recovery_rate']:.2f}%), including **{net['fec_recovered_packets']}/{net['eligible_groups']}** single erasures with repair present. {net['multi_loss_groups']} groups lost multiple media packets; {net['lost_repairs']} repairs were lost. Mean / P95 / max recovery: **{net['recovery_mean_ms']:.6f} / {net['recovery_p95_ms']:.6f} / {net['recovery_max_ms']:.6f} ms** from repair arrival, excluding group fill and transport. No RTT is needed for recovery. Random-loss counts exclude retransmissions.{burst}

{response}

First {net['congestion_reports']} reports congested, then clean. `{net['encoder_backend']}`, bounds {net['abr_min_kbps']}–{net['abr_max_kbps']} kbps, {net['encoder_restarts']} encoder restarts. Only authenticated SRTCP drives the new UDP control loop. Context targets are not measured wire rates; hardware behavior depends on the encoder and driver. All report targets are archived.

`rt_engine_poll_latest_view_p23` returns 2360 bytes with the unchanged 2328-byte P22 prefix. Schema 23 health, the cockpit, Summary HTML and research DICOM-SR JSON expose `glare_ratio`, `artifact_suppressed_frames`, `fec_recovered_packets` (receiver feedback, not parity sent) and `current_target_bitrate_kbps`. The 215 earlier CSV records are retained. Each archive adds four tracking, three injection and one transport row once.

```bash
.venv/Scripts/python.exe experiments/benchmark_av16.py
.venv/Scripts/python.exe experiments/run_ablation.py --av16-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV16 from {source}; {count} rows')


def refresh_av17(archive_path):
    """Regenerate P24 tables without decoding media or replacing historical measurements."""
    from experiments.benchmark_av17 import OPTICAL_MODELS, PAIR_CLIP, summarize

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    result = json.loads(path.read_text(encoding='utf-8'))
    runs, paired, raw = summarize(result)
    limits = ('One workstation, two counterbalanced paired rounds on the same clip, four sparse-label sources, '
              'and two modeled stress cases. This is not a clinical validation or prevalence estimate.')
    base = dict(experiment='av17', phase='P24', source=source, limitations=limits)
    rows = [dict(base, scope='paired-round' if s['trial'].startswith('pair') else 'clip', **s) for s in runs]
    rows.extend(dict(base, scope='paired-pooled', video=PAIR_CLIP, variant=arm, scene='raw', **s)
                for arm, s in paired.items())
    rows.append(dict(base, scope='scene-pooled', video='all-originals', variant='F1', scene='raw', **raw))

    def timing(arm, group, sample):
        times = ' / '.join(f"{sample[f'artifact_{rank}_ms']:.4f}" for rank in ('mean', 'p95', 'max'))
        return [group, arm, sample['frames_processed'], sample['frames_inferred'], times,
                sample['gray_plane_reused_frames'], f"{sample['effective_fps']:.3f}", f"{sample['pipeline_wall_fps']:.3f}"]

    pair_table = markdown_table(
        ['Round', 'Arm', 'Outputs', 'CNN frames', 'Front end mean / P95 / max ms', 'Gray reuse', 'Effective FPS', 'Wall FPS'],
        [timing(s['variant'], s['trial'], s) for s in runs if s['trial'].startswith('pair')]
        + [timing(arm, 'Pooled', s) for arm, s in paired.items()])
    scene_names = {'raw': 'Original', 'modeled_glare': 'Modeled wet-surface glare', 'modeled_blur': 'Modeled withdrawal blur'}

    def scene(label, sample):
        def px(key):
            value = sample[key]
            return 'N/A' if value is None else f'{value:.3f}'

        return [label, sample['frames_processed'], sample['gt_positive_frames'], sample['gt_pairs'], sample['matched_frames'],
                px('gt_center_mean_px'), px('gt_center_p95_px'), f"{sample['gt_miou']:.4f}",
                f"{sample['artifact_suppressed_frames']} / {sample['glare_suppressed_frames']} / {sample['blur_suppressed_frames']}",
                f"{sample['effective_fps']:.3f} / {sample['pipeline_wall_fps']:.3f}"]

    scene_cases = [s for s in runs[1:] if s['trial'] != 'pair-2']

    def case_label(s):
        bounds = ''
        if s['scene'] in OPTICAL_MODELS:
            model = OPTICAL_MODELS[s['scene']]
            bounds = f" ({model['start']}–{model['stop'] - 1})"
        return f"{scene_names[s['scene']]} {s['video']}{bounds}"

    scene_table = markdown_table(
        ['Scene / clip (F1 unless stated)', 'Outputs', 'GT+', 'GT box pairs', 'IoU ≥ 0.5', 'Mean px', 'P95 px', 'mIoU',
         'Attenuated total / glare / blur', 'Effective / wall FPS'],
        [scene(f'{PAIR_CLIP} pair pooled ({arm})', s) for arm, s in paired.items()]
        + [scene(case_label(s), s) for s in scene_cases]
        + [scene('Originals pooled (one pass per clip)', raw)])
    quality_table = markdown_table(
        ['Scene / clip', 'Peak glare %', 'Min. Laplacian variance', 'Glare >15% / variance <40', 'YUV direct frames', 'Decoder'],
        [[case_label(s), f"{100 * s['max_glare_ratio']:.2f}", f"{s['min_sharpness_score']:.2f}",
          f"{s['glare_threshold_frames']} / {s['blur_threshold_frames']}", s['yuv_direct_frames'], s['demuxer_backend']]
         for s in scene_cases])
    blur_model = OPTICAL_MODELS['modeled_blur']
    blur_dx, blur_dy = blur_model['translation_px']
    a, b = (paired[arm] for arm in ('F0', 'F1'))
    speed = (b['effective_fps'] / a['effective_fps'] - 1) * 100
    reduction = (1 - b['artifact_mean_ms'] / a['artifact_mean_ms']) * 100
    budget = 'met' if b['artifact_mean_ms'] < .25 else 'not met'
    historical = (b['effective_fps'] / 11.032 - 1) * 100
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 29. AV-17 / P24 fused front end and multi-clip validation', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.22 AV-17 / P24 融合前端与多片段实测', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 17, marker)
        link = path.relative_to(EXPERIMENTS).as_posix() if target == REPORT_PATH else source
        section = f'''{heading}

[Archived frame observations]({link}) · {limits}

**Paired throughput.** F0 (`--fused-frontend 0`) and F1 (`1`, default) process the same 242 original 102.mp4 frames and INT8 QDQ model in lossless FIFO order. Only the front-end switch changes: both use AV-16 C1 (ORT CPU, two threads, spin off, automatic detection interval, Kalman on, flow scale 0.5, feature reuse, FFmpeg, direct YUV, synchronous media). Order: F0 → F1 → F1 → F0. Timings include the cold frames and the front-end analysis, not CNN time. Effective FPS is outputs from first capture to the last inference decision; wall FPS uses the native pipeline wall interval. Pooled rates use total frames divided by total measured time.

{pair_table}

Pooled F1 front-end mean **{b['artifact_mean_ms']:.4f} ms** vs F0 **{a['artifact_mean_ms']:.4f} ms** ({reduction:+.2f}% reduction); the <0.25 ms target was **{budget}**. Effective throughput changed **{speed:+.2f}%** in the pair. AV-16 C1's historical mean was 0.6273 ms and its effective rate was 11.032 FPS (F1 is {historical:+.2f}% relative to that separately collected rate, not the controlled comparison).

**Scene localization.** Raw inputs are unmodified LDPolypVideo validation clips, not selected natural impairment examples. Unknown frames are not negatives. GT pairs count each labeled positive with a primary box, even when overlap is zero; center error uses these pairs with nearest-rank P95. mIoU uses every labeled positive, assigning zero to a missing box. Hits use IoU ≥ 0.5. Paired pooled GT counts include two observations per source label. The original-scene pool uses the first F1 102 pass and one pass on each other clip. Predictions are not detector hits, and metrics are not held-out clinical performance.

{scene_table}

{quality_table}

**Modeled stress (not naturally captured artifacts).** The glare control adds gently drifting, neutral specular lobes to decoded 102.mp4 in approximate linear light with sensor clipping. The blur control averages {blur_model['exposure_samples']} ordered camera poses on each decoded 117.mp4 frame over one symmetric exposure ({blur_dx:g} × {blur_dy:g} px directional travel, {blur_model['zoom_span']:.1%} zoom span); labels remain at the mid-exposure pose. These offline models are calibrated against the native glare and Laplacian gates, not a calibrated physical endoscope. Frames are saved as temporary lossless FFV1; decoder/preprocessing work differs from the raw MP4 paths, so scene FPS is descriptive, not a controlled cross-codec comparison. Pure glare and blur counts partition actual pre-tracker confidence attenuations by the stronger active signal (ties count as blur). Threshold crossings can occur without a candidate and do not establish false-positive reduction.

The 239 earlier CSV records are preserved. Each valid AV-17 archive adds four pair-round, two pair-pooled, five scene-clip and one raw scene-pool row once. Schema 24 reports fused-front-end status, gray-plane reuse and blur suppression while preserving the P23 prefix.

```bash
.venv/Scripts/python.exe experiments/benchmark_av17.py
.venv/Scripts/python.exe experiments/run_ablation.py --av17-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV17 from {source}; {count} rows')


def refresh_av18(archive_path):
    """Publish the four P25 arms from one archive, never from historical baselines."""
    from experiments.benchmark_av18 import summarize

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    result = json.loads(path.read_text(encoding='utf-8'))
    samples = summarize(result)
    limits = ('One sequential round on one workstation and clip; synthetic glyph attenuation is not OCR, '
              'clinical validation or a guarantee of de-identification.')
    rows = [dict(experiment='av18', phase='P25', source=source, scope='paired-round', limitations=limits, **s)
            for s in samples]
    table = markdown_table(
        ['Privacy + precision HUD', 'CLI OSD mean / P95 ms', 'Probe privacy mean / P95 ms', 'Wall FPS', 'vs off',
         'Effective FPS', 'vs off', 'Masked area', 'Gradient reduction (pooled / worst)', 'Center max error'],
        [[s['variant'], f"{s['osd_compose_mean_ms']:.4f} / {s['osd_compose_p95_ms']:.4f}",
          f"{s['privacy_mean_ms']:.4f} / {s['privacy_p95_ms']:.4f}", f"{s['pipeline_wall_fps']:.3f}",
          f"{s['pipeline_wall_fps_delta_pct']:+.2f}%", f"{s['effective_fps']:.3f}",
          f"{s['effective_fps_delta_pct']:+.2f}%", f"{s['privacy_masked_ratio']:.2%}",
          f"{s['gradient_suppression_pct']:.5f}% / {s['worst_corner_suppression_pct']:.5f}%",
          s['center_max_error']] for s in samples])
    passed = all(s['worst_corner_suppression_pct'] >= 98 for s in samples if s['variant'] in ('vignette', 'frosted'))
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 30. AV-18 / P25 optical privacy and precision HUD', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.23 AV-18 / P25 光学脱敏与精密 HUD 实测', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 18, marker)
        link = path.relative_to(EXPERIMENTS).as_posix() if target == REPORT_PATH else source
        section = f'''{heading}

[Archived frame observations]({link}) · {limits}

**Same-round throughput.** Four lossless `rt_engine_cli` FIFO passes on all 242 original 560×480 frames of `102.mp4`, in table order. Each uses CPU INT8 QDQ, two threads, ORT spin off, detection every frame, fused front end, synchronous H.264 clip output, `--burn-osd on --hud-style precision --phi-mask off`. Only `--privacy-mode` changes. CLI OSD includes composition of the actual HUD. Wall FPS = outputs / native pipeline wall seconds; effective FPS stops at the last inference decision. Deltas use the same round's `off`, not an earlier experiment. P95 is nearest rank, including the first frame.

{table}

**Privacy-only control.** The native probe renders changing white glyphs on black in all four 112×48 corners of each decoded frame, rotating the first mode. Its separate timer covers the BGR copy and privacy pass with HUD and PiP disabled, not glyph creation or scoring. Energy is the sum of squared horizontal and vertical BGR differences inside each corner. Reduction = 100 × (1 − output / input), pooled over 968 corners and also reported for the worst individual corner. The ≥98% per-corner target for both vignette and frosted was **{'met' if passed else 'not met'}**. The central 280×240 crop is compared byte for byte on every frame. This control does not measure the independent upstream `--phi-mask`.

```bash
.venv/Scripts/python.exe experiments/benchmark_av18.py
.venv/Scripts/python.exe experiments/run_ablation.py --av18-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV18 from {source}; {count} rows')


def refresh_av19(archive_path):
    """Publish the isolated frosted probe once, alongside the paired HUD passes."""
    from experiments.benchmark_av19 import BUDGET_MS, HISTORICAL, summarize

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    mask, pair, old = summarize(json.loads(path.read_text(encoding='utf-8')))
    limits = ('One sequential pair on one workstation and clip. Synthetic glyph attenuation is not OCR, '
              'a de-identification guarantee or clinical validation.')
    base = dict(experiment='av19', phase='P26', source=source, limitations=limits)
    rows = [dict(base, scope='privacy-only', **mask)]
    rows.extend(dict(base, scope='paired-round', **s) for s in pair)
    probe_table = markdown_table(
        ['Frosted probe', 'Mean / P95 ms', 'Masked area', 'Gradient reduction (pooled / worst)', 'Center max error'],
        [[label, f"{s['privacy_mean_ms']:.4f} / {s['privacy_p95_ms']:.4f}", f"{s['privacy_masked_ratio']:.2%}",
          f"{s['gradient_suppression_pct']:.5f}% / {s['worst_corner_suppression_pct']:.5f}%", s['center_max_error']]
         for label, s in (('AV-18 historical', old), ('AV-19', mask))])
    pipeline_table = markdown_table(
        ['Frosted + precision HUD', 'OSD mean / P95 ms', 'Wall FPS', 'vs layers off', 'Effective FPS', 'Final trail length'],
        [[label, f"{s['osd_compose_mean_ms']:.4f} / {s['osd_compose_p95_ms']:.4f}", f"{s['pipeline_wall_fps']:.3f}",
          '—' if s is old else f"{s['pipeline_wall_fps_delta_pct']:+.2f}%", f"{s['effective_fps']:.3f}",
          s.get('active_track_trail_len', '—')]
         for label, s in zip(('AV-18 historical', 'AV-19 both off', 'AV-19 both on'), (old, *pair), strict=True)])
    n = mask['frames_processed']
    mean_target = 'met' if mask['privacy_mean_ms'] < BUDGET_MS else 'not met'
    suppression_target = 'met' if mask['worst_corner_suppression_pct'] >= 98 else 'not met'
    historical_ratio = old['privacy_mean_ms'] / mask['privacy_mean_ms']
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 31. AV-19 / P26 frosted privacy and HUD layers', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.24 AV-19 / P26 毛玻璃脱敏与轨迹、雷达实测', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 19, marker)
        link = path.relative_to(EXPERIMENTS).as_posix() if target == REPORT_PATH else source
        previous = HISTORICAL.name if target == REPORT_PATH else f'experiments/{HISTORICAL.name}'
        section = f'''{heading}

[AV-19 observations]({link}) · [AV-18 historical reference]({previous}) · {limits}

**Mask only.** The same native AV-18 probe rotates mode order on all {n} decoded 560×480 frames of `102.mp4`. It times the BGR copy and privacy pass, not HUD, PiP, glyph drawing or scoring. P95 uses nearest rank including frame zero. Reduction = 100 × (1 − output / input) for squared horizontal and vertical BGR differences in four 112×48 glyph patches, pooled over {4*n} corners and separately for the worst corner. Center error is the maximum absolute channel difference in the 280×240 crop across all frames, not a claim about the burned HUD.

{probe_table}

The <{BUDGET_MS:g} ms **mean** target was **{mean_target}**; {mask['privacy_over_budget_frames']}/{n} frames took ≥{BUDGET_MS:g} ms (max {mask['privacy_max_ms']:.4f} ms). The ≥98% **per-corner** target was **{suppression_target}**. Historical / current mean time: {historical_ratio:.2f}×. AV-18 was a different run and build, not a same-round speedup measurement.

**Paired throughput.** Two lossless FIFO passes in table order, each with {n} outputs and CNN decisions. Both burn the actual precision HUD with `--privacy-mode frosted --burn-osd on --hud-style precision --phi-mask off`, CPU INT8 QDQ, two threads, spin off, fused front end, Kalman tracking and synchronous H.264 media. Only `--hud-trail` and `--hud-radar` change together. Wall FPS divides outputs by native pipeline wall seconds; effective FPS stops at the last inference decision. The paired delta uses AV-19 both off, not AV-18. It cannot separate the two layers or exclude order effects.

{pipeline_table}

**Controls and telemetry.** `--hud-trail on|off` and `--hud-radar on|off` both default to `on`. `POST /api/config` accepts `hud_trail` and `hud_radar` independently as booleans or `"on"` / `"off"`, not numbers. For example, `{{"hud_trail":false,"hud_radar":"on"}}` changes the next frame. `GET /api/health` schema 26 and `rt_engine_poll_latest_view_p26` expose `hud_trail_active` and `hud_radar_active` (configured 0/1, not pixel visibility) and `active_track_trail_len` (0–16, zero when disabled). The 2416-byte `RtTelemetryP26` extends the unchanged 2400-byte P25 prefix; P8–P25 layouts and polls are retained.

```bash
.venv/Scripts/python.exe experiments/benchmark_av19.py
# Regenerate from the published archive, or substitute the new path printed above.
.venv/Scripts/python.exe experiments/run_ablation.py --av19-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV19 from {source}; {count} rows')


def refresh_av20(archive_path):
    """Append one browser observation per source, retaining every earlier experiment."""
    path = archive_path.resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    link = path.relative_to(EXPERIMENTS).as_posix()
    result = json.loads(path.read_text(encoding='utf-8'))
    if (result['schema_version'] != 27 or result['video'] != '102.mp4' or
            result['offline_events'] != result['keyframes'] or not result['keyframes'] or
            any(result[key] for key in ('console_errors', 'external_requests', 'offline_requests'))):
        raise ValueError('AV-20 requires a successful P27 browser run')
    seconds = result['observation_seconds']
    if any(result['sample_' + key] <= 0 for key in ('waterfallPaints', 'ellipsePaints', 'contourPaints', 'loupeSamples')):
        raise ValueError('Missing concurrent visual layer evidence')
    for metric in ('received', 'rendered', 'raf'):
        if seconds < 4 or not math.isclose(result[metric + '_frames'] / seconds, result[metric + '_fps']):
            raise ValueError('Inconsistent browser measurement')
    limits = 'One local headless replay; Canvas draws are not display presents, clinical imaging or native throughput.'
    row = dict(result, experiment='av20', phase='P27', scope='browser', variant='theater-optical',
               source=source, limitations=limits)
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 32. AV-20 / P27 browser optical stage', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.25 AV-20 / P27 剧院驾驶舱与关键帧对比', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 20, marker)
        section = f'''{heading}

[AV-20 browser observations]({link if target == REPORT_PATH else source}) · {limits}

**Theater Focus (F).** Toggle the enlarged viewport and glass HUD. Cyan indicates scanning, amber indicates glare or withdrawal caution, and red indicates a confirmed observed primary track. The default 2.5× loupe samples only a local region of the decoded right feed on hover or lock. Its green/blue contrast is simulated, not acquired NBI. Tick marks are angular; a 1 mm reference appears only with a valid scale and sufficient space. The independent 95% ellipse uses the predicted center and native position covariance, not box size. Spatial Contours is a geometric attention proxy with optical-flow particles, not a probability map.

**Frame review.** Pipeline Waterfall shows decode, quality, preprocess, infer, postprocess, track and encode costs against 40 ms / 25 FPS. Hatched rows indicate skipped inference; stage sums are not E2E latency. Scrolling uses animation frames while visible, not a fixed 60 FPS guarantee. The filmstrip retains up to 16 decoded lock/suppression events. Wipe compares the same received frame before and after browser contrast, never a different FIFO timestamp. Export HTML embeds event images and interactive sliders; avoid sharing sensitive content. Reset clears the session collection.

**P27.** `rt_engine_poll_latest_view_p27` and `/api/health` schema 27 add `kalman_cov_rx`, `kalman_cov_ry` (one-sigma semiaxes in pixels; zero when unavailable natively), `kalman_cov_angle_rad`, `last_frame_infer_ms`, `last_frame_track_ms` and `frame_infer_skipped`. `RtTelemetryP27` is 2456 bytes with the original 2416-byte P26 prefix. P8–P26 polls remain available. No extra image transmission.

**Replay.** {result['browser']}, 1440×960, embedded server, CPU INT8 QDQ, two threads, detect interval 2, `102.mp4`. Theater, loupe, ellipse and spatial contours enabled. Over {seconds:.3f} s after startup: {result['received_frames']} received ({result['received_fps']:.2f} FPS), {result['rendered_frames']} successful right Canvas draws ({result['rendered_fps']:.2f} FPS), {result['raf_fps']:.2f} animation callbacks/s. Full run: {result['extrapolatedRows']} skipped-inference samples, {result['keyframes']} retained events. Live/offline split moved to {result['live_split_pct']}% / {result['offline_split_pct']}%; {result['console_errors']} console errors, {result['external_requests']} external requests, {result['offline_requests']} offline network requests.

```bash
.venv/Scripts/python.exe experiments/benchmark_av20.py
.venv/Scripts/python.exe experiments/run_ablation.py --av20-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements([row], archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV20 from {source}; {count} rows')


def refresh_av34(archive_path):
    """逐项复算覆盖率，按来源追加，重发同一份归档不重复计数。"""
    from experiments.benchmark_av34 import small_rescues, validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    limit = "低阈值关联可改善微小目标连续性，也可能引入短时低置信度候选波动，需结合时间持续性滤波综合判读。"
    rows = [dict(r, experiment="av34", phase="P41", schema_version=41, source=source,
                 active_ep="cpu", safety_first_active=int(r["variant"] == "on"), limitations=limit)
            for r in data["results"]]
    injected = rows[:2]
    table = ["| 原片 | 帧 | 有效追踪帧 | 覆盖率 | 增量 (百分点) | 挽救目标帧 | 平均匹配 IoU | 关联耗时 (µs/帧) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for off, on in zip(rows[2::2], rows[3::2], strict=True):
        video = "合计" if off["scope"] == "aggregate" else off["video"]
        iou = " → ".join(f'{r["multi_tracker_mean_iou"]:.3f}' if r["multi_tracker_mean_iou"] != ""
                         else "无匹配" for r in (off, on))
        delta = 100 * (on["tracked_frames"] - off["tracked_frames"]) / off["frames_captured"]
        table.append(f'| {video} | {off["frames_captured"]} | {off["tracked_frames"]} → {on["tracked_frames"]} | '
                     f'{off["track_coverage_pct"]:.2f}% → {on["track_coverage_pct"]:.2f}% | {delta:+.2f} | '
                     f'{on["small_lesion_rescued_count"]} | {iou} | '
                     f'{off["multi_tracker_us"]:.4f} → {on["multi_tracker_us"]:.4f} |')
    a, b = injected
    tiny = small_rescues(data)
    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 46. AV-34 / P41 安全优先双阈值多病灶追踪", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.39 AV-34 / P41 安全优先双阈值多病灶追踪", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 34, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧观测、配对计时与输入摘要]({link})。表中箭头均表示关闭 → 开启 Safety-First。{limit}

**原始四段视频。** CPU 双线程、INT8 QDQ、560 × 480、25 FPS、检测间隔 1，检测置信度下限 0.15。每段原片各跑两次，交替先后顺序。有效追踪帧要求至少一个 P41 实测框，排除仅预测帧。挽救按低分关联成功的目标帧累加，同一目标可以重复计入。

{chr(10).join(table)}

按有效视野复核，{rows[-1]['small_lesion_rescued_count']} 次挽救中有 {tiny} 次符合面积 <4% 条件，其余 {rows[-1]['small_lesion_rescued_count'] - tiny} 次仅满足短时模糊条件。平均 IoU 是关联前后两个实测框的交并比，按成功匹配次数加权，首帧新建不参与。耗时为 C++ 关联器内部逐帧计时的算术平均，排除推理、解码和网络。单次成对回放不能证明耗时优势。覆盖率没有使用病理或逐帧真实标签，不能解释为召回率、诊断准确率或新增独立病灶数。

**102.mp4 检测框注入。** 在每帧原始高分框旁加入一个移动的 16 × 16 微小框，每 12 帧先 5 帧 0.83，再 7 帧 0.32。两组共用输入和 C++ 关联器。以 IoU ≥ 0.5 确认注入目标，ID 变化比较相邻两次命中，包含断轨后重现。注入发生在检测后，仅考察关联连续性。

| 模式 | 命中帧 | 目标覆盖率 | ID 变化 | 挽救目标帧 | 同帧至少两个目标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | {a['tracked_frames']}/{a['frames_captured']} | {a['track_coverage_pct']:.2f}% | {a['injected_id_switches']} | {a['small_lesion_rescued_count']} | {a['multi_lesion_frames']} |
| on | {b['tracked_frames']}/{b['frames_captured']} | {b['track_coverage_pct']:.2f}% | {b['injected_id_switches']} | {b['small_lesion_rescued_count']} | {b['multi_lesion_frames']} |

设计参考 [foroughm423/polyp-detection-safety-first](https://github.com/foroughm423/polyp-detection-safety-first) 的双阈值防漏检思路。以下为本项目的实现和口径。

- `SafetyFirstMultiTracker` 最多维护 8 条轨迹。按 IoU 从大到小一对一匹配，先用 ≥0.45 的框（IoU ≥0.20），再用 [0.25, 0.45) 的框（IoU ≥0.30）续接未匹配轨迹。低分框不能建轨。框与有效视野相交的面积严格小于视野的 4% 时可持续续接，其他框仅在模糊主导时最多连续续接两帧。两次观测源帧号差超过 3 时原 ID 失效。
- `--safety-first on|off` 默认 on。两种服务均接受 `POST /api/config` 的 `{{"safety_first":false}}` 或 on/off 字符串。Schema 41 的 `safety_first` 表示请求状态，`safety_first_active` 表示当前帧模式。启停不清零累计值，新会话或病例切换重置。上游置信度过滤和质量衰减仍生效。
- `RtTelemetryP41` 为 4192 B。保留 P8–P40 的 ABI，`rt_engine_poll_latest_view_p41` 在 4176 B 前缀后追加 `safety_first_active`、`active_lesion_count`、`small_lesion_rescued_count` 和零值 `tracker_reserved`。健康接口和帧包另含 `active_lesions`、`multi_tracker_mean_iou`、`multi_tracker_matches` 和 `multi_tracker_ns`。
- 主锁定与测量继续使用光流追踪器。次级框以虚线和独立 L 编号显示，LOW 表示低分续接。离线 HTML、研究用二进制 DICOM TID 1500 SR（99RT 文本项）及 FHIR R4 Bundle（DiagnosticReport 扩展）记录模式、活跃数和累计挽救目标帧。该演示仅用于算法学习。

构建 Release 并保留本地模型与测试视频后，可复跑基准。第二条命令重复发布现有归档时保留原有记录，发布新一次测量时换成新生成的文件名。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av34.py
.venv/Scripts/python.exe experiments/run_ablation.py --av34-archive {source}
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or count < len(prior) or any(
            new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av34" and r["source"] == source]
    if len(published) != len(rows) or any(
            record[k] != str(v) for row, record in zip(rows, published) for k, v in row.items()):
        raise ValueError("AV-34 归档与 CSV 不一致")
    for target, content in docs:
        target.write_text(content, encoding="utf-8", newline="\n")
    print(f"AV-34 归档完成，共 {count} 条记录")


def refresh_av33(archive_path):
    """按来源发布已核验的成对回放，保留已有表头、记录和章节。"""
    from experiments.benchmark_av33 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    limit = "向心阻尼是名义管腔几何约束代理，未经真实电磁或光学空间定位仪标定。"
    rows = [dict(r, experiment="av33", phase="P40", schema_version=40, source=source,
                 active_ep="cpu", limitations=limit) for r in data["results"]]
    pairs = list(zip(rows[:-1:2], rows[1:-1:2], strict=True))
    bundle = rows[-1]
    table = ["| 原片 | 帧 | 末帧偏心距 (mm) | 峰值 (mm) | 平均增益 | 计算耗时 (µs/帧) | 阻尼次数 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a, b in pairs:
        table.append(f'| {a["video"]} | {a["frames_captured"]} | '
                     f'{a["odom_radial_offset_mm"]:.4f} → {b["odom_radial_offset_mm"]:.4f} | '
                     f'{a["odom_max_radial_mm"]:.4f} → {b["odom_max_radial_mm"]:.4f} | '
                     f'{b["odom_lcc_gain"]:.6f} | {a["odom_compute_us"]:.2f} → {b["odom_compute_us"]:.2f} | '
                     f'{b["odom_damped_steps"]} |')
    adjusted = sum(b["odom_lcc_adjusted_frames"] for a, b in pairs)
    anchors = sum(b["odom_anchor_frames"] for a, b in pairs)
    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 45. AV-33 / P40 光度校准、管腔约束与离线归档", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.38 AV-33 / P40 光度校准、管腔约束与离线归档", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 33, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧轨迹和打包耗时]({link})。{limit} 偏心距表示探头横向位置到虚拟轴线的距离。该读数受算法约束，不能用来估算真实定位误差或声称临床精度。

**成对回放**

LDPolypVideo 四段视频每组 614 帧，560×480、25 FPS、CPU 双线程、INT8、每帧检测，阈值 0.15。每段单独归零。箭头左侧关闭向心阻尼，右侧开启。两组都做相同光度校准，并开启 P34 中心测量，亮度补偿强度为零。

{chr(10).join(table)}

计算耗时为圆形视野采样、必要时灰度变换和位姿更新的原生墙钟时间，排除 LK 求解、P34 中心检测、模型推理和传输。两组各单次顺序回放，耗时受调度影响。{adjusted} 帧应用非单位增益，{anchors} 帧的 P34 中心置信度达到 0.45。两组只隔离阻尼影响，不能从该对照单独估计光度校准的收益。

**观测与接口**

- 参考 [CoIVO](https://github.com/HNUicda/CoIVO) 与 [SimCol-Entry](https://github.com/ESandML/SimCol-Entry) 的研究方向，独立实现帧间亮度校准和名义管腔约束。相邻帧在视野内切圆采样，剔除灰度低于 17 或达到 240 的像素，以前帧与当前帧比值的中位数估计增益。增益限制在 0.5 至 2，样本不足 64 或接近单位增益时保留原图。仅全局 LK 读取校正灰度，历史帧保留原值。
- 横向积分复用有效扫查位移与原有尺度，缺少标定时使用每视野对角线 50 mm 的名义值。1 mm 内自由移动，超出后按距离增加回拉系数，最大 0.35，外半径限于 12 mm。P34 中心可信时移动弹性平衡点，否则回到轴心。退镜深度沿用已有估算。OpenIGTLink TRANSFORM 和驾驶舱轨迹共用绝对横向坐标。
- `RtTelemetryP40` 为 4176 B，前 4160 B 保留 P39。`rt_engine_poll_latest_view_p40` 追加 `odom_lcc_gain`、`odom_radial_offset_mm`、`odom_damped_steps`、`clinical_bundle_exports`。Schema 40 健康接口与帧包另含 `odom_x_mm`、`odom_y_mm` 和 `odom_compute_ns`。

**原生归档**

`GET /api/export/bundle` 返回 `application/zip`，使用内存 ZIP32 STORE 与已有 CRC32。`102.mp4` 末帧经 FastAPI TestClient 预热 1 次，再测 {bundle["bundle_requests"]} 次，平均 {bundle["bundle_mean_ms"]:.3f} ms、{bundle["bundle_mean_bytes"]:.1f} bytes，范围 {bundle["bundle_min_bytes"]} 至 {bundle["bundle_max_bytes"]} bytes。计时涵盖进程内 HTTP 请求、序列化和审计记录，解压校验单独执行。审计记录随导出增长，包大小也会变化。

归档包含 `report_tid1500.dcm`、`fhir_bundle.json`、`audit_chain.json`、`photodoc_manifest.json` 和 `clinical_summary.html`。每次读回复核五项 CRC、DICOM Part 10 与 FHIR 内容一致性、留图摘要、离线报告、SHA-256 链和另外四项成员摘要。审计链取自导出前快照，生成后记录本次 ZIP 的摘要。包内摘要用于一致性核对，未提供外部签名。仅做项目内读回，未经完整标准符合性认证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av33.py
.venv/Scripts/python.exe experiments/run_ablation.py --av33-archive {source}
node tests/av29_playwright.cjs
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or count < len(prior) or any(
            new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av33" and r["source"] == source]
    if len(published) != len(rows) or any(
            record[k] != str(v) for row, record in zip(rows, published) for k, v in row.items()):
        raise ValueError("AV-33 归档与 CSV 不一致")
    for target, text in docs:
        target.write_text(text, encoding="utf-8")
    print(f"AV-33 归档完成，共 {count} 条记录")


def refresh_av32(archive_path):
    """核对逐帧统计后发布 AV-32，重复发布同一来源不增加行。"""
    from experiments.benchmark_av32 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    limit = ("边界不确定性和 5 mm / 10 mm 尺寸分档是基于名义工作距离与二维图像梯度的研究代理，"
             "未经实体标定尺或离体病理测量验证。")
    rows = [dict(r, experiment="av32", phase="P39", schema_version=39, source=source,
                 active_ep="cpu", limitations=limit) for r in data["results"]]
    original, paired = rows[:5], rows[5:]
    total = original[-1]
    clean, fixed, adaptive = paired

    def values(row, *fields):
        return " / ".join(f"{row[k]:.4f}" if k in row else "—" for k in fields)

    videos = markdown_table(
        ["原片", "帧", "有效", "评分均值 / P95", "半宽 P05 / 中位 / P95 (mm)",
         "缺测 / <5 / 5–<10 / ≥10 mm", "均耗 / P95 (µs)"],
        [["四段" if r["scope"] == "aggregate" else r["video"], str(r["frames_captured"]),
          str(r["boundary_valid_frames"]), values(r, "boundary_score_mean", "boundary_score_p95"),
          values(r, "half_mm_p05", "half_mm_median", "half_mm_p95"),
          " / ".join(str(r[f"size_tier_{n}_frames"]) for n in range(4)),
          f'{r["boundary_estimator_us"]:.2f} / {r["boundary_estimator_p95_us"]:.2f}'] for r in original])
    controls = markdown_table(
        ["102.mp4 对照", "共同有效帧 / 相邻帧对", "平均评分", "半宽中位数 (mm)", "中心位移标准差 (px)"],
        [[label, f'{r["boundary_valid_frames"]} / {r["boundary_pairs"]}', f'{r["boundary_score_mean"]:.4f}',
          f'{r["half_mm_median"]:.4f}', f'{r["center_jitter_px"]:.4f}']
         for label, r in zip(("原片，自适应", "注入，固定 R", "注入，自适应 R"), paired, strict=True)])

    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 44. AV-32 / P39 边界不确定性与尺寸分档", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.37 AV-32 / P39 边界不确定性与尺寸分档", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 32, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧记录与注入轮廓]({link})。{limit} 分档只描述尺寸，不能据此判断病理风险。半宽是启发式误差带，没有统计置信水平。

**四段原片**

{videos}

LDPolypVideo 共 {total["frames_captured"]} 帧，560×480、25 FPS，CPU 两线程，每帧检测，置信度阈值 0.15。沿用 AV-29 名义参数，焦距 500 px、主点 (280, 240)、径向畸变系数为零、工作距离 30 mm。均值与分位数按有效帧合并，P05、P95 取最近秩。共 {total["boundary_valid_frames"]} 帧可用，{total["size_tier_0_frames"]} 帧缺测。缺测表示没有可用于该读数的配对观测，不能推断病灶不存在。耗时为原生估计器墙钟时间，计入缺测快速返回，排除解码、检测、轮廓细化和传输。

**局部边缘模糊与阴影抖动**

{controls}

在 102.mp4 的 {clean["frames_captured"]} 帧中，按原片的 {clean["injected_frames"]} 个有效轮廓，在两侧各约 13 px 的窄带内施加 σ=5 px 高斯模糊及左右交替阴影，边界羽化后以 FFV1 无损保存。固定与自适应分支读取同一注入视频，只切换边界噪声倍率。固定分支沿用原有框尺度与置信度噪声模型。

三支均有有效测量、未冻结且两个注入中心分别距原片中心不超过 40 px 时纳入对照。仅使用各支内部轨迹 ID 均连续的相邻帧对。抖动按 sqrt(Var(Δx) + Var(Δy)) 计算，采用总体方差。注入后自适应分支评分相对原片变化 {adaptive["boundary_score_mean"] - clean["boundary_score_mean"]:+.4f}，相对固定分支的抖动抑制率为 {adaptive["jitter_suppression_pct"]:.2f}%。位移包含真实运动，筛选排除了失配与断轨。该结果不衡量定位精度、召回率或其他视频上的抑制率。

**实现和读数**

- 参照 UACANet 与 BDG-Net 关注边界模糊区域的思路，独立实现 C++ 窄带采样。沿配对轮廓法向在 ±1 和 ±4 px 处双线性采样，按边长合并亮度与色差对比、局部锐度及高亮低色差残留。评分范围 0–1。半宽取 (0.5 + 3.5 × 评分) px，按同一轮廓的物理等效直径与像素等效直径之比换算。
- 当前帧先关联、再细化轮廓。同一主轨迹下一次关联门控与四状态卡尔曼更新使用相同倍率 1 + 15 × max(0, (评分 − 0.20) / 0.80)²。缺测和低分保留基础噪声。交互遮挡期间维持同一轨迹上一次可靠读数，换轨和重启清空。
- 尺寸编码 0 缺测、1 Diminutive（<5 mm）、2 Small（5 至不足 10 mm）、3 Large（≥10 mm）。区间跨阈值时按中心值编码并明确提示。在没有有效尺度时保留图像评分，毫米半宽为 −1，分档为 0。无有效轮廓时两项连续量均为 −1。
- `RtTelemetryP39` 为 4160 B，保留 P38 的 4144 B 前缀。`rt_engine_poll_latest_view_p39`、Schema 39 健康接口、帧包及 OpenIGTLink TRANSFORM 元数据提供 `boundary_uncertainty_score`、`contour_uncertainty_mm`、`size_risk_tier`。DICOM TID 1500 SR 与 FHIR R4 使用 99RT 本地研究编码 BND-SCORE、BND-HALF、SIZE-TIER。缺测在 SR 中使用空数值序列和限定码，在 FHIR 中使用 `dataAbsentReason`。已做项目内读回核验，未经完整标准符合性认证。
- 驾驶舱用紫色半透明带表示评分，显示宽度随分数变化。尺寸区间、分档和冻结状态同步写入离线 Export Summary HTML。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av32.py
.venv/Scripts/python.exe experiments/run_ablation.py --av32-archive {source}
node tests/av29_playwright.cjs
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or count < len(prior) or any(
            new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av32" and r["source"] == source]
    if len(published) != len(rows) or any(
            record[k] != str(v) for row, record in zip(rows, published) for k, v in row.items()):
        raise ValueError("AV-32 归档与 CSV 不一致")
    for target, text in docs:
        target.write_text(text, encoding="utf-8")
    print(f"AV-32 归档完成，共 {count} 条记录")


def refresh_av31(archive_path):
    """仅从已核验的逐帧记录生成表格，保留历史行、扩展列和后续章节。"""
    from experiments.benchmark_av31 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    limit = "镜面高光漫反射修复是基于有效邻域插值的实时几何代理，无法还原大面积饱和截断下的真实黏膜细节。"
    rows = [dict(r, experiment="av31", phase="P38", schema_version=38, source=source,
                 active_ep="cpu", limitations=limit) for r in data["results"]]
    off, on = rows[:2]
    before, after = rows[-2:]
    injected = markdown_table(
        ["修复", "帧", "注入区 PSNR (dB)", "整帧 PSNR (dB)", "新增 Frangi 强响应像素",
         "LK 离群 / 参考", "均耗 / P95 (ms)"],
        [[label, str(r["frames_captured"]), f'{r["highlight_psnr_db"]:.3f}', f'{r["frame_psnr_db"]:.3f}',
          str(r["frangi_false_pixels"]), f'{r["lk_outliers"]} / {r["lk_valid"]}',
          f'{r["specular_restore_ms"]:.3f} / {r["specular_restore_p95_ms"]:.3f}']
         for label, r in zip(("关", "开"), rows[:2])])
    natural = markdown_table(
        ["原片", "帧", "累计修复像素", "像素/帧", "视野 VDI 均值（关 / 开）",
         "相邻帧平均绝对差（关 / 开）", "均耗 / P95 (ms)"],
        [["四段" if b["scope"] == "aggregate" else b["video"], str(b["frames_captured"]),
          str(b["specular_restored_pixels"]), f'{b["restored_px_per_frame"]:.2f}',
          f'{a["vdi_fov_mean"]:.6f} / {b["vdi_fov_mean"]:.6f}',
          f'{a["vdi_fov_abs_delta"]:.7f} / {b["vdi_fov_abs_delta"]:.7f}',
          f'{b["specular_restore_ms"]:.3f} / {b["specular_restore_p95_ms"]:.3f}']
         for a, b in zip(rows[2::2], rows[3::2], strict=True)])
    gain = on["highlight_psnr_db"] - off["highlight_psnr_db"]
    full_gain = on["frame_psnr_db"] - off["frame_psnr_db"]

    def change(a, b, key):
        return f'{100 * (b[key] / a[key] - 1):+.2f}%' if a[key] else "无可用基线"

    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 43. AV-31 / P38 镜面高光漫反射修复", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.36 AV-31 / P38 镜面高光漫反射修复", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 31, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧实测与误差统计]({link})。{limit}仅用于算法演示，不能据此判断病理性质或真实血管密度。

**合成高光对照**

{injected}

在 102.mp4 全部 {on['frames_captured']} 帧上注入三处移动椭圆白斑与两层晕圈，保留注入前图像作配对参考，不再编码。按所有通道的总平方误差计算 PSNR。注入区（含晕圈）变化 {gain:+.2f} dB，整帧变化 {full_gain:+.2f} dB。原帧仍可能有天然反光，整帧误差也计入注入区以外的修复。

在注入区向外扩展 6 px 的范围内，参考 Frangi 响应低于 0.20、处理后达到 0.20 的像素计为新增强响应，数量变化 {change(off, on, 'frangi_false_pixels')}。在前一原帧的相同范围内取最多 100 个角点，按相邻原帧 LK 成功跟踪的点配对，跟踪失败或与参考终点相差超过 3 px 计为离群，数量变化 {change(off, on, 'lk_outliers')}。两项均为注入扰动对照，参考光流也有估计误差。

**天然反光与视野 VDI**

{natural}

LDPolypVideo 四段共 {after['frames_captured']} 帧，560×480，25 FPS。开关两支使用相同的解码帧，调用原生 `VesselnessAnalyzer`，在固定内接圆内计算 Frangi 强响应面积占比，避免轮廓切换影响配对。此处的视野 VDI 与驾驶舱的病灶轮廓内 VDI 取样范围不同。按每段内部的 {after['vdi_adjacent_pairs']} 对相邻帧合并计算，平均绝对差相对变化 {change(before, after, 'vdi_fov_abs_delta')}。各段变化方向不同，不能据此认定天然视频的 VDI 稳定性普遍改善。原片无高光像素真值，计数只表示实际改写量。

时间取 CPU AVX2 单线程原生修复器的墙钟时间，含掩码、插值、输出及光流灰度修补，排除解码、Frangi、LK 和传输。P95 取全组帧耗时的最近秩。关闭时绕过算子，计 0。逐帧统计不跨视频拼接光流。

**实现与接口**

- 根据 Endoscopic-Artifact-Inpainting 和 UnReflectAnything 的高光分离与修复思路独立实现。未使用预训练修复网络。内接圆内 BGR 最大值至少 236 且极差不超过 32 视为核心。仅向相邻高亮低色差像素羽化 2 px。沿八个方向各搜索最多 32 步，亮度按距离倒数、色差按距离平方倒数加权。有效方向少于三个时保留原值，核心超过全幅三分之一时保留整帧。
- `--specular-restore on|off` 默认开启。原图供检测、曝光质量、器械识别及拼图筛选使用。修复图进入光流、Frangi 和显示链。未注释的原始 BGR 借用视图仍保留原图。发生旁路时显示原图，修复读数归零。
- `RtTelemetryP38` 为 4144 B，保留 P37 的 4128 B 前缀。`rt_engine_poll_latest_view_p38`、Schema 38 健康接口及帧包发布 `specular_restore_active`、`specular_restored_pixels`、`specular_restore_ms`。向 `POST /api/config` 发送 `{{"specular_restore":false}}` 或 `{{"specular_restore":true}}` 可在下一帧切换。健康字段 `specular_restore` 表示请求状态，暂停时已发布帧的读数保持不变。
- 光学区的 Specular Restore 开关可用于对比。Export Summary HTML 保存当前帧状态、像素数与耗时。DICOM TID 1500 SR 与 FHIR R4 按 99RT 本地研究编码 SPEC-ACTIVE、SPEC-PIXELS、SPEC-MS 导出，已做项目内读回核验，未做完整标准符合性认证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av31.py
.venv/Scripts/python.exe experiments/run_ablation.py --av31-archive {source}
node tests/av29_playwright.cjs
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or count < len(prior) or any(
            new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av31" and r["source"] == source]
    if len(published) != len(rows) or any(
            record[k] != str(v) for row, record in zip(rows, published) for k, v in row.items()):
        raise ValueError("AV-31 归档与 CSV 不一致")
    for target, text in docs:
        target.write_text(text, encoding="utf-8")
    print(f"AV-31 归档完成，共 {count} 条记录")


def refresh_av30(archive_path):
    """根据逐帧网格复算，再按来源追加。"""
    from experiments.benchmark_av30 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    limit = "管腔拼图与 Paris/NICE 分级均为二维研究代理，未经病理切片金标准或双目几何标定验证。"
    rows = [dict(r, experiment="av30", phase="P37", source=source,
                 scope="aggregate" if r["video"] == "all_4" else "video",
                 model=data["model"], schema_version=37, detect_interval=1, active_ep="cpu",
                 threshold=data["threshold"], limitations=limit) for r in data["results"]]
    table = markdown_table(
        ["序列", "Mt", "帧", "关键帧", "末帧覆盖率", "Paris 1 / 2", "NICE 1 / 2 / 3", "缺测", "拼图 µs/帧"],
        [["四段" if r["video"] == "all_4" else r["video"], "开" if r["variant"] == "mt_on" else "关",
          str(r["frames_captured"]), str(r["lumen_keyframes_count"]), f'{r["lumen_coverage_pct"]:.3f}%',
          f'{r["paris_1_frames"]} / {r["paris_2_frames"]}',
          f'{r["nice_1_frames"]} / {r["nice_2_frames"]} / {r["nice_3_frames"]}',
          str(r["phenotype_missing_frames"]), f'{r["lumen_mosaic_us"]:.2f}'] for r in rows])
    off, on = rows[-2:]
    delta = on["lumen_coverage_pct"] - off["lumen_coverage_pct"]

    def indices(run):
        samples = run["samples"]
        return [frame[0] for i, frame in enumerate(samples) if frame[2] > (samples[i - 1][2] if i else 0)]

    details = []
    for a, b in zip(data["runs"][::2], data["runs"][1::2], strict=True):
        before, after = indices(a), indices(b)
        if before != after:
            details.append(f'{a["video"]} 关闭时取帧 {before}，开启时取帧 {after}（从 0 计）。')
    cells = [sum(sum(x.bit_count() for x in run["grids"][-1]) for run in data["runs"][j::2] if run["grids"])
             for j in range(2)]
    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 42. AV-30 / P37 管腔覆盖拼图与联合研究表型", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.35 AV-30 / P37 管腔覆盖拼图与联合研究表型", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 30, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧遥测与关键帧网格]({link})。{limit}图像亮度梯度、色度和血管纹理不能确定真实隆起高度、黏膜面积或组织学性质。仅用于算法演示。

**四序列成对回放**

{table}

每组独立回放 LDPolypVideo 的同一批 614 帧（560×480，25 FPS），使用 `{data["model"]}`、CPU 双线程、检测间隔 1、阈值 {data["threshold"]}。只切换拼图器的 Mt，既有运动质量门控、器械保护与表型计算保持启用。关闭时每个空间关键帧计满一圈。开启后四段末帧覆盖率等权均值变化 {delta:+.2f} 个百分点。四段合计覆盖格数从 {cells[0]} 变为 {cells[1]}，未用真实覆盖标注评估准确率。{"".join(details)}

四段行的帧数、关键帧和分型计数为求和，覆盖率取各段末帧算术平均。时间为所有帧的原生拼图均耗，包括视野采样、关键帧判断与网格更新，排除检测、分级、网络及渲染。计时和异步轮廓可随调度变化。表型按帧计，含同一目标的重复观察。Mt 开启时 {on["frames_captured"] - on["phenotype_missing_frames"]} 帧可分级，缺测不计入任何类别。

**算法与接口**

- 设计参考 [EndoGSLAM](https://github.com/Loping151/EndoGSLAM) 的曝光筛选和稀疏关键帧思路，以及 PICCOLO 和 [deep-learning-colonoscopy](https://github.com/sing-group/deep-learning-colonoscopy) 的形态与表面表型任务。此处不运行 SLAM 或训练分型网络。
- 圆形视野的环带按顺时针划分 36 个扇区。每区 6 条射线、12 个径向采样点，至少 80% 曝光有效且有效点中至少 1/8 有局部纹理。过滤黑边、过曝、严重模糊和冲洗，至少 4 个扇区有效才参与拼图。首个有效帧初始化，随后光流累计弧长增加视野短边的 5% 或名义深度变化 3 mm 才取帧。按相机累计转角反向配准，同格重复观察只计一次。
- 分母固定为 36 × 24 = 864 格。深度每 3 mm 一层，末层合并 ≥69 mm 的尾段。深度沿用光流估计，无法定位真实褶皱或推断全肠检查率。`lumen_grid` 每层一个 36 位整数，最低位对应图像右方。WebGL2 与 Canvas 2D 共用完整快照，支持拖动查看背面，离线 HTML 展开所有扇区。换源或换病例重置拼图。
- 匹配实测主目标与有效轮廓，剔除低置信度读数。轮廓内外均值亮度差的绝对值加一半内部平均梯度，达到 24 记 Paris 1（0-Ip/Is），否则记 2（0-IIa）。Frangi VDI 加两倍归一化红蓝色度差（加项上限 0.30），按 0.15、0.45 两个阈值分为 NICE 1、2、3。均为启发式阈值。`tool_interaction_active` 时保持同一目标最近的有效分级，无基线则缺测。旧版 NBI `nice_type` 独立保留。
- `RtTelemetryP37` 为 4128 B，保留 P36 的 4112 B 前缀。`rt_engine_poll_latest_view_p37`、Schema 37 健康接口与帧包输出 `lumen_coverage_pct`、`lumen_keyframes_count`、`paris_class_code`、`nice_class_code`。表型缺测使用 ABI 0、JSON null、页面 --。
- DICOM TID 1500 SR 和 FHIR R4 Bundle 使用 99RT 本地研究编码，表型缺测分别写空 Measured Value Sequence 加 Numeric Value Qualifier（NO-PHENOTYPE）和 `dataAbsentReason`。OpenIGTLink v3 的 `ProbeToRAS` TRANSFORM 元数据使用同名 ASCII 键，缺测为文本 `null`。已做本项目读回核对，未做完整标准符合性验证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av30.py
.venv/Scripts/python.exe experiments/run_ablation.py --av30-archive {source}
node tests/av29_playwright.cjs
# 可选，已有 Node Playwright 时用它启动本地 Chromium，沿用原 CDP 断言
$env:RT_TEST_PLAYWRIGHT = "1"
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or count < len(prior) or any(
            new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av30" and r["source"] == source]
    if len(published) != len(rows) or any(
            not all(record[k] == str(v) for k, v in row.items()) for row, record in zip(rows, published)):
        raise ValueError("AV-30 归档与 CSV 不一致")
    for target, text in docs:
        target.write_text(text, encoding="utf-8")
    print(f"AV-30 归档完成，共 {count} 条记录")


def refresh_av29(archive_path):
    """按逐帧记录复算。相同来源重复运行不追加，已有行和列保持原值。"""
    from experiments.benchmark_av29 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    limit = "金属高光与轴向几何启发式检测，未经真实手术器械像素真值标定。"
    rows = [dict(r, experiment="av29", phase="P36", source=source,
                 scope="aggregate" if r["video"] == "all_4" else "video",
                 model=data["model"], schema_version=36, detect_interval=1, active_ep="cpu",
                 threshold=data["threshold"], limitations=limit) for r in data["results"]]
    off, on = rows[:2]
    shifts = markdown_table(
        ["冻结窗口", "关闭时最大偏移", "开启时最大偏移", "抑制率", "有效帧 关 / 开"],
        [[label, f'{off[key + "_max_shift"]:.6f}', f'{on[key + "_max_shift"]:.6f}',
          f'{on[key + "_suppression_pct"]:.2f}%', f'{off[key + "_valid"]} / {on[key + "_valid"]}']
         for key, label in (("area", "投影面积 mm²"), ("irregularity", "不规则度"), ("vdi", "VDI"))])
    controls = markdown_table(
        ["原始视频", "帧数", "检出帧", "表观误检率", "冻结帧", "保护器 µs/帧", "回放耗时 s"],
        [[r["video"], str(r["frames_captured"]), str(r["tool_frames"]), f'{r["tool_fpr_pct"]:.4f}%',
          str(r["frozen_frames"]), f'{r["guard_us"]:.2f}', f'{r["elapsed_s"]:.3f}'] for r in rows[2:]])
    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 41. AV-29 / P36 器械交互与定量冻结", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.34 AV-29 / P36 器械交互与定量冻结", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 29, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧数值归档]({link})。InstrumentGuard 默认开启，使用纯 C++ 与已有 OpenCV，无需器械分割权重。{limit}仅供教学研究，不能用于临床避碰或切除决策。

在 `102.mp4` 前 {data["frames"]} 帧上，以 FFV1 无损保存同一段渐进伸入序列。第 {data["injection"][0]}–{data["injection"][1]-1} 帧加入水平金属杆、高光芯线和钳口，随后移除。关闭与开启各独立回放一次。两组取保护开启时的 {on["contact_frames"]} 个交互帧，用同一目标接触前最近的有效非低置信实测值（第 {on["reference_frame"]} 帧，从 0 计）作为共同基线。最大偏移为有效帧与该基线的最大绝对差，缺测不补零。抑制率为 1 减去开启与关闭时的偏移之比。冻结直接复用基线，零偏移只说明保持功能生效。运动和分割本身也会改变关闭组读数。

{shifts}

- 注入检出 {on["detected_frames"]}/{on["injected_frames"]} 帧，进入干预阶段 {on["intervention_frames"]} 帧。尖端平均欧氏误差 {on["tip_mae_px"]:.3f} px，最大 {on["tip_max_px"]:.3f} px。可测 {on["distance_frames"]} 帧，距离 MAE {on["distance_mae_mm"]:.4f} mm，最大 {on["distance_max_mm"]:.4f} mm。参考值由已知注入尖端到同帧输出轮廓的独立点到多边形计算获得。模拟内参 fx = fy = 500 px、主点 (280, 240)、零畸变、工作距离 30 mm。该比较无法衡量真实轮廓、深度或标定误差。
- 合成序列保护器均耗 {on["guard_us"]:.2f} µs/帧，整段回放关闭 {off["elapsed_s"]:.3f} s、开启 {on["elapsed_s"]:.3f} s。原生计时覆盖检测、交互判定、测距与基线维护。回放计时含逐帧推理、轮询、健康检查和 EOF 排空，不含启动和生成视频。两次单独回放的耗时差受调度和异步分割影响。
- 原始 LDPolypVideo 按无器械假设统计检出帧占比。四段均为 560×480、25 FPS，`{data["model"]}`，CPU 双线程，阈值 {data["threshold"]}，逐帧推理。初次回放中 `103.mp4` 的弯曲亮带触发过一次误检。下表为增加方向矩形填充率筛选后的同集复测，四段参与调试，不能代表独立测试集性能。

{controls}

**接口与边界**

- 圆形视野内筛选低饱和亮芯线，检查边缘连通性、长宽比和沿轴高光连续性。可由调用方提供 `InstrumentHead` 接入可选 ONNX 头。暗色、偏色、弯曲、截断和多个器械均可能失检，强反光可能误检。器械在场驱动既有阶段机，连续至少 3 帧且满 120 ms 后进入 `INTERVENTION`（4）。
- 杆身穿过锁定框或尖端接近框边（芯线半宽至少 2 px，另加短边的 10%）立即冻结。框收缩时也检查仍相交的最近无遮挡框。暂停新 ROI 分割和 VDI 计算，复用同锁定 ID 的稳定形态量（含等效直径）和 VDI。无基线按原有缺测规则显示，换锁、换病例及旁路清空。VDI 冻结时 `frangi_roi_ms` 为 0。
- `tool_lesion_distance_mm` 是去径向畸变后在名义工作平面上到闭合轮廓各线段的最小无符号距离。尖端在内部时仍计算至边界的距离。无器械、无实测锁定、无有效配对轮廓或无内参时缺测。分割轮廓沿用已有的 12 帧时效限制。使用 `--camera-fx`、`--camera-fy`、`--camera-cx`、`--camera-cy`、`--camera-dist-k1`、`--camera-dist-k2`、`--working-dist-mm` 配置。
- `RtTelemetryP36` 4112 B 保留 P35 的 4088 B 前缀。`rt_engine_poll_latest_view_p36`、Schema 36 和帧包提供 `tool_present`、`tool_interaction_active`、`tool_tip_x`、`tool_tip_y` 与 `tool_lesion_distance_mm`。坐标按画面宽高归一化，缺测为 ABI −1、JSON null。驾驶舱准星与连线使用同帧投影端点，离线 Export Summary HTML 同步冻结状态。
- 二进制 TID 1500 SR 与 FHIR R4 Bundle 使用 99RT 本地数值编码。SR 省略缺测 NUM 并写入说明，FHIR 使用 `dataAbsentReason`。OpenIGTLink v3 在原 `PolypMemory` POINT 列表追加 `ToolTip`，组名 `Tool/Live/数值mm` 或 `Tool/Frozen/数值mm`，缺测写 `NAmm`，无器械时省略该点。位置沿用图像平面的近似 RAS 变换。此为研究扩展，未做完整标准符合性验证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av29.py
.venv/Scripts/python.exe experiments/run_ablation.py --av29-archive {source}
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av29" and r["source"] == source]
    if len(published) != len(rows) or any(
            not all(record[k] == str(v) for k, v in row.items()) for row, record in zip(rows, published)):
        raise ValueError("AV-29 归档与 CSV 不一致")
    for target, text in docs:
        target.write_text(text, encoding="utf-8")
    print(f"AV-29 归档完成，共 {count} 条记录")


def refresh_av28(archive_path):
    """核对逐帧证据，按来源去重追加。历史列和值一并保留。"""
    from experiments.benchmark_av28 import PHASES, validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    rows = [dict(r, experiment="av28", phase="P35", source=source,
                 scope="aggregate" if r["video"] == "all_4" else "video",
                 model=data["model"], schema_version=35, detect_interval=1, active_ep="cpu",
                 threshold=data["threshold"], limitations="运动与光学启发式时序代理，未经完整解剖部位标注验证。")
            for r in data["results"]]
    table = markdown_table(
        ["视频", "帧", "推进 %", "退镜 %", "精查 %", "冲洗 %", "干预 %", "切换", "净退镜 s", "留图",
         "全帧均分", "留图均分", "相对提升", "阶段 µs/帧"],
        [[r["video"], str(r["frames_captured"]), *(f'{r[k.lower() + "_pct"]:.2f}' for k in PHASES),
          str(r["phase_transitions"]), f'{r["effective_withdrawal_sec"]:.2f}', str(r["autodoc_captured_count"]),
          f'{r["frame_quality_mean"]:.4f}', f'{r["autodoc_quality_mean"]:.4f}',
          f'{r["autodoc_gain_pct"]:+.2f}%', f'{r["workflow_phase_us"]:.3f}'] for r in rows])
    docs = []
    for target, heading, marker in (
            (REPORT_PATH, "## 40. AV-28 / P35 工作流阶段与自动留图", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.33 AV-28 / P35 工作流阶段与自动留图", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 28, marker)
        link = path.name if target == REPORT_PATH else source
        absent = "、".join(label for label, name in zip(("推进", "退镜", "精查", "冲洗", "干预"), PHASES)
                          if not rows[-1][name.lower() + "_pct"])
        caveat = f"四段中未触发{absent}，相应分支仅有合成测试证据。" if absent else ""
        section = f"""{heading}

[逐帧实测归档]({link})。LDPolypVideo 四段短视频，560×480、25 FPS，CPU 双线程，`{data["model"]}`，阈值 {data["threshold"]}，每段独立启动原生 DLL，逐帧同步推理，MJPEG，关闭音频、导航与光照补偿。检查阶段是基于运动与光学特征的启发式时序代理，未经完整解剖部位标注验证。{caveat}阶段占比不能解释为识别准确率。

{table}

- 全局光流扩张表示推进候选，收缩表示退镜候选。使用通过一致性检查的每秒对数缩放，±0.04 内沿用已确认方向。当前帧器械检测、高反光和低速近距高 VDI 依次优先。切换需连续至少 3 帧且驻留满 120 ms。初始为推进，按视频内相邻帧计切换。退镜净时长只累计已确认且方向相符、光流可信、无降质与快速扫查的源帧，每帧至多 1/FPS 秒，丢帧和旁路不补时。
- 异步队列复用原生 Laplacian 方差 L 和反光率 G，评分为 0.45 L/(L+100) + 0.25 (1−G) + 0.15 居中度 + 0.15 置信度。居中度由框中心到画面中心的归一化距离计算，缺少实测锁定框时后两项为零。帧分取该帧实测目标的最高分。每阶段及每个去重病灶独立择优，同帧合并，最多 24 张，满时优先保留阶段代表。队列忙时放弃候选并计数，本次丢弃 {rows[-1]["autodoc_dropped_frames"]} 帧。
- 全帧和留图分别按帧数和不同留图数汇总。相对提升为留图均分除以全帧均分再减一。选图和评估使用同一启发式分数，无法证明诊断收益。耗时只覆盖原生状态机的单次更新，含计时开销，不含已有光流、推理、缩略图编码与 HTTP。
- `RtTelemetryP35` 为 4088 B，完整保留 P34 的 4072 B 前缀。`rt_engine_poll_latest_view_p35`、Schema 35 与实时包提供阶段、有效退镜秒数和留图数。阶段编号 0–4 依次为 `ADVANCEMENT`、`WITHDRAWAL_INSPECTION`、`CLOSEUP_VASCULAR`、`MUCOSAL_WASH`、`INTERVENTION`。留图数随后台处理更新，结束时排空队列。
- `GET /api/photodoc` 返回 `timeline`、评分统计及 `photos`，含阶段、源帧、时间戳、病灶 ID 和 `thumbnail_png_base64`。`POST /api/photodoc/reset` 清空当前画廊与评分，保留时间轴和计时。驾驶舱可预览，Export Summary HTML 内嵌 PNG。二进制 TID 1500 SR 与 FHIR R4 Bundle 以 99RT 本地编码写入数值，以 SR 文本和 DiagnosticReport 扩展记录阶段起点。仅供学习，未做完整标准符合性验证。四角遮蔽无法保证去标识化，分享前需复核。基准归档只保留数值与阶段信息。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av28.py
.venv/Scripts/python.exe experiments/run_ablation.py --av28-archive {source}
```

"""
        docs.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) != count or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av28" and r["source"] == source]
    if len(published) != len(rows) or any(
            not any(all(record[k] == str(v) for k, v in row.items()) for record in published) for row in rows):
        raise ValueError("AV-28 归档与 CSV 不一致")
    for target, text in docs:
        target.write_text(text, encoding="utf-8")
    print(f"AV-28 归档完成，共 {count} 条记录")


def refresh_av27(archive_path):
    """Recompute all four groups before changing any archived measurements."""
    from experiments.benchmark_av27 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    rows = [dict(r, experiment="av27", phase="P34", source=source, scope="video",
                 model=data["model"], schema_version=34, detect_interval=1, active_ep="cpu",
                 threshold=data["threshold"], limitations="二维图像代理，未标定。本机同步回放，含调度开销。")
            for r in data["results"]]
    table = markdown_table(
        ["模式", "光学", "帧数", "平均 FPS", "P50 ms", "P95 ms", "P99 ms", "P99.9 ms",
         "准时率", "光学 ms/帧", "工作集 Δ MiB", "高置信帧"],
        [[mode, label, str(r["frames_captured"]), f'{r["effective_fps"]:.2f}',
          *(f'{r["response_" + q + "_ms"]:.3f}' for q in ("p50", "p95", "p99", "p999")),
          f'{r["on_time_pct"]:.2f}%' if "on_time_pct" in r else "—",
          f'{r["optics_comp_ms"]:.3f}', f'{r["working_set_delta_mib"]:+.2f}', str(r["lumen_confident_frames"])]
         for mode, label, r in zip(("30 FPS", "30 FPS", "AFAP", "AFAP"), ("关", "开", "关", "开"), rows)])
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, "## 39. AV-27 / P34 径向照度与肠腔中心", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.32 AV-27 / P34 径向照度与肠腔中心", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 27, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧实测归档]({link})。LDPolypVideo `102.mp4`，560×480，`{data["model"]}`，CPU 双线程，阈值 {data["threshold"]}，逐帧推理，同步 MJPEG，关闭音频和导航服务。每组 {data["rounds"]} 轮 × {data["frames"]} 帧，交替模式并平衡开关先后顺序。先各预热 12 帧，正式轮次各建独立会话，保留每轮首帧。

{table}

- 30 FPS 由独立生产线程按单调时钟的绝对时刻投递文件帧序号，保持 FIFO 顺序。关闭与开启时平均输入分别为 {rows[0]['feed_fps']:.3f} 和 {rows[1]['feed_fps']:.3f} FPS，投递偏迟 P99 分别为 {rows[0]['feed_p99_ms']:.3f} 和 {rows[1]['feed_p99_ms']:.3f} ms。延迟从计划采集时刻算到同帧 P34 轮询返回，包含迟发与积压。下一节拍前返回计为准时，不跳帧、不重置落后时钟。关闭和开启时消费端启动偏迟的 P99 分别为 {rows[0]["dispatch_p99_ms"]:.3f} 和 {rows[1]["dispatch_p99_ms"]:.3f} ms。回放只覆盖本机文件读取、推理与遥测，不含物理采集、网络和浏览器显示。单独从 step 到轮询返回的 P99 分别为 {rows[0]['service_p99_ms']:.3f} 和 {rows[1]['service_p99_ms']:.3f} ms，持续低于输入速率时，排队使端到端延迟随片长增长。
- AFAP 无休眠，延迟从调用 `step` 到取回 P34。FPS 为每轮帧数除以实耗时间后取算术平均，关闭范围 {rows[2]["fps_min"]:.2f}–{rows[2]["fps_max"]:.2f}，开启范围 {rows[3]["fps_min"]:.2f}–{rows[3]["fps_max"]:.2f}。工作集为每轮进程 RSS 结束减开始的均值，包含缓存和分配器波动，不能据此判断长期泄漏。分位数合并各组帧后线性插值，每组 968 帧，P99.9 接近最大值，受极少数样本影响。开关差异还包含 BGR 预处理路径变化和系统负载，不宜全部归因于 LUT。
- 默认关闭。原生 CLI 或 Python Web CLI 可加 `--optics on --optics-strength 0.7`，也可在驾驶舱切换或 POST `/api/config` 发送 `{{"optics_enabled":true,"optics_strength":0.7}}`。强度范围 0–1，开启且强度为 0 时只定位。径向增益按归一化半径平方预计算，中心保留亮度余量，边缘增益限幅，已截断的高光无法恢复。校正在光流、推理和地形采样之前执行。`optics_comp_ms` 包含定位与必要的建表。
- 暗连通域重心与邻域梯度法线交点融合，左上角为原点，坐标归一化。置信度达到 0.45 时跟踪，否则平滑回到 (0.5, 0.5)。青色与灰色准星分别表示跟踪与回退。P28 按动态锚点分区，保留会话累计覆盖语义。高置信帧数包含重复回放，不代表定位准确率。肠腔中心与径向照度补偿均为基于图像亮度梯度的二维光学代理，未经内窥镜双目或深度标定板实测，不提供解剖定位或定量深度。
- `RtTelemetryP34` 为 4072 B，完整保留 P33 的 4056 B 前缀。`rt_engine_poll_latest_view_p34`、Schema 34、RTFR 和离线 HTML 同步四项读数。二进制 TID 1500 SR 与 FHIR R4 采用本地 99RT 代码，关闭时不把回退坐标当作测量值。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av27.py
.venv/Scripts/python.exe experiments/run_ablation.py --av27-archive {source}
```

"""
        documents.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) < len(prior) or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av27" and r["source"] == source]
    if len(published) != len(rows) or any(
            not any(all(record[k] == str(v) for k, v in row.items()) for record in published) for row in rows):
        raise ValueError("AV-27 归档与 CSV 不一致")
    for target, text in documents:
        target.write_text(text, encoding="utf-8")
    print(f"AV-27 归档完成，共 {count} 条记录")


def refresh_av26(archive_path):
    """校验两次回放的字节账目，按来源幂等追加，逐字段核对历史记录。"""
    from experiments.benchmark_av26 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    rows = [dict(r, experiment="av26", phase="P33", source=source, scope="video",
                 model=data["model"], schema_version=33, detect_interval=1, active_ep="cpu",
                 threshold=data["threshold"], limitations="单次本机 TCP 配对，视觉位姿与名义深度近似。")
            for r in data["results"]]
    off, on = rows
    change = 100 * (on["effective_fps"] / off["effective_fps"] - 1)
    table = markdown_table(
        ["订阅", "帧数", "序列化 µs/帧", "CRC 通过/接收", "接收字节", "Mbit/s", "FPS", "锁定点/休眠点"],
        [[label, str(r["frames_captured"]), f'{r["igtl_serialization_us_per_frame"]:.2f}',
          f'{r["igtl_crc_passed"]}/{r["igtl_packets_sent"]}', str(r["igtl_bytes_sent"]),
          f'{r["igtl_rx_mbps"]:.2f}', f'{r["effective_fps"]:.3f}',
          f'{r["igtl_lock_points"]}/{r["igtl_ghost_points"]}']
         for label, r in zip(("无客户端", "1 个客户端"), rows)])
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, "## 38. AV-26 / P33 OpenIGTLink v3 导航推流", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.31 AV-26 / P33 OpenIGTLink v3 导航推流", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 26, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

原生 CLI 与 Python Web CLI 默认在播放期间监听本机 `127.0.0.1:18944`。`--igtl-port 0` 关闭推流，`--igtl-port auto` 请求系统分配端口，实际值见 `/api/health` 的 `igtl_port`。直接使用 DLL 或库接口时默认关闭，启动前可用 `rt_engine_configure_igtl` 或 `CppCoreEngine.create(..., igtl_port=-1)` 请求动态端口。仅限本机可信环境，TCP 未加密、无认证，勿用于可识别患者的影像。

```powershell
cpp_engine/build/rt_engine_cli.exe --serve --port 2002 --web-dir web --igtl-port 18944
```

在驾驶舱启动视频后可暂停，在同机 3D Slicer 的 OpenIGTLinkIF 中新建 Client，填写上述地址和端口，连接后恢复播放。查看 `EndoscopeRGB`、`ProbeToRAS` 和 `PolypMemory` 三种设备。可将演示探头模型挂到变换节点下。实测使用独立 Python 客户端，未验证具体 Slicer 版本的渲染与节点导入行为。

- [OpenIGTLink 头结构](https://github.com/openigtlink/OpenIGTLink/blob/master/Source/igtlutil/igtl_header.h)与[消息封装](https://github.com/openigtlink/OpenIGTLink/blob/master/Source/igtlMessageBase.cxx)使用 58 B 通用头（版本 2）、12 B 扩展头和末尾 2 B 空元数据索引。大端编码，CRC-64/ECMA-182 覆盖整个消息体。每帧三包共享消息 ID 和 Unix 32.32 时间戳。
- IMAGE 为单层 RGB8，单位方向，优先采用校准间距，缺测时用名义 50 mm 视场对角线估算。TRANSFORM 的 12 个列序浮点数表示 4×4 齐次矩阵的前三行。平移累加 P28 平滑光流步长（−dx、+dy），绕 Z 轴累加背景旋转，Z 取 `sweep_depth_mm`。该位姿基于视觉光流与名义退镜深度近似映射，未经电磁或光学空间定位仪实测，不提供解剖配准。
- POINT 将实测锁定框中心投影到上述局部坐标系，单位 mm。休眠点沿用最后一次观测的位置，不随当前探头移动。无点时仍发送空列表。参考 [PlusLib 服务端](https://github.com/PlusToolkit/PlusLib/blob/master/src/PlusServer/vtkPlusOpenIGTLinkServer.cxx)，采用独立连接状态。最多 8 个订阅端共享一份编码，每个慢端只保留正在发送及最新候发的一组，积压时可跳帧。
- `RtTelemetryP33` 为 4056 B，保留 P32 全部 4032 B 前缀。`rt_engine_poll_latest_view_p33`、Schema 33、驾驶舱和离线 HTML 展示监听端口、连接数、完整报文数和 TCP 已写字节。报文数按客户端累计，字节数包含短写。离线报告展示最后快照。

{table}

[本轮原始计时与计数]({link})。在 `102.mp4` 上按无订阅、单订阅顺序各回放 242 帧，CPU 双线程、INT8 QDQ、逐帧推理、同步 MJPEG、音频关闭。序列化计时含 BGR 转 RGB、封包与 CRC，不含推理、姿态计算和 socket 写入。端到端从首个 step 前计至末帧处理和 TCP 接收均完成，按十进制 Mbit/s 计，独立客户端随后逐包校验。无订阅时未生成报文。单次配对 FPS 变化为 **{change:+.2f}%**，受顺序与系统负载影响。点数按逐帧记录累计，同一目标可多次出现。此结果只覆盖本机回放。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av26.py
.venv/Scripts/python.exe experiments/run_ablation.py --av26-archive {source}
```

"""
        documents.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) < len(prior) or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av26" and r["source"] == source]
    if len(published) != len(rows) or any(
            not any(all(record[k] == str(v) for k, v in row.items()) for record in published) for row in rows):
        raise ValueError("AV-26 归档与 CSV 不一致")
    for target, text in documents:
        target.write_text(text, encoding="utf-8")
    print(f"AV-26 归档完成，共 {count} 条记录")


def refresh_av25(archive_path):
    """逐帧复算，按来源、模式和序列保留每次实测。"""
    from experiments.benchmark_av25 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    rows = [dict(row, experiment="av25", phase="P32", source=source, model=data["model"],
                 scope="aggregate" if row["video"] == "all_4" else "video",
                 schema_version=32, detect_interval=1, active_ep="cpu", threshold=data["threshold"],
                 iou_threshold=data["iou"], lost_frames=data["lost_frames"],
                 limitations="稀疏标注，无病灶身份真值，BBPS 为单帧图像代理。")
            for row in data["results"]]
    by_mode = {(r["video"], r["variant"]): r for r in rows}
    cells = []
    for name in (*TEST_FRAMES, "all_4"):
        off, on = (by_mode[name, mode] for mode in ("off", "on"))

        def pair(key, fmt=""):
            return " / ".join(format(r[key], fmt) for r in (off, on))
        cells.append([name, off["frames_captured"], off["raw_track_ids"], pair("unique_lesion_count"),
                      pair("reid_recall_count"), pair("bbps_score_mean", ".3f"), pair("false_positive_events"),
                      pair("unknown_events"), pair("event_fp_per_min", ".2f")])

    table = markdown_table(["序列", "帧", "原轨迹 ID 数", "独立事件", "召回", "平均 BBPS 代理",
                            "FP 事件", "未知", "FP/min"], cells)
    off, on = (by_mode["all_4", mode] for mode in ("off", "on"))
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, "## 37. AV-25 / P32 折皱遮挡记忆与清洁度代理", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.30 AV-25 / P32 折皱遮挡记忆与清洁度代理", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 25, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[逐帧实测归档]({link})。每格按关闭 / 开启记忆排列。两组均使用 CPU、2 线程、逐帧推理、置信度阈值 {data['threshold']}、25 fps。同一序列的实测框与清洁度逐帧一致。合计 {off['frames_captured']} 帧，独立事件由 {off['unique_lesion_count']} 个变为 {on['unique_lesion_count']} 个，召回 {on['reid_recall_count']} 次。

{table}

仅为已确认且实际观测到的轨迹分配会话内编号。连续缺失 {data['lost_frames']} 帧后，关闭组把下一次锁定计为新事件，开启组进入 GHOST_MEMORY。原轨迹 ID 可能在滑行后复用，表中另列去重后的原始 ID 数。每段独立重置，最多保留最近 16 个锚点，按源时间在离场 15 秒后过期。默认缺失阈值 8 帧是工程设定。回归位置、ROI 归一化色彩直方图与尺寸共同匹配，仅在主轨迹取得配对测量时更新直径和 VDI，缺测时保留该编号上次有效值。VDI 可用时参与比较。两次都有标定才比较等效毫米直径，本次未提供标定，采用像素尺寸。虚线框标记历史位置，计时从最后一次实测开始。

每 8 帧有一份标注，包含显式阴性。每个阳性帧只允许最高 IoU 且达到 0.5 的一个实测框命中。按持久编号汇总，覆盖标注帧且从未命中的事件计一次 FP，完全未覆盖标注的事件计为未知。FP/min 为 FP 事件数除以完整视频分钟数，汇总按总时长计算。数据没有跨遮挡身份或折皱真值，召回次数表示算法合并次数，无法验证真实去重准确率。短片与稀疏标注限制了该估计的可靠性。

BBPS Proxy 是基于色彩与清晰度统计的单帧图像清洁度代理。椭圆视野内按可见黏膜比例、未遮挡比例和局部对比度加权到 0–3，低于 1.5 显示提示。均值按帧加权。未进行临床分段评分或临床验证，色调和光照变化会影响结果。

`RtTelemetryP32` 为 4032 B，P31 前缀保持 2576 B。Schema 32 同步输出事件总数、召回次数、BBPS 代理、轨迹编号映射和幽灵锚点。二进制 SR 和 FHIR R4 使用本地代码 `99RT/UNIQUE`、`REID`、`BBPS-PROXY`，报告采用会话计数和当前帧分数。缺测分数在 ABI 中为 −1，在 JSON 中为 null。命令行可用 `--polyp-memory on|off` 和 `--memory-lost-frames 8` 设置。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av25.py
.venv/Scripts/python.exe experiments/run_ablation.py --av25-archive {source}
```

"""
        documents.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) < len(prior) or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史记录发生变化")
    published = [r for r in saved if r["experiment"] == "av25" and r["source"] == source]
    if len(published) != len(rows) or any(
            not any(all(record[k] == str(v) for k, v in row.items()) for record in published) for row in rows):
        raise ValueError("AV-25 归档与 CSV 不一致")
    for target, text in documents:
        target.write_text(text, encoding="utf-8")
    print(f"AV-25 归档完成，共 {count} 条记录")


def refresh_av24(archive_path):
    """逐帧复核后按序列、阈值及汇总行归档。"""
    from experiments.benchmark_av24 import DEFAULT, THRESHOLDS, validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    results = data["results"]
    rows = []
    for row in results:
        pooled = row["video"] == "all_4"
        rows.append(dict(row, experiment="av24", phase="P31", variant=f"conf-{row['threshold']:.2f}",
                         scope="aggregate" if pooled else "video", source=source, model=data["model"],
                         schema_version=31, detect_interval=1, active_ep="cpu", iou_threshold=data["iou"],
                         lock_frames=data["lock_frames"], limitations="稀疏标注，未锁定记缺测，VDI 为暗线纹理代理。"))

    def fmt(value, digits=4):
        return "缺测" if value is None else f"{value:.{digits}f}"

    def point(row):
        return [row["video"], f"{row['threshold']:.2f}", f"{row['matched_frames']}/{row['positive_frames']}",
                fmt(row["sensitivity"]), f"{row['false_positives']}/{row['labeled_frames']}",
                fmt(row["fp_per_frame"]), row["ttfd_videos"], fmt(row["ttfd_ms"], 1)]

    header = ["序列", "置信度", "TP/阳性帧", "Sensitivity", "FP/标注帧", "FP/frame", "锁定序列数", "TTFD (ms)"]
    aggregate = markdown_table(header, [point(r) for r in results if r["video"] == "all_4"])
    clips = markdown_table(header, [point(r) for r in results if r["video"] != "all_4"])
    base = [r for r in results if r["threshold"] == DEFAULT]
    roi = markdown_table(["序列", "VDI 有效/总帧", "缺测帧", "VDI 均值", "Frangi 均值 (ms)", "P95 (ms)",
                          "首阳性帧", "锁定帧", "TTFD (ms)"], [
        [r["video"], f"{r['valid_vdi_frames']}/{r['frames_captured']}", r["missing_vdi_frames"],
         fmt(r["vascular_density_index_mean"], 6), fmt(r["frangi_roi_ms_mean"]), fmt(r["frangi_roi_ms_p95"]),
         r.get("onset_frame", "—"), "—" if "lock_frame" not in r else (r["lock_frame"] if r["lock_frame"] is not None else "未锁定"),
         fmt(r["ttfd_ms"], 1)] for r in base])
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, "## 36. AV-24 / P31 多尺度 Frangi 与四序列 FROC、TTFD", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.29 AV-24 / P31 多尺度 Frangi 与四序列 FROC、TTFD", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 24, marker)
        report = target == REPORT_PATH
        links = (path.name, "../docs/IEC_62304_TRACEABILITY.md") if report else (source, "docs/IEC_62304_TRACEABILITY.md")
        details = (f"\n逐序列工作点如下，未锁定时 TTFD 为空。\n\n{clips}\n" if report else
                   "\n[逐序列工作点](experiments/ablation_report.md)及 [CSV](experiments/ablation_summary.csv) 保留各阈值结果。\n")
        section = f"""{heading}

[逐帧实测数据]({links[0]}) · [风险与回归双向追溯]({links[1]})。本项目为公开数据研究原型，未经临床验证或 IEC 62304 认证。VDI 是图像纹理代理，不能用于诊断或推断真实微血管密度。

**回放与 FROC。** LDPolypVideo 四段视频共 614 帧，560×480，25 FPS。`{data['model']}`，CPU 两线程，逐帧检测。离线评测把看门狗及负载调节目标均设为 1000 ms，逐帧检查无旁路、跳检或降级。每个置信度阈值独立启动原生引擎。只评估 68 个阳性标注帧和 11 个显式阴性帧，另外 535 帧没有标注。每个阳性帧最多匹配一个实测框（IoU ≥ 0.5），所有其他实测框计 FP，排除纯预测框。以下为按帧合并的 FROC 工作点，灵敏度按阳性帧计算，FP/frame 的分母为 79。四段验证视频不能用于估计人群或病灶级灵敏度。

{aggregate}

**首次稳定检出。** 起点为首个阳性标注帧，终点为同一 ID 连续至少 3 个源帧均有确认观测后，首次在阳性标注帧满足 IoU 条件的时刻。已知阴性、标注不匹配或中断会重置连续计数。未标注帧只提供连续性证据。源帧编号从 0 开始，帧差乘 40 ms。标注间隔 8 帧（320 ms），无法还原精确入镜时间或端到端处理延迟。汇总 TTFD 仅对已锁定序列取均值，未锁定不补零。
{details}
**默认阈值 {DEFAULT:.2f} 的逐帧定量。** VDI 和算子耗时使用全部有效轮廓帧，独立于稀疏真值。各帧等权，P95 按最近秩计算，耗时包括掩膜生成及 ROI 滤波。异步轮廓更新与系统负载会使复测结果变化。

{roi}

**算法及接口。** 原始绿通道上计算尺度归一化高斯 Hessian（σ 为 1、2、3 px），以绝对值较大的特征值为正筛选暗脊。Frangi 取 β=0.5、c=8，逐像素取多尺度最大响应。VDI 为轮廓内响应 ≥ 0.20 的像素占比（0–1），参数是固定研究设置。AVX2 并行求特征值与响应指数，尾部走标量路径。放大镜在 WebGL2 中对局部解码图近似增强，Canvas 回退保留模拟光谱对比度，悬停位置不会改变病灶读数。无物理标定仍可计算 VDI，皱襞、阴影或压缩伪影也可能产生响应。

`RtTelemetryP31` 大小 2576 B，保留 P30 前缀 2560 B，追加 `vascular_density_index` 和 `frangi_roi_ms`。缺测时 ABI 为 −1 和 0，Schema 31 的健康接口与帧包均为 null。驾驶舱与离线 HTML 显示 --。二进制 SR 在 TID 1500 的测量组中使用本地代码 `99RT/VDI` 和 UCUM `1`，缺测时省略 NUM 并明确说明。FHIR R4 的 `vascular-density-index` 观测项缺测时只写 `dataAbsentReason`，有效零值保留。两种导出均为项目子集，仅作互操作实验。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av24.py
.venv/Scripts/python.exe experiments/run_ablation.py --av24-archive {source}
```

"""
        documents.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) < len(prior) or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史实验记录发生变化")
    published = [r for r in saved if r["experiment"] == "av24" and r["source"] == source]
    if len(published) != len(THRESHOLDS) * 5 or any(
            not any(all(record[k] == ("" if v is None else str(v)) for k, v in row.items())
                    for record in published) for row in rows):
        raise ValueError("AV-24 归档与 CSV 数据不一致")
    for target, text in documents:
        target.write_text(text, encoding="utf-8")
    print(f"AV-24 归档完成，共 {count} 条记录")


def refresh_av23(archive_path):
    """从一份已通过验收的 AV-23 快照更新 CSV 和两处文档。"""
    from experiments.benchmark_av23 import validate

    path = Path(archive_path).resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding="utf-8"))
    validate(data)
    run, ledger, browser = data["replay"], data["ledger"], data["browser"]
    stats = run["morphology"]
    exports = run["exports"]
    limits = "演示内参和名义工作距离，无测距传感器，仅作标定近似；未做临床验证或标准认证。"
    row = dict(experiment="av23", phase="P30", scope="stepped", variant="nominal-plane",
               video=data["video"], model=data["model"], source=source, limitations=limits,
               schema_version=data["schema_version"], frames_captured=run["frames_captured"],
               valid_morphology_frames=run["valid_frames"], missing_morphology_frames=run["missing_frames"],
               clinical_interlock_frames=run["clinical_interlock_frames"], bypass_frames=run["bypass_frames"],
               session_audit_entries=run["session_entries"], sr_measured_bytes=exports["measured"]["sr_bytes"],
               sr_missing_bytes=exports["missing"]["sr_bytes"], fhir_resources=exports["measured"]["fhir_resources"],
               browser=browser["product"], external_requests=browser["external_requests"],
               local_http_requests=browser["local_http_requests"], console_errors=browser["console_errors"],
               browser_audit_verified=browser["audit_verified"], browser_sr_bytes=browser["sr_bytes"],
               browser_fhir_bytes=browser["fhir_bytes"], **{k.replace("-", "_"): v for k, v in data["camera"].items()},
               **{f"audit_{k}": v for k, v in ledger.items()},
               **{f"{key}_{stat}": v for key, values in stats.items() for stat, v in values.items()})
    names = {"lesion_area_mm2": "投影面积 (mm²)", "lesion_diameter_mm": "等效直径 (mm)",
             "lesion_irregularity_index": "不规则度 (0–1)"}
    table = markdown_table(["有效帧统计", "最小值", "中位数", "均值", "最大值"], [
        [label, *(f"{stats[key][s]:.4f}" for s in ("min", "median", "mean", "max"))]
        for key, label in names.items()])
    lost = exports.get("lost")
    loss_check = (f"第 {lost['frame']} 帧在有效帧后转为缺测，两种导出均未沿用前一有效帧的数值。"
                  if lost else "")
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, "## 35. AV-23 / P30 物理量估算、结构化导出与安全联锁", "## Engineering Limits"),
            (PROJECT_ROOT / "README.md", "### 2.28 AV-23 / P30 物理量估算、结构化导出与安全联锁", "## 3. 消融实验与传输实测")):
        text = target.read_text(encoding="utf-8")
        start, end = _av_section(text, 23, marker)
        link = path.name if target == REPORT_PATH else source
        section = f"""{heading}

[AV-23 逐帧实测记录]({link})。在 `102.mp4`（560 × 480）上用 `{data['model']}` 逐帧运行 Release DLL，CPU 预处理，ORT 2 线程，每帧请求检测，启用启发式轮廓，使用同步 MJPEG，关闭音频，看门狗超时 1000 ms。连续读取 {run['frames_captured']} 帧，有效 {run['valid_frames']} 帧，缺测 {run['missing_frames']} 帧。统计仅含有效帧，同一目标可出现多次，跟踪可能沿用历史轮廓。

{table}

**测量边界。** 未接入测距传感器，名义工作距离下的物理测量仅为标定近似值。此处采用演示参数 fx = fy = 500 px、主点 (280, 240) px、k1 = −0.08、k2 = 0.01、工作距离 30 mm，未使用实拍镜头标定或病灶尺寸真值。对轮廓做径向去畸变并投影到假设平面，面积为 A，周长为 L，等效直径为 2√(A/π)，不规则度为 1 − 4πA/L²。工作距离翻倍时直径翻倍、面积变为四倍。未指定内参时沿用有效的活检钳比例，缺测显示为 `--`。

**互操作。** `/api/export/dicom-sr-dcm` 输出 Part 10 Comprehensive SR，使用 Explicit VR Little Endian，按 TID 1500 组织测量报告。首个有效帧 #{exports['measured']['frame']} 的 SR 为 {exports['measured']['sr_bytes']} B，含 3 个 NUM 和 UCUM 单位。缺测帧 #{exports['missing']['frame']} 的 SR 为 {exports['missing']['sr_bytes']} B，省略数值组并写明缺测。`/api/export/fhir` 输出 FHIR R4 collection Bundle，含 1 个 Patient、1 个 DiagnosticReport 和 3 个 Observation，缺测使用 `dataAbsentReason`。两种新导出读取当前发布帧。{loss_check}旧 `/api/export/dicom` 仍提供 Secondary Capture，前端原有 SR JSON 仍可用。校验范围为本项目的二进制结构、资源引用和数值一致性，未做外部标准符合性认证。

**联锁与审计。** P30 为 2560 B，保留 P29 的 2528 B 前缀，健康接口与帧包使用 Schema 30。旁路、处理延迟超出目标或连续三帧严重光学伪影会触发 IEC 62304 相关研究提示，提醒查看原始光学图像。本次联锁 {run['clinical_interlock_frames']} 帧，旁路 {run['bypass_frames']} 帧。该功能未经医疗验证或 IEC 62304 认证。会话链共 {run['session_entries']} 条记录。`/api/audit/verify` 检查内存中 SHA-256 链。独立 Release 探针对 {ledger['entries']:,} 条、每条 {ledger['payload_bytes']} B 载荷测得追加 {ledger['append_per_s']:,.0f} 条/秒，整链验证 {ledger['verify_per_s']:,.0f} 条/秒。修改副本中间记录的摘要后检出篡改。未外部锚定链头，无法证明持久性或抵御整链重写。

**本地浏览器。** {browser['product']} 单独播放同一视频，在出现读数后暂停，实际下载并解析 SR（{browser['sr_bytes']} B）与 FHIR（{browser['fhir_bytes']} B），页面审计校验通过。CDP 记录本机 HTTP 请求 {browser['local_http_requests']} 次，外部 HTTP(S) / WebSocket 请求 {browser['external_requests']} 次，控制台错误 {browser['console_errors']} 次。浏览器只做交互验证，帧数取自独立 DLL 回放。

```bash
.venv/Scripts/python.exe experiments/benchmark_av23.py
.venv/Scripts/python.exe experiments/run_ablation.py --av23-archive {source}
```

"""
        documents.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements([row], archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) < len(prior) or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError("历史实验记录发生变化")
    if not any(all(r.get(k) == str(v) for k, v in row.items()) for r in saved):
        raise ValueError("归档来源与 CSV 数据不一致")
    for target, text in documents:
        target.write_text(text, encoding="utf-8")
    print(f"AV-23 归档完成，共 {count} 条记录")


def refresh_av22(archive_path):
    """Append verified P29 runs by source without replacing preceding rows or sections."""
    from experiments.benchmark_av22 import STALL_FRAME, validate

    path = archive_path.resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding='utf-8'))
    validate(data)
    reuse = data['reuse_probe']
    http = data['http_trace']
    rows = [dict(row, experiment='av22', phase='P29', scope='fifo', video=data['video'], source=source,
                 model=data['model'], reuse_probe_commit=reuse['commit'], reuse_probe_slots=reuse['slots'],
                 reuse_probe_acquisitions=reuse['acquisitions'],
                 reuse_probe_startup=reuse['startup_allocations'], reuse_probe_steady=reuse['steady_allocations'],
                 http_trace_events=http['events'], http_trace_stages=len(http['stages']),
                 http_trace_stage_names='|'.join(http['stages']),
                 limitations='只计受管工作区回退；强制堆回退不是旧版。原版复用探针独立测量，不含视频回放。')
            for row in data['runs']]
    table = markdown_table(
        ['条件', '源帧 / 编码帧', '推理调用', '旁路帧', '受管堆回退', '峰值工作集 MiB', '记录 μs/帧', '事件', '线程', '跨线程重叠对'],
        [[r['variant'], f"{r['frames_captured']} / {r['encoded_frames']}", r['inference_calls'],
          r['bypass_frames'], r['hotpath_alloc_count'], f"{r['peak_working_set_mb']:.2f}",
          f"{r['blackbox_us_per_frame']:.3f}", r['trace_events'], r['thread_count'], r['overlap_pairs']]
         for r in rows])
    stall = rows[2]
    peak_delta = rows[1]['peak_working_set_mb'] - rows[0]['peak_working_set_mb']
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 34. AV-22 / P29 帧工作区、熔断与跨线程追踪', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.27 AV-22 / P29 帧工作区、熔断与跨线程追踪', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 22, marker)
        link = path.name if target == REPORT_PATH else source
        section = f'''{heading}

[AV-22 实测记录]({link})。三组均使用 LDPolypVideo `{data['video']}`（25 帧/秒）和 `{data['model']}`，每组独立进程。FIFO 容量 1，CPU INT8 QDQ，ORT 2 线程，预热 3 次，逐帧请求检测，关闭二阶段与负载调节，启用 OSD 与 H.264，提交媒体后等待编码。

稳态对照要求零旁路、零熔断。预试时 1000 ms 仍出现超时，旁路跳过 OSD 会少计回退，因此两组正式对照统一使用 {rows[0]['timeout_ms']} ms。故障组保留默认 {stall['timeout_ms']} ms，不能用稳态组推断默认时限下的可靠性。

{table}

**P28 独立复用探针。** 用 MSVC `/W4 /WX` 单独编译提交 `{reuse['commit'][:12]}` 的原始帧槽头文件。{reuse['slots']} 个槽在初始化时调用 `_aligned_malloc` {reuse['startup_allocations']} 次；轮换获取 {reuse['acquisitions']} 次，张量地址稳定，新增调用 {reuse['steady_allocations']} 次。该探针不解码视频，不代表旧版整条流水线的分配数。复跑需要本地 Git 历史和 VS C++ 工具链。

**P29 分配与内存。** `heap-control` 是同版 `--no-frame-arena` 强制回退，不是 P28。全灰度、半灰度、缩放与 OSD 工作区每帧各回退一次。`hotpath_alloc_count` 只累计受管工作区回退，不含跟踪结果容器、媒体副本、OpenCV、ORT、编解码器或驱动内部堆分配。常规 Arena 的受管回退为零，但本次进程峰值工作集相对强制回退为 {peak_delta:+.2f} MiB（Windows PeakWorkingSetSize / 2^20）。预触页不等于锁页。

黑匣子记录耗时是写入函数内计时合计除以源帧数，不含导出和网络。重叠对按不同线程的正时长事件区间相交计数，不表示两核同时运行。

**注入窗口。** 从零基帧号 {STALL_FRAME} 的推理开始计时：在途 {stall['stall_duration_ms']:.3f} ms，首次旁路 {stall['first_bypass_ms']:.3f} ms，首次熔断（OPEN_BYPASS）{stall['trip_latency_ms']:.3f} ms。帧 {STALL_FRAME}–{stall['probe_frame'] - 1} 共 {stall['injected_bypass_frames']} 帧直通，其中 {stall['encoded_during_stall']} 帧在阻塞推理返回前已完成编码。开路至 HALF_OPEN {stall['open_window_ms']:.3f} ms，帧 {stall['probe_frame']} 探测至 CLOSED {stall['probe_ms']:.3f} ms。**阻塞推理返回至首次恢复闭环 {stall['recovery_ms']:.3f} ms**，不是从阻塞开始算起，也不是最坏时延保证。

**故障组全片。** 首次恢复后另有 {stall['additional_trips']} 次熔断、{stall['additional_bypass_frames']} 帧旁路，未计入上述注入窗口。全片累计 {stall['watchdog_trip_count']} 次熔断、{stall['direct_encoded']} 帧旁路编码，结束时为 CLOSED。时限还受采集后排队与编码耗时影响，不能把全片旁路都归因于注入，也不能把编码帧数视为有效 AI 结果数。

**接口和限制。** P29 为 2528 B，完整保留 P28 的 2488 B 前缀，健康探针 Schema 29。`--watchdog-timeout-ms` 默认 150；首次等待超时立即放行已按 PHI 策略处理的帧，连续三帧超限或推理仍忙时熔断，异常直接开路。冷却 500 ms 且在途任务结束后放行一次探测。旁路不绘制 HUD 或视觉遮罩；PHI 处理仍取决于配置。独立工作线程不能恢复解码器、输出设备或整个进程阻塞；退出仍需等待底层推理返回。仅教学演示，未经医疗验证。

**独立 HTTP 快照。** 本机原生服务（1000 ms）在空闲时通过 `GET /api/trace/chrome` 返回 `{{"traceEvents":[]}}`。收到首个二进制帧包后导出 {http['events']} 个事件，覆盖 {len(http['stages'])} 个阶段（{'、'.join(http['stages'])}）。这是一次流式快照，不是表中的全片事件数。驾驶舱可导出最近 512 个源帧编号范围内的 `trace_event.json`，时间单位 μs；旧追踪端点不变。CLI 的 Windows 崩溃过滤器尽力在转储旁写入不含图像的 `.av22` 快照。HTML 摘要与研究用 DICOM-SR JSON 包含相同指标，非医疗诊断报告。

以下命令分别用于重新实测和重发本次归档。若要发布新实测，请用第一条命令输出的相对路径替换第二条中的归档路径。

```bash
.venv/Scripts/python.exe experiments/benchmark_av22.py
.venv/Scripts/python.exe experiments/run_ablation.py --av22-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    prior = read_csv_rows(SUMMARY_PATH)
    count = _append_measurements(rows, archive=True)
    saved = read_csv_rows(SUMMARY_PATH)
    if len(saved) < len(prior) or any(new.get(k) != v for old, new in zip(prior, saved) for k, v in old.items()):
        raise ValueError('历史实验记录发生变化')
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'AV-22 归档完成，共 {count} 条记录')


def refresh_av21(archive_path):
    """Append one row per browser condition without rewriting earlier observations."""
    from experiments.benchmark_av21 import validate

    path = archive_path.resolve()
    source = path.relative_to(PROJECT_ROOT).as_posix()
    data = json.loads(path.read_text(encoding='utf-8'))
    validate(data)
    off, on = data['pair']
    delta = 100 * (on['raf_fps'] / off['raf_fps'] - 1)
    limits = 'One sequential pair; JS submission time is not GPU completion or display latency.'
    common = {k: v for k, v in data.items() if k not in ('pair', 'mask_transitions')}
    common.update(experiment='av21', phase='P28', source=source, scope='paired-browser', limitations=limits)
    rows = [{**common, **{k: v for k, v in run.items() if k != 'pointer'}} for run in data['pair']]
    table = markdown_table(
        ['Browser layers', 'Source window', 'Seconds', 'rAF FPS', 'Draw ms/frame', 'Received FPS', 'Rendered FPS', 'Received total'],
        [[r['variant'], f"{r['first_frame']}–{r['last_frame']}", f"{r['observation_seconds']:.3f}", f"{r['raf_fps']:.2f}",
          f"{r['draw_ms_per_frame']:.3f}", f"{r['received_fps']:.2f}", f"{r['rendered_fps']:.2f}", r['received_total']]
         for r in rows])
    transitions = ' → '.join(f'{frame}:0x{mask:X}' for frame, mask in data['mask_transitions'])
    documents = []
    for target, heading, marker in (
            (REPORT_PATH, '## 33. AV-21 / P28 spatial sweep and paired browser effects', '## Engineering Limits'),
            (PROJECT_ROOT / 'README.md', '### 2.26 AV-21 / P28 三维扫查与浏览器视觉层配对实测', '## 3. 消融实验与传输实测')):
        text = target.read_text(encoding='utf-8')
        start, end = _av_section(text, 21, marker)
        link = path.relative_to(EXPERIMENTS).as_posix() if target == REPORT_PATH else source
        section = f'''{heading}

[AV-21 原始记录]({link}) · `{data['browser']}` headless，1440×960，单个浏览器和本地嵌入式服务，`102.mp4`，CPU INT8 QDQ、2 线程、检测间隔 2。按表序各回放一次，固定剧场布局、滚动位置与鼠标位置。在源帧索引 16–220 内，取两组共同观测到的最早与最晚帧为相同边界，以实际计数差和单调时钟计算。只切换 Effects，不改变原生处理、解码、遥测和图表。

{table}

**On 相对 Off 的 rAF 变化：{delta:+.2f}%**。rAF 是回调率；接收计数为解码后进入右侧应用的不同帧，绘制耗时是右侧视频、光学层、瀑布流和三维视口的主线程绘制提交总耗时除以成功绘制视频帧数，不含异步 GPU 完成或显示延迟。单组顺序实验不能消除负载与顺序效应。AV-20 的 17.82 FPS 来自不同轮次与采样窗，不能据此归因 GPU 加速。控制台错误 {data['console_errors']}，外部请求 {data['external_requests']}，离线网络请求 {data['offline_requests']}。

**操作与边界。** `3D Lumen` 独立开关；地形+轨迹、纯轨迹、地形网格三种视图，拖动旋转、滚轮缩放、Reset view 复位。WebGL2 顶点高度来自图像局部亮度梯度与清晰度，标柱随已锁定病灶移动；轨迹用接收帧的平滑全局光流与估计退镜深度，环带表示四象限覆盖。**三维黏膜微地形和扫查轨迹仅为图像梯度与光流的几何可视化代理，不是真实三维内镜深度重建或解剖测量。** WebGL2 片元着色器执行模拟 NBI 和等高线；无 WebGL2 时使用 Canvas 2D 等轴测、局部 SVG 颜色矩阵和矢量等高线。On 采样窗内三维绘制 {on['lumenPaints']} 次、GPU 放大镜 {on['gpuLoupePaints']} 次、GPU 等高线 {on['gpuContourPaints']} 次。HTML 和研究用途的 SR JSON 包含指标与轨迹俯视 SVG。最新帧传输可能跳帧，浏览器轨迹不是无损记录。

**独立无损复核。** 同一视频通过 DLL 同步逐帧处理 {data['frames_processed']} 帧：`sweep_arc_length_px` = {data['sweep_arc_length_px']:.3f} px，`sweep_depth_mm` = {data['sweep_depth_mm']:.3f} mm，`uncovered_quadrant_mask` 变化（零基帧号:掩码）为 {transitions}。按上、下、左、右从低到高置位，可用帧中覆盖达到 35% 则清位。有效连续步长的二维位移采用 α=0.3 的 EMA；深度按图像扫查速度、源时间与名义 50 mm 视场对角线换算，会话重启清零。`rt_engine_poll_latest_view_p28` 与 `/api/health` schema 28 另提供 `sweep_dx_px`、`sweep_dy_px`；`RtTelemetryP28` 2488 B，前 2456 B 为 P27，保留 P8–P27。

```bash
.venv/Scripts/python.exe experiments/benchmark_av21.py
.venv/Scripts/python.exe experiments/run_ablation.py --av21-archive {source}
```

'''
        documents.append((target, text[:start] + section + text[end:]))
    count = _append_measurements(rows, archive=True)
    for target, text in documents:
        target.write_text(text, encoding='utf-8')
    print(f'Published AV21 from {source}; {count} rows')


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def tracking_report(rows):
    by_case = {(r["video"], r["variant"]): r for r in rows}
    totals = [by_case["all_4", label] for label in MODES.values()]
    p1 = totals[-1]
    continuity = markdown_table(
        ["Strategy", "ID Switches", "Matched switches", "Re-ID Recoveries (expired)", "Fragments",
         "Primary coverage (%)", "Matched positives", "TTFD (ms)", "Videos hit"],
        [[r["variant"], r["id_switches"], r["matched_id_switches"],
          f"{r['reid_recoveries']} ({r['gallery_recoveries']})", r["track_fragmentation"],
          format_value(r["valid_trajectory_coverage_pct"]),
          f"{r['matched_frames']}/{r['positive_frames']}", format_value(r["ttfd_ms"]) or "N/A",
          f"{r['ttfd_videos']}/{len(TEST_FRAMES)}"] for r in totals],
    )
    times = markdown_table(
        ["Video", *MODES.values()],
        [[name, *(format_value(by_case[name, label]["ttfd_ms"], 0) or "N/A"
                  for label in MODES.values())] for name in TEST_FRAMES],
    )
    negative = []
    for key, name in [("all_4", "Labeled negatives"), ("synthetic", "Synthetic video"),
                      ("injected", "Injected detector pulses")]:
        group = [by_case[key, label] for label in MODES.values()]
        raw = group[0]["false_events"]
        reduction = 100 * (1 - group[-1]["false_events"] / raw) if raw else None
        negative.append([name, group[0]["negative_frames"], format_value(group[0]["negative_seconds"]),
                         *(f"{r['false_events']} / {format_value(r['fpm']) or 'N/A'}" for r in group),
                         format_value(reduction, 1) or "N/A"])
    fpm = markdown_table(["Source", "Frames", "Seconds", *MODES.values(), "P1 vs detection only: reduction (%)"], negative)
    qc = markdown_table(
        ["Replay", "Mean px/s", "Normal", "Caution", "Rapid", "Rapid entries"],
        [[r["variant"], format_value(r["avg_sweep_px_s"]),
          r["frames_inferred"] - r["caution_frames"] - r["rapid_frames"],
          r["caution_frames"], r["rapid_frames"], r["rapid_events"]] for r in totals[1:]],
    )
    labels = p1["positive_frames"] + p1["negative_frames"]
    return f"""## 3. Cross-Frame Tracking and Scan QC

`python experiments/run_ablation.py --tracking-only` runs FP32 ONNX on CPU once per source, then replays the same post-NMS boxes sequentially through `tracker_replay.exe` without ring drops. Both native modes use high/low = 0.45/0.15, min_hits = 3, max_age = 45. The older Python result (4 switches, max_age = 15) is not the translation control.

{continuity}

ID switches count primary changes across nonempty outputs per clip. Detection uses a fresh temporary ID per nonempty frame and has no persistent coverage. Primary coverage includes predictions. Matched switches compare successive observed matches to the single labeled lesion, not ground-truth identity IDs. A fragment is a matched / missed / rematched sequence on positive labels, reset at negatives. Re-ID counts both expired gallery matches and unobserved coasting priors; parentheses isolate the former. P1 appearance stage mean / max: {p1['avg_reid_ms']:.4f} / {p1['max_reid_ms']:.4f} ms per frame, including frames without a valid crop. Frames above 0.5 ms: {p1['reid_over_budget_frames']}/{p1['frames_inferred']}.

### 3.1 Sampled TTFD (ms)

{times}

Only {labels}/{p1['frames_captured']} source frames have local YOLO labels. Time starts at the first labeled positive and ends at the first labeled IoU >= 0.5 match (observed CONFIRMED for trackers; first detection for raw). Use source FPS, not wall time. N/A means no match and is excluded from the video mean. At stride 8 and 25 FPS this is a 320 ms sampled proxy, not exact onset latency; zero means both occurred at the same sample.

### 3.2 False events / FPM

{fpm}

One alarm per contiguous run of negative source frames with any observed output. FPM = 60 times events divided by negative seconds. Missing labels and predicted-only boxes are not counted. Sparse negatives are isolated samples, not a continuous negative exam; the extrapolated rate is unstable. The 10 s synthetic stream renders folds, bubbles and highlights and runs the detector. The separate injection control replaces detections with ten 0.9-confidence one- or two-frame pulses to isolate temporal confirmation. Neither is pooled with real video.

### 3.3 Withdrawal speed monitor

{qc}

Both modes use the same monitor on their own inliers. Mean flow magnitude is converted to px/s using the source gap. Speed and sharpness use EMA 0.3. Caution: smoothed speed >= 150 or smoothed sharpness < 80. Rapid: three consecutive gap-free updates with at least four vectors, raw and smoothed speed >= 300 and both sharpness scores < 80. These are demonstration thresholds, not a direction estimate, physical withdrawal speed or clinical limits."""


def render_report(
    videos,
    schedule_per_video,
    schedule_aggregates,
    legacy,
    engine_rows,
    tracking_rows,
):
    serial = schedule_aggregates["serial"]
    queue = schedule_aggregates["queue"]
    ring = schedule_aggregates["ring"]

    table1_rows = []
    native_rows = []
    for mode, label in SCHEDULE_VARIANTS:
        aggregate = schedule_aggregates[mode]
        if mode != "serial":
            native = mode.startswith("cpp_")
            native_rows.append(
                [
                    label if native else f"Python {label}",
                    format_value(aggregate["avg_e2e_ms"]),
                    format_value(aggregate.get("avg_e2e_result_ms")) or "N/A",
                    f"{aggregate['overwritten']} / {aggregate['skipped']}"
                    if native
                    else "N/A",
                    f"{aggregate['result_overwritten']} / {aggregate['result_skipped']}"
                    if native
                    else "N/A",
                ]
            )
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
                format_value(aggregate["peak_mem_increment_mb"]) or "N/A",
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
                "N/A" if row["val_map50"] is None else f"{row['val_map50']:.6f}",
            ]
        )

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
                "Captured / Results",
                "Effective FPS",
                "Avg E2E (ms)",
                "P95 (ms)",
                "P99 (ms)",
                "Max (ms)",
                "Stale drop (%)",
                "Python peak increment (MiB)",
            ],
            table1_rows,
        )
    }

Definitions:
- Each video and variant runs in a separate, sequential process. Effective FPS = result count divided by summed per-video time spans from first recorded capture to last inference completion. Percentiles pool all result rows.
- E2E freshness latency = capture timestamp to inference completion timestamp. It does not include offline annotation or visualization.
- Stale drop rate = `(captured - results) / captured * 100`. The CSV column `frames_inferred` counts final rows, not necessarily all inference calls. Both rings have capacity 4.
- Peak memory increment is the largest per-process Python `tracemalloc` increment. It excludes native allocations and process RSS; C++ memory is not measured.
- The Stage-1 reference uses a different detector (RT-DETR-L) on one video; it documents provenance and is not a controlled comparator for the ONNX rows.

Python scheduling observations:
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

{tracking_report(tracking_rows)}

## 4. Native pipeline versus Python

{
        markdown_table(
            [
                "Implementation",
                "Freshness avg (ms)",
                "Result avg (ms)",
                "Input overwritten / skipped",
                "Output overwritten / skipped",
            ],
            native_rows,
        )
    }

`rt_engine_cli.exe --mode fifo` uses bounded blocking queues, unlike Python's unbounded FIFO. `--mode ring` may discard stale input or output. These are pipeline comparisons, not isolated language speedups. Result latency ends after tracking; freshness ends at inference. The CLI is not the Web DLL or a browser benchmark.

## Engineering Limits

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
    tracking_rows,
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
                    **{
                        key: run.get(key)
                        for key in ("avg_e2e_result_ms", *CPP_COUNTERS)
                    },
                    "source": str(CPP_CLI.relative_to(PROJECT_ROOT).as_posix())
                    if mode.startswith("cpp_")
                    else "experiments/run_ablation.py",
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
                **{
                    key: aggregate.get(key)
                    for key in ("avg_e2e_result_ms", *CPP_COUNTERS)
                },
                "source": CPP_CLI.relative_to(PROJECT_ROOT).as_posix()
                if mode.startswith("cpp_")
                else "experiments/run_ablation.py",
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

    rows.extend(tracking_rows)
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

    if len(sys.argv) == 3 and sys.argv[1] == "--av34-archive":
        refresh_av34(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av33-archive":
        refresh_av33(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av32-archive":
        refresh_av32(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av31-archive":
        refresh_av31(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av30-archive":
        refresh_av30(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av29-archive":
        refresh_av29(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av28-archive":
        refresh_av28(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av27-archive":
        refresh_av27(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av26-archive":
        refresh_av26(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av25-archive":
        refresh_av25(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av24-archive":
        refresh_av24(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av23-archive":
        refresh_av23(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av22-archive":
        refresh_av22(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av21-archive":
        refresh_av21(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == "--av20-archive":
        refresh_av20(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av19-archive":
        refresh_av19(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av18-archive":
        refresh_av18(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av17-archive":
        refresh_av17(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av16-archive":
        refresh_av16(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av15-archive":
        refresh_av15(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av14-archive":
        refresh_av14(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av13-archive":
        refresh_av13(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av12-archive":
        refresh_av12(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av11-archive":
        refresh_av11(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av10-archive":
        refresh_av10(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av9-archive":
        refresh_av9(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av8-archive":
        refresh_av8(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av7-archive":
        refresh_av7(Path(sys.argv[2]))
        return

    if len(sys.argv) == 3 and sys.argv[1] == "--av6-archive":
        refresh_av6(Path(sys.argv[2]))
        return

    if sys.argv[1:] not in ([], ["--tracking-only"], ["--p2-only"]):
        raise SystemExit("Usage: run_ablation.py [--tracking-only | --p2-only | --avN-archive PATH (N=6..30)]")

    videos = [VIDEO_DIR / name for name in TEST_FRAMES]
    for video in videos:
        if video_frame_count(video) != TEST_FRAMES[video.name]:
            raise RuntimeError(f"Unexpected source length: {video}")
    if sys.argv[1:] == ["--p2-only"]:
        refresh_p2(run_p2(videos))
        return
    if not DEFAULT_MODEL.is_file():
        raise FileNotFoundError(f"Model not found: {DEFAULT_MODEL}")
    if sys.argv[1:] == ["--tracking-only"]:
        refresh_tracking(run_tracking_ablation(videos, DEFAULT_MODEL))
        return
    if not CPP_CLI.is_file():
        raise FileNotFoundError(f"Build rt_engine_cli first: {CPP_CLI}")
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
                elif mode.startswith("cpp_"):
                    run = run_cpp_case(mode, video_path, DEFAULT_MODEL, temp_dir)
                else:
                    run = run_pipeline_case(mode, video_path, DEFAULT_MODEL, temp_dir)
                expected = TEST_FRAMES[video_path.name]
                if (
                    run["frames_captured"] != expected
                    or not 0 < run["frames_inferred"] <= expected
                ):
                    raise RuntimeError(f"Invalid counts for {mode} {video_path.name}")
                if (
                    mode not in ("ring", "cpp_ring")
                    and run["frames_inferred"] != expected
                ):
                    raise RuntimeError(f"Missing results for {mode} {video_path.name}")
                schedule_per_video[mode][video_path.name] = run
                print(
                    f"[ablation] {mode:6s} {video_path.name}: "
                    f"captured={run['frames_captured']} inferred={run['frames_inferred']} "
                    f"avg_e2e_ms={run['avg_e2e_ms']:.3f} "
                    f"p99_ms={run['p99_e2e_ms']:.3f} "
                    f"fps={run['effective_fps']:.3f} "
                    f"peak_mem_mb={format_value(run['peak_mem_increment_mb']) or 'N/A'}",
                    flush=True,
                )

    schedule_aggregates = {
        mode: aggregate_schedule(schedule_per_video[mode])
        for mode, _ in SCHEDULE_VARIANTS
    }

    print("[ablation] running tracking strategy comparison", flush=True)
    tracking_rows = run_tracking_ablation(videos, DEFAULT_MODEL)
    legacy_row = load_legacy_serial_reference(SERIAL_REFERENCE_PATH)
    engine_rows = load_engine_benchmark(ONNX_BENCHMARK_PATH)
    summary_rows = build_summary_rows(
        videos,
        schedule_per_video,
        schedule_aggregates,
        legacy_row,
        engine_rows,
        tracking_rows,
    )
    report = render_report(
        videos,
        schedule_per_video,
        schedule_aggregates,
        legacy_row,
        engine_rows,
        tracking_rows,
    )
    prior = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    if prior:
        for start, end in [("### 2.1 Four-video", "## 3. Cross-Frame"),
                           ("## 5. Execution Provider", "## Engineering Limits")]:
            if start in prior:
                section = prior[prior.index(start):prior.index(end, prior.index(start))]
                section = section.split("## 7. P2")[0]
                report = report.replace(end, section + end, 1)
    p2 = run_p2(videos)
    report = report.replace("## Engineering Limits", p2_report(p2) + "\n\n## Engineering Limits")
    if "## 8. P4" in prior:
        section = prior[prior.index("## 8. P4"):prior.index("## Engineering Limits")]
        report = report.replace("## Engineering Limits", section + "## Engineering Limits")
    _append_measurements(summary_rows + p2)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"ablation summary csv: {SUMMARY_PATH}")
    print(f"ablation report md: {REPORT_PATH}")
    for mode, summary in schedule_aggregates.items():
        print(
            f"[ablation] {mode}: {summary['frames_captured']} inputs, "
            f"{summary['frames_inferred']} results, avg={summary['avg_e2e_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
