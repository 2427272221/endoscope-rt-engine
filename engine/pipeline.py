import argparse
import csv
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.ring_buffer import OverwriteRingBuffer


EOF = object()
DEFAULT_VIDEO = PROJECT_ROOT / "data/test_videos/102.mp4"
DEFAULT_MODEL = PROJECT_ROOT / "models/polyp_best.onnx"
FIELDNAMES = (
    "frame_index",
    "capture_ns",
    "infer_start_ns",
    "preprocess_done_ns",
    "infer_done_ns",
    "queue_wait_ms",
    "preprocess_ms",
    "infer_ms",
    "e2e_freshness_ms",
)


def prepare_frame(frame, image_size):
    # Mirrors tools/benchmark_onnx.py:prepare_frame so latency stays comparable.
    resized = cv2.resize(
        frame, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor)


def create_session(model_path, intra_threads):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def probe_video(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    return fps, width, height, reported_frames


def decoder_worker(video_path, raw_buffer, mode, stop_event, state):
    capture = cv2.VideoCapture(str(video_path))
    frame_index = 0
    first_capture_ns = None
    last_capture_ns = None
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        period_ns = int(1_000_000_000 / fps)
        next_deadline_ns = time.perf_counter_ns()
        while not stop_event.is_set():
            wait_s = (next_deadline_ns - time.perf_counter_ns()) / 1e9
            if wait_s > 0 and stop_event.wait(wait_s):
                break
            ok, frame = capture.read()
            if not ok:
                break
            capture_ns = time.perf_counter_ns()
            if first_capture_ns is None:
                first_capture_ns = capture_ns
            last_capture_ns = capture_ns
            raw_buffer.put((frame_index, capture_ns, frame))
            frame_index += 1
            next_deadline_ns += period_ns
            now_ns = time.perf_counter_ns()
            if next_deadline_ns < now_ns:
                next_deadline_ns = now_ns
    except BaseException as exc:
        state.setdefault("error", exc)
        stop_event.set()
    finally:
        capture.release()
        state["captured"] = frame_index
        state["first_capture_ns"] = first_capture_ns
        state["last_capture_ns"] = last_capture_ns
        if mode == "ring":
            raw_buffer.close()
        else:
            raw_buffer.put(EOF)


def infer_worker(
    raw_buffer,
    result_buffer,
    session,
    input_name,
    image_size,
    mode,
    stop_event,
    state,
):
    try:
        while True:
            if mode == "ring":
                item = raw_buffer.get_latest(timeout=0.1)
                if item is None:
                    if raw_buffer.closed or stop_event.is_set():
                        break
                    continue
            else:
                item = raw_buffer.get()
                if item is EOF:
                    break
            frame_index, capture_ns, frame = item
            infer_start_ns = time.perf_counter_ns()
            tensor = prepare_frame(frame, image_size)
            preprocess_done_ns = time.perf_counter_ns()
            session.run(None, {input_name: tensor})
            infer_done_ns = time.perf_counter_ns()
            result_buffer.put(
                {
                    "frame_index": frame_index,
                    "capture_ns": capture_ns,
                    "infer_start_ns": infer_start_ns,
                    "preprocess_done_ns": preprocess_done_ns,
                    "infer_done_ns": infer_done_ns,
                    "queue_wait_ms": (infer_start_ns - capture_ns) / 1_000_000,
                    "preprocess_ms": (preprocess_done_ns - infer_start_ns) / 1_000_000,
                    "infer_ms": (infer_done_ns - preprocess_done_ns) / 1_000_000,
                    "e2e_freshness_ms": (infer_done_ns - capture_ns) / 1_000_000,
                }
            )
    except BaseException as exc:
        state.setdefault("error", exc)
        stop_event.set()
    finally:
        result_buffer.put(EOF)


def result_worker(result_buffer, stop_event, state):
    rows = []
    try:
        while True:
            try:
                item = result_buffer.get(timeout=0.2)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue
            if item is EOF:
                break
            rows.append(item)
    except BaseException as exc:
        state.setdefault("error", exc)
        stop_event.set()
    finally:
        state["rows"] = rows


def write_metrics(metrics_path, rows):
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "frame_index": row["frame_index"],
                    "capture_ns": row["capture_ns"],
                    "infer_start_ns": row["infer_start_ns"],
                    "preprocess_done_ns": row["preprocess_done_ns"],
                    "infer_done_ns": row["infer_done_ns"],
                    "queue_wait_ms": f"{row['queue_wait_ms']:.3f}",
                    "preprocess_ms": f"{row['preprocess_ms']:.3f}",
                    "infer_ms": f"{row['infer_ms']:.3f}",
                    "e2e_freshness_ms": f"{row['e2e_freshness_ms']:.3f}",
                }
            )


def run_pipeline(args):
    video_path = args.video
    model_path = args.model
    metrics_path = args.metrics
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    cpu_count = os.cpu_count() or 4
    intra_threads = args.intra_threads or max(1, cpu_count - 2)

    session = create_session(model_path, intra_threads)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_shape = input_meta.shape
    image_size = input_shape[2] if isinstance(input_shape[2], int) else 416

    fps, width, height, reported_frames = probe_video(video_path)

    dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    for _ in range(args.warmup):
        session.run(None, {input_name: dummy})

    if args.mode == "ring":
        raw_buffer = OverwriteRingBuffer(capacity=args.capacity)
    else:
        raw_buffer = queue.Queue()
    result_buffer = queue.Queue()
    stop_event = threading.Event()
    state = {}

    print(
        f"mode={args.mode} video={video_path} fps={fps:.3f} "
        f"reported_frames={reported_frames} size={width}x{height} "
        f"model={model_path} input={input_name} shape={input_shape} "
        f"cpu_count={cpu_count} intra_op_num_threads={intra_threads} "
        f"warmup={args.warmup} "
        f"capacity={args.capacity if args.mode == 'ring' else 'unbounded'}"
    )

    threads = [
        threading.Thread(
            target=result_worker,
            args=(result_buffer, stop_event, state),
            name="result-consumer",
            daemon=True,
        ),
        threading.Thread(
            target=infer_worker,
            args=(
                raw_buffer,
                result_buffer,
                session,
                input_name,
                image_size,
                args.mode,
                stop_event,
                state,
            ),
            name="infer-worker",
            daemon=True,
        ),
        threading.Thread(
            target=decoder_worker,
            args=(video_path, raw_buffer, args.mode, stop_event, state),
            name="decoder",
            daemon=True,
        ),
    ]
    started_ns = time.perf_counter_ns()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=args.join_timeout)
        if thread.is_alive():
            stop_event.set()
            if args.mode == "ring":
                raw_buffer.close()
            else:
                raw_buffer.put(EOF)
            thread.join(timeout=5.0)
            raise RuntimeError(
                f"Thread did not finish within {args.join_timeout}s: {thread.name}"
            )
    finished_ns = time.perf_counter_ns()

    error = state.get("error")
    if error is not None:
        raise error

    rows = state.get("rows", [])
    captured = state.get("captured", 0)
    first_capture_ns = state.get("first_capture_ns")
    if not rows or first_capture_ns is None:
        raise RuntimeError("Pipeline finished without inference results")

    e2e = np.asarray([row["e2e_freshness_ms"] for row in rows], dtype=np.float64)
    infer = np.asarray([row["infer_ms"] for row in rows], dtype=np.float64)
    preprocess = np.asarray([row["preprocess_ms"] for row in rows], dtype=np.float64)
    overwritten = raw_buffer.overwritten_count if args.mode == "ring" else 0
    last_done_ns = max(row["infer_done_ns"] for row in rows)
    span_s = (last_done_ns - first_capture_ns) / 1e9
    effective_fps = len(rows) / span_s if span_s > 0 else float("inf")

    write_metrics(metrics_path, rows)

    print(
        "| Mode | Captured | Inferred | Overwritten | Avg E2E ms | "
        "P99 E2E ms | Max E2E ms | Effective FPS |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| {args.mode} | {captured} | {len(rows)} | {overwritten} | "
        f"{float(e2e.mean()):.3f} | {float(np.percentile(e2e, 99)):.3f} | "
        f"{float(e2e.max()):.3f} | {effective_fps:.3f} |"
    )
    print(f"Avg infer ms: {float(infer.mean()):.3f}")
    print(f"Avg preprocess ms: {float(preprocess.mean()):.3f}")
    dropped_rate = overwritten / captured if captured else 0.0
    print(f"Stale frames dropped rate: {dropped_rate:.4f}")
    print(
        "Effective FPS denominator: last infer_done_ns - first capture_ns = "
        f"{span_s:.3f} s"
    )
    print(f"Pipeline wall time: {(finished_ns - started_ns) / 1e9:.3f} s")
    print(f"metrics csv: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the 3-stage overwrite ring buffer inference pipeline."
    )
    parser.add_argument("--mode", choices=("ring", "queue"), default="ring")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--intra-threads", type=int, default=None)
    parser.add_argument("--join-timeout", type=float, default=120.0)
    args = parser.parse_args()
    if args.metrics is None:
        args.metrics = PROJECT_ROOT / f"experiments/pipeline_{args.mode}_metrics.csv"
    run_pipeline(args)


if __name__ == "__main__":
    main()
