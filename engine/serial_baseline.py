import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import RTDETR

if __package__:
    from .phi_masker import mask_phi
else:
    from phi_masker import mask_phi


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_video(video_path, model, output_path, metrics_path, phi_mask="auto"):
    video_path = Path(video_path)
    output_path = Path(output_path)
    metrics_path = Path(metrics_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open input video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        capture.release()
        writer.release()
        raise RuntimeError(f"Unable to open output video: {output_path}")

    rows = []
    try:
        while True:
            total_start = time.perf_counter_ns()
            decode_start = total_start
            ok, frame = capture.read()
            decode_end = time.perf_counter_ns()
            if not ok:
                break

            mask_phi(frame, phi_mask)
            infer_start = time.perf_counter_ns()
            result = model(frame, verbose=False)[0]
            infer_end = time.perf_counter_ns()

            draw_start = infer_end
            annotated = result.plot()
            writer.write(annotated)
            draw_end = time.perf_counter_ns()

            rows.append(
                {
                    "frame": len(rows),
                    "decode_ms": (decode_end - decode_start) / 1_000_000,
                    "infer_ms": (infer_end - infer_start) / 1_000_000,
                    "draw_ms": (draw_end - draw_start) / 1_000_000,
                    "total_ms": (draw_end - total_start) / 1_000_000,
                }
            )
    finally:
        capture.release()
        writer.release()

    if not rows:
        raise RuntimeError(f"No frames decoded from input video: {video_path}")

    with metrics_path.open("w", newline="", encoding="utf-8") as metrics_file:
        writer_csv = csv.DictWriter(
            metrics_file,
            fieldnames=("frame", "decode_ms", "infer_ms", "draw_ms", "total_ms"),
        )
        writer_csv.writeheader()
        writer_csv.writerows(rows)

    total_ms = np.asarray([row["total_ms"] for row in rows], dtype=np.float64)
    mean_ms = float(total_ms.mean())
    p99_ms = float(np.percentile(total_ms, 99))
    average_fps = 1000.0 / mean_ms if mean_ms > 0 else math.inf
    return average_fps, mean_ms, p99_ms, len(rows)


def main():
    parser = argparse.ArgumentParser(description="Run a serial RT-DETR video baseline.")
    parser.add_argument(
        "--video", type=Path, help="Input MP4; defaults to first test video"
    )
    parser.add_argument("--phi-mask", choices=("auto", "corners", "off"), default="auto")
    parser.add_argument("--model", default="rtdetr-l.pt")
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "experiments/serial_output.mp4"
    )
    parser.add_argument(
        "--metrics", type=Path, default=PROJECT_ROOT / "experiments/serial_metrics.csv"
    )
    args = parser.parse_args()

    video_path = args.video
    if video_path is None:
        candidates = sorted((PROJECT_ROOT / "data/test_videos").glob("*.mp4"))
        if not candidates:
            parser.error(
                "No MP4 files found in data/test_videos; pack dataset sequences first"
            )
        video_path = candidates[0]

    model = RTDETR(args.model)
    average_fps, mean_ms, p99_ms, frame_count = run_video(
        video_path, model, args.output, args.metrics, args.phi_mask
    )
    print(f"Frames: {frame_count}")
    print(f"Average FPS: {average_fps:.2f}")
    print(f"Average end-to-end latency (ms): {mean_ms:.3f}")
    print(f"P99 latency (ms): {p99_ms:.3f}")


if __name__ == "__main__":
    main()
