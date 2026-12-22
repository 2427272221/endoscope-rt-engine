import argparse
import importlib
import re
from pathlib import Path


def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


def pack_sequence(sequence_dir, output_dir):
    cv2 = importlib.import_module("cv2")
    sequence_dir = Path(sequence_dir)
    output_dir = Path(output_dir)
    frames = sorted(sequence_dir.glob("*.jpg"), key=natural_key)
    if not frames:
        raise ValueError(f"No .jpg frames found in {sequence_dir}")

    first_frame = cv2.imread(str(frames[0]))
    if first_frame is None:
        raise ValueError(f"Unable to read frame: {frames[0]}")
    height, width = first_frame.shape[:2]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{sequence_dir.name}.mp4"
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (width, height)
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Unable to open video writer: {output_path}")

    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path))
            if frame is None:
                raise ValueError(f"Unable to read frame: {frame_path}")
            if frame.shape[:2] != (height, width):
                raise ValueError(f"Frame size mismatch: {frame_path}")
            writer.write(frame)
    finally:
        writer.release()
    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Pack LDPolypVideo JPG sequences into MP4 files."
    )
    parser.add_argument(
        "--source", type=Path, default=Path("data/raw_ldpolyp/Test/Images")
    )
    parser.add_argument("--output", type=Path, default=Path("data/test_videos"))
    parser.add_argument(
        "--seqs", nargs="+", required=True, help="Sequence folder names"
    )
    args = parser.parse_args()

    for sequence in args.seqs:
        sequence_dir = args.source / sequence
        if not sequence_dir.is_dir():
            parser.error(f"Sequence directory does not exist: {sequence_dir}")
        output_path = pack_sequence(sequence_dir, args.output)
        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
