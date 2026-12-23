import argparse
import re
import shutil
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def natural_key(value):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(value))
    ]


def sequence_key(path):
    return (0, int(path.name)) if path.name.isdigit() else (1, natural_key(path.name))


def sequence_dirs(split_root):
    image_root = Path(split_root) / "Images"
    annotation_root = Path(split_root) / "Annotations"
    if not image_root.is_dir() or not annotation_root.is_dir():
        raise FileNotFoundError(f"Expected Images and Annotations under {split_root}")
    sequences = sorted(
        (path for path in image_root.iterdir() if path.is_dir()), key=sequence_key
    )
    if not sequences:
        raise FileNotFoundError(f"No sequence directories under {image_root}")
    return image_root, annotation_root, sequences


def parse_annotation(annotation_path, width, height):
    lines = [
        line.strip()
        for line in annotation_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not lines:
        return []

    first = lines[0].split()
    try:
        expected = int(float(first[0]))
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Invalid object count in {annotation_path}") from exc
    if expected < 0:
        raise ValueError(f"Negative object count in {annotation_path}")
    rows = lines[1:]
    if expected != len(rows):
        raise ValueError(
            f"Object count mismatch in {annotation_path}: declared {expected}, found {len(rows)}"
        )

    labels = []
    for row_index, row in enumerate(rows, start=2):
        values = row.split()
        if len(values) < 4:
            raise ValueError(f"Expected x1 y1 x2 y2 at {annotation_path}:{row_index}")
        try:
            x1, y1, x2, y2 = (float(value) for value in values[:4])
        except ValueError as exc:
            raise ValueError(f"Invalid box at {annotation_path}:{row_index}") from exc

        left = max(0.0, min(x1, x2))
        right = min(float(width), max(x1, x2))
        top = max(0.0, min(y1, y2))
        bottom = min(float(height), max(y1, y2))
        if right <= left or bottom <= top:
            raise ValueError(f"Zero-area box at {annotation_path}:{row_index}")

        center_x = ((left + right) / 2.0) / width
        center_y = ((top + bottom) / 2.0) / height
        box_width = (right - left) / width
        box_height = (bottom - top) / height
        labels.append(
            f"0 {center_x:.6f} {center_y:.6f} {box_width:.6f} {box_height:.6f}"
        )
    return labels


def iter_records(split_root, selected_sequences, stride):
    _, annotation_root, _ = sequence_dirs(split_root)
    for sequence_dir in selected_sequences:
        frames = sorted(
            (
                path
                for path in sequence_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=natural_key,
        )
        if not frames:
            raise FileNotFoundError(f"No image frames under {sequence_dir}")
        for frame_index, image_path in enumerate(frames[::stride]):
            annotation_path = (
                annotation_root / sequence_dir.name / f"{image_path.stem}.txt"
            )
            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"Missing annotation for {image_path}: {annotation_path}"
                )
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"Unable to read image: {image_path}")
            height, width = image.shape[:2]
            if (width, height) != (560, 480):
                raise ValueError(
                    f"Expected 560x480 image, got {width}x{height}: {image_path}"
                )
            labels = parse_annotation(annotation_path, width, height)
            yield sequence_dir.name, frame_index, image_path, labels


def write_yaml(yaml_path, dataset_dir):
    yaml_path.write_text(
        f"path: {dataset_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: polyp\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert LDPolypVideo annotations to YOLO format."
    )
    parser.add_argument(
        "--source", type=Path, default=PROJECT_ROOT / "data/raw_ldpolyp"
    )
    parser.add_argument("--train-source", type=Path)
    parser.add_argument("--val-source", type=Path)
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/ldpolyp_yolo"
    )
    parser.add_argument("--yaml", type=Path, default=PROJECT_ROOT / "data/ldpolyp.yaml")
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove an existing converted dataset before writing",
    )
    args = parser.parse_args()

    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if not 0.0 < args.val_ratio < 1.0:
        parser.error("--val-ratio must be between 0 and 1")
    if bool(args.train_source) != bool(args.val_source):
        parser.error("--train-source and --val-source must be supplied together")

    source = args.source.resolve()
    if args.train_source and args.val_source:
        train_root = args.train_source.resolve()
        val_root = args.val_source.resolve()
        train_sequences = sequence_dirs(train_root)[2]
        val_sequences = sequence_dirs(val_root)[2]
    elif (source / "TrainValid").is_dir() and (source / "Test").is_dir():
        train_root = source / "TrainValid"
        val_root = source / "Test"
        train_sequences = sequence_dirs(train_root)[2]
        val_sequences = sequence_dirs(val_root)[2]
    else:
        train_root = source
        val_root = source
        all_sequences = sequence_dirs(source)[2]
        split_index = max(
            1,
            min(
                len(all_sequences) - 1,
                round(len(all_sequences) * (1.0 - args.val_ratio)),
            ),
        )
        train_sequences = all_sequences[:split_index]
        val_sequences = all_sequences[split_index:]

    train_ids = {path.name for path in train_sequences}
    val_ids = {path.name for path in val_sequences}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(
            f"Sequence leakage detected: {sorted(overlap, key=natural_key)}"
        )

    if args.clean and args.output.exists():
        shutil.rmtree(args.output)
    for split in ("train", "val"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)
    args.yaml.parent.mkdir(parents=True, exist_ok=True)

    split_counts = {}
    for split, split_root, sequences in (
        ("train", train_root, train_sequences),
        ("val", val_root, val_sequences),
    ):
        count = 0
        for sequence_id, _, image_path, labels in iter_records(
            split_root, sequences, args.stride
        ):
            output_stem = f"{split}_seq_{sequence_id}_{image_path.stem}"
            output_image = (
                args.output
                / "images"
                / split
                / f"{output_stem}{image_path.suffix.lower()}"
            )
            output_label = args.output / "labels" / split / f"{output_stem}.txt"
            shutil.copy2(image_path, output_image)
            output_label.write_text(
                "\n".join(labels) + ("\n" if labels else ""), encoding="utf-8"
            )
            count += 1
            if count % 1000 == 0:
                print(f"{split} images converted: {count}", flush=True)
        split_counts[split] = count

    write_yaml(args.yaml, args.output)
    print(f"train sequences: {len(train_ids)}")
    print(f"val sequences: {len(val_ids)}")
    print(f"train images: {split_counts['train']}")
    print(f"val images: {split_counts['val']}")
    print(f"dataset yaml: {args.yaml}")


if __name__ == "__main__":
    main()
