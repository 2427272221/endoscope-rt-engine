import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def select_device(requested):
    if requested != "auto":
        return requested
    return 0 if torch.cuda.is_available() else "cpu"


def resume_checkpoint(run_dir, name):
    checkpoint = Path(run_dir) / name / "weights" / "last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training checkpoint does not exist: {checkpoint}")
    return checkpoint


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune a lightweight polyp detector and export ONNX."
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/ldpolyp.yaml")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--run-dir", type=Path, default=PROJECT_ROOT / "experiments/train_runs"
    )

    parser.add_argument("--name", default="polyp_yolo11n")
    parser.add_argument(
        "--weights", type=Path, default=PROJECT_ROOT / "models/polyp_best.pt"
    )
    parser.add_argument(
        "--onnx", type=Path, default=PROJECT_ROOT / "models/polyp_best.onnx"
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.imgsz < 32 or args.batch == 0:
        parser.error("epochs and imgsz must be positive, and batch cannot be zero")
    if not args.data.is_file():
        parser.error(f"Dataset YAML does not exist: {args.data}")

    device = select_device(args.device)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    args.onnx.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = resume_checkpoint(args.run_dir, args.name) if args.resume else None
    model = YOLO(str(checkpoint) if checkpoint else args.model)
    model.train(
        data=str(args.data),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=str(args.run_dir),
        name=args.name,
        exist_ok=True,
        cache=False,
        amp=False,
        plots=False,
        seed=0,
        resume=args.resume,
    )

    if model.trainer is None:
        raise RuntimeError("Ultralytics did not attach a trainer after train()")
    run_dir = Path(model.trainer.save_dir)
    best_path = run_dir / "weights" / "best.pt"
    if not best_path.is_file():
        raise FileNotFoundError(f"Training did not produce best weights: {best_path}")
    shutil.copy2(best_path, args.weights)

    best_model = YOLO(str(args.weights))
    exported = best_model.export(
        format="onnx",
        imgsz=args.imgsz,
        batch=1,
        dynamic=False,
        opset=17,
        simplify=False,
        nms=False,
        device=device,
    )
    exported_path = Path(str(exported))
    if not exported_path.is_file():
        raise FileNotFoundError(
            f"Ultralytics export did not produce an ONNX file: {exported_path}"
        )
    if exported_path.resolve() != args.onnx.resolve():
        shutil.copy2(exported_path, args.onnx)

    print(f"device: {device}")
    print(f"best weights: {args.weights}")
    print(f"onnx model: {args.onnx}")


if __name__ == "__main__":
    main()
