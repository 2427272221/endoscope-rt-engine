# Endoscope RT Engine

## Stage 1: Serial baseline

This repository contains a JPG-sequence packer and a serial RT-DETR baseline. Download and extract LDPolypVideo into `data/raw_ldpolyp` before packing sequences. The dataset repository currently links to the full dataset through Baidu Cloud and Google Drive; no direct Test archive URL is provided on its README page.

```powershell
python -m pip install -r requirements.txt
python tools/pack_test_videos.py --seqs 101 102 103
python engine/serial_baseline.py
```

The packer expects folders such as `data/raw_ldpolyp/Test/Images/101/*.jpg`. The baseline writes measured per-frame values to `experiments/serial_metrics.csv` and annotated output to `experiments/serial_output.mp4`.

## Stage 2: Dataset conversion, fine-tuning, and ONNX benchmark

Keep the extracted dataset outside the repository if local disk space is limited. For the official directory layout `E:\csprojdata\TrainValid` and `E:\csprojdata\Test`, convert one frame in each eight-frame interval with sequence-level separation:

```powershell
python tools/convert_ldpolyp.py --source E:\csprojdata --stride 8 --clean
python tools/train_polyp.py --model models/yolo11n.pt --data data/ldpolyp.yaml --imgsz 416 --epochs 8 --workers 0 --device cpu
python tools/benchmark_onnx.py --video data/test_videos/117.mp4 --imgsz 416 --workers 0 --device cpu
```

If CPU training is interrupted, continue from the last saved checkpoint using `--resume` with the same run name and epoch target. The conversion writes an absolute dataset path in `data/ldpolyp.yaml`; image data, downloaded weights, ONNX files, and generated videos are ignored by Git. The benchmark excludes ten warmup frames from its pure-inference and decode-plus-preprocess-plus-inference latency samples.

## Local service ports

No web or API service is enabled in stage 1. Reserved, currently unused ports after local occupancy inspection:

| Service | Port | Status |
| --- | ---: | --- |
| Frontend | 1001 | Reserved for a later stage |
| Backend | 2001 | Reserved for a later stage |

No database is configured in stage 1; connection credentials are not applicable.
