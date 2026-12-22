# Endoscope RT Engine

## Stage 1: Serial baseline

This repository contains a JPG-sequence packer and a serial RT-DETR baseline. Download and extract LDPolypVideo into `data/raw_ldpolyp` before packing sequences. The dataset repository currently links to the full dataset through Baidu Cloud and Google Drive; no direct Test archive URL is provided on its README page.

```powershell
python -m pip install -r requirements.txt
python tools/pack_test_videos.py --seqs 101 102 103
python engine/serial_baseline.py
```

The packer expects folders such as `data/raw_ldpolyp/Test/Images/101/*.jpg`. The baseline writes measured per-frame values to `experiments/serial_metrics.csv` and annotated output to `experiments/serial_output.mp4`.

## Local service ports

No web or API service is enabled in stage 1. Reserved, currently unused ports after local occupancy inspection:

| Service | Port | Status |
| --- | ---: | --- |
| Frontend | 1001 | Reserved for a later stage |
| Backend | 2001 | Reserved for a later stage |

No database is configured in stage 1; connection credentials are not applicable.
