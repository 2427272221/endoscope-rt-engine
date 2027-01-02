# Endoscope RT Engine Ablation Report

Sections 3 and 7 report separate P1 and P2 runs of `101.mp4`, `102.mp4`, `103.mp4`, and `117.mp4` (614 source frames per pass). P1 used `OPENCV_FFMPEG_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. The architecture and quantization tables retain the P0 measurements. Section 6 measures P3 packing. Section 8 measures the two P4 services and offline replay. Section 9 separates P5 mask agreement, synthetic scale calibration and asynchronous timing. Section 10 reports P6 provider selection, CPU binding and synthetic depth-aware QC. Section 11 archives P7 privacy, mining and chaos results; Section 12 summarizes P0-P7 without treating the separate runs as a controlled cumulative speedup.

## 1. Scheduling Architecture Ablation

| Architecture | Captured / Results | Effective FPS | Avg E2E (ms) | P95 (ms) | P99 (ms) | Max (ms) | Stale drop (%) | Python peak increment (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial Baseline | 614 / 614 | 3.912 | 231.320 | 501.994 | 806.144 | 1564.174 | 0.000 | 7.790 |
| Multi-Thread FIFO Queue | 614 / 614 | 3.584 | 20177.933 | 57381.195 | 70713.740 | 71878.598 | 0.000 | 156.244 |
| Multi-Thread Overwrite Ring | 614 / 98 | 3.503 | 314.424 | 603.411 | 752.702 | 781.589 | 84.039 | 13.764 |
| C++20 Bounded FIFO | 614 / 614 | 6.872 | 851.010 | 1347.419 | 1747.328 | 1992.533 | 0.000 | N/A |
| C++20 Lock-Free Ring, FP32 refreshed run | 614 / 168 | 6.382 | 179.985 | 353.378 | 443.971 | 467.562 | 72.638 | N/A |
| Stage-1 serial reference (RT-DETR-L, 117.mp4 only) | 59 / 59 | 0.164 | 6101.259 | 16278.111 | 19965.152 | 20928.260 | 0.000 | not recorded |

E2E freshness latency is the capture timestamp to inference completion timestamp. Effective FPS is the result count divided by the sum of each video's first-capture to last-inference span. Stale drop rate is `(captured - results) / captured * 100`. The refreshed C++ ring run used four independent sequential processes and ring capacity 4.

## 2. Inference Engine and Quantization Ablation

The single-video ONNX benchmark uses CPU execution, input size 416, and 10 discarded warmup frames.

| Model Variant | Frames | Avg Latency (ms) | P99 Latency (ms) | FPS | Val mAP@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 49 | 284.454 | 548.831 | 3.516 | 0.534372 |
| ONNX FP32 | 49 | 67.925 | 122.432 | 14.722 | 0.525502 |
| ONNX INT8 | 49 | 956.691 | 1709.667 | 1.045 | 0.474920 |
| ONNX Static QDQ INT8 | 49 | 58.857 | 81.368 | 16.990 | 0.505863 |

The static QDQ calibration used 128 uniformly sampled frames from the four MP4 files. Seventeen reachable tail decode nodes were excluded from quantization so the coordinate decoding path stayed FP32. The maximum-confidence box alignment over the calibration samples was IoU average 0.814729, P05 0.000000, and minimum 0.000000. The validation mAP@50 changed from 0.525502 to 0.505863, a delta of -0.019638.

### 2.1 Four-video C++ ring comparison

Both models ran with `--mode ring --ep auto`, `Ort::IoBinding` enabled, and no concurrent compilation. The active provider was `CPUExecutionProvider`; no provider fallback occurred after session creation or during I/O binding. Inference latency is the `avg_infer_ms` measured around `session.Run`; freshness latency is reported separately.

| Model | Active EP | IoBinding | Captured / Results | Avg infer (ms) | P95 infer (ms) | Avg freshness (ms) | Effective FPS | Stale drop (%) | Val mAP@50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | CPUExecutionProvider | 1 | 614 / 168 | 148.681 | 293.208 | 179.985 | 6.382 | 72.638 | 0.525502 |
| Static QDQ INT8 | CPUExecutionProvider | 1 | 614 / 391 | 60.963 | 115.871 | 85.855 | 15.572 | 36.319 | 0.505863 |

Per-video ring measurements:

| Model | Video | Results | Avg infer (ms) | Effective FPS | Stale drop (%) | Input overwritten / skipped | Output overwritten / skipped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 101.mp4 | 41 | 183.786 | 5.135 | 77.348 | 29 / 110 | 0 / 1 |
| FP32 | 102.mp4 | 62 | 157.444 | 5.973 | 74.380 | 42 / 136 | 0 / 2 |
| FP32 | 103.mp4 | 51 | 102.703 | 9.411 | 61.364 | 2 / 79 | 0 / 0 |
| FP32 | 117.mp4 | 14 | 174.558 | 5.507 | 76.271 | 12 / 33 | 0 / 0 |
| Static QDQ INT8 | 101.mp4 | 114 | 61.607 | 15.465 | 37.017 | 1 / 66 | 0 / 0 |
| Static QDQ INT8 | 102.mp4 | 156 | 60.252 | 15.889 | 35.537 | 0 / 86 | 0 / 0 |
| Static QDQ INT8 | 103.mp4 | 77 | 66.087 | 14.120 | 41.667 | 0 / 53 | 0 / 2 |
| Static QDQ INT8 | 117.mp4 | 44 | 52.851 | 17.843 | 25.424 | 0 / 15 | 0 / 0 |

Relative to the refreshed FP32 ring run, static QDQ INT8 reduced average inference latency by 59.00%, increased aggregate effective FPS by 2.44 times, and reduced stale drop from 72.638% to 36.319%. The QDQ run retained a 0.019638 absolute mAP@50 decrease on the local validation split.

## 3. Cross-Frame Tracking and Scan QC

`python experiments/run_ablation.py --tracking-only` runs FP32 ONNX on CPU once per source, then replays the same post-NMS boxes sequentially through `tracker_replay.exe` without ring drops. Both native modes use high/low = 0.45/0.15, min_hits = 3, max_age = 45. The older Python result (4 switches, max_age = 15) is not the translation control.

| Strategy | ID Switches | Matched switches | Re-ID Recoveries (expired) | Fragments | Primary coverage (%) | Matched positives | TTFD (ms) | Videos hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Detection only | 399 | 42 | 0 (0) | 4 | 0.000 | 45/68 | 426.667 | 3/4 |
| C++ translation | 2 | 2 | 0 (0) | 4 | 65.472 | 42/68 | 640.000 | 3/4 |
| C++ 4-DoF + Re-ID | 0 | 0 | 1 (0) | 4 | 65.472 | 43/68 | 640.000 | 3/4 |

ID switches count primary changes across nonempty outputs per clip. Detection uses a fresh temporary ID per nonempty frame and has no persistent coverage. Primary coverage includes predictions. Matched switches compare successive observed matches to the single labeled lesion, not ground-truth identity IDs. A fragment is a matched / missed / rematched sequence on positive labels, reset at negatives. Re-ID counts both expired gallery matches and unobserved coasting priors; parentheses isolate the former. P1 appearance stage mean / max: 0.1398 / 25.7464 ms per frame, including frames without a valid crop. Frames above 0.5 ms: 4/614.

### 3.1 Sampled TTFD (ms)

| Video | Detection only | C++ translation | C++ 4-DoF + Re-ID |
| --- | --- | --- | --- |
| 101.mp4 | 960 | 960 | 960 |
| 102.mp4 | 0 | 0 | 0 |
| 103.mp4 | N/A | N/A | N/A |
| 117.mp4 | 320 | 960 | 960 |

Only 79/614 source frames have local YOLO labels. Time starts at the first labeled positive and ends at the first labeled IoU >= 0.5 match (observed CONFIRMED for trackers; first detection for raw). Use source FPS, not wall time. N/A means no match and is excluded from the video mean. At stride 8 and 25 FPS this is a 320 ms sampled proxy, not exact onset latency; zero means both occurred at the same sample.

### 3.2 False events / FPM

| Source | Frames | Seconds | Detection only | C++ translation | C++ 4-DoF + Re-ID | P1 vs detection only: reduction (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Labeled negatives | 11 | 0.440 | 1 / 136.364 | 0 / 0.000 | 0 / 0.000 | 100.0 |
| Synthetic video | 250 | 10.000 | 1 / 6.000 | 0 / 0.000 | 0 / 0.000 | 100.0 |
| Injected detector pulses | 250 | 10.000 | 10 / 60.000 | 0 / 0.000 | 0 / 0.000 | 100.0 |

One alarm per contiguous run of negative source frames with any observed output. FPM = 60 times events divided by negative seconds. Missing labels and predicted-only boxes are not counted. Sparse negatives are isolated samples, not a continuous negative exam; the extrapolated rate is unstable. The 10 s synthetic stream renders folds, bubbles and highlights and runs the detector. The separate injection control replaces detections with ten 0.9-confidence one- or two-frame pulses to isolate temporal confirmation. Neither is pooled with real video.

### 3.3 Withdrawal speed monitor

| Replay | Mean px/s | Normal | Caution | Rapid | Rapid entries |
| --- | --- | --- | --- | --- | --- |
| C++ translation | 113.514 | 455 | 159 | 0 | 0 |
| C++ 4-DoF + Re-ID | 96.783 | 498 | 116 | 0 | 0 |

Both historical P1 modes used the same uncalibrated monitor on their own inliers. Mean flow magnitude is converted to px/s using the source gap. Speed and sharpness use EMA 0.3. Caution: smoothed speed >= 150 or smoothed sharpness < 80. Rapid: three consecutive gap-free updates with at least four vectors, raw and smoothed speed >= 300 and both sharpness scores < 80. These are demonstration thresholds, not a direction estimate, physical withdrawal speed or clinical limits.

## 4. Native Pipeline Versus Python

| Implementation | Freshness avg (ms) | Result avg (ms) | Input overwritten / skipped | Output overwritten / skipped |
| --- | ---: | ---: | ---: | ---: |
| Python Multi-Thread FIFO Queue | 20177.933 | N/A | N/A | N/A |
| Python Multi-Thread Overwrite Ring | 314.424 | N/A | N/A | N/A |
| C++20 Bounded FIFO | 851.010 | 911.735 | 0 / 0 | 0 / 0 |
| C++20 Lock-Free Ring, FP32 | 179.985 | 266.893 | 85 / 358 | 0 / 3 |
| C++20 Lock-Free Ring, Static QDQ INT8 | 85.855 | 118.677 | 1 / 220 | 0 / 2 |

The C++ ring uses a fixed capacity of 4 and favors fresh results over complete frame delivery. Result latency ends after tracking; freshness latency ends after inference. These are pipeline measurements, not isolated language benchmarks.

## 5. Execution Provider and I/O Binding Notes

`rt_engine_cli.exe` accepts `--ep auto|cpu|openvino|dml`. The historical runs in Section 2.1 used the former OpenVINO, DirectML, CPU order. P6 now tries DirectML first (Section 10). The original runs used only `CPUExecutionProvider`, so `active_ep=CPUExecutionProvider` for all eight processes. Each process reported `io_binding=1` and `io_binding_fallback=0`. The input and output buffers are 64-byte aligned and bound to preallocated `Ort::Value` tensors; the implementation falls back to standard `session.Run` if an execution provider rejects prebound output.

## 6. Right-frame packing and WebSocket transfer

Run `.venv\Scripts\python.exe experiments\benchmark_rtfr.py` from the repository root with the Release DLL. The test uses `102.mp4` (560 x 480), Static QDQ INT8, `CPUExecutionProvider` and JPEG quality 75. Each of three sequential runs discards the first 10 of 242 frames, leaving 232 pairs per run. The 696 pairs cover 232 distinct frame indices. The paired messages use the same unannotated BGR frames and telemetry, but WIC and Python OpenCV produce different JPEG byte streams; the mean encoded sizes were 33,505.3 B for C++ and 33,719.5 B for Python.

| Method | Mean pack (ms) | Median pack (ms) | Mean JPEG (ms) | Mean other (ms) | JPEG B | Message (B) | WebSocket (B) | WebSocket (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python JPEG + Base64 JSON | 6.772 | 5.607 | 3.573 | 3.199 | 33,719.5 | 48,759.8 | 48,763.8 | 48.764 |
| C++ WIC JPEG + RTFR | 10.920 | 7.049 | 10.080 | 0.841 | 33,505.3 | 37,393.9 | 37,397.9 | 37.398 |

Each pair uses the same unannotated BGR frame and telemetry. Python times `cv2.imencode`, Base64, compact JSON and UTF-8 encoding. C++ `pack_ms` includes the native WIC JPEG encode, header formatting and the final JPEG copy. Other time is total minus JPEG. Decode, inference, tracking, overlay drawing, replay and browser work are outside the timer. The three per-run mean pack times were 6.118, 6.002 and 8.196 ms for Python, and 13.988, 11.045 and 7.727 ms for C++.

The benchmark replays text and binary messages on a loopback WebSocket with compression disabled. It verifies each message and counts server-to-client socket bytes including WebSocket framing, excluding the handshake, lower-layer headers, controls and the left feed. KB is 1,000 bytes. RTFR reduced mean message and WebSocket bytes by 23.31% at equal frame count. The WIC and OpenCV JPEG byte streams are intentionally not compared for byte identity; both decode to the same source dimensions.

Mean total packing time increased by 61.25% on this host. Less time spent on serialization reduced the wire size, but the native WIC JPEG encode remained slower than Python OpenCV in this run. These results measure the installed paths, not language speed or end-to-end playback latency.

## 7. P2 asynchronous ROI and load control

`python experiments/run_ablation.py --p2-only` runs each clip sequentially using the CPU ring, four ORT threads, Static QDQ INT8 and IoBinding. Off and async alternate order by video. Both lock the flow budget at 80 points with `--no-governor`. Only off sets `--no-stage2`.

| Variant | Source / results | Freshness ms | Result E2E ms | Effective FPS | Stage 2 runs | Full / balanced / degraded |
| --- | --- | --- | --- | --- | --- | --- |
| Stage 2 off | 614 / 231 | 219.095 | 259.099 | 5.748 | 0 | 231 / 0 / 0 |
| Stage 2 async | 614 / 318 | 138.499 | 174.962 | 9.033 | 68 | 318 / 0 / 0 |
| PID 120 ms | 614 / 259 | 184.329 | 214.725 | 6.786 | 0 | 12 / 4 / 243 |
| PID 240 ms | 614 / 214 | 220.870 | 254.727 | 5.497 | 17 | 57 / 10 / 147 |

Async minus off: -84.136 ms result E2E, +3.285 FPS. Result time includes tracking, ROI copy and result lookup, not waiting for segmentation. FPS uses summed first-capture to last-inference spans. Ring drops can change the frame mix. One pass per condition cannot establish zero overhead or a speedup.

| Video | Samples | Box % | Mask % | Mask EMA % | Diameter % | Excess % | Circularity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 23 | 4.541 | 0.685 | 0.796 | 6.130 | 84.429 | 0.302 |
| 102.mp4 | 44 | 4.668 | 1.330 | 1.140 | 8.324 | 72.764 | 0.334 |
| 103.mp4 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| 117.mp4 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| all_4 | 67 | 4.624 | 1.109 | 1.022 | 7.571 | 76.768 | 0.323 |

Deduplicate by video, track and mask source frame. Count only valid masks merged before the last publication. Runs also include completed attempts with no valid component. Box and raw mask use the same clipped pixel box and FOV; excess averages 100 × (box - mask) / box per pair, not the ratio of means. Area EMA uses alpha 0.3. Diameter is relative to the FOV diagonal. Circularity uses the full external perimeter. The built-in color estimate is not a pixel annotation or a clinical measurement.

| Target | Video | Peak window ms | Level @ source frame |
| --- | --- | --- | --- |
| PID 120 ms | 101.mp4 | 409.395 | 0@0 1@7 2@13 |
| PID 120 ms | 102.mp4 | 342.253 | 0@0 1@6 2@15 |
| PID 120 ms | 103.mp4 | 358.170 | 0@0 1@5 2@9 |
| PID 120 ms | 117.mp4 | 325.325 | 0@0 1@8 2@13 |
| PID 240 ms | 101.mp4 | 414.297 | 0@0 1@15 2@26 1@93 0@102 |
| PID 240 ms | 102.mp4 | 481.888 | 0@0 1@15 2@21 |
| PID 240 ms | 103.mp4 | 509.331 | 0@0 1@16 2@24 |
| PID 240 ms | 117.mp4 | 459.683 | 0@0 1@15 2@23 |

Sleep inside inference calls 4 through 8 (one-based): 200 ms at the default 120 ms target, 400 ms at 240 ms to test recovery with extra headroom. This models delayed service, not extra CPU work. Trace entries are level changes at zero-based source frames. Levels 0/1/2 use strides 3/8/paused and 80/40/40 flow points. Decisions apply to the next result. Recovery needs six consecutive window means below 80% of target per step without excess drops. A clip ending above zero did not fully recover by EOF.

### 7.1 No-drop mask replay

Use `--mode fifo --no-governor` with the same detector and thread count. All 614 frames reach the tracker. This run measures morphology and dispatch, not ring latency. The worker completed 102 refinements by final publication. Stage 1 spent a mean of 0.012860 ms (P95 0.051515 ms) per result in the refiner call, including non-trigger frames. This covers lookup, any crop copy and submission, not background computation or its CPU contention.

| Video | Samples | Box % | Mask % | Mask EMA % | Diameter % | Excess % | Circularity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 39 | 3.675 | 0.670 | 0.762 | 5.752 | 80.055 | 0.367 |
| 102.mp4 | 58 | 4.354 | 1.222 | 1.149 | 8.431 | 70.839 | 0.318 |
| 103.mp4 | 0 | N/A | N/A | N/A | N/A | N/A | N/A |
| 117.mp4 | 3 | 1.846 | 0.933 | 0.969 | 7.657 | 49.396 | 0.564 |
| all_4 | 100 | 4.014 | 0.998 | 0.993 | 7.363 | 73.790 | 0.345 |

## 8. P4 native streaming and replay

Run `.venv\Scripts\python.exe experiments\benchmark_p4.py` with the Release CLI and DLL. The script waits for host CPU below 12% over two seconds before each process. OpenCV, FFmpeg and OpenBLAS thread limits are set to 1. Tests, builds and services run separately. The client uses the installed `websockets` and `psutil` packages.

### 8.1 WebSocket receipt

`102.mp4`, 560 × 480, 25 FPS, Static QDQ INT8, CPUExecutionProvider, four ORT threads, IoBinding, WIC JPEG quality 75. A is `engine/web_server.py --right-only` and B is `rt_engine_cli.exe --serve --port 2002 --web-dir web`. Both use the same native processing and RTFR code, with no left FIFO, WebSocket compression or browser. The gateway polls with a 20 ms asyncio timeout; the native service requests a 2 ms WSAPoll timeout while running. Actual waits depend on the Windows scheduler.

Each pass received frames 0–241 in order over IPv4 loopback. Discard frames 0–9. All times below are ms/frame. P95 uses nearest rank across samples, not the mean of per-run percentiles.

| Pass | Pre-run CPU | Frames | E2E mean | P95 | Core | Pack | JPEG in pack | Residual | Service CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 FastAPI | 6.9% | 232 | 134.660 | 198.827 | 108.129 | 8.661 | 7.874 | 17.871 | 351.428 |
| B1 native | 8.9% | 232 | 110.197 | 162.937 | 93.770 | 7.337 | 6.503 | 9.090 | 299.906 |
| B2 native | 10.0% | 232 | 145.854 | 258.000 | 128.728 | 8.343 | 7.683 | 8.784 | 368.871 |
| A2 FastAPI | 6.4% | 232 | 110.793 | 141.297 | 87.691 | 7.090 | 6.219 | 16.013 | 273.303 |
| FastAPI pooled | | 464 | 122.727 | 173.859 | 97.910 | 7.875 | 7.047 | 16.942 | 312.365 |
| Native pooled | | 464 | 128.025 | 213.289 | 111.249 | 7.840 | 7.093 | 8.937 | 334.388 |

E2E starts at `capture_ns` before decode and ends immediately after the client receives the complete RTFR message, before JSON parsing, JPEG decode or display. MSVC `steady_clock` and Python `perf_counter_ns()` share the Windows performance counter on this host. Core is `telemetry.e2e_latency_ms`; pack is `pack_ms` including JPEG. Residual = E2E − core − pack, including snapshot work, polling, framing, socket transfer and client wakeup. Service CPU sums user and kernel time across the server process tree between receipt of frames 9 and 241, divided by 232. It includes inference across threads and can exceed wall time.

Native residual was 8.005 ms lower, but the core took 13.339 ms longer. Mean E2E rose 5.298 ms and service CPU rose 22.023 ms/frame. The difference in packing was only 0.035 ms. The runs vary substantially; neither the residual difference nor the CPU difference isolates language overhead.

### 8.2 Flight recorder and radar

The recorder copied all 242 BGR frames before ring admission. The little-endian `RTRC` v1 file was 195,152,712 bytes: 40-byte header, then a microsecond timestamp (u64), byte count (u32), CRC32 (u32) and 806,400 pixel bytes per frame. Every payload passed an independent CRC32 check. Both replays used FIFO, fixed flow budget, no Stage 2 and the same CPU model. The replay thread releases frames at absolute offsets from the first timestamp, divided by speed. The 160 MiB replay queue is bounded and can backpressure longer clips.

| Mode | Frames | Target span (s) | Source span (s) | CLI wall (s) | Re-recorded file |
| --- | ---: | ---: | ---: | ---: | --- |
| Record | 242 | — | 11.341 | 12.443 | Original |
| 1.0x | 242 | 11.341 | 11.375 | 19.446 | Byte-identical |
| 0.25x | 242 | 45.363 | 45.370 | 47.215 | Byte-identical |

Source span measures first to last release. CLI wall time includes startup, model warmup and draining inference. Frame indices, detection counts, primary IDs, similarity motion, withdrawal status, coverage and mask matched across speeds at CSV precision. This does not imply identical wall timings or asynchronous refinement results.

The radar projects background inlier motion through the fitted similarity transform and bins motion midpoints about the FOV center. Each 10-degree bin takes the maximum displacement capped at 4 px and normalized to [0, 1]. For source gap `g`, evidence is `min(1, 0.97^g × previous + 0.09 × clarity × motion / g)`. Clarity downweights blur and glare. Each quadrant averages nine bins. Mean superior / inferior / left / right scores were 65.681 / 24.038 / 86.138 / 19.855 percent. Bits 0–3 require RAPID and a score below 35%. There were no alerts on this clip; the synthetic rapid blurred sweep raised `0x0F`. These scores describe image motion, not anatomical coverage.

## 9. P5 segmentation and forceps calibration

Run `tools/export_lite_seg_onnx.py` to train locally, then `experiments/eval_segmentation.py --count 128 --repeats 2` with the Release CLI, DLL and `segmentation_replay.exe`. The local LitePolypUNet used 640 training ROIs with box-inscribed ellipse targets and 256 synthetic examples over 320 steps. The 99,805-byte ONNX takes float32 RGB `[1,3,128,128]` in [0,1] and emits `[1,1,128,128]` logits. The native worker applies sigmoid, resizes the probability map, thresholds at 0.5 and selects the largest valid in-box component.

### 9.1 Mask agreement

All methods receive the same supplied box, so this isolates segmentation from detection. BOX fills it. HEURISTIC_ROI and ONNX_SEG use the production decoders with 10% and 12% context respectively. Score the pixel masks **before** reducing the contour to 24 display points. Each entry is the mean over ROIs; foreground mIoU excludes background. Boundary IoU compares inner bands formed by erosion, with width 2% of the evaluation crop diagonal rounded to at least one pixel.

| Reference | ROIs | Method | Dice | Foreground mIoU | Boundary IoU |
| --- | ---: | --- | ---: | ---: | ---: |
| Validation, Weak-GrabCut | 128 | BOX | 0.27215 | 0.18331 | 0.01845 |
| Validation, Weak-GrabCut | 128 | HEURISTIC_ROI | 0.27879 | 0.19466 | 0.09281 |
| Validation, Weak-GrabCut | 128 | ONNX_SEG | 0.31838 | 0.22442 | 0.03164 |
| Synthetic, known mask | 128 | BOX | 0.76915 | 0.62715 | 0.03510 |
| Synthetic, known mask | 128 | HEURISTIC_ROI | 0.98756 | 0.97599 | 0.83871 |
| Synthetic, known mask | 128 | ONNX_SEG | 0.91690 | 0.84786 | 0.29114 |

The validation split has box labels, not manual pixel outlines. GrabCut uses a foreground seed at the center and fixes the exterior of the box as background. Its edges can follow illumination or texture rather than the lesion. ONNX_SEG agrees more closely with this proxy on Dice and foreground IoU, but **its Boundary IoU is lower than the heuristic's** (0.03164 vs 0.09281). This is not evidence of more accurate lesion borders. On the separate synthetic shapes with known masks the heuristic leads on all three metrics. Neither comparison establishes clinical accuracy. Use `--mask-dir` with full-frame binary PNG labels for a pixel-annotated evaluation.

### 9.2 Synthetic forceps calibration

The fixture uses six projected jaw openings (36, 48, 60, 70, 84 and 96 px), each representing a fully open 7.0 mm reference, and a circular target of radius 48 px. A constant detector supplies the search boxes; native tip localization and segmentation run on lossless frames. For each span, score only the first positive area within 48 steps. The reference scale is `7 / span_px` mm/px. Scale MAPE tests tip localization; the area and equivalent-diameter MAEs also include segmentation error.

| Run | Backend | Valid spans | Scale MAPE (%) | Diameter MAE (mm) | Area MAE (mm²) |
| --- | --- | ---: | ---: | ---: | ---: |
| Full repeat | HEURISTIC_ROI | 4/6 | 1.0553 | 0.0948 | 1.4228 |
| Full repeat | ONNX_SEG | 4/6 | 1.0330 | 0.4919 | 8.2823 |
| Calibration only | HEURISTIC_ROI | 6/6 | 1.0584 | 0.1184 | 2.3719 |
| Calibration only | ONNX_SEG | 6/6 | 1.0584 | 0.5804 | 11.9038 |

In the full repeat, each backend returned a size for only four spans. Missing measurements are excluded, not scored as zero error. Repeating only the calibration with the same 48-step limit produced all six measurements for both backends, each at source index 3. The complete set reproduces the initial **1.0584%** scale MAPE. The same scale gave different size errors because the masks differed. The full run did not log which spans failed, so its lower errors are not evidence of improvement.

This setup assumes that the fully open tips and the target lie in the same focal plane with the same local magnification. It does not test real instrument detection, tilt, partial opening, depth offsets, lens distortion or changes in working distance while a scale is held. The scale error is **not** a bound on lesion size error. In the live pipeline, the scale may persist for 75 source frames and the matched mask for 12; area uses the unsmoothed component pixel count times the squared scale. Diameter is the equal-area circle diameter, not the longest axis.

### 9.3 Asynchronous cost

The first P5 run reported an ONNX dispatch increment of **0.0189 ms per frame** and a mean worker time of **78.9047 ms per job**. The two timers have different denominators. Dispatch wraps the refiner call, including lookup and any crop copy and submission, over all frames including non-triggers. It excludes scale calibration and worker CPU contention. The `stage2_refine` event measures the background task, not just the ONNX call. These measurements do not show an equivalent reduction in end-to-end latency.

The following **separate repeat** used `102.mp4`, the default FP32 detector, bounded FIFO, CPU EP, four Stage 1 ORT threads and `--no-governor`. Each backend processed all 242 frames twice, in forward then reverse order. OpenCV, FFmpeg and OpenBLAS thread limits were 1. Entries average the two runs, including the per-run P95s and the number of traced worker jobs. No valid scale was reported on this clip in any run.

| Backend | Jobs/run | Mean dispatch (ms/frame) | P95 dispatch (ms/frame) | Mean worker (ms/job) | Stage 1 inference (ms/frame) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DISABLED | 0 | 0.0010 | 0.0014 | N/A | 312.0883 |
| HEURISTIC_ROI | 59.5 | 0.0233 | 0.0783 | 207.1992 | 289.6276 |
| ONNX_SEG | 62 | 0.4242 | 0.0716 | 158.7314 | 216.6055 |

ONNX dispatch averaged 0.4232 ms/frame above DISABLED in the repeat. The mean exceeded the mean of the per-run P95s, so the first run's 0.0189 ms increment is not a stable upper bound. Stage 1 times also varied across runs; do not attribute their differences to the choice of segmenter. The CSV separates the original `initial-timing` figures from `fifo-timing` and leaves unreported values blank. To repeat just the calibration from the project root, run `python -c "from experiments import eval_segmentation as e; e.cv2.setNumThreads(1); e.calibration(e.MODEL)"`.

**Repeatability note.** In two full test runs the constant-color ONNX bridge test received no contour within 48 steps. It passed in isolation and in two subsequent full runs (36 C++ and 81 Python tests each), one with the Python test process at above-normal priority and the last at normal priority. CPU utilization sampled between attempts reached 100%. The worker runs below normal priority, but the samples do not establish the cause of the intermittent failure or the missing calibration measurements.

## 10. P6 provider probing and depth-aware withdrawal QC

### 10.1 What ran on this host

Windows 11 x64, Intel Core i5-1135G7, Intel Iris Xe, MSVC Release. Both the native SDK (`rt_engine_cli.exe --list-eps`) and Python ORT 1.32.0 listed `AzureExecutionProvider` and `CPUExecutionProvider`. Of the requested local backends only CPU was available. The system DirectML DLL is not an ORT EP. The system ORT 1.10.0 was not substituted for the project runtime.

Auto tries DirectML, then OpenVINO GPU and CPU, then ORT CPU. DirectML uses `--gpu-id` (default 0), sequential execution and no memory pattern. A non-default provider must receive graph nodes; this does not guarantee full graph offload. With `117.mp4`, the Static QDQ INT8 detector and adapter 0, `auto`, `dml` and `openvino` each reported `active_ep=CPUExecutionProvider`, `ep_device_label=CPU:AVX2`, `ep_fallback=1`, `io_binding=1`, `io_binding_fallback=0`. These were fallback checks, **not GPU benchmarks**. Device-side zero-copy and GPU acceleration remain unverified.

### 10.2 CPU binding and latency

Run `experiments/benchmark_p6.py --only ep --threads 4 --gpu-id 0` with `OPENCV_FFMPEG_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Static QDQ INT8, ring capacity 4, three warm-ups per process, default governor and proxy. Each clip ran serially with alternating binding order. Both paths reuse host buffers; Run wraps the tensors per frame, while IoBinding reuses per-slot bindings. The two CPU paths reported no EP or binding fallback. Inference times are measured on published results, not all source frames. P95 pools those results. FPS divides results by summed first-capture to last-inference spans. Stale drop is 100 × (1 − results / captures), including skipped or overwritten inputs and outputs.

| Pass | Binding | Results / source | Mean infer (ms) | P95 (ms) | Effective FPS | Stale drop (%) |
|---|---|---:|---:|---:|---:|---:|
| Initial, 24 × 24 grid | Run | 269 / 614 | 102.6559 | 180.7666 | 9.1350 | 56.1889 |
| Initial, 24 × 24 grid | IoBinding | 272 / 614 | 105.3844 | 177.2880 | 8.9587 | 55.7003 |
| Final, 16 × 16 grid | Run | 355 / 614 | 67.7642 | 98.1747 | 14.0974 | 42.1824 |
| Final, 16 × 16 grid | IoBinding | 349 / 614 | 68.8513 | 103.6322 | 13.8228 | 43.1596 |

| Final clip | Source | Run results | Run mean (ms) | Bound results | Bound mean (ms) |
|---|---:|---:|---:|---:|---:|
| 101.mp4 | 181 | 112 | 62.643 | 105 | 67.224 |
| 102.mp4 | 242 | 133 | 72.117 | 135 | 70.231 |
| 103.mp4 | 132 | 75 | 68.246 | 75 | 68.894 |
| 117.mp4 | 59 | 35 | 66.581 | 34 | 68.307 |

No consistent IoBinding gain was observed. The final bound run was slower than the historical 60.963 ms / 15.572 FPS / 36.319% drop reference in Section 2.1. These are not matched host-load measurements. The ring changes which frames reach inference. Proxy timing excludes the pre-existing LK fit; the small change in downstream proxy cost cannot explain the large between-pass detector timing difference.

| Proxy wall time per result | Mean (ms) | P95 (ms) | Maximum (ms) | At least 0.2 ms |
|---|---:|---:|---:|---:|
| Initial Run | 0.032882 | 0.047560 | 1.677600 | not counted |
| Initial IoBinding | 0.023936 | 0.051945 | 0.260500 | not counted |
| Final Run | 0.014494 | 0.019890 | 0.296800 | 2 / 355 |
| Final IoBinding | 0.013742 | 0.026320 | 0.082000 | 0 / 349 |

702 of 704 final measurements were below 0.2 ms. This is not a hard worst-case guarantee.

### 10.3 Paired synthetic withdrawal QC

The default prior samples non-clipped luma inside the FOV and estimates `z = sqrt(106 × (1 − 0.35 r²) / luma)` at normalized radius `r`. The optional single-thread CPU CNN exported by `tools/export_lite_depth_onnx.py` (67,780 bytes) maps normalized RGB `[1,3,128,128]` to `[1,1,128,128]` values `d` in [0,1], decoded as `0.45 + 1.75 d`. It was fit to synthetic illumination, not measured endoscopic depth. Both paths use a center-weighted mean and the existing 4-DoF fit: `axial = clamp(−log(scale) × fps / frame_gap, −1, 1)`. Positive values indicate contraction. Depth is adjusted by `1 + 0.12 × axial`, clamped to [0.45, 2.20] and temporally smoothed. Insufficient photometric evidence returns 1.0.

`calibrated_sweep_speed = camera_sweep_px_s × relative_depth`. Both instantaneous and EMA speeds use the same current multiplier. The raw control and calibrated branch share the same inliers, blur gates, 150/300 px/s thresholds and three-frame RAPID confirmation (Section 3.3). Run `experiments/benchmark_p6.py --only qc` after export. The FIFO fixture uses a constant detector, no Stage 2 or governor, real LK flow, lossless 560 × 480 video at 25 FPS, seeds 601–603 and 32 frames per seed. Near negatives oscillate by ±7.5 px on a bright field. Far positives contract by a factor of 0.976 per frame with 8 px drift on a dark field. Rates count RAPID **frames**, including initialization and debounce, not independent events. The raw branch is evaluated within each replay, not a separate timing run.

| Scene | Method | Mean depth | Mean speed (px/s) | RAPID / 96 | RAPID rate | Mean depth cost (ms) |
|---|---|---:|---:|---:|---:|---:|
| Near jitter | Raw | — | 332.9454 | 75 | 78.13% false positive | — |
| Near jitter | Proxy | 0.7118 | 237.0172 | 0 | 0.00% false positive | 0.0121 |
| Near jitter | ONNX | 0.6446 | 214.6107 | 0 | 0.00% false positive | 4.3674 |
| Far withdrawal | Raw | — | 192.6358 | 0 | 0.00% detected | — |
| Far withdrawal | Proxy | 1.8510 | 357.9634 | 76 | 79.17% detected | 0.0110 |
| Far withdrawal | ONNX | 1.7898 | 346.0505 | 76 | 79.17% detected | 3.9251 |

Mean axial scores were −0.0006 near and +0.5873 far. Both corrections suppressed the near RAPID alerts but still missed 20 far frames. These fixtures deliberately couple brightness and motion to the scene label. Exposure control, reflectance, specular highlights, modality changes, tissue deformation and optical zoom can break that relationship. The real clips test throughput, not depth accuracy. Neither relative depth nor adjusted image speed is a physical measurement or a clinical threshold.

## 11. P7 privacy, hard-example mining and chaos replay

### 11.1 Privacy and report contracts

`--phi-mask auto|corners|off` defaults to `auto`. Native AVX2 channel-gradient checks operate only in the corner spans outside a centered inscribed circular FOV. Triggered spans become a single coarsely quantized mosaic cell. `corners` masks without gradient detection; `off` leaves pixels unchanged. Masking runs before ring admission and recording, before native JPEG/RTFR publication, and at the Python display inputs. Tests cover exact central-disc and boundary preservation, odd/even dimensions, non-contiguous ROI sentinels, repeated masking and recording/view/packet agreement. The assumed circle is not a general FOV detector: off-center fields, other burned-in locations and low-contrast text can escape. This is not guaranteed de-identification or OCR-based PHI verification.

Mining is disabled unless `--mine-dir` is provided. A below-normal-priority I/O thread consumes a bounded queue of owned frames and telemetry. Triggers are high-confidence bright transient candidates rejected by temporal confirmation, and actual HSV expired-gallery recoveries; they are not adjudicated false positives. Cases contain before/current/after frames where available; missing boundary frames are explicit. Real-time admission can drop at capacity; shutdown waits for space and drains accepted and pending jobs. Successful atomic directory publication increments `hard_cases_mined`; write failures and dropped jobs are separate. `data/hard_cases/` is ignored by Git.

`RtTelemetryP7` is 648 bytes, with its tail at offset 616; previous telemetry layouts remain 216/264/512/536/560/616 bytes. Its dedicated Poll shares the BGR cursor with older Polls; RTFR has an independent cursor. `phi_masked_regions` counts this frame (0–4); mining counts are cumulative per start and may lag while I/O completes. Query mining stats after stop for drained totals. The 94 existing DOM IDs remain. Browser download is local TID 1500-inspired semantic research JSON, **not a conformant DICOM dataset or binary SR**. It includes device, withdrawal QC, four image-motion coverage quadrants, calibrated estimates, privacy counts and paired lesion contours. Unknown measurements remain null; video names, paths and free-text events are excluded. Neither structured export nor heuristic masking certifies clinical or privacy compliance.

### 11.2 Recorded chaos conditions and results

Source: [`p7_chaos_20261229T103303462835Z.jsonl`](p7_chaos_20261229T103303462835Z.jsonl), retained unchanged. Run `.venv/Scripts/python.exe experiments/benchmark_chaos.py`; the default creates a timestamped JSONL with exclusive creation, and `--output` also refuses an existing file. The archive contains metadata, 13 summaries with complete per-frame curves, and aggregate PHI timings. CSV adds 14 P7 rows (13 conditions plus PHI aggregate) and 8 qualitative architecture rows to the previous 128 records, for 150 records. Blank values mean unknown/not applicable, not zero. The architecture rows are not benchmark observations.

Each condition replays all 242 frames of `102.mp4`, 560 × 480 at 25 source FPS, Static QDQ INT8, four detector threads, CPU:AVX2, auto masking, mining enabled and governor target 60 ms. Step execution is unpaced; these core processing times exclude JPEG/RTFR and browser receipt and are not Web E2E latency. No warm-up frames are removed from the archived frame series or PHI aggregate. Blur uses horizontal kernels 9/23/51 pixels; glare uses radii 22/58/105 pixels for two of every five frames; CPU contention uses 2/4/7 worker processes. Those windows are [44,108). Water replaces every source pixel for 16/48/64 frames beginning at frame 44, ending at 60/92/108; it does not inherit positive source labels.

| Condition | Strength | Bad/window | Matched/labeled positives | Filtered candidates | Core P50 / P95 (ms) | Observed recovery (frames) | Cases saved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control | 0 | 0/64 | 6/8 | 0 | 592.484 / 1378.262 | 29 | 0 |
| blur | 9 | 15/64 | 0/8 | 0 | 185.018 / 312.095 | 14 | 0 |
| blur | 23 | 41/64 | 2/8 | 0 | 232.663 / 355.570 | 29 | 0 |
| blur | 51 | 54/64 | 1/8 | 1 | 513.930 / 983.624 | 29 | 0 |
| glare | 22 | 0/64 | 4/8 | 2 | 490.776 / 1041.477 | 14 | 0 |
| glare | 58 | 0/64 | 2/8 | 7 | 491.465 / 853.651 | 29 | 3 |
| glare | 105 | 0/64 | 1/8 | 5 | 282.198 / 599.681 | 14 | 0 |
| wash | 16 | 16/16 | N/A | 0 | 189.193 / 399.913 | 20 | 0 |
| wash | 48 | 48/48 | N/A | 0 | 626.524 / 1171.084 | 11 | 0 |
| wash | 64 | 64/64 | N/A | 0 | 232.168 / 490.188 | 29 | 0 |
| cpu | 2 | 0/64 | 6/8 | 0 | 281.696 / 389.831 | 29 | 0 |
| cpu | 4 | 0/64 | 6/8 | 0 | 179.152 / 529.232 | 29 | 0 |
| cpu | 7 | 0/64 | 6/8 | 0 | 404.322 / 799.184 | 29 | 0 |

Observed recovery is the zero-based delay after injection ends to the first of three consecutive frames containing observed tracks. It does not require the original ID or a labeled lesion match. Quality recovered immediately (delay 0) after all windows. Only blur 9 and glare 22 had a sustained original-ID return (14 frames); this was not an HSV event. All conditions had **0 HSV and 0 expired-gallery recoveries**, including the three long water occlusions. The benchmark therefore does not demonstrate HSV long-occlusion recovery, although deterministic trigger and writer tests pass.

Each condition has only 0.08 s of explicitly labeled real negatives, with zero false events; its extrapolated 0 FPM cannot establish a long-term false-alarm rate. The other non-water injection windows contain no explicitly labeled negatives: window FPM is N/A, not zero. Synthetic water windows have 0 events over 0.64/1.92/2.56 s (0 synthetic FPM); these are not pooled with real negatives. Filtered candidates are not ground-truth false alarms. Medium glare saved 3 cases; all other conditions saved 0, with 0 drops and 0 write errors. Case metadata counts matched the published directories before temporary case files were cleaned up.

The host was already approximately 100% CPU-loaded in the control. Every condition had governor pre/peak/final **2/2/2**, with no sustained return to FULL. The non-monotonic timings do not isolate the effect of added CPU workers, and do not demonstrate governor recovery. Do not compare this saturated run to earlier P0-P6 timings as a controlled cumulative performance regression or improvement.

### 11.3 PHI timing and acceptance limits

| Frame calls | P50 (ms) | P95 (ms) | P99 (ms) | Maximum (ms) | At least 0.15 ms |
|---:|---:|---:|---:|---:|---:|
| 3146 | 0.139150 | 0.562500 | 4.115180 | 219.298600 | 1358 (43.17%) |

These are wall-clock timings across 13 passes over the same source, not independent patient observations. P50 is at the requested 0.15 ms scale; P95 and the per-frame budget fail that threshold. Scheduling contention is included, and its share is not isolated. **No hard real-time guarantee is established.** Implementation acceptance passed 45 C++ and 106 Python tests (151 total, no skips), including old ABI canaries and the 94 legacy DOM IDs. Actual browser playback, privacy counters, report download, reset and 1920/1536/1280/390-width layouts were checked. Temporary mining directories, load workers and UI service were cleaned up.

## 12. P0-P8 architecture evolution

These stages describe capability evolution. Metrics were collected in separate experiments with different frame mixes, host load and timing boundaries; they are not a single additive speedup curve.

| Phase | Architecture / capability | Recorded evidence | Boundary |
| --- | --- | --- | --- |
| P0 | Bounded freshness pipeline and Static QDQ INT8 | Historical four-video QDQ ring: 60.963 ms mean inference; 15.572 effective FPS; 36.319% stale drop | CPU-only; changed frame mix; 0.019638 absolute validation mAP50 loss |
| P1 | 4-DoF optical flow, temporal gate and HSV appearance Re-ID | Historical P1: 0 primary switches; 43/68 matched positives; 1 coasting recovery; 0 expired-gallery recoveries | Sparse labels and four short clips; no long-occlusion recovery proof |
| P2 | Low-priority asynchronous ROI refinement and load governor | No-drop dispatch mean/P95 0.012860/0.051515 ms; separate 240 ms control recovered on 101.mp4 | Dispatch excludes worker CPU; recovery not universal |
| P3 | Native JPEG plus borrowed RTFR packet bridge | Paired loopback bytes reduced 23.31%; mean native packing increased 61.25% | WIC JPEG slower on host; not end-to-end acceleration |
| P4 | Native WebSocket service, flight recorder and motion radar | 242 recorded frames CRC-checked; two replay speeds byte-identical; native residual lower by 8.005 ms | Native mean E2E higher by 5.298 ms; radar is image-motion evidence |
| P5 | Local ONNX segmentation and forceps-referenced size estimate | Weak-reference ONNX Dice 0.31838; calibration-only scale MAPE 1.0584% | No manual pixel truth; full-open same-plane assumption; scale error is not size error |
| P6 | Execution-provider probing and depth-aware image-speed QC | Only CPU:AVX2 available; final binding 68.8513 ms mean inference; synthetic far RAPID 76/96 | No GPU benchmark; depth fits synthetic illumination, not physical distance |
| P7 | Corner PHI masking, asynchronous hard-case mining, research SR JSON and chaos replay | 151/151 implementation tests; 13 conditions / 3146 frames; 3 mined candidates; 94 legacy DOM IDs retained | PHI P95 0.5625 ms; HSV recovery 0; governor 2/2/2; semantic JSON not conformant DICOM SR |
| P8 / AV-1 | Native FFmpeg, bounded H.264 fMP4 recording, local ECharts and interactive offline reports | 242 decoder/recording frames; actual QSV encoder; offline wheel zoom and missing-vendor fallback passed | CPU decoding on this host; truncated fragments are not power-loss safety; chart throttling is not zero overhead |

## 13. AV-1 / P8 native media and offline cockpit

Source: [`av1_20261229T120809702631Z.json`](av1_20261229T120809702631Z.json). Run `.venv/Scripts/python.exe experiments/benchmark_av1.py` after the Release build. The archive retains every frame's PTS, actual decoder label and stage timings, the recording pass, and real headless Chromium observations. This adds five AV-1 observations and one qualitative P8 architecture row; all prior 150 CSV records retain their original field values (156 records total). The P7 JSONL and its limits remain unchanged. Full, tracking-only and P2-only ablation refreshes retain AV-1 records and this report section.

### 13.1 Decoder comparison

All passes decode the complete `102.mp4`: 242 frames, 560 × 480, 25 source FPS, auto corner masking, no inference and no playback pacing. Recording is a separate fourth pass, not included in the decoder comparison. Open-through-EOF wall time includes input opening, PHI, queue consumption and metadata work; native stage times execute in the asynchronous worker and overlap the consumer. OpenCV exposes only combined read/decode/conversion time, so its demux and swscale cells are unavailable, not measured zeros. These are single, sequential workstation passes, not repeated controlled trials or an inference E2E speedup measurement.

| Requested decoder | Actual decoder | Frames | Hardware frames | Open → EOF (ms) | Mean demux (ms) | Mean decode (ms) | Mean swscale/download (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| OpenCV | OpenCV | 242 | 0 | 1650.5937 | unavailable | 6.425450 combined | unavailable |
| FFmpeg CPU | FFmpeg-CPU | 242 | 0 | 768.3305 | 0.409468 | 1.017475 | 1.513945 |
| FFmpeg prefer D3D11VA | FFmpeg-CPU | 242 | 0 | 802.5705 | 0.285209 | 0.934288 | 1.781473 |

Every archived sequence has strictly increasing microsecond PTS. This host did **not** produce D3D11VA frames; the UI and telemetry correctly showed `FFmpeg:CPU`. No hardware-decoding throughput claim is established. Deterministic FFV1 fixtures also exercise the unsupported-hardware CPU fallback and frame-count agreement with OpenCV. Missing or repeated source timestamps are repaired monotonically; reported PTS are media time, not wall-clock capture time. Hardware runtime recovery reopens stable file input and skips already published display-order frames; it is not a live-camera reconnect guarantee.

### 13.2 H.264 fragmented MP4 and truncation

The encoder was actually opened and used as **h264_qsv** after the earlier probe candidate failed. This is independent of CPU decoding. The benchmark's finite 512-slot recording queue accommodates the complete 242-frame pass without drops; production defaults to eight pending frames and can drop recording work rather than wait for queue space. Both RTRC and MP4 receive default-PHI-processed BGR frames. RTRC remains raw BGR with timestamps and CRC, while H.264 is lossy and does not replace RTRC's byte-exact replay contract.

| Measurement | Result |
|---|---:|
| Accepted / encoded / dropped MP4 frames | 242 / 242 / 0 |
| Raw P4 RTRC bytes | 195152712 |
| H.264 fMP4 bytes | 5004608 |
| RTRC / fMP4 size ratio | 38.994605 × |
| Mean encoder send/receive wall time | 13.157596 ms/frame |
| Mean RTRC append wall time | 13.500984 ms/frame |
| Mean MP4 admission/copy wall time | 0.738274 ms/frame |
| Standard OpenCV decode of complete MP4 | 242 frames |
| Cut file size | 4826459 bytes |
| Complete fragments preceding cut fragment | 9 |
| Standard decoder returned after cut | 233 frames |

Encoder timing covers `avcodec_send_frame` / `avcodec_receive_packet` only: it excludes BGR conversion, queue delay, muxing and disk writes. RTRC append includes copying and may wait for its bounded writer; these costs are **not like-for-like encode benchmarks**. Whole recording-pass wall time was 10599.8474 ms, including encoder startup/probing, both recorders and drain. MP4 admission cost is separately recorded. No isolated disk-throughput or per-frame total compression-latency claim is made.

The simulation cuts **inside the final mdat**, after nine complete prior fragments, with `+frag_keyframe+empty_moov+default_base_moof`. The standard decoder returned 233 frames including any readable part of the incomplete tail; those 233 must not all be described as complete-fragment frames. Partial-file / invalid-final-NAL diagnostics are expected for this deliberately damaged tail. Earlier complete fragments remained parseable. This does not prove recovery from arbitrary truncation, lost filesystem metadata, storage-controller caches or power loss; userspace flush is not fsync or hardware durability.

### 13.3 Real offline ECharts browser observations

ECharts 6.1.0 is vendored from its official npm distribution, with Apache license and NOTICE. Both local HTTP servers serve it. The real headless Chromium run starts the native QDQ CPU right stream, waits for at least eight unique received frames, then differences read-only counters over **4.2204 seconds**. Animation is disabled and telemetry chart updates are capped at 200 ms intervals. Counts represent different boundaries; they are not interchangeable FPS measurements.

| Browser boundary | Count | Observed rate |
|---|---:|---:|
| Main-thread requestAnimationFrame callbacks | 195 | 46.204151 callbacks/s |
| Different right-side video frames received | 16 | 3.791110 frames/s |
| Telemetry chart refresh batches | 14 | 3.317221 Hz |
| Console errors / external page requests | 0 / 0 | not applicable |

The chart rate stayed below the **5 Hz ceiling**, but did not sustain 5 Hz. rAF was below 60 Hz on this host, and video receipt remained inference-bound. There is no matched Canvas-only control, so these measurements do not prove zero ECharts overhead or an improved main-video frame rate. rAF callbacks are not compositor presentation, display refresh or a hard real-time guarantee.

Actual browser assertions passed for ECharts scene rendering and wheel zoom on the live linked trends; real HTML download; `file://` embedded charts with all HTTP/HTTPS/WebSocket requests blocked; wheel zoom of the offline report; zero offline script errors and network requests; and blocking the vendor resource followed by a fresh page load with working Canvas fallback and successful video drawing. Actual screenshots also showed the offline dual-axis trends, alert shading and quadrant radar. No source path, patient identifier or free-text event is added to the report data. Missing physical calibration remains null rather than invented mm values. Temporary recordings, browser profiles and child processes are owned and cleaned by the experiment.

### 13.4 Final implementation acceptance

After the final source/layout changes: MSVC Release targets built successfully; `node --check web/app.js` and Python `py_compile` passed; `test_cpp_core.exe` passed **45/45**; Python unittest discovery passed **115/115**, with no skips (**160/160 total**). The full run includes actual native/Python gateway media paths, old ABI canaries, all 94 legacy DOM IDs, archive-preservation entry points and the real browser/offline/fallback acceptance. Actual responsive checks at 1365, 1280 and 390 CSS pixels found no trend-selector/Samples overlap or page horizontal overflow. FFmpeg/ORT header warnings and existing alignment padding warnings are not runtime failures; deliberately truncated media emits expected decoder diagnostics.

## 14. AV-2 / P9 in-band annotations and H.264 streaming

Source: [`av2_20261229T133102620374Z.json`](av2_20261229T133102620374Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av2.py` after the Release build. The probe runs the real Static QDQ INT8 detector, CPU with two ORT threads, sequentially through all 242 frames of `102.mp4` (560 × 480, 25 source FPS). Both encoders receive the exact same PHI-processed native BGR frame. No warmup frames are removed. These are one paired workstation pass, not controlled repeated trials.

### 14.1 Paired transport and encoding

| Path | Actual encoder | Message B/frame | WebSocket B/frame | Equivalent kbps at 25 FPS | Encode + pack ms/frame |
|---|---|---:|---:|---:|---:|
| RTFR MJPEG | WIC JPEG, quality 75 | 33914.1281 | 33918.1281 | 6783.6256 | 7.005931 |
| RTAV H.264 + SEI | h264_qsv | 29151.1860 | 29155.1860 | 5831.0372 | 28.512824 |

The measured WebSocket-byte reduction is **14.042468%**, not an assumed H.264 compression ratio. Headers contain the full tracking snapshot; RTAV additionally embeds that snapshot in SEI. Equivalent bitrate uses the source FPS and unmasked WebSocket framing; it is not actual inference-limited network throughput. Bytes exclude handshake, control, TCP/IP and retransmissions. These are the exact generated message sizes with WebSocket header accounting, not a second network capture.

Encode/pack timings include BGR conversion, H.264/JPEG encoding, SEI insertion where applicable and binary envelope creation; they exclude inference, network waiting and browser rendering. The first H.264 frame includes initialization. H.264 encoding/packing is **slower** on this host in this pass; lower bandwidth is not proof of lower E2E latency or a sustained 25 FPS encode rate. Stream QSV uses zero B frames, async depth 1 and IDR parameter sets; recorder QSV is a separate encoder. No comparison to historical AV-1 timings establishes an additive speedup.

### 14.2 Annotation persistence and RFC 6184

The annotated fMP4 contains **242/242** demuxed H.264 packets with one matching project UUID SEI each. Every JSON snapshot matches the admitted stream annotation, frame index and original microsecond PTS; demuxed MP4 PTS matches source PTS minus recording origin. The standard decoder also returns 242 frames. There are 230 frames with tracks; empty detections are preserved rather than fabricated. Boxes, flow vectors, contour provenance, QC and physical-size/null values are retained; this verifies association and serialization, not detector or metric-size accuracy.

| Check | Observed result |
|---|---:|
| SEI / PTS / frame identity matches | 242/242 (100%) |
| Recorded fMP4 bytes; actual encoder | 5887744; h264_qsv |
| Stream IDR frames | 10 |
| RFC6184 round-trip access units | 242/242 |
| RTP packets packetized; full-packet MTU | 5734; 1200 B |
| Annex-B bytes → RTP bytes | 5884626 → 5959518 |
| Packetization overhead relative to Annex-B | 1.272672% |
| RTP packets sent on network | 0 |

RTP is a validating packetizer/reassembler loopback in this experiment. Live media is **RTAV over WebSocket**, not RTP/WebRTC. RTP bytes replace Annex-B start codes with RTP/FU-A framing; the overhead percentage is not simply 12 bytes per NAL. Optional libdatachannel development files were absent in the project/local configured SDK locations. `/api/webrtc/offer` reports HTTP 501; no WebRTC media connection is claimed. No new TLS/WebRTC dependencies were installed.

SEI is inserted before VCL with UUID `ENSC-RT-AV2-SEI0`, payloadType 5, extended lengths, strict EPB and RBSP trailing bits. The recorder matches pending metadata by encoder PTS through drain, not by assuming synchronous output. Production queues remain bounded and can reject recording work; this complete benchmark is not a no-drop guarantee. A transcoder can strip unknown SEI, so persistence through arbitrary re-encoding is not guaranteed.

### 14.3 Real browser and compatibility acceptance

Local Chromium actually decoded SPS-derived `avc1.64001e`: first five observed decoded VideoFrames matched five SEI timestamps, with **0 SEI errors, 0 decoder errors, 0 recoveries and 0 drops** at that observation boundary. This is a short browser acceptance window, not a 242-frame browser playback or compositor measurement. The native probe independently verifies all 242 persisted frames. `prefer-hardware` is a browser preference; the experiment does not prove the decoder used a GPU hardware engine.

A second real browser session removed `VideoDecoder` before page scripts ran. The page sent the fallback control, received RTFR from the native service and rendered JPEG pixels; fallback count was one and H.264 decoded/SEI counts remained zero. Both sessions had zero page console errors and external requests, rendered actual canvas pixels, and downloaded an HTML summary containing bitrate/protocol/SEI observations. All JS, charts and report assets remain local. Browser shutdown and temporary recordings/profiles are owned and cleaned by the harness.

Actual playback exposed QSV PPS-only repetition on P frames. Parameter sets are now compared independently by NAL type; omission of SPS does not trigger a false configuration change. A deterministic regression test covers this behavior. Native publish-latest skips and explicit decoder recovery request real IDRs; RTFR stays available for unsupported contexts.

### 14.4 Verification

MSVC Release built successfully. Final regression after the PPS-continuity and stream-badge changes: **49/49 C++ and 128/128 Python, 177/177 total with no skips**. `node --check web/app.js` passed. The complete 242-frame AV-2 experiment and both real browser sessions passed; the Python suite also includes actual browser/offline acceptance. The three archive-preservation tests cover full, tracking-only and P2-only rewrites, including AV-2 precision and unknown values. All prior 156 CSV records retain their original field values; four AV-2 measurement rows and one P9 architecture row bring the total to 161 records.

## 15. AV-3 / P10 audio, sample-clock synchronization and dual-track recording

Source: [`av3_20261230T024230853510Z.json`](av3_20261230T024230853510Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av3.py` after the Release build. Both recording passes use the same 242 decoded frames from `102.mp4`, 560 × 480 at 25 source FPS, and byte-identical deterministic diagnostic frame IDs, PTS and boxes in UUID SEI. The probe exercises the production `AudioEngine` synthetic source and `AvSyncController`; it does not run the detector or claim those boxes are lesion output. It does not repeat AV-2's PHI/inference/full-tracking workload, and cannot establish a speedup over that experiment.

### 15.1 Paired video-only versus dual-track fMP4

Actual video backend: **h264_qsv** in both passes. Actual requested/active audio source: **synthetic**; encoder: native FFmpeg **aac**, 48 kHz mono FLTP. Sequential whole-recorder wall time covers open/probing, admission, conversion, encoding, muxing, flush and close; source decode and cue synthesis occur before the timed passes. Codec send/receive wall times are separately cumulative and do not add up to the entire recorder boundary. One workstation pair is not a repeated controlled performance trial.

| Measurement | H.264 + SEI video-only | H.264 + SEI + AAC |
|---|---:|---:|
| File bytes | 4753359 | 4831735 |
| Open through recorder drain/close, ms | 3784.9992 | 4094.0327 |
| H.264 codec cumulative ms | 1603.2573 | 1508.6799 |
| AAC codec cumulative ms | 0 | 569.2519 |
| Decoded video frames | 242 | 242 |
| Exact diagnostic SEI / original video PTS matches | 242 | 242 |
| AAC packets | 0 | 455 |
| Admitted media-time PCM samples | not applicable | 464640 |
| Decoded AAC samples including tail padding | not applicable | 464896 |
| Explicit partial-tail padding samples | not applicable | 256 |

The added track costs **78376 B (1.648855%)** and **309.0335 ms (8.164691%)** whole-recorder wall time in this pair. The apparent reduction in the video codec component is not attributed to AAC; scheduler/probing variation is not isolated. Full effective audio coverage is exactly **464640 samples / 9.68 s**, equal to 242 frames at 25 FPS. PCM gaps and overlap trimming are both zero in the uninterrupted benchmark; separate short regressions exercise leading audio delay, a source timestamp gap, repeated capture timestamps, compatibility silence, and one-frame AAC drain.

Both streams have strictly increasing PTS/DTS within each stream. Interleaving uses each stream's rational time base; equal cross-stream presentation times are valid, not a strict global-order violation. AAC encoder priming is represented with edit lists; `delay_moov` is added while retaining `+frag_keyframe+empty_moov+default_base_moof`. Initialization can therefore be delayed until initial packet timing is known. Neither userspace flush nor a delayed initialization segment proves power-loss durability. PCM and video are admitted as one bounded queue item; production defaults still allow recording drops.

The corruption check removed **580 bytes** from the complete file through the final media payload and trailing index, leaving **242 decodable video frames and 463872 decoded audio samples**. The final audio tail was damaged; no claim of complete audio recovery is made. This validates only the retained prefix for this cut. A very short recording without an earlier complete fragment has no guaranteed recoverable audio/video prefix.

### 15.2 Sample-clock offset and acoustic cues

Across all **242** uninterrupted synthetic replay observations, video-minus-audio offset mean, P95 absolute offset and maximum absolute offset were **0 / 0 / 0 ms**, all within ±20 ms. This is an exact rational sample-clock/source-PTS replay result, not an independent hardware-clock drift measurement. Timestamp monotonic repairs are counted separately from drift; no resampling-based long-term device drift correction is established.

The production synthesizer played **20** scheduled confirmed-lock diagnostic cues, with generated onset mean/P95/max **0.021 / 0.021 / 0.021 ms** after event PTS. A muted twin cancels the deterministic microphone signal when detecting cue onset. The decoded AAC threshold onset mean/P95/max was **1.2916667 ms**; codec smoothing/pre-echo and the chosen amplitude threshold affect this observation. Neither value measures event-to-DAC, speaker-to-ear latency or remote browser playback. Five deterministic microphone energy rises generated five VAD markers; this is energy gating, not speech recognition or clinical language understanding. Physical microphone feedback rejection is not validated.

**Actual WASAPI boundary:** a separate real Chromium smoke run requested `auto`, activated **wasapi**, and reported **-460.766 ms / AUDIO_LEAD** between source-file video PTS and native capture on the inspection steady epoch. That hardware/file-replay observation fails the ±20 ms window; it was not retimed to fabricate `IN_SYNC`. Hardware device capture, file replay, inference-limited presentation, and physical speaker latency remain distinct timing domains. Synthetic replay acceptance must not be advertised as real-hardware synchronization or long-examination drift acceptance. Live microphone PCM was not archived in this experiment.

### 15.3 ABI, cockpit and verification

P10 is a separate **936-byte** structure following the unchanged **832-byte P9** prefix. Earlier caller-owned buffers and shared BGR/independent packet cursors remain compatible. The gateway and native server accept boolean `audio_mute` controls before start and while active; status/ack and telemetry preserve that preference. Mute suppresses cues, not capture, RMS or voice markers. Native endpoint initialization errors fall back only in `auto`; explicit `wasapi` reports them. Runtime device failure disables the backend rather than keeping an active hardware label.

Real Chromium received H.264/SEI video and native audio telemetry, toggled mute before start and during playback, paused, downloaded both actual HTML and research DICOM-SR JSON reports, and opened the downloaded HTML offline without script errors. The JSON retained the actual `wasapi`, `AUDIO_LEAD`, offset and mute state. At **1440, 1280 and 390 CSS px** there was no document horizontal overflow. There were **zero external page requests and zero page script errors**. Existing DOM IDs remain. RTAV/RTFR still carry video plus telemetry, **not browser audio media**; cues play on the native host and AAC is present in recordings only. Research SR JSON is not a conformant DICOM dataset.

Final verification: VS Release build successful; `node --check web/app.js` and Python compilation passed; **51/51 C++ and 145/145 Python tests, 196/196 total, no skips**, in the final default-thread-environment discovery run. The existing asynchronous P2 ROI test remains scheduler-sensitive: one alternate thread-cap run missed its contour window, while isolated and final default-environment runs passed without changing production ROI code or weakening its assertions. Expected FFmpeg diagnostics from deliberately cut final packets are not full-recording failures. All **161** historical CSV records retain their previous field values; two AV-3 measurement rows and one P10 architecture row produce **164 records**. Full, tracking-only and P2-only refresh tests preserve AV-3 precision and unknowns.

## 16. AV-4 / P11 dual clocks, cue streaming, native OSD and Secondary Capture

Source: [`av4_20261230T033358828781Z.json`](av4_20261230T033358828781Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av4.py`. The paired production-DLL passes run the actual Static QDQ detector on the same 242 frames of `102.mp4`, 560 × 480 at 25 source FPS, CPU with two inference threads. Single-step polling retains every observation; the governor latency target is relaxed to fix the upstream flow budget. This is not sustained real-time throughput or a comparison with AV-3's diagnostic-only probe.

| Measurement | Native OSD off | Native OSD on |
|---|---:|---:|
| FILE_PTS offset mean / absolute P95 / absolute max, ms | 0 / 0 / 0 | 0 / 0 / 0 |
| OSD clone-and-rasterization mean, ms/frame | 0 | 7.364917769 |
| OSD clone-and-rasterization P95, ms/frame | 0 | 10.227380 |
| PCM16 cue payload bytes, 242 frames | 929280 | 929280 |
| PCM bytes / RTAV bytes excluding PCM | 11.319441941% | 11.361599583% |
| Recorded fragmented MP4 bytes | 6526222 | 6495365 |
| Keyframe SC bytes / RGB pixel bytes | 808030 / 806400 | 808030 / 806400 |
| Stepped processing through recorder drain, ms | 26715.026400 | 25021.141700 |

All 242 original BGR SHA-256 values and same-frame track IDs, states, boxes and confidences match across OSD off/on. Asynchronous ROI contours and timing fields are deliberately excluded from deterministic equality. The standard OpenCV/FFmpeg decoder reads both fMP4 files and observes different first-frame pixels, independently of the browser canvas. OSD timing includes its cloned output and rasterization, excludes encoding and export-cache preparation. These are single sequential passes: the lower total wall time with OSD enabled is uncontrolled scheduling/codec variation, not an OSD speedup. Recording queues remain bounded and may drop at other loads.

FILE_PTS auto selection uses source-PTS-driven synthetic audio instead of comparing finite-file progress with a live microphone epoch. Absolute sample-boundary rounding also has a 242-frame fractional-FPS regression. The zero offset is a source/sample timeline invariant, not long-term device-drift correction. LIVE_MASTER uses capture/monotonic time, pacing and late-video drops. Live-loop reopen, pause/step/stop, silent loopback UDP opening and established-stream timeouts, cancellation during open/read/backpressure, and bounded unreachable RTSP failure are exercised locally. No hospital network or prolonged live-device trial is claimed.

RTAV preserves magic and JSON framing; `payload_bytes` counts video plus PCM, while `video_bytes` and `audio_bytes` delimit the two payloads. Old header readers remain compatible; old H.264 consumers must use the video boundary rather than treating PCM as NAL bytes. RTFR remains JPEG-only. Each full 25 FPS window carries 1920 samples / 3840 B of 48 kHz PCM16LE mono. The percentages above count PCM alone relative to the rest of the completed envelope; additional JSON-field bytes, TCP overhead and retransmissions are not part of the numerator. Only synthesized cues leave the native process via RTAV, not microphone PCM.

Real local Chromium ran with its normal GPU capability retained, activated AudioContext through actual mouse input, scheduled **1920 nonzero cue samples**, stopped all queued sources on mute, and downloaded `endoscope_keyframe_sc.dcm` through the real `Export .DCM` button. The downloaded 808030-byte dataset has a 560 × 480 interleaved RGB image, 806400 pixel bytes. There were **zero external page requests and zero console errors**. The cockpit screenshot was inspected, then temporary screenshots, browser profiles, downloads, diagnostic scripts and recordings were removed. This is browser scheduling/visual evidence, not a physical speaker-latency or acoustic validation.

Built-in binary parsing verifies the Part 10 preamble, Explicit VR Little Endian lengths, File Meta Information group length, SC SOP class, matching instance UIDs, RGB attributes and complete pixel data. pydicom is not installed, so no pydicom acceptance is claimed. SC exports always composite a masked, anonymous snapshot even with recording OSD disabled; a missing frame gives HTTP 409 on both native and FastAPI services. Research Secondary Capture is not a binary SR, PACS conformance certification, or medical-device approval; corner masking does not guarantee de-identification.

Release compilation succeeded. Sequential regression: **54/54 C++ and 157/157 Python, 211/211 total, no skips**. The final read-only browser-initialization observable adjustment was additionally checked with **11/11 AV-3/AV-4 Web tests**, `node --check`, and the successful real-browser benchmark. Expected codec fallback and deliberately damaged-fragment diagnostics are not failed assertions. Historical CSV values remain preserved; the archive-refresh tests include AV-4 precision, unknown values and all three rewrite entry points.

## 17. AV-5 / P12 cached OSD, stabilized PiP, UDP/RTP and runtime health

Source: [`av5_20261230T040909514290Z.json`](av5_20261230T040909514290Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av5.py`. The production DLL processes all 242 frames of `102.mp4`, 560 × 480, CPU with two inference threads, single-step polling, HUD enabled and PiP following HUD. OSD timing includes owned-output cloning, first-use layout construction and eligible PiP rendering, excludes H264 encoding. No historical slow pass was rerun.

| Measurement | AV-4 historical | AV-5 measured |
|---|---:|---:|
| OSD mean / P95, ms/frame | 7.364917769 / 10.227380 | 1.637455372 / 3.851540 |
| Historical/current time ratio, mean / P95 | — | 4.497782288 / 2.655400178 |
| Actual UDP packets sent / received | 0 / not measured | 6243 / 6243 |
| Actual UDP bytes sent / received | not measured | 6591224 / 6591224 |
| Sender drops / errors / receiver missing packets | not measured | 0 / 0 / 0 |
| Sequence gaps / duplicates / reordered packets | not measured | 0 / 0 / 0 |
| Completed RFC6184 AUs / exact same-PTS NAL matches / aligned project SEI | memory loopback only | 242 / 242 / 242 |
| Receive completion rate, FPS | not measured | 8.409556278 |
| Original-SDP FFmpeg smoke output | not measured | 8 RGB24 frames, 6451200 B |
| 60 Hz phase-0 false markers, old / joint VAD | not measured | 5 / 0 |
| 60 Hz phase-90 false markers, old / joint VAD | not measured | 5 / 0 |
| AM 1 kHz speech-band markers, old / joint VAD | not measured | 5 / 5 |

The **under-1-ms OSD mean target was not met**. Ratios compare separate historical runs, not a controlled paired speedup; host scheduling and PiP workload differ. Confirmed tracks are observed on 230/242 frames. Renderer eligibility predicts 174/242 PiP frames (71.900826%); this is explicitly an inference, not compositor-visible telemetry. Native pixel tests separately verify bilinear crops, 0.25-gain center smoothing, identity/resolution/loss resets, integer alpha and upstream frame isolation.

The receive rate is 241 intervals divided by 28.6578735 seconds between first/last complete arrivals, bounded by stepped inference rather than network capacity. The separate FFmpeg smoke consumes the original native SDP without editing it, sends at most 16 source frames including parameter-set priming and requires eight complete nonzero RGB images. No remote-network, RTCP, congestion-control, sustained line-rate or jitter-resilience claim is made. Nonblocking send failures count as drops; successful sends alone do not establish remote delivery.

Both VAD algorithms consume identical 48 kHz PCM with the same 3.6-second burst/silence schedule (four complete bursts and a final partial burst). The old control reproduces AV-4's adaptive raw-energy floor and 20/100 ms debounce. Strong 60 Hz input has approximately -3.52 dBFS raw energy, -31.45/-30.99 dBFS filtered energy and 0.00252/0.00260 ZCR; both phases fall from five false marker events to zero. The modulated 1 kHz control retains five markers, approximately -19.71 dBFS filtered energy and 0.04161 ZCR. Rejected raw-energy-positive windows are a separate counter: 106 per noise case, not 106 rejected marker events. Synthetic tones do not establish speech sensitivity or real operating-room noise performance.

P12 is a separate 1080-byte C ABI extension; P9/P10/P11 remain 832/936/952 bytes. Both HTTP services expose `/api/health`, with real working set, worker/audio queue occupancy and high-water marks, existing analysis-stage timings, OSD/stream-encode timings, RTP and VAD counters. `stages_ms.total` retains the existing pre-output analysis boundary and is not the sum including encoding. The production-DLL snapshot's process working set is 231.804688 MiB and worker queue peak is one; the hosting Python process includes Python and native-library memory. Native fatal-fault boundaries terminate on structured faults rather than resuming corrupted state; ordinary C++ exceptions retain normal unwinding.

Real Chromium acceptance verifies P12 inspector values, live health JSON, actual decoded canvas pixels, downloaded offline HTML with numeric memory and interactive embedded charts. Live and offline network violations and console/script errors are all zero. All legacy DOM IDs and local-only assets are retained. Release compilation and **58/58 C++ plus 176/176 Python tests passed, 234/234 total without skips**. Old ABI canaries, native and Python health lifecycles, independent JPEG-WebSocket/H264-RTP selection, automatic SDP, socket delivery and fatal-fault child termination are covered. The original 167 CSV rows retain every original field value; six new AV-5 rows bring the archive to 173. Temporary SDP/media, browser profiles, downloads and child processes are cleaned up.

## 18. AV-6 / P13 paired SIMD OSD, asynchronous media and RTCP ABR

Source: [`av6_20261230T044856026648Z.json`](av6_20261230T044856026648Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av6.py`; use `--frames N` only for narrow checks. The formal pass uses all 242 frames of `102.mp4` at 560 × 480. Both OSD paths receive identical real decoded BGR and deterministic diagnostic tracks/telemetry, with full HUD, contour, radar and PiP actually visible on 242 frames. These overlays are explicitly not detector predictions. Scalar/SIMD order alternates per frame; timing includes independent output cloning and first-use cache construction, excludes decode, comparison and encoding. No historical timing is treated as a paired baseline.

| Paired OSD measurement | Scalar | SIMD |
|---|---:|---:|
| Mean, ms/frame | 0.912717 | 0.755619 |
| P95, ms/frame | 1.294185 | 1.111200 |
| Scalar/SIMD time ratio, mean / P95 | — | 1.207906 / 1.164673 |

Different pixels / channels: **0 / 0** across 195148800 compared channels; maximum channel error **0**, mean absolute channel error **0.000000**. Actual SIMD dispatch: **True**. SIMD mean below 1 ms: **True**. This is a measured host result, not a worst-case deadline.

| Actual QDQ inference + H264, CPU two threads, HUD/PiP | Synchronous | Asynchronous |
|---|---:|---:|
| Frames inferred | 242 | 242 |
| Inference publication FPS | 17.310253 | 20.509999 |
| Input FPS including media drain | 17.301931 | 20.495598 |
| Publication wall / stop-drain wall, ms | 13980.153800 / 6.724300 | 11799.122700 / 8.291000 |
| Final pending queue / overwritten media frames | 0 / 0 | 0 / 16 |
| Actual encoder | h264_qsv | h264_qsv |

Async/sync publication throughput ratio **1.184847**, drained input throughput ratio **1.184584**. Model construction/startup excluded. `step()` preserves output-drained legacy behavior; `step_async()` waits for inference publication only. Media jobs own cloned pixels and same-frame metadata; a fixed four-pending-job overwrite queue favors freshness and stop/EOF drains accepted work. Publication FPS is not delivered encode FPS; discarded media is not silently counted as output. One sync-then-async sequential pair cannot isolate host-load/order effects or prove a statistical speedup.

The separate network pass uses actual production H264 encoding and localhost UDP SR + SDES/CNAME / RR + SDES/CNAME. First eight AUs deliberately discard three of every twenty arriving RTP packets at the receiver; later AUs accept every datagram. RR loss and RFC3550 arrival jitter are computed from the actual receiver, not injected statistics. Measured impaired-phase application loss: **15.894040%**. Physical UDP missing packets: **0**; application-discarded packets: **24**. Sender reports received / receiver reports sent / consumed: **4 / 242 / 242**. Production target: **1200 → 450 → 1200 kbps**; full recovery: **True**. RR loss is quantized to 1/256. Every per-frame applied/target bitrate, report loss/jitter, SR NTP/RTP mapping and RR is archived.

Observed target-change timeline: f1@67.6ms: 1200→750; f3@710.2ms: 750→450; f14@1621.1ms: 450→500; f22@2582.3ms: 500→550; f30@3460.3ms: 550→600; f38@4338.6ms: 600→650; f46@5133.2ms: 650→700; f54@5898.3ms: 700→750; f62@6639.3ms: 750→800; f70@7380.4ms: 800→850; f78@8122.0ms: 850→900; f86@8878.9ms: 900→950; f94@9614.5ms: 950→1000; f102@10335.2ms: 1000→1050; f110@11062.4ms: 1050→1100; f118@11831.6ms: 1100→1150; f126@12599.2ms: 1150→1200.

The encoder applies each changed target to the next frame using a safe zero-delay reopen/IDR. This is local application-level controlled impairment, not WAN congestion-control validation or physical network-loss emulation. Objective acceptance flags are retained in JSON; no browser, medical-device, clinical, remote capacity or hard-real-time claim follows from these timings. All 173 pre-AV6 CSV rows remain unchanged; each new archive adds six independent AV6 rows and republishing the same archive is idempotent.

## 19. AV-7 / P14 embedded RTSP, reusable OSD, AVX2 color and auxiliary PiP

Source: [av7_20261230T071215263063Z.json](av7_20261230T071215263063Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av7.py --publish`; `--frames 4` is only a narrow check.

| Measurement | AV7 observed |
| --- | --- |
| Warmed HUD + lesion PiP mean / P95, ms | 0.427643 / 0.599245 |
| Warmed HUD + dual PiP mean / P95, ms | 0.557528 / 0.809080 |
| YUV420P scalar / swscale / AVX2 mean, ms | 1.848964 / 0.180386 / 0.319807 |
| Scalar / AVX2 and swscale / AVX2 time ratio | 5.781492 / 0.564044 |
| Scalar / AVX2 max channel error, LSB | 0 |
| RTSP client decoded H264 / UUID SEI frames | 239 / 239 |
| Async log records / dropped / high-water | 244 / 0 / 1 |

Real decoded 102.mp4 YUV420P planes; fixed-point BT601 limited-range scalar/AVX2 and swscale timed separately on same planes. OSD render_into uses reusable output after eight untimed warmups; full HUD/12-point contour/radar/lesion PiP, dual case also AUX FEED. Synthetic diagnostic overlays, not detector predictions. Decode, comparison, auxiliary scaling and encode outside single-OSD timing; dual timing includes cached auxiliary compositing.

Mean / P95 below 1 ms: **True / True**. P95 below historical AV6 1.111 ms: **True**. AV6 included independent output allocation and first-use cache construction; AV7 uses warmed `render_into`, so the historical difference is not a paired speedup or hard-real-time deadline. Native tests separately count warmed OpenCV allocations. All color timings are paired on actual decoded planes; swscale is an optimized reference, not assumed slower.

RTSP uses bounded nonblocking TCP control and client-specific RTP/RTCP UDP sockets. The independent local FFmpeg client negotiates OPTIONS/DESCRIBE/SETUP/PLAY and exits through TEARDOWN; ffprobe decodes the received H264 while UUID SEI frame order and P14 fields are checked. Initial SPS/PPS priming and client bootstrap are excluded from the requested 239 received frames. Auxiliary stream actually observed: **True**. Model/startup/initial SPS-PPS frame excluded; synchronous stepped source with auxiliary loop. Client exits after bounded frame count and TEARDOWN; temporary files removed.

`RtTelemetryP14` is 1176 bytes with the unchanged 1136-byte P13 prefix. Native/Python health and online/offline HTML/SR JSON expose RTSP, auxiliary, color dispatch and log counters. JSON SR remains research semantics, not a clinical DICOM-SR conformance claim. MiniDump tests write diagnostics on demand and check MDMP without crashing. Crash dumps may contain process memory: keep them local, access-controlled and out of version control. No WAN, clinical, crash recovery, zero-allocation encoder or full-pipeline allocation claim follows from this experiment. All 179 pre-AV7 CSV rows and original field precision are preserved; each unique formal archive adds six rows idempotently.

## 20. AV-8 / P15 interleaved dual-track RTSP, GOP DVR and live configuration

Source: [av8_20261230T083750872555Z.json](av8_20261230T083750872555Z.json). Reproduce with `.venv/Scripts/python.exe experiments/benchmark_av8.py --publish`.

| Measurement | TCP client | UDP client |
| --- | --- | --- |
| Decoded H264 / ordered UUID SEI frames | 239 / 239 | 239 / 239 |
| Decoded mono48k AAC samples | 459776 | 459776 |
| Receive FPS over common source-send window | 12.057107 | 12.057107 |
| Received container bytes | 3370835 | 3370835 |

Concurrent H264 and SEI equality: **True**; decoded audio payload equality: **True**. Saved clips **2**; manual clip decoded video / SEI **204 / 204**, AAC samples **390272**. Pre/post history **6.160 / 1.960 s**; trigger acceptance **0.012200 ms**. Full inference+media step mean / P95 / max **81.613473 / 98.125800 / 140.022700 ms**; media drops **0**. One CPU2 QDQ stepped localhost pass. Initial parameter-set frame and client negotiation excluded. Receive FPS uses shared source-send window, not link capacity. Trigger acceptance is timed separately from async mux/drain; no hard-real-time or statistically zero overhead claim. Temporary recordings and child processes cleaned.

`--rtsp-port` now accepts independent TCP interleaved or UDP transports per track and up to 16 clients. Audio-enabled sessions advertise H264/90000 and MPEG4-GENERIC/48000/1 AAC-hbr with the actual AudioSpecificConfig. `--rtsp-auth <user:pass>` optionally challenges DESCRIBE/SETUP/PLAY with Basic realm EndoscopeRTSP. Basic is reversible encoding, not encryption: use an isolated trusted network or an authenticated encrypted tunnel; TCP traverses single-port policies, not arbitrary NAT routing or hospital security controls.

`--clip-dir` enables compressed H264+SEI/AAC GOP retention, first-confirmation and manual event triggers, pre5s plus post2s asynchronous remux. A manual event overlapping an active clip extends its post-roll without allocating another job; repeated automatic triggers remain rejected while collecting. The first retained frame is an IDR; history can extend to the preceding GOP, and startup/EOF cannot invent missing history. Retention and pending output are bounded; a slow disk can reject work and errors remain observable. No raw BGR history or video re-encoding is used for clips. Accepted jobs drain on stop; this is not fsync, crash recovery, clinical validation or a hard-real-time guarantee.

P15 appends a new telemetry structure without resizing P14 or older layouts. Both HTTP servers expose POST `/api/config` for confidence, ABR min/max, burn OSD and PiP, and POST `/api/clip/trigger`. Runtime changes are validated as one update and apply at frame/media boundaries without replacing the model or restarting the engine. The local cockpit preserves old IDs, adds Save Event Clip, event count and confidence controls; health and offline reports expose TCP/UDP and DVR counters. No new CDN dependency is introduced.

All 185 pre-AV8 CSV rows and original field strings are preserved; each unique formal archive adds three rows idempotently.

## 21. AV-9 / P16 native WebCodecs, RTSP recovery and shared memory

Source: [av9_20261230T090328107069Z.json](av9_20261230T090328107069Z.json). One actual 242-frame source pass; separate short actual-UI acceptance.

| Measurement | AV-9 observed result |
| --- | --- |
| Chromium / codec | Chrome/159.0.8154.113 / avc1.42c01e |
| Native WebCodecs decoded / exact SEI frames | 242 / 242 |
| MJPEG fallback / decoder / console errors | 0 / 0 / 0 |
| Accept-to-output mean / P95, ms | 14.400413 / 3.000000 |
| Accept-to-output maximum including cold start, ms | 814.900000 |
| Discarded / byte-exact retransmitted UDP packets | 9 / 9 |
| NACK exact recovery rate | 100.00% |
| Timeout setting / observed idle reap, ms | 1000 / 1031.868 |
| SHM published / independent exact snapshots | 242 / 242 |
| SHM publish mean / P95, us | 87.054959 / 169.945000 |
| SHM timed publish payload, MiB/s | 8833.994 |
| SHM stable-read mean / P95, us | 143.591736 / 281.995000 |
| SHM timed independent-read payload, MiB/s | 5355.761 |

AV-8 browser acceptance used MJPEG fallback; its source already derived the codec from SPS, so a hardcoded codec was not the demonstrated root cause. AV-9 advertises the exact SPS-derived `avc_codec_string` and `is_keyframe`, ensures SPS/PPS before each IDR, uses `hardwareAcceleration: "no-preference"`, and submits the initial complete keyframe immediately. Only unavailable WebCodecs or repeated decoder exceptions switch to MJPEG. The active cockpit path follows actual decoded/rendered output. Native WebCodecs success does not prove GPU decoding.

`--rtsp-timeout-sec 15` applies to both UDP and interleaved TCP sessions. Complete RTSP commands and valid track-matching RTCP RR refresh the steady-clock watchdog; outgoing media and NACK-only packets do not keep zombies alive. Each client retains 128 original video RTP packets; validated RFC 4585 PT205/FMT1 feedback selects PID and BLP packets, preserving original bytes and sequence numbers. Feedback must match the negotiated peer and media SSRC. Cache eviction is a recovery limit, not an unbounded reliability promise.

`--shm-sink Local\EndoscopeVideo` enables the Windows-x64 BGR24 bus after OSD composition, published by the media worker. Its version-1 128-byte `ENSC_SHM` header and two 64-byte-aligned pixel slots are documented in `cpp_engine/include/shm_video_sink.hpp`. A reader must acquire-load latest and slot sequence, read/copy the selected slot, issue a full fence, and recheck the same even sequence. A borrowed pixel view is speculative and not indefinitely stable; retained snapshots require copy/retry. Publication copies pixels once into shared pages; this is not end-to-end zero-copy. Existing mappings reject a second publisher, and handles close on stop/destruction. This is an interprocess feed for a purpose-built consumer, not a registered DirectShow/OBS virtual-camera driver.

P16 appends 48 bytes to the unchanged 1720-byte P15 prefix (new size 1768). Older polling entry points retain their original write sizes. The Python bridge negotiates the newest available ABI and rejects explicit unsupported P16 configuration. Both health servers, cockpit telemetry and offline HTML / research DICOM-SR JSON expose codec, reclaimed sessions, NACKs, retransmissions and shared frames. No CDN is used; SR JSON remains research semantics, not a clinical DICOM-SR conformance claim.

One CPU2 QDQ production-DLL stepped pass over actual 102.mp4; model/startup excluded. Independent native publish probe decodes the same requested real source frames; extra actual-UI acceptance is a separate short source replay.

Every captured RTAV packet is fetched locally into the shipped Av2StreamDecoder. Per-frame performance.now starts immediately before accept (includes AU/SEI parsing/configure/decode and scheduling), ends at VideoFrame output before drawing; excludes HTTP fetch/envelope parsing, inference, compositor/display and physical latency. Bounded pending frames with one terminal WebCodecs flush include output scheduling and terminal flush wait. no-preference does NOT prove GPU/hardware decoding.

Localhost negotiated UDP client retains deliberately discarded originals solely as a byte oracle; PID+BLP recovery is checked before the 128-packet cache can evict originals. No actual link-loss emulator, congestion/WAN guarantee or decoded damaged-stream claim. First priming frame precedes PLAY. Complete OPTIONS requests keep the session alive during streaming; final idle measurement leaves the TCP socket open, sends no teardown/keepalive and observes native expiry at 5ms polling resolution.

Windows x64 independent native process opens existing mapping and uses aligned interlocked sequence reads, private pixel copy, full fence and slot recheck; every byte/frame_id/PTS compared with borrowed native view. Parent waits for each reader acknowledgement, so exact-frame coverage is not an unpaced overwrite stress claim. Write throughput is timed publish payload bytes/s, excluding decode; first two actual-frame buffer/page warmups excluded. Independent reader snapshot timing spans acquire/latest through successful full-fence/slot recheck and includes retry/copy, but excludes oracle pipe transfer, comparison and output. Read throughput divides actual copied payload bytes by summed snapshot time; reader runs in another process with producer waiting. Oracle-pipe acknowledgement timing is separate and includes expected pixel IPC/byte comparison/JSON acknowledgement, not SHM-only throughput. Neither path is zero-copy or an unpaced contention benchmark.

Cold-start outputs for the first 4 frames span 637.400 to 814.900 ms. They remain included in the mean, percentiles and maximum; no steady-state-only latency claim is made.

```bash
.venv/Scripts/python.exe experiments/benchmark_av9.py
.venv/Scripts/python.exe experiments/run_ablation.py --av9-archive experiments/av9_20261230T090328107069Z.json
cpp_engine/build/rt_engine_cli.exe --serve --rtsp-port 8554 --rtsp-timeout-sec 15 --burn-osd on --shm-sink Local\EndoscopeVideo
```

All 188 pre-AV9 CSV rows and original field strings remain preserved; each unique successful formal AV9 archive appends four rows idempotently.

## 22. AV-10 / P17 cold-inclusive decoding, HTTP HLS and clip review

Source: [av10_20261230T104156851381Z.json](av10_20261230T104156851381Z.json). Actual 242-frame source, separate full-source browser / HTTP acceptance.

Start the native cockpit with `rt_engine_cli.exe --serve --port 2002 --clip-dir clips --enhance-vascular auto`, then select a source and press Start. H264 output publishes `/live/stream.m3u8`, `/live/init.mp4` and `/live/seg_<seq>.m4s` from memory. Complete short GOPs are grouped to at least one source second before an IDR boundary; the last six segments are retained, with a fixed two-second target duration and a shorter EOF tail. This prevents recovery IDRs from collapsing the live window to six frames. Readiness is HTTP503; invalid or evicted segments are404. Standard FFmpeg can read the playlist directly; native HLS support in a browser video element is browser-dependent.

`GET /api/clips` lists completed MP4 clips and actual saved-SEI lesion statistics. Saved Clips Review opens the local native-video drawer. `GET /api/clips/<filename>` returns HTTP 206 for a satisfiable single closed, open-ended or suffix byte range. Malformed or unsatisfiable single `bytes=` ranges return HTTP 416. Unknown units and multiple ranges are ignored (full HTTP 200 response). Clip downloads use bounded chunks and do not block native WebSocket polling.

`--enhance-vascular auto|on|off` defaults to output-only NBI enhancement; WLI-auto and off preserve the input pixels. `POST /api/config` with `{"enhance_vascular":"on"}` changes the next frame's output without altering inference input. P17 adds a separate1800-byte telemetry poll while the1768-byte P16 and earlier ABIs remain unchanged; health, cockpit and offline exports include HLS counts, enhancement state and native first-packet timing.

| Measurement | AV-10 observed result |
| --- | --- |
| Chromium / exact production frames | Chrome/159.0.8154.113 / 242 |
| First output / first-four maximum, ms | 41.200000 / 41.200000 |
| First four output delays, ms | 41.200000, 5.400000, 5.600000, 2.100000 |
| All-frame mean / P95 / maximum, ms | 2.317355 / 4.295000 / 41.200000 |
| Historical AV9 cold maximum, ms (not paired) | 814.900 |
| Actual WebSocket UI first / first-four max, ms (second decoder) | 22.600000 / 34.400000 |
| Native health first-frame pipeline time, ms (not decoder) | 23.494600 |
| Independent HTTP HLS decoded frames / segments | 242 / 9 |
| Actual clip bytes / exact Range cases | 1109491 / 4 |
| Native video seek / playback end, seconds | 1.520000 / 1.630800 |
| Enhancement off / on production step mean, ms | 227.977417 / 147.133746 |
| Console errors / external browser requests | 0 / 0 |

| Actual frame | Mean absolute channel difference | Changed pixels, % | PSNR, dB | Red-minus-green stddev off / on |
| --- | --- | --- | --- | --- |
| 0 | 1.702130 | 92.211310 | 37.015735 | 36.715771 / 36.419174 |
| 1 | 1.779241 | 98.299851 | 36.972815 | 36.631538 / 36.296700 |
| 121 | 1.268300 | 89.411458 | 39.874287 | 33.554474 / 33.640388 |
| 241 | 1.367070 | 97.060640 | 39.467493 | 35.347519 / 35.143673 |

Uses the project's established AV9/AV1 CDP workflow and the shipped decoder, not an external browser service. Binary HTTP preload completes before decoder creation, followed by source-PTS paced submissions (at most four pending) and one terminal flush. This differs from AV9's interleaved local HTTP fetching; the archived 814.900 ms maximum is not an apples-to-apples controlled baseline. Every cold frame stays in the mean, percentiles and maximum. Existing streaming x264 zerolatency/lookahead0/bframes0 settings are not a newly demonstrated cold-start fix. `hardwareAcceleration: no-preference` does not establish GPU use. HLS is decoded live by the repository's independent ffmpeg executable and compared frame-for-frame against exact HTTP-collected fragments. The drawer uses real local native-video seeking and decoding. Enhancement figures describe whole-pipeline on/off timing and uncalibrated image differences, not clinical benefit.

CPU2 QDQ production-DLL paired off/on passes over actual102.mp4; independent full242 source replay in the shipped UI for HTTP HLS / clip acceptance. Smoke changes only paired/native decoder frame count and is never formal.

Established project AV9/AV1 CDP workflow. All local HTTP binary packet preload finishes before constructing the shipped decoder; source-PTS paced submissions with max4 pending and actual task yields, no CDP packet-by-packet or submit-all/drain-all batching. Only one terminal flush. Every frame including first / first4 / global maximum remains archived. Accept-to-VideoFrame callback includes parser, configuration, decoder and scheduling, excludes packet fetch, inference and display. Fresh browser profile; no-preference does not verify GPU. Preloading before construction changes AV9's interleaved-fetch environment, so historical AV9 maximum814.900ms is not apples-to-apples or a controlled paired baseline or proof of an encoder fix; libx264 zerolatency/lookahead0/bframes0 already existed.

Independent repository ffmpeg.exe reads native localhost live HTTP while real source runs; full per-frame framemd5 / PTS compared with independently decoded exact HTTP-fetched init plus all segments, plus contiguous embedded SEI frame IDs. Localhost continuity only, not WAN / packet-loss / capacity / glass-to-glass latency.

Actual triggered native DVR file compared byte-for-byte with HTTP200 and closed/middle/suffix/open-end206 ranges;416 and encoded traversal rejected. End-to-end request timings include local transport and Python read. Real drawer controls select native video; actual HTMLMediaElement seek and decoded-frame playback, not mocked events.

Two sequential CPU2 production-DLL stepped passes; step includes inference and media, includes first frame, excludes model construction and pixel comparisons. Difference is whole-pipeline observational overhead, not isolated filter runtime or causal speedup. Four or fewer paired actual rendered BGR previews; legacy annotation is enabled identically in both passes because the raw consumer view intentionally remains unenhanced. Burn OSD and PiP are disabled. Pixel difference, PSNR, luma and red-minus-green variability include those shared annotation pixels and are uncalibrated image statistics, not clinical benefit or lesion-detection accuracy.

```bash
.venv/Scripts/python.exe experiments/benchmark_av10.py
.venv/Scripts/python.exe experiments/run_ablation.py --av10-archive experiments/av10_20261230T104156851381Z.json
```

All 192 pre-AV10 CSV rows and their original field strings remain preserved; each unique successful formal AV10 archive appends five rows idempotently.

## 23. AV-11 / P18 secure media, adaptive HLS and saved SEI review

Source: [av11_20261230T113433895866Z.json](av11_20261230T113433895866Z.json).

`--srtp-key` accepts exactly16-byte master key plus14-byte master salt encoded as60 hex or40 base64 characters. Native CNG (`bcrypt.lib`) implements RFC3711 AES-CM/HMAC-SHA1-80, per-SSRC ROC and64-packet replay windows. RTP UDP SDP and RTSP use `RTP/SAVP` plus SDES `a=crypto`. Protect the SDP/signaling and provisioning; SRTP is not DTLS, RTSP TLS or SRTCP, and keys must not be committed or logged.

`/live/master.m3u8` advertises independently encoded `high/stream.m3u8` and `low/stream.m3u8`; low uses even-rounded half dimensions and300kbps target. Both six-segment windows publish together on aligned IDRs. The existing `/live/stream.m3u8`, init and segment routes remain high aliases.

`GET /api/clips/<filename>.mp4/sei` demuxes embedded saved SEI without pixel decoding; frames expose clip-relative `pts_sec` and original metadata. Saved Clips Review renders historical boxes, contours, NICE and calibrated mm on a transparent, letterbox-aligned canvas while seeking or playing. Missing calibration is not invented. P18 adds a separate1824-byte poll, retaining1800-byte P17 and older layouts; health and offline exports expose SRTP activity/counters and HLS variant count.

| Measurement | AV-11 observed result |
| --- | --- |
| Actual source / encrypted RTP packets | 242 frames / 1288 |
| Plain header validation only, us/packet | 0.078494 |
| SRTP protect / unprotect, us/packet | 17.180280 / 11.950311 |
| Protect / unprotect serialized capacity, Mbit/s | 499.770609 / 718.491684 |
| Authentication tag wire overhead, % | 0.931728 |
| High / low average CMAF, kbit/s | 1130.421488 / 293.828099 |
| High / low independently decoded frames | 242 / 242 |
| Saved clip SEI / video frames | 62 / 62 |
| Saved clip PTS alignment, % | 100.000000 |
| SEI endpoint elapsed, ms | 30.718500 |
| Actual overlay seeks / browser errors / external requests | 2 / 0 / 0 |

CNG on actual encoded source RTP packets; sequential per-packet protect/unprotect timing excludes vector preparation and equality comparison, includes CNG calls and replay bookkeeping. Plain reference measures only RTP header validation, not a cipher. Throughput is serialized CPU service capacity, not network delivery. Public RFC3711 test material, no deployment key archived. Tags add10 bytes per packet; RTCP remains plaintext, no SRTCP claim. SDES requires trusted confidential signaling; no DTLS or key-exchange claim.

Actual full242-frame source independently encoded1200/300kbps at full/even-half dimensions using existing encoder backend. CMAF segments are collected from the native dual muxer before six-segment eviction, then independently FFmpeg-decoded over localhost HTTP as an all-segment VOD snapshot. Production native master/high/low routes are separately checked in the actual UI pass. Average rate includes fragment container bytes, excludes init/HTTP overhead; localhost readability does not establish adaptive-player switching or WAN behavior.

Separate full-source production CLI/UI run with actual model inference, triggered native DVR, endpoint metadata compared against independently decoded MP4 timestamps; actual saved-lesion canvas pixels at two native seeks and advancing playback. No injected app state or synthetic detections. Alignment denominator is saved clip video frames, not all source frames. Research overlay, not a clinical sizing accuracy claim.

```bash
.venv/Scripts/python.exe experiments/benchmark_av11.py
.venv/Scripts/python.exe experiments/run_ablation.py --av11-archive experiments/av11_20261230T113433895866Z.json
```

All197 pre-AV11 CSV rows and original field strings remain preserved; each unique formal archive appends three rows idempotently.

## 24. AV-12 / P19 control protection, GPU preprocessing and EQI

[242-frame archive and EQI curve](av12_20261230T125801839369Z.json)

`--srtp-key` now requires encrypted, authenticated SRTCP for feedback. RFC 3711 labels 03/04/05 select encryption/authentication/salt. SR, RR and NACK retain eight clear bytes, then ciphertext, E + 31-bit index and HMAC-SHA1-80. This profile requires E=1 and strictly increasing indices per SSRC; `srtcp_auth_failures` counts all rejected control packets including replays. Use fresh key material for each session; never reuse an SSRC/index under the same key. SDES signaling is not confidential by itself.

`--gpu-preprocess auto|d3d11|cpu` defaults to `auto`: CPU inference uses CPU preprocessing. Explicit `d3d11` requests GPU preprocessing even for CPU inference, with CPU fallback if unavailable; `cpu` forces CPU preprocessing. The AV-12 GPU comparison explicitly requests `d3d11`. `rt_engine_poll_latest_view_p19` returns 2032 bytes including the unchanged 1824-byte P18 prefix; `/api/health`, the local cockpit, research DICOM-SR JSON and offline HTML expose the new fields. Binary Part 10 remains Secondary Capture; private creator `(0011,0010)` is `RT_RESEARCH_EQI` and `(0011,1001)` contains the session EQI JSON, which can be newer than the cached lesion image.

EQI weights: non-RAPID stability 30, four-quadrant coverage 25, effective duration 25, WLI/NBI 10, confirmed-lesion measurement completeness 10. Without confirmed lesions the measurement weight is excluded. Duration saturates at 360 s; modality targets are 5 s WLI and 2 s NBI. These are demonstration parameters, not clinical thresholds.

| Measurement | AV-12 / P19 |
| --- | --- |
| Adapter / source / RGB NCHW FP32 | Intel(R) Iris(R) Xe Graphics / 560 x 480 / 3 x 416 x 416 |
| CPU AVX2 / D3D11 mean wall, ms/frame | 1.841245 / 4.202276 |
| Upload host / dispatch GPU / readback host, ms | 0.277972 / 0.148539 / 3.837096 |
| Maximum absolute tensor error | 5.96046448e-08 |
| Protected SR / RR / NACK; rejected clear, tampered or replayed RR | 242 / 244 / 242; 726 |
| ABR initial / after invalid / after authenticated loss, kbit/s | 1200 / 1200 / 750 |
| EQI at frames 1 / 61 / 121 / 181 / 242 | 0.000 / 53.694 / 58.302 / 53.669 / 59.283 |
| Stability / coverage / duration / modality / measurement | 100.000 / 54.455 / 2.678 / 50.000 / 100.000 |
| Effective observation, s / DICOM SC EQI | 9.640 / 59.283 |

Paired packed BGR24 frames; alternate CPU/GPU order, include first allocation, exclude device creation, decode and comparison. Host upload and synchronized readback overlap GPU execution; do not add GPU timestamps to host durations. The existing detector uses RGB/255 with zero mean and unit standard deviation. This is not zero-copy inference.

Controlled source-linked stress schedule, not natural network traffic: one SR+SDES and one NACK roundtrip per actual encoded frame; one authenticated RR and three rejected RR cases (clear, bad tag, replay) via the production ABR ingress, then two authenticated loss reports. No signaling or WAN security claim.

Sequential native DLL steps on 102.mp4, CPU detector with two threads and D3D11 preprocessing. EQI is a research heuristic, not a validated clinical index. Coverage is an image-motion proxy, not anatomical completeness. A separate local browser run checks live display, research JSON and offline HTML without external requests.

```bash
.venv/Scripts/python.exe experiments/benchmark_av12.py
.venv/Scripts/python.exe experiments/run_ablation.py --av12-archive experiments/av12_20261230T125801839369Z.json
```

The 200 pre-AV12 rows are retained. Each distinct AV12 archive adds three rows once.

## 25. AV-13 / P20 YUV transfers, case recovery and FIFO latency

[102.mp4: 242-frame archive](av13_20261231T023358873391Z.json)

`--gpu-async on` (default) lets `auto` use D3D11 on eligible FFmpeg BT.601 limited-range YUV420P/NV12 frames even with CPU inference. `--gpu-preprocess d3d11 --gpu-async off` selects synchronous transfer. Tracking and OSD still need BGR. Masked frames use the redacted BGR image. DirectML needs a GPU input, a shareable D3D12 buffer opened on D3D11 and successful ORT IoBinding; only that path reports `D3D11-DirectML-IoBinding`.

Use Active Case or `GET /api/cases`, `POST /api/cases` (`{"note":"demo"}`), `POST /api/cases/select` (`{"id":"..."}`). `--case-store` defaults to `data/cases_catalog.jsonl`. Use one writer process per ledger, no identifying notes. CRC32 detects accidental corruption, not tampering. Keep the associated files: paths, not media bytes, are journaled. Set `--clip-dir` to enable event recording. EQI is saved at a case boundary or clean shutdown.

`rt_engine_poll_latest_view_p20` returns 2272 bytes with the unchanged 2032-byte P19 prefix. Schema 20 `latency_ms` uses nearest ranks over the last 256 samples per stage (zero when empty). Decode is decoder time; preprocess counts host submission and retrieval, not overlapped waiting. The offline HTML and research SR JSON carry the case ID and matrix. Binary DICOM remains Secondary Capture with private JSON at `(0011,1003)`.

| Measurement | AV-13 / P20 |
| --- | --- |
| Adapter / transfer | Intel(R) Iris(R) Xe Graphics / D3D11-AsyncPingPong |
| Historical AV-12 BGR sync / current BGR sync / YUV async, ms/frame | 4.202 / 30.662256 / 6.914369 |
| Preprocessing throughput, sync / async, frames/s | 32.613 / 144.626 |
| Async throughput ratio vs current sync / historical AV-12 | 4.4346x (+343.46%) / 0.6077x |
| Maximum absolute error vs CPU YUV reference | 5.96046448e-08 |
| Recovered cases / media owner / selected case | 2 / CASE-20261231-0001 / CASE-20261231-0002 |
| Recovered MP4 clips / manual clip decoded frames / audio samples | 2 / 205 / 392192 |
| DICOM SC keyframes / bytes / restored EQI | 1 / 809020 / 48.5614 |
| FIFO captured / inferred / effective FPS | 242 / 242 / 11.420 |

| P20 stage | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- |
| decode | 0.062900 | 0.170900 | 0.638800 |
| preprocess | 2.131800 | 5.847700 | 12.147200 |
| infer | 82.985000 | 112.670300 | 139.270000 |
| track | 28.996300 | 39.696500 | 57.939900 |
| osd | 0.910400 | 2.076100 | 5.212800 |
| encode | 8.231100 | 14.207900 | 17.520500 |
| e2e | 547.041000 | 684.338600 | 785.194100 |

Paired preprocessing wall time per frame on 102.mp4, including host transfer and drain. After warmup the order alternates by batch (up to 16 frames). Decode, inference and the elementwise CPU tensor check are excluded. The speedup compares synchronous BGR with asynchronous YUV, not buffering alone. The rounded AV-12 reference is historical, not paired. Throughput is for preprocessing alone, not application FPS or DirectML zero-readback.

A separate 242-frame stepped DLL run records a manual event and exports binary Secondary Capture. After the writer process exits, a fresh reader compares both cases, decodes H.264/AAC with SEI, and verifies the DICOM bytes and session EQI. Temporary media and the ledger are removed. EQI is a research heuristic, not a clinical index.

Final rolling P20 percentiles from a 242-frame FIFO pass, not a sum of stage quantiles. CPU detector (two threads), D3D11 YUV ping-pong, FFmpeg file clock, PHI masking off for this public test clip, SIMD OSD, H.264 event encoder and synthetic audio; asynchronous media, stage 2 and governor disabled. Stages can overlap.

```bash
.venv/Scripts/python.exe experiments/benchmark_av13.py
.venv/Scripts/python.exe experiments/run_ablation.py --av13-archive experiments/av13_20261231T023358873391Z.json
```

The 203 pre-AV13 rows are retained. Each distinct AV13 archive adds three rows once.

## 26. AV-14 / P21 motion-aware detection and direct CPU tensors

[242-frame paired measurements](av14_20261231T042155266221Z.json) · effective FPS change **-29.45%**.

| Stage (ms) | AV13 P50 | P95 | P99 | AV14 P50 | P95 | P99 |
| --- | --- | --- | --- | --- | --- | --- |
| decode | 0.0675 | 0.2537 | 2.2440 | 0.0638 | 0.3939 | 5.6548 |
| preprocess | 3.6203 | 21.0348 | 49.2796 | 2.6589 | 21.0012 | 123.9331 |
| infer | 149.4975 | 254.6572 | 349.4480 | 154.2445 | 577.1812 | 753.1864 |
| track | 53.7098 | 117.0206 | 300.4793 | 10.1193 | 96.5021 | 212.1124 |
| osd | 1.1414 | 4.9879 | 11.0051 | 1.0845 | 5.3750 | 10.4703 |
| encode | 12.8017 | 141.2825 | 288.1029 | 11.3087 | 24.1955 | 30.8427 |
| e2e | 1369.4290 | 2059.3722 | 2285.2190 | 1155.6359 | 2631.4878 | 3279.6941 |

| 102.mp4 | AV13 controls | AV14 auto |
| --- | --- | --- |
| Decoder | FFmpeg-CPU | FFmpeg-CPU |
| Effective FPS | 6.176 | 4.357 |
| CNN calls | 242 | 167 |
| Predictions | 0 | 75 |
| Reused background frames | 0 | 196 |
| Labeled positives | 29 | 29 |
| Measured primary coverage (%) | 75.862 | 44.828 |
| Coverage including predictions (%) | 75.862 | 72.414 |
| Adjacent primary pairs | 230 | 230 |
| Same ID on adjacent pairs (%) | 99.565 | 99.565 |
| Primary ID switches | 1 | 1 |

Primary centers on 231 common frames: mean / P95 / max distance **7.859 / 31.478 / 63.868 px** at 560×480. Single sequential pair, not a clinical sensitivity or real-time guarantee. IoU >= 0.5 on labeled positive frames, primary track only; predictions are not observations. Coasting can keep a box visible after the lesion leaves. Missing labels are excluded. ID retention compares consecutive frames with a primary output, including predictions, not ground-truth identities. The sparse positive labels have no adjacent matched pairs.

The [serialized pilot](av14_20261231T040418404384Z.json) regressed from 6.666 to 5.629 FPS. The final scheduler hands the tracker back after association so that the next flow decision and inference can overlap OSD and encoding. The CLI uses one OpenCV thread for half-scale LK to avoid nested worker contention. These are combined changes, not isolated effects. Compare tails as well as medians; host load and order are uncontrolled.

The AV13 column is a fresh control run, not the historical 11.42 FPS archive. Both use FIFO capacity 4, three warmups, two CPU threads, QDQ INT8, FFmpeg file clock, synthetic audio, SIMD OSD and synchronous H.264 event output; no governor, stage 2 or PHI masking on this public clip. Control: `--detect-interval 1 --flow-scale 1 --flow-reuse off --hsv-stride 1 --gpu-preprocess d3d11 --gpu-async on`. AV14: `--detect-interval auto` with half-scale LK, cached background points, 2×2 HSV sampling and CPU YUV input. Effective FPS uses processed frames from first capture through last inference decision, not display FPS. E2E includes encode completion. Percentiles are independent nearest ranks over the last 256 samples; skipped CPU preprocessing and inference contribute zero. Tracking includes the motion gate. The median does not measure the cost of a CNN call when most frames skip it.

416×416 AVX2 YUV420P → RGB NCHW FP32: **4.721213 ms/frame**, maximum absolute difference from scalar **0** across all 242 tensors. This excludes decode and verification. CPU inference prefers software planar decoding; BGR remains necessary for quality, display and appearance. Redacted images use masked BGR. An explicit D3D11 selection retains the GPU route.

`--detect-interval 1` remains the default. Fixed `2`/`3` are periodic controls. `auto` requires confident confirmed tracks, stable current flow and no rapid withdrawal, and skips at most twice. A new lesion cannot be discovered by CNN until the next keyframe. `POST /api/config` accepts `{"detect_interval":"auto"}` or 1–3. Schema 21 and the offline HTML / research SR JSON report skipped frames, reused points per processed frame and the last tensor path. `rt_engine_poll_latest_view_p21` returns 2296 bytes with the original 2272-byte P20 prefix.

```bash
.venv/Scripts/python.exe experiments/benchmark_av14.py
.venv/Scripts/python.exe experiments/run_ablation.py --av14-archive experiments/av14_20261231T042155266221Z.json
```

All 206 historical rows are retained. Each distinct AV14 archive adds three rows once.

## 27. AV-15 / P22 ORT spinning, queue wait and guarded extrapolation

[Paired 102.mp4 measurements](av15_20261231T074329074398Z.json) · A → B → C, 242 consecutive outputs each, no FIFO or encoder drops. With full detection, disabling ORT spinning changed Infer P95 by **-6.857 ms** and P99 by **-25.605 ms** (B − A). Single sequential A/B/C round. Only A vs B isolates spinning; C changes scheduling, flow, HSV and tensor path too. Primary-only localization on sparse labels, not clinical sensitivity or a real-time guarantee.

| ms: P50 / P95 / P99 | A: 1, spin 1 | B: 1, spin 0 | C: auto, spin 0 |
| --- | --- | --- | --- |
| decode | 2.9203 / 6.9229 / 15.8774 | 3.2073 / 5.9569 / 7.2482 | 2.7022 / 5.1203 / 6.5279 |
| preprocess | 1.8360 / 7.6542 / 14.4500 | 1.9754 / 5.9861 / 11.5874 | 1.9756 / 3.3461 / 4.6280 |
| infer | 73.1291 / 119.0541 / 157.9743 | 78.0763 / 112.1971 / 132.3694 | 60.1374 / 86.4607 / 95.8295 |
| track | 30.9494 / 45.0883 / 51.6239 | 32.2400 / 42.6736 / 50.3514 | 5.4387 / 13.8009 / 17.7149 |
| osd | 0.8212 / 2.7098 / 8.1278 | 0.9136 / 2.1113 / 5.9945 | 0.8092 / 1.5105 / 3.1210 |
| encode | 7.3281 / 12.9056 / 19.5628 | 7.9055 / 13.1795 / 16.0004 | 7.2695 / 12.4498 / 16.5703 |
| e2e | 497.3852 / 711.1151 / 805.3327 | 516.2279 / 659.7002 / 731.6529 | 148.5519 / 198.5510 / 240.3213 |
| Queue Wait (P50 / P95) | 375.9262 / 558.8324 | 390.7340 / 506.7980 | 67.5657 / 98.2723 |
| Infer (CNN calls only) | 73.1290 / 119.0540 / 157.9740 | 78.0760 / 112.1970 / 132.3690 | 61.8090 / 86.9410 / 95.8290 |

| 102.mp4 | A | B | C |
| --- | --- | --- | --- |
| Decoder | FFmpeg-CPU | FFmpeg-CPU | FFmpeg-CPU |
| Effective FPS | 12.454 | 12.198 | 15.158 |
| Pipeline wall FPS | 12.329 | 12.087 | 15.125 |
| CNN / skipped / aborted | 242 / 0 / 0 | 242 / 0 / 0 | 211 / 31 / 67 |
| Reused feature frames | 0 | 0 | 196 |
| Matched incl. predictions | 22/29 (75.86%) | 22/29 (75.86%) | 22/29 (75.86%) |
| Matched and measured | 22/29 (75.86%) | 22/29 (75.86%) | 18/29 (62.07%) |
| Primary frames / ID switches | 231 / 1 | 231 / 1 | 231 / 1 |

| Comparison | Common frames | Mean px | P95 px | Max px | Effective FPS change | Wall FPS change |
| --- | --- | --- | --- | --- | --- | --- |
| B vs A | 231 | 0.000 | 0.000 | 0.000 | -2.06% | -1.96% |
| C vs A | 231 | 4.775 | 29.800 | 33.652 | +21.71% | +22.68% |
| C vs B | 231 | 4.775 | 29.800 | 33.652 | +24.27% | +25.13% |

C vs A center distance by C decision (skip: 31 frames, P95 17.717 px; cnn: 200 frames, P95 30.090 px). A CNN call can still yield a coasting track. Guarding skipped frames does not bound differences on all frames. Matched coverage including predictions and coverage from fresh CNN observations are distinct.

All runs: requested FIFO capacity 4, three warmups, QDQ INT8 CPU, ORT 2 threads, OpenCV and codec 1 each, FFmpeg file clock, synthetic audio, SIMD OSD and synchronous H.264 event encoding. Governor, stage 2 and PHI masking off for this public clip. A and B use `--detect-interval 1`, D3D11 async preprocessing, full-scale LK, no reuse and HSV stride 1. Only `--ort-spin` changes (1 → 0, default 0). A reproduces the AV-14 control settings on the new build, not its historical timings. Order and host load are uncontrolled.

C uses `--detect-interval auto --ort-spin 0`, half-scale LK, background point reuse, HSV stride 2 and direct CPU YUV. Auto admits at most one prepared successor, applying backpressure before capture. A rejected extrapolation runs the CNN on that frame: aborts are a subset of calls, not skips. Target LK rejects round trips over 3.5 source pixels, insufficient support, area ratios outside 0.8–1.25, excessive displacement or decayed confidence. These are research thresholds, not validated safety bounds. This comparison cannot isolate individual checks. The detector cannot discover a new target on a skipped frame.

`rt_engine_poll_latest_view_p22` returns 2328 bytes including the unchanged 2296-byte P21 prefix. Schema 22 `/api/health`, the cockpit, offline Summary HTML and research DICOM-SR JSON expose `queue_wait_p50_ms`, `queue_wait_p95_ms`, `extrapolation_aborted_frames` and `ort_spinning_enabled`. The DLL runs inference and tracking inline, so only the media handoff contributes to queue wait there. Older DLLs do not supply these fields.

Nearest ranks over the final 256-sample window (242 frames here). Skips contribute zero to preprocess and Infer. CNN-only ranks use non-skipped CSV samples rounded to 0.001 ms. Queue Wait sums post-capture handoffs including blocked enqueue and media dispatch, excluding decoder read-ahead, pre-capture pacing and operator work. Stages overlap; percentiles cannot be added. E2E includes encoding. Effective FPS counts all outputs through the last inference decision from first capture; wall FPS is 242 / CLI `pipeline_wall_s` including media setup and drain, not display cadence or process startup.

Coverage uses the primary box at IoU ≥ 0.5 on the 29 LDPolypVideo labeled positives; unknown labels are excluded. Predictions can sustain coverage without new observations. Center distance compares 560×480 primary outputs on common frames, including predictions; it is not error against annotations. The 212 historical CSV rows are retained. Each distinct AV-15 archive adds three rows once.

```bash
.venv/Scripts/python.exe experiments/benchmark_av15.py
.venv/Scripts/python.exe experiments/run_ablation.py --av15-archive experiments/av15_20261231T074329074398Z.json
```

## 28. AV-16 / P23 tracking, artifact control and protected transport

[102.mp4 observations](av16_20261231T090731862873Z.json) · A0 → C0 → A1 → C1, 242 consecutive FIFO outputs each. A and C reuse the AV-15 settings above. `--kalman-track 0` keeps the prior tracker, `1` (default) enables the four-state constant-velocity center filter. Both use the same artifact policy. Single sequential round; sparse single-lesion annotations; primary predictions are not detections. Synthetic artifacts and local loss injection are not clinical or WAN validation.

| Arm | CNN | GT pairs / 29 | GT mean px | GT P95 px | mIoU / 29 | IoU ≥ 0.5 | Artifact mean / P95 / max ms | Flagged / penalized | Clear % | EQI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 242 | 29 | 42.697 | 179.174 | 0.5626 | 22 | 0.5703 / 1.0182 / 3.1490 | 0 / 0 | 100.00 | 52.27 |
| C0 | 211 | 29 | 45.835 | 184.321 | 0.5568 | 22 | 0.4601 / 0.9171 / 3.1052 | 0 / 0 | 100.00 | 51.87 |
| A1 | 242 | 29 | 13.494 | 40.842 | 0.6723 | 27 | 0.7302 / 1.3715 / 16.1607 | 0 / 0 | 100.00 | 52.97 |
| C1 | 209 | 29 | 11.963 | 27.091 | 0.6961 | 28 | 0.6273 / 1.3468 / 6.8539 | 0 / 0 | 100.00 | 52.75 |

| C vs A | All n / P95 px | C ran CNN n / P95 px | 131–152 n / P95 px | Tail C measured / skipped | C vs fixed A0 P95 px |
| --- | --- | --- | --- | --- | --- |
| C0 vs A0 | 231 / 29.800 | 200 / 30.090 | 22 / 32.232 | 0 / 0 | 29.800 |
| C1 vs A1 | 231 / 8.773 | 198 / 8.183 | 22 / 2.875 | 14 / 0 | 177.483 |

| Arm | 131–152 GT pairs | GT mean px | GT P95 px | mIoU |
| --- | --- | --- | --- | --- |
| A0 | 3 | 139.396 | 149.581 | 0.0305 |
| C0 | 3 | 163.314 | 179.064 | 0.0003 |
| A1 | 3 | 11.989 | 19.231 | 0.6580 |
| C1 | 3 | 11.567 | 17.370 | 0.6789 |

This round: `sweep-uncertainty`, 4 AVX2 stripe(s). Source indices are zero-based and inclusive. LDPolypVideo has 29 labeled positives (3 in 131–152). GT center distance uses every available primary on these positives, even zero overlap; absent boxes have no center and count as zero IoU. Unknown frames are not negatives. Configuration distances use common primary boxes at 560×480, nearest-rank P95. A CNN invocation can still publish a prediction. Changing both trackers changes the reference; the fixed A0 column keeps it constant. The AV-15 29.800 px was an all-pair P95, not an annotation error.

[Earlier C1 trial](av16_20261231T083555078158Z.json): fixed process noise, one stripe, tail P95 35.972 px, artifact mean 0.7031 ms. The revised filter adds bounded position uncertainty for camera sweep, larger for rejected warps. The detector splits large tracker frames into four independent row ranges and joins their seams. This is same-clip tuning, not held-out validation.

The new filter compensates coherent camera motion, predicts residual velocity with source-frame gaps and gates high/weak associations by IoU or bounded reacquisition plus squared Mahalanobis distance ≤13.816. Reciprocal LK on skipped frames is a noisy measurement, not a detector hit. Abrupt motion may fragment tracks; long coasts may drift.

| Injection | Glare % | Laplacian variance | Confidence scale | Output score |
| --- | --- | --- | --- | --- |
| clear | 0.00 | 25232.611 | 1.0000 | 0.9700 |
| glare | 50.00 | 12669.111 | 0.5000 | 0.4850 |
| blur | 0.00 | 3.505 | 0.5438 | 0.5275 |

The AVX2 pass includes grayscale output, glare (max channel ≥240, spread ≤25% of max) and interior Laplacian variance. Over 15% glare or variance below 40 reduces lesion confidence down to 0.5× before reapplying the detection threshold. Penalized frames require a candidate. The FFV1 controls hold the input score at 0.97 to isolate this effect. They do not measure false-positive reduction. Unusable frames earn no effective observation time. EQI scales by `0.9 + 0.1 × clear fraction`. Timings include cold frames, not the BGR copy or CNN; 0.3 ms is a target, not a deadline guarantee. Without concurrent CNN work, the same detector in the 242-frame UDP probe took 0.7533 / 0.4217 / 2.4648 / 8.7811 ms (mean / P50 / P95 / max).

`--fec-group 0` disables parity (default); `2..32` sends one XOR repair per complete group on the UDP video path. The receiver must use the same group size and media SSRC. Feed PT 96 and PT 127 to `RtpFecReceiver::receive`, enqueue both returned media spans by sequence and return `receiver_report` (RR + FEC1) to the sender. With SRTP, authenticate both streams and protect feedback. A final partial group has no repair. This is a project format, not an interoperable RFC 5109 implementation. With 4+1 and seeded 5% independent drops after loopback UDP receipt, **47/55** lost media packets recovered (85.45%), including **47/47** single erasures with repair present. 3 groups lost multiple media packets; 12 repairs were lost. Mean / P95 / max recovery: **0.019996 / 0.027600 / 0.043200 ms** from repair arrival, excluding group fill and transport. No RTT is needed for recovery. Random-loss counts exclude retransmissions. A separate two-loss burst took 1 authenticated UDP retransmission plus one XOR repair. Call `pending_nack` after the reordering deadline, before the next repair, and send the returned SRTCP to the feedback endpoint. The sender caches 64 protected packets. A missing repair or an expired cache entry cannot be repaired by this pending-group mechanism.

| Authenticated RR | 0 | 1 | 2 | 5 | 10 | 20 | 21 | 40 | 80 | 242 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Target kbps | 1200 | 1200 | 1080 | 972 | 710 | 450 | 450 | 838 | 1200 | 1200 |

First 20 reports congested, then clean. `libx264`, bounds 450–1200 kbps, 0 encoder restarts. Only authenticated SRTCP drives the new UDP control loop. Context targets are not measured wire rates; hardware behavior depends on the encoder and driver. All report targets are archived.

`rt_engine_poll_latest_view_p23` returns 2360 bytes with the unchanged 2328-byte P22 prefix. Schema 23 health, the cockpit, Summary HTML and research DICOM-SR JSON expose `glare_ratio`, `artifact_suppressed_frames`, `fec_recovered_packets` (receiver feedback, not parity sent) and `current_target_bitrate_kbps`. The 215 earlier CSV records are retained. Each archive adds four tracking, three injection and one transport row once.

```bash
.venv/Scripts/python.exe experiments/benchmark_av16.py
.venv/Scripts/python.exe experiments/run_ablation.py --av16-archive experiments/av16_20261231T090731862873Z.json
```

## 29. AV-17 / P24 fused front end and multi-clip validation

[Archived frame observations](av17_20261231T095747402252Z.json) · One workstation, two counterbalanced paired rounds on the same clip, four sparse-label sources, and two modeled stress cases. This is not a clinical validation or prevalence estimate.

**Paired throughput.** F0 (`--fused-frontend 0`) and F1 (`1`, default) process the same 242 original 102.mp4 frames and INT8 QDQ model in lossless FIFO order. Only the front-end switch changes: both use AV-16 C1 (ORT CPU, two threads, spin off, automatic detection interval, Kalman on, flow scale 0.5, feature reuse, FFmpeg, direct YUV, synchronous media). Order: F0 → F1 → F1 → F0. Timings include the cold frames and the front-end analysis, not CNN time. Effective FPS is outputs from first capture to the last inference decision; wall FPS uses the native pipeline wall interval. Pooled rates use total frames divided by total measured time.

| Round | Arm | Outputs | CNN frames | Front end mean / P95 / max ms | Gray reuse | Effective FPS | Wall FPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pair-1 | F0 | 242 | 209 | 0.1967 / 0.3738 / 0.5088 | 0 | 25.016 | 24.936 |
| pair-1 | F1 | 242 | 209 | 0.2500 / 0.4086 / 0.8490 | 242 | 25.022 | 24.930 |
| pair-2 | F1 | 242 | 209 | 0.3833 / 0.8105 / 3.7898 | 242 | 23.298 | 23.238 |
| pair-2 | F0 | 242 | 209 | 0.2746 / 0.4990 / 6.5725 | 0 | 22.698 | 22.634 |
| Pooled | F0 | 484 | 418 | 0.2357 / 0.4263 / 6.5725 | 0 | 23.801 | 23.729 |
| Pooled | F1 | 484 | 418 | 0.3166 / 0.6406 / 3.7898 | 484 | 24.129 | 24.054 |

Pooled F1 front-end mean **0.3166 ms** vs F0 **0.2357 ms** (-34.35% reduction); the <0.25 ms target was **not met**. Effective throughput changed **+1.38%** in the pair. AV-16 C1's historical mean was 0.6273 ms and its effective rate was 11.032 FPS (F1 is +118.72% relative to that separately collected rate, not the controlled comparison).

**Scene localization.** Raw inputs are unmodified LDPolypVideo validation clips, not selected natural impairment examples. Unknown frames are not negatives. GT pairs count each labeled positive with a primary box, even when overlap is zero; center error uses these pairs with nearest-rank P95. mIoU uses every labeled positive, assigning zero to a missing box. Hits use IoU ≥ 0.5. Paired pooled GT counts include two observations per source label. The original-scene pool uses the first F1 102 pass and one pass on each other clip. Predictions are not detector hits, and metrics are not held-out clinical performance.

| Scene / clip (F1 unless stated) | Outputs | GT+ | GT box pairs | IoU ≥ 0.5 | Mean px | P95 px | mIoU | Attenuated total / glare / blur | Effective / wall FPS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 102.mp4 pair pooled (F0) | 484 | 58 | 58 | 56 | 11.963 | 27.091 | 0.6961 | 0 / 0 / 0 | 23.801 / 23.729 |
| 102.mp4 pair pooled (F1) | 484 | 58 | 58 | 56 | 11.963 | 27.091 | 0.6961 | 0 / 0 / 0 | 24.129 / 24.054 |
| Original 102.mp4 | 242 | 29 | 29 | 28 | 11.963 | 27.091 | 0.6961 | 0 / 0 / 0 | 25.022 / 24.930 |
| Original 101.mp4 | 181 | 20 | 19 | 16 | 15.619 | 72.434 | 0.5978 | 0 / 0 / 0 | 22.655 / 22.510 |
| Original 103.mp4 | 132 | 13 | 0 | 0 | N/A | N/A | 0.0000 | 0 / 0 / 0 | 23.244 / 23.170 |
| Original 117.mp4 | 59 | 6 | 1 | 1 | 7.076 | 7.076 | 0.1289 | 2 / 0 / 2 | 25.389 / 24.728 |
| Modeled wet-surface glare 102.mp4 (0–95) | 96 | 10 | 10 | 10 | 8.492 | 19.250 | 0.7564 | 82 / 82 / 0 | 25.020 / 24.800 |
| Modeled withdrawal blur 117.mp4 (0–58) | 59 | 6 | 0 | 0 | N/A | N/A | 0.0000 | 18 / 0 / 18 | 25.153 / 24.780 |
| Originals pooled (one pass per clip) | 614 | 68 | 49 | 45 | 13.281 | 40.888 | 0.4841 | 2 / 0 / 2 | 23.925 / 23.770 |

| Scene / clip | Peak glare % | Min. Laplacian variance | Glare >15% / variance <40 | YUV direct frames | Decoder |
| --- | --- | --- | --- | --- | --- |
| Original 102.mp4 | 7.77 | 100.97 | 0 / 0 | 242 | FFmpeg-CPU |
| Original 101.mp4 | 13.51 | 109.36 | 0 / 0 | 181 | FFmpeg-CPU |
| Original 103.mp4 | 8.52 | 391.74 | 0 / 0 | 132 | FFmpeg-CPU |
| Original 117.mp4 | 4.32 | 20.04 | 0 / 9 | 59 | FFmpeg-CPU |
| Modeled wet-surface glare 102.mp4 (0–95) | 40.26 | 165.34 | 96 / 0 | 0 | FFmpeg-CPU |
| Modeled withdrawal blur 117.mp4 (0–58) | 4.11 | 3.08 | 0 / 57 | 0 | FFmpeg-CPU |

**Modeled stress (not naturally captured artifacts).** The glare control adds gently drifting, neutral specular lobes to decoded 102.mp4 in approximate linear light with sensor clipping. The blur control averages 21 ordered camera poses on each decoded 117.mp4 frame over one symmetric exposure (22 × 7.7 px directional travel, 3.5% zoom span); labels remain at the mid-exposure pose. These offline models are calibrated against the native glare and Laplacian gates, not a calibrated physical endoscope. Frames are saved as temporary lossless FFV1; decoder/preprocessing work differs from the raw MP4 paths, so scene FPS is descriptive, not a controlled cross-codec comparison. Pure glare and blur counts partition actual pre-tracker confidence attenuations by the stronger active signal (ties count as blur). Threshold crossings can occur without a candidate and do not establish false-positive reduction.

The 239 earlier CSV records are preserved. Each valid AV-17 archive adds four pair-round, two pair-pooled, five scene-clip and one raw scene-pool row once. Schema 24 reports fused-front-end status, gray-plane reuse and blur suppression while preserving the P23 prefix.

```bash
.venv/Scripts/python.exe experiments/benchmark_av17.py
.venv/Scripts/python.exe experiments/run_ablation.py --av17-archive experiments/av17_20261231T095747402252Z.json
```

## 30. AV-18 / P25 optical privacy and precision HUD

[Archived frame observations](av18_20261231T103737537997Z.json) · One sequential round on one workstation and clip; synthetic glyph attenuation is not OCR, clinical validation or a guarantee of de-identification.

**Same-round throughput.** Four lossless `rt_engine_cli` FIFO passes on all 242 original 560×480 frames of `102.mp4`, in table order. Each uses CPU INT8 QDQ, two threads, ORT spin off, detection every frame, fused front end, synchronous H.264 clip output, `--burn-osd on --hud-style precision --phi-mask off`. Only `--privacy-mode` changes. CLI OSD includes composition of the actual HUD. Wall FPS = outputs / native pipeline wall seconds; effective FPS stops at the last inference decision. Deltas use the same round's `off`, not an earlier experiment. P95 is nearest rank, including the first frame.

| Privacy + precision HUD | CLI OSD mean / P95 ms | Probe privacy mean / P95 ms | Wall FPS | vs off | Effective FPS | vs off | Masked area | Gradient reduction (pooled / worst) | Center max error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| off | 0.5342 / 0.9513 | 0.1974 / 0.5025 | 17.475 | +0.00% | 17.549 | +0.00% | 0.00% | 0.00000% / 0.00000% | 0 |
| solid | 0.6507 / 1.4163 | 0.1561 / 0.3042 | 14.164 | -18.95% | 14.231 | -18.91% | 8.00% | 100.00000% / 100.00000% | 0 |
| vignette | 1.0428 / 2.0928 | 0.3443 / 0.9861 | 11.198 | -35.92% | 11.220 | -36.07% | 43.04% | 100.00000% / 100.00000% | 0 |
| frosted | 16.9442 / 25.1123 | 9.9783 / 18.3310 | 7.184 | -58.89% | 7.212 | -58.90% | 27.12% | 99.94364% / 99.89591% | 0 |

**Privacy-only control.** The native probe renders changing white glyphs on black in all four 112×48 corners of each decoded frame, rotating the first mode. Its separate timer covers the BGR copy and privacy pass with HUD and PiP disabled, not glyph creation or scoring. Energy is the sum of squared horizontal and vertical BGR differences inside each corner. Reduction = 100 × (1 − output / input), pooled over 968 corners and also reported for the worst individual corner. The ≥98% per-corner target for both vignette and frosted was **met**. The central 280×240 crop is compared byte for byte on every frame. This control does not measure the independent upstream `--phi-mask`.

```bash
.venv/Scripts/python.exe experiments/benchmark_av18.py
.venv/Scripts/python.exe experiments/run_ablation.py --av18-archive experiments/av18_20261231T103737537997Z.json
```

## 31. AV-19 / P26 frosted privacy and HUD layers

[AV-19 observations](av19_20261231T115426765525Z.json) · [AV-18 historical reference](av18_20261231T103737537997Z.json) · One sequential pair on one workstation and clip. Synthetic glyph attenuation is not OCR, a de-identification guarantee or clinical validation.

**Mask only.** The same native AV-18 probe rotates mode order on all 242 decoded 560×480 frames of `102.mp4`. It times the BGR copy and privacy pass, not HUD, PiP, glyph drawing or scoring. P95 uses nearest rank including frame zero. Reduction = 100 × (1 − output / input) for squared horizontal and vertical BGR differences in four 112×48 glyph patches, pooled over 968 corners and separately for the worst corner. Center error is the maximum absolute channel difference in the 280×240 crop across all frames, not a claim about the burned HUD.

| Frosted probe | Mean / P95 ms | Masked area | Gradient reduction (pooled / worst) | Center max error |
| --- | --- | --- | --- | --- |
| AV-18 historical | 9.9783 / 18.3310 | 27.12% | 99.94364% / 99.89591% | 0 |
| AV-19 | 0.3149 / 0.5114 | 27.12% | 99.90049% / 99.83158% | 0 |

The <0.5 ms **mean** target was **met**; 14/242 frames took ≥0.5 ms (max 1.3032 ms). The ≥98% **per-corner** target was **met**. Historical / current mean time: 31.69×. AV-18 was a different run and build, not a same-round speedup measurement.

**Paired throughput.** Two lossless FIFO passes in table order, each with 242 outputs and CNN decisions. Both burn the actual precision HUD with `--privacy-mode frosted --burn-osd on --hud-style precision --phi-mask off`, CPU INT8 QDQ, two threads, spin off, fused front end, Kalman tracking and synchronous H.264 media. Only `--hud-trail` and `--hud-radar` change together. Wall FPS divides outputs by native pipeline wall seconds; effective FPS stops at the last inference decision. The paired delta uses AV-19 both off, not AV-18. It cannot separate the two layers or exclude order effects.

| Frosted + precision HUD | OSD mean / P95 ms | Wall FPS | vs layers off | Effective FPS | Final trail length |
| --- | --- | --- | --- | --- | --- |
| AV-18 historical | 16.9442 / 25.1123 | 7.184 | — | 7.212 | — |
| AV-19 both off | 0.9802 / 1.8927 | 18.893 | +0.00% | 18.956 | 0 |
| AV-19 both on | 1.9039 / 2.8791 | 17.914 | -5.18% | 17.966 | 16 |

**Controls and telemetry.** `--hud-trail on|off` and `--hud-radar on|off` both default to `on`. `POST /api/config` accepts `hud_trail` and `hud_radar` independently as booleans or `"on"` / `"off"`, not numbers. For example, `{"hud_trail":false,"hud_radar":"on"}` changes the next frame. `GET /api/health` schema 26 and `rt_engine_poll_latest_view_p26` expose `hud_trail_active` and `hud_radar_active` (configured 0/1, not pixel visibility) and `active_track_trail_len` (0–16, zero when disabled). The 2416-byte `RtTelemetryP26` extends the unchanged 2400-byte P25 prefix; P8–P25 layouts and polls are retained.

```bash
.venv/Scripts/python.exe experiments/benchmark_av19.py
# Regenerate from the published archive, or substitute the new path printed above.
.venv/Scripts/python.exe experiments/run_ablation.py --av19-archive experiments/av19_20261231T115426765525Z.json
```

## 32. AV-20 / P27 browser optical stage

[AV-20 browser observations](av20_20261231T125549647845Z.json) · One local headless replay; Canvas draws are not display presents, clinical imaging or native throughput.

**Theater Focus (F).** Toggle the enlarged viewport and glass HUD. Cyan indicates scanning, amber indicates glare or withdrawal caution, and red indicates a confirmed observed primary track. The default 2.5× loupe samples only a local region of the decoded right feed on hover or lock. Its green/blue contrast is simulated, not acquired NBI. Tick marks are angular; a 1 mm reference appears only with a valid scale and sufficient space. The independent 95% ellipse uses the predicted center and native position covariance, not box size. Spatial Contours is a geometric attention proxy with optical-flow particles, not a probability map.

**Frame review.** Pipeline Waterfall shows decode, quality, preprocess, infer, postprocess, track and encode costs against 40 ms / 25 FPS. Hatched rows indicate skipped inference; stage sums are not E2E latency. Scrolling uses animation frames while visible, not a fixed 60 FPS guarantee. The filmstrip retains up to 16 decoded lock/suppression events. Wipe compares the same received frame before and after browser contrast, never a different FIFO timestamp. Export HTML embeds event images and interactive sliders; avoid sharing sensitive content. Reset clears the session collection.

**P27.** `rt_engine_poll_latest_view_p27` and `/api/health` schema 27 add `kalman_cov_rx`, `kalman_cov_ry` (one-sigma semiaxes in pixels; zero when unavailable natively), `kalman_cov_angle_rad`, `last_frame_infer_ms`, `last_frame_track_ms` and `frame_infer_skipped`. `RtTelemetryP27` is 2456 bytes with the original 2416-byte P26 prefix. P8–P26 polls remain available. No extra image transmission.

**Replay.** Chrome/159.0.8154.113, 1440×960, embedded server, CPU INT8 QDQ, two threads, detect interval 2, `102.mp4`. Theater, loupe, ellipse and spatial contours enabled. Over 4.433 s after startup: 18 received (4.06 FPS), 18 successful right Canvas draws (4.06 FPS), 17.82 animation callbacks/s. Full run: 111 skipped-inference samples, 2 retained events. Live/offline split moved to 78% / 79%; 0 console errors, 0 external requests, 0 offline network requests.

```bash
.venv/Scripts/python.exe experiments/benchmark_av20.py
.venv/Scripts/python.exe experiments/run_ablation.py --av20-archive experiments/av20_20261231T125549647845Z.json
```

## 33. AV-21 / P28 spatial sweep and paired browser effects

[AV-21 原始记录](av21_20261231T135343043608Z.json) · `Chrome/159.0.8154.113` headless，1440×960，单个浏览器和本地嵌入式服务，`102.mp4`，CPU INT8 QDQ、2 线程、检测间隔 2。按表序各回放一次，固定剧场布局、滚动位置与鼠标位置。在源帧索引 16–220 内，取两组共同观测到的最早与最晚帧为相同边界，以实际计数差和单调时钟计算。只切换 Effects，不改变原生处理、解码、遥测和图表。

| Browser layers | Source window | Seconds | rAF FPS | Draw ms/frame | Received FPS | Rendered FPS | Received total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Effects Off | 17–219 | 11.229 | 55.93 | 0.140 | 12.11 | 12.11 | 168 |
| Effects On | 17–219 | 10.049 | 55.73 | 7.381 | 13.83 | 13.83 | 170 |

**On 相对 Off 的 rAF 变化：-0.35%**。rAF 是回调率；接收计数为解码后进入右侧应用的不同帧，绘制耗时是右侧视频、光学层、瀑布流和三维视口的主线程绘制提交总耗时除以成功绘制视频帧数，不含异步 GPU 完成或显示延迟。单组顺序实验不能消除负载与顺序效应。AV-20 的 17.82 FPS 来自不同轮次与采样窗，不能据此归因 GPU 加速。控制台错误 0，外部请求 0，离线网络请求 0。

**操作与边界。** `3D Lumen` 独立开关；地形+轨迹、纯轨迹、地形网格三种视图，拖动旋转、滚轮缩放、Reset view 复位。WebGL2 顶点高度来自图像局部亮度梯度与清晰度，标柱随已锁定病灶移动；轨迹用接收帧的平滑全局光流与估计退镜深度，环带表示四象限覆盖。**三维黏膜微地形和扫查轨迹仅为图像梯度与光流的几何可视化代理，不是真实三维内镜深度重建或解剖测量。** WebGL2 片元着色器执行模拟 NBI 和等高线；无 WebGL2 时使用 Canvas 2D 等轴测、局部 SVG 颜色矩阵和矢量等高线。On 采样窗内三维绘制 127 次、GPU 放大镜 127 次、GPU 等高线 127 次。HTML 和研究用途的 SR JSON 包含指标与轨迹俯视 SVG。最新帧传输可能跳帧，浏览器轨迹不是无损记录。

**独立无损复核。** 同一视频通过 DLL 同步逐帧处理 242 帧：`sweep_arc_length_px` = 921.292 px，`sweep_depth_mm` = 44.194 mm，`uncovered_quadrant_mask` 变化（零基帧号:掩码）为 0:0xF → 14:0xB → 16:0xA → 77:0x2。按上、下、左、右从低到高置位，可用帧中覆盖达到 35% 则清位。有效连续步长的二维位移采用 α=0.3 的 EMA；深度按图像扫查速度、源时间与名义 50 mm 视场对角线换算，会话重启清零。`rt_engine_poll_latest_view_p28` 与 `/api/health` schema 28 另提供 `sweep_dx_px`、`sweep_dy_px`；`RtTelemetryP28` 2488 B，前 2456 B 为 P27，保留 P8–P27。

```bash
.venv/Scripts/python.exe experiments/benchmark_av21.py
.venv/Scripts/python.exe experiments/run_ablation.py --av21-archive experiments/av21_20261231T135343043608Z.json
```

## 34. AV-22 / P29 帧工作区、熔断与跨线程追踪

[AV-22 实测记录](av22_20270101T043115751884Z.json)。三组均使用 LDPolypVideo `102.mp4`（25 帧/秒）和 `polyp_best_int8_qdq.onnx`，每组独立进程。FIFO 容量 1，CPU INT8 QDQ，ORT 2 线程，预热 3 次，逐帧请求检测，关闭二阶段与负载调节，启用 OSD 与 H.264，提交媒体后等待编码。

稳态对照要求零旁路、零熔断。预试时 1000 ms 仍出现超时，旁路跳过 OSD 会少计回退，因此两组正式对照统一使用 5000 ms。故障组保留默认 150 ms，不能用稳态组推断默认时限下的可靠性。

| 条件 | 源帧 / 编码帧 | 推理调用 | 旁路帧 | 受管堆回退 | 峰值工作集 MiB | 记录 μs/帧 | 事件 | 线程 | 跨线程重叠对 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heap-control | 242 / 242 | 242 | 0 | 968 | 142.96 | 2.549 | 1452 | 5 | 149 |
| arena | 242 / 242 | 242 | 0 | 0 | 154.50 | 4.214 | 1452 | 5 | 147 |
| stall | 242 / 242 | 212 | 32 | 0 | 153.68 | 2.886 | 1366 | 5 | 197 |

**P28 独立复用探针。** 用 MSVC `/W4 /WX` 单独编译提交 `7bf437e6f4dc` 的原始帧槽头文件。16 个槽在初始化时调用 `_aligned_malloc` 80 次；轮换获取 242 次，张量地址稳定，新增调用 0 次。该探针不解码视频，不代表旧版整条流水线的分配数。复跑需要本地 Git 历史和 VS C++ 工具链。

**P29 分配与内存。** `heap-control` 是同版 `--no-frame-arena` 强制回退，不是 P28。全灰度、半灰度、缩放与 OSD 工作区每帧各回退一次。`hotpath_alloc_count` 只累计受管工作区回退，不含跟踪结果容器、媒体副本、OpenCV、ORT、编解码器或驱动内部堆分配。常规 Arena 的受管回退为零，但本次进程峰值工作集相对强制回退为 +11.54 MiB（Windows PeakWorkingSetSize / 2^20）。预触页不等于锁页。

黑匣子记录耗时是写入函数内计时合计除以源帧数，不含导出和网络。重叠对按不同线程的正时长事件区间相交计数，不表示两核同时运行。

**注入窗口。** 从零基帧号 4 的推理开始计时：在途 625.132 ms，首次旁路 153.796 ms，首次熔断（OPEN_BYPASS）153.892 ms。帧 4–19 共 16 帧直通，其中 15 帧在阻塞推理返回前已完成编码。开路至 HALF_OPEN 534.392 ms，帧 20 探测至 CLOSED 17.959 ms。**阻塞推理返回至首次恢复闭环 81.111 ms**，不是从阻塞开始算起，也不是最坏时延保证。

**故障组全片。** 首次恢复后另有 1 次熔断、16 帧旁路，未计入上述注入窗口。全片累计 2 次熔断、32 帧旁路编码，结束时为 CLOSED。时限还受采集后排队与编码耗时影响，不能把全片旁路都归因于注入，也不能把编码帧数视为有效 AI 结果数。

**接口和限制。** P29 为 2528 B，完整保留 P28 的 2488 B 前缀，健康探针 Schema 29。`--watchdog-timeout-ms` 默认 150；首次等待超时立即放行已按 PHI 策略处理的帧，连续三帧超限或推理仍忙时熔断，异常直接开路。冷却 500 ms 且在途任务结束后放行一次探测。旁路不绘制 HUD 或视觉遮罩；PHI 处理仍取决于配置。独立工作线程不能恢复解码器、输出设备或整个进程阻塞；退出仍需等待底层推理返回。仅教学演示，未经医疗验证。

**独立 HTTP 快照。** 本机原生服务（1000 ms）在空闲时通过 `GET /api/trace/chrome` 返回 `{"traceEvents":[]}`。收到首个二进制帧包后导出 8 个事件，覆盖 6 个阶段（Decode、Encode、Infer、OSD、Preprocess、Track）。这是一次流式快照，不是表中的全片事件数。驾驶舱可导出最近 512 个源帧编号范围内的 `trace_event.json`，时间单位 μs；旧追踪端点不变。CLI 的 Windows 崩溃过滤器尽力在转储旁写入不含图像的 `.av22` 快照。HTML 摘要与研究用 DICOM-SR JSON 包含相同指标，非医疗诊断报告。

以下命令分别用于重新实测和重发本次归档。若要发布新实测，请用第一条命令输出的相对路径替换第二条中的归档路径。

```bash
.venv/Scripts/python.exe experiments/benchmark_av22.py
.venv/Scripts/python.exe experiments/run_ablation.py --av22-archive experiments/av22_20270101T043115751884Z.json
```

## 35. AV-23 / P30 物理量估算、结构化导出与安全联锁

[AV-23 逐帧实测记录](av23_20270101T091805113547Z.json)。在 `102.mp4`（560 × 480）上用 `polyp_best_int8_qdq.onnx` 逐帧运行 Release DLL，CPU 预处理，ORT 2 线程，每帧请求检测，启用启发式轮廓，使用同步 MJPEG，关闭音频，看门狗超时 1000 ms。连续读取 242 帧，有效 164 帧，缺测 78 帧。统计仅含有效帧，同一目标可出现多次，跟踪可能沿用历史轮廓。

| 有效帧统计 | 最小值 | 中位数 | 均值 | 最大值 |
| --- | --- | --- | --- | --- |
| 投影面积 (mm²) | 0.2801 | 9.7305 | 14.0400 | 99.6985 |
| 等效直径 (mm) | 0.5971 | 3.5198 | 3.8267 | 11.2668 |
| 不规则度 (0–1) | 0.2415 | 0.5194 | 0.5372 | 0.8220 |

**测量边界。** 未接入测距传感器，名义工作距离下的物理测量仅为标定近似值。此处采用演示参数 fx = fy = 500 px、主点 (280, 240) px、k1 = −0.08、k2 = 0.01、工作距离 30 mm，未使用实拍镜头标定或病灶尺寸真值。对轮廓做径向去畸变并投影到假设平面，面积为 A，周长为 L，等效直径为 2√(A/π)，不规则度为 1 − 4πA/L²。工作距离翻倍时直径翻倍、面积变为四倍。未指定内参时沿用有效的活检钳比例，缺测显示为 `--`。

**互操作。** `/api/export/dicom-sr-dcm` 输出 Part 10 Comprehensive SR，使用 Explicit VR Little Endian，按 TID 1500 组织测量报告。首个有效帧 #12 的 SR 为 3390 B，含 3 个 NUM 和 UCUM 单位。缺测帧 #0 的 SR 为 2128 B，省略数值组并写明缺测。`/api/export/fhir` 输出 FHIR R4 collection Bundle，含 1 个 Patient、1 个 DiagnosticReport 和 3 个 Observation，缺测使用 `dataAbsentReason`。两种新导出读取当前发布帧。第 48 帧在有效帧后转为缺测，两种导出均未沿用前一有效帧的数值。旧 `/api/export/dicom` 仍提供 Secondary Capture，前端原有 SR JSON 仍可用。校验范围为本项目的二进制结构、资源引用和数值一致性，未做外部标准符合性认证。

**联锁与审计。** P30 为 2560 B，保留 P29 的 2528 B 前缀，健康接口与帧包使用 Schema 30。旁路、处理延迟超出目标或连续三帧严重光学伪影会触发 IEC 62304 相关研究提示，提醒查看原始光学图像。本次联锁 32 帧，旁路 0 帧。该功能未经医疗验证或 IEC 62304 认证。会话链共 30 条记录。`/api/audit/verify` 检查内存中 SHA-256 链。独立 Release 探针对 50,000 条、每条 256 B 载荷测得追加 40,526 条/秒，整链验证 85,713 条/秒。修改副本中间记录的摘要后检出篡改。未外部锚定链头，无法证明持久性或抵御整链重写。

**本地浏览器。** Chrome/159.0.8154.113 单独播放同一视频，在出现读数后暂停，实际下载并解析 SR（3392 B）与 FHIR（2269 B），页面审计校验通过。CDP 记录本机 HTTP 请求 17 次，外部 HTTP(S) / WebSocket 请求 0 次，控制台错误 0 次。浏览器只做交互验证，帧数取自独立 DLL 回放。

```bash
.venv/Scripts/python.exe experiments/benchmark_av23.py
.venv/Scripts/python.exe experiments/run_ablation.py --av23-archive experiments/av23_20270101T091805113547Z.json
```

## 36. AV-24 / P31 多尺度 Frangi 与四序列 FROC、TTFD

[逐帧实测数据](av24_20270101T102221085346Z.json) · [风险与回归双向追溯](../docs/IEC_62304_TRACEABILITY.md)。本项目为公开数据研究原型，未经临床验证或 IEC 62304 认证。VDI 是图像纹理代理，不能用于诊断或推断真实微血管密度。

**回放与 FROC。** LDPolypVideo 四段视频共 614 帧，560×480，25 FPS。`polyp_best_int8_qdq.onnx`，CPU 两线程，逐帧检测。离线评测把看门狗及负载调节目标均设为 1000 ms，逐帧检查无旁路、跳检或降级。每个置信度阈值独立启动原生引擎。只评估 68 个阳性标注帧和 11 个显式阴性帧，另外 535 帧没有标注。每个阳性帧最多匹配一个实测框（IoU ≥ 0.5），所有其他实测框计 FP，排除纯预测框。以下为按帧合并的 FROC 工作点，灵敏度按阳性帧计算，FP/frame 的分母为 79。四段验证视频不能用于估计人群或病灶级灵敏度。

| 序列 | 置信度 | TP/阳性帧 | Sensitivity | FP/标注帧 | FP/frame | 锁定序列数 | TTFD (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all_4 | 0.05 | 34/68 | 0.5000 | 2/79 | 0.0253 | 2 | 640.0 |
| all_4 | 0.15 | 34/68 | 0.5000 | 2/79 | 0.0253 | 2 | 640.0 |
| all_4 | 0.30 | 31/68 | 0.4559 | 2/79 | 0.0253 | 2 | 640.0 |
| all_4 | 0.45 | 23/68 | 0.3382 | 2/79 | 0.0253 | 2 | 3040.0 |
| all_4 | 0.60 | 9/68 | 0.1324 | 0/79 | 0.0000 | 1 | 4800.0 |
| all_4 | 0.75 | 5/68 | 0.0735 | 0/79 | 0.0000 | 1 | 5760.0 |
| all_4 | 0.90 | 0/68 | 0.0000 | 0/79 | 0.0000 | 0 | 缺测 |

**首次稳定检出。** 起点为首个阳性标注帧，终点为同一 ID 连续至少 3 个源帧均有确认观测后，首次在阳性标注帧满足 IoU 条件的时刻。已知阴性、标注不匹配或中断会重置连续计数。未标注帧只提供连续性证据。源帧编号从 0 开始，帧差乘 40 ms。标注间隔 8 帧（320 ms），无法还原精确入镜时间或端到端处理延迟。汇总 TTFD 仅对已锁定序列取均值，未锁定不补零。

逐序列工作点如下，未锁定时 TTFD 为空。

| 序列 | 置信度 | TP/阳性帧 | Sensitivity | FP/标注帧 | FP/frame | 锁定序列数 | TTFD (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 0.05 | 13/20 | 0.6500 | 1/23 | 0.0435 | 1 | 960.0 |
| 102.mp4 | 0.05 | 21/29 | 0.7241 | 1/31 | 0.0323 | 1 | 320.0 |
| 103.mp4 | 0.05 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.05 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |
| 101.mp4 | 0.15 | 13/20 | 0.6500 | 1/23 | 0.0435 | 1 | 960.0 |
| 102.mp4 | 0.15 | 21/29 | 0.7241 | 1/31 | 0.0323 | 1 | 320.0 |
| 103.mp4 | 0.15 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.15 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |
| 101.mp4 | 0.30 | 13/20 | 0.6500 | 1/23 | 0.0435 | 1 | 960.0 |
| 102.mp4 | 0.30 | 18/29 | 0.6207 | 1/31 | 0.0323 | 1 | 320.0 |
| 103.mp4 | 0.30 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.30 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |
| 101.mp4 | 0.45 | 11/20 | 0.5500 | 1/23 | 0.0435 | 1 | 1280.0 |
| 102.mp4 | 0.45 | 12/29 | 0.4138 | 1/31 | 0.0323 | 1 | 4800.0 |
| 103.mp4 | 0.45 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.45 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |
| 101.mp4 | 0.60 | 6/20 | 0.3000 | 0/23 | 0.0000 | 1 | 4800.0 |
| 102.mp4 | 0.60 | 3/29 | 0.1034 | 0/31 | 0.0000 | 0 | 缺测 |
| 103.mp4 | 0.60 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.60 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |
| 101.mp4 | 0.75 | 5/20 | 0.2500 | 0/23 | 0.0000 | 1 | 5760.0 |
| 102.mp4 | 0.75 | 0/29 | 0.0000 | 0/31 | 0.0000 | 0 | 缺测 |
| 103.mp4 | 0.75 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.75 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |
| 101.mp4 | 0.90 | 0/20 | 0.0000 | 0/23 | 0.0000 | 0 | 缺测 |
| 102.mp4 | 0.90 | 0/29 | 0.0000 | 0/31 | 0.0000 | 0 | 缺测 |
| 103.mp4 | 0.90 | 0/13 | 0.0000 | 0/17 | 0.0000 | 0 | 缺测 |
| 117.mp4 | 0.90 | 0/6 | 0.0000 | 0/8 | 0.0000 | 0 | 缺测 |

**默认阈值 0.15 的逐帧定量。** VDI 和算子耗时使用全部有效轮廓帧，独立于稀疏真值。各帧等权，P95 按最近秩计算，耗时包括掩膜生成及 ROI 滤波。异步轮廓更新与系统负载会使复测结果变化。

| 序列 | VDI 有效/总帧 | 缺测帧 | VDI 均值 | Frangi 均值 (ms) | P95 (ms) | 首阳性帧 | 锁定帧 | TTFD (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 61/181 | 120 | 0.368036 | 1.3302 | 3.4037 | 8 | 32 | 960.0 |
| 102.mp4 | 164/242 | 78 | 0.252966 | 1.7870 | 3.4816 | 16 | 24 | 320.0 |
| 103.mp4 | 0/132 | 132 | 缺测 | 缺测 | 缺测 | 32 | 未锁定 | 缺测 |
| 117.mp4 | 7/59 | 52 | 0.009774 | 1.8102 | 2.0517 | 16 | 未锁定 | 缺测 |
| all_4 | 232/614 | 382 | 0.275884 | 1.6676 | 3.4701 | — | — | 640.0 |

**算法及接口。** 原始绿通道上计算尺度归一化高斯 Hessian（σ 为 1、2、3 px），以绝对值较大的特征值为正筛选暗脊。Frangi 取 β=0.5、c=8，逐像素取多尺度最大响应。VDI 为轮廓内响应 ≥ 0.20 的像素占比（0–1），参数是固定研究设置。AVX2 并行求特征值与响应指数，尾部走标量路径。放大镜在 WebGL2 中对局部解码图近似增强，Canvas 回退保留模拟光谱对比度，悬停位置不会改变病灶读数。无物理标定仍可计算 VDI，皱襞、阴影或压缩伪影也可能产生响应。

`RtTelemetryP31` 大小 2576 B，保留 P30 前缀 2560 B，追加 `vascular_density_index` 和 `frangi_roi_ms`。缺测时 ABI 为 −1 和 0，Schema 31 的健康接口与帧包均为 null。驾驶舱与离线 HTML 显示 --。二进制 SR 在 TID 1500 的测量组中使用本地代码 `99RT/VDI` 和 UCUM `1`，缺测时省略 NUM 并明确说明。FHIR R4 的 `vascular-density-index` 观测项缺测时只写 `dataAbsentReason`，有效零值保留。两种导出均为项目子集，仅作互操作实验。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av24.py
.venv/Scripts/python.exe experiments/run_ablation.py --av24-archive experiments/av24_20270101T102221085346Z.json
```

## 37. AV-25 / P32 折皱遮挡记忆与清洁度代理

[逐帧实测归档](av25_20270101T110303839389Z.json)。每格按关闭 / 开启记忆排列。两组均使用 CPU、2 线程、逐帧推理、置信度阈值 0.15、25 fps。同一序列的实测框与清洁度逐帧一致。合计 614 帧，独立事件由 9 个变为 8 个，召回 1 次。

| 序列 | 帧 | 原轨迹 ID 数 | 独立事件 | 召回 | 平均 BBPS 代理 | FP 事件 | 未知 | FP/min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 181 | 3 | 6 / 5 | 0 / 1 | 1.670 / 1.670 | 1 / 1 | 1 / 0 | 8.29 / 8.29 |
| 102.mp4 | 242 | 2 | 2 / 2 | 0 / 0 | 2.244 / 2.244 | 0 / 0 | 0 / 0 | 0.00 / 0.00 |
| 103.mp4 | 132 | 0 | 0 / 0 | 0 / 0 | 2.413 / 2.413 | 0 / 0 | 0 / 0 | 0.00 / 0.00 |
| 117.mp4 | 59 | 1 | 1 / 1 | 0 / 0 | 2.266 / 2.266 | 0 / 0 | 1 / 1 | 0.00 / 0.00 |
| all_4 | 614 | 6 | 9 / 8 | 0 / 1 | 2.113 / 2.113 | 1 / 1 | 2 / 1 | 2.44 / 2.44 |

仅为已确认且实际观测到的轨迹分配会话内编号。连续缺失 8 帧后，关闭组把下一次锁定计为新事件，开启组进入 GHOST_MEMORY。原轨迹 ID 可能在滑行后复用，表中另列去重后的原始 ID 数。每段独立重置，最多保留最近 16 个锚点，按源时间在离场 15 秒后过期。默认缺失阈值 8 帧是工程设定。回归位置、ROI 归一化色彩直方图与尺寸共同匹配，仅在主轨迹取得配对测量时更新直径和 VDI，缺测时保留该编号上次有效值。VDI 可用时参与比较。两次都有标定才比较等效毫米直径，本次未提供标定，采用像素尺寸。虚线框标记历史位置，计时从最后一次实测开始。

每 8 帧有一份标注，包含显式阴性。每个阳性帧只允许最高 IoU 且达到 0.5 的一个实测框命中。按持久编号汇总，覆盖标注帧且从未命中的事件计一次 FP，完全未覆盖标注的事件计为未知。FP/min 为 FP 事件数除以完整视频分钟数，汇总按总时长计算。数据没有跨遮挡身份或折皱真值，召回次数表示算法合并次数，无法验证真实去重准确率。短片与稀疏标注限制了该估计的可靠性。

BBPS Proxy 是基于色彩与清晰度统计的单帧图像清洁度代理。椭圆视野内按可见黏膜比例、未遮挡比例和局部对比度加权到 0–3，低于 1.5 显示提示。均值按帧加权。未进行临床分段评分或临床验证，色调和光照变化会影响结果。

`RtTelemetryP32` 为 4032 B，P31 前缀保持 2576 B。Schema 32 同步输出事件总数、召回次数、BBPS 代理、轨迹编号映射和幽灵锚点。二进制 SR 和 FHIR R4 使用本地代码 `99RT/UNIQUE`、`REID`、`BBPS-PROXY`，报告采用会话计数和当前帧分数。缺测分数在 ABI 中为 −1，在 JSON 中为 null。命令行可用 `--polyp-memory on|off` 和 `--memory-lost-frames 8` 设置。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av25.py
.venv/Scripts/python.exe experiments/run_ablation.py --av25-archive experiments/av25_20270101T110303839389Z.json
```

## 38. AV-26 / P33 OpenIGTLink v3 导航推流

原生 CLI 与 Python Web CLI 默认在播放期间监听本机 `127.0.0.1:18944`。`--igtl-port 0` 关闭推流，`--igtl-port auto` 请求系统分配端口，实际值见 `/api/health` 的 `igtl_port`。直接使用 DLL 或库接口时默认关闭，启动前可用 `rt_engine_configure_igtl` 或 `CppCoreEngine.create(..., igtl_port=-1)` 请求动态端口。仅限本机可信环境，TCP 未加密、无认证，勿用于可识别患者的影像。

```powershell
cpp_engine/build/rt_engine_cli.exe --serve --port 2002 --web-dir web --igtl-port 18944
```

在驾驶舱启动视频后可暂停，在同机 3D Slicer 的 OpenIGTLinkIF 中新建 Client，填写上述地址和端口，连接后恢复播放。查看 `EndoscopeRGB`、`ProbeToRAS` 和 `PolypMemory` 三种设备。可将演示探头模型挂到变换节点下。实测使用独立 Python 客户端，未验证具体 Slicer 版本的渲染与节点导入行为。

- [OpenIGTLink 头结构](https://github.com/openigtlink/OpenIGTLink/blob/master/Source/igtlutil/igtl_header.h)与[消息封装](https://github.com/openigtlink/OpenIGTLink/blob/master/Source/igtlMessageBase.cxx)使用 58 B 通用头（版本 2）、12 B 扩展头和末尾 2 B 空元数据索引。大端编码，CRC-64/ECMA-182 覆盖整个消息体。每帧三包共享消息 ID 和 Unix 32.32 时间戳。
- IMAGE 为单层 RGB8，单位方向，优先采用校准间距，缺测时用名义 50 mm 视场对角线估算。TRANSFORM 的 12 个列序浮点数表示 4×4 齐次矩阵的前三行。平移累加 P28 平滑光流步长（−dx、+dy），绕 Z 轴累加背景旋转，Z 取 `sweep_depth_mm`。该位姿基于视觉光流与名义退镜深度近似映射，未经电磁或光学空间定位仪实测，不提供解剖配准。
- POINT 将实测锁定框中心投影到上述局部坐标系，单位 mm。休眠点沿用最后一次观测的位置，不随当前探头移动。无点时仍发送空列表。参考 [PlusLib 服务端](https://github.com/PlusToolkit/PlusLib/blob/master/src/PlusServer/vtkPlusOpenIGTLinkServer.cxx)，采用独立连接状态。最多 8 个订阅端共享一份编码，每个慢端只保留正在发送及最新候发的一组，积压时可跳帧。
- `RtTelemetryP33` 为 4056 B，保留 P32 全部 4032 B 前缀。`rt_engine_poll_latest_view_p33`、Schema 33、驾驶舱和离线 HTML 展示监听端口、连接数、完整报文数和 TCP 已写字节。报文数按客户端累计，字节数包含短写。离线报告展示最后快照。

| 订阅 | 帧数 | 序列化 µs/帧 | CRC 通过/接收 | 接收字节 | Mbit/s | FPS | 锁定点/休眠点 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 无客户端 | 242 | 0.00 | 0/0 | 0 | 0.00 | 5.320 | 0/0 |
| 1 个客户端 | 242 | 3404.22 | 726/726 | 195271592 | 40.56 | 6.283 | 179/126 |

[本轮原始计时与计数](av26_20270101T120032716295Z.json)。在 `102.mp4` 上按无订阅、单订阅顺序各回放 242 帧，CPU 双线程、INT8 QDQ、逐帧推理、同步 MJPEG、音频关闭。序列化计时含 BGR 转 RGB、封包与 CRC，不含推理、姿态计算和 socket 写入。端到端从首个 step 前计至末帧处理和 TCP 接收均完成，按十进制 Mbit/s 计，独立客户端随后逐包校验。无订阅时未生成报文。单次配对 FPS 变化为 **+18.10%**，受顺序与系统负载影响。点数按逐帧记录累计，同一目标可多次出现。此结果只覆盖本机回放。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av26.py
.venv/Scripts/python.exe experiments/run_ablation.py --av26-archive experiments/av26_20270101T120032716295Z.json
```

## 39. AV-27 / P34 径向照度与肠腔中心

[逐帧实测归档](av27_20270102T024122637210Z.json)。LDPolypVideo `102.mp4`，560×480，`polyp_best_int8_qdq.onnx`，CPU 双线程，阈值 0.15，逐帧推理，同步 MJPEG，关闭音频和导航服务。每组 4 轮 × 242 帧，交替模式并平衡开关先后顺序。先各预热 12 帧，正式轮次各建独立会话，保留每轮首帧。

| 模式 | 光学 | 帧数 | 平均 FPS | P50 ms | P95 ms | P99 ms | P99.9 ms | 准时率 | 光学 ms/帧 | 工作集 Δ MiB | 高置信帧 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 FPS | 关 | 968 | 20.42 | 1802.631 | 7595.672 | 9113.847 | 9457.165 | 1.76% | 0.000 | +21.71 | 0 |
| 30 FPS | 开 | 968 | 20.84 | 1624.454 | 5746.077 | 6850.132 | 7209.228 | 0.52% | 2.295 | +21.26 | 76 |
| AFAP | 关 | 968 | 24.29 | 37.377 | 70.646 | 93.439 | 127.401 | — | 0.000 | +18.63 | 0 |
| AFAP | 开 | 968 | 22.22 | 40.483 | 97.260 | 131.566 | 164.059 | — | 2.152 | +19.92 | 76 |

- 30 FPS 由独立生产线程按单调时钟的绝对时刻投递文件帧序号，保持 FIFO 顺序。关闭与开启时平均输入分别为 30.000 和 30.000 FPS，投递偏迟 P99 分别为 39.716 和 23.532 ms。延迟从计划采集时刻算到同帧 P34 轮询返回，包含迟发与积压。下一节拍前返回计为准时，不跳帧、不重置落后时钟。关闭和开启时消费端启动偏迟的 P99 分别为 9039.239 和 6757.102 ms。回放只覆盖本机文件读取、推理与遥测，不含物理采集、网络和浏览器显示。单独从 step 到轮询返回的 P99 分别为 131.820 和 125.535 ms，持续低于输入速率时，排队使端到端延迟随片长增长。
- AFAP 无休眠，延迟从调用 `step` 到取回 P34。FPS 为每轮帧数除以实耗时间后取算术平均，关闭范围 18.46–29.89，开启范围 13.05–28.35。工作集为每轮进程 RSS 结束减开始的均值，包含缓存和分配器波动，不能据此判断长期泄漏。分位数合并各组帧后线性插值，每组 968 帧，P99.9 接近最大值，受极少数样本影响。开关差异还包含 BGR 预处理路径变化和系统负载，不宜全部归因于 LUT。
- 默认关闭。原生 CLI 或 Python Web CLI 可加 `--optics on --optics-strength 0.7`，也可在驾驶舱切换或 POST `/api/config` 发送 `{"optics_enabled":true,"optics_strength":0.7}`。强度范围 0–1，开启且强度为 0 时只定位。径向增益按归一化半径平方预计算，中心保留亮度余量，边缘增益限幅，已截断的高光无法恢复。校正在光流、推理和地形采样之前执行。`optics_comp_ms` 包含定位与必要的建表。
- 暗连通域重心与邻域梯度法线交点融合，左上角为原点，坐标归一化。置信度达到 0.45 时跟踪，否则平滑回到 (0.5, 0.5)。青色与灰色准星分别表示跟踪与回退。P28 按动态锚点分区，保留会话累计覆盖语义。高置信帧数包含重复回放，不代表定位准确率。肠腔中心与径向照度补偿均为基于图像亮度梯度的二维光学代理，未经内窥镜双目或深度标定板实测，不提供解剖定位或定量深度。
- `RtTelemetryP34` 为 4072 B，完整保留 P33 的 4056 B 前缀。`rt_engine_poll_latest_view_p34`、Schema 34、RTFR 和离线 HTML 同步四项读数。二进制 TID 1500 SR 与 FHIR R4 采用本地 99RT 代码，关闭时不把回退坐标当作测量值。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av27.py
.venv/Scripts/python.exe experiments/run_ablation.py --av27-archive experiments/av27_20270102T024122637210Z.json
```

## 40. AV-28 / P35 工作流阶段与自动留图

[逐帧实测归档](av28_20270102T045815072959Z.json)。LDPolypVideo 四段短视频，560×480、25 FPS，CPU 双线程，`polyp_best_int8_qdq.onnx`，阈值 0.15，每段独立启动原生 DLL，逐帧同步推理，MJPEG，关闭音频、导航与光照补偿。检查阶段是基于运动与光学特征的启发式时序代理，未经完整解剖部位标注验证。四段中未触发冲洗、干预，相应分支仅有合成测试证据。阶段占比不能解释为识别准确率。

| 视频 | 帧 | 推进 % | 退镜 % | 精查 % | 冲洗 % | 干预 % | 切换 | 净退镜 s | 留图 | 全帧均分 | 留图均分 | 相对提升 | 阶段 µs/帧 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 181 | 44.75 | 43.09 | 12.15 | 0.00 | 0.00 | 9 | 2.20 | 7 | 0.7344 | 0.8291 | +12.91% | 0.775 |
| 102.mp4 | 242 | 14.46 | 20.66 | 64.88 | 0.00 | 0.00 | 5 | 1.52 | 3 | 0.7270 | 0.8517 | +17.15% | 1.199 |
| 103.mp4 | 132 | 41.67 | 58.33 | 0.00 | 0.00 | 0.00 | 6 | 2.60 | 2 | 0.6437 | 0.6836 | +6.21% | 0.792 |
| 117.mp4 | 59 | 94.92 | 5.08 | 0.00 | 0.00 | 0.00 | 1 | 0.12 | 2 | 0.5237 | 0.7001 | +33.69% | 0.476 |
| all_4 | 614 | 36.97 | 33.88 | 29.15 | 0.00 | 0.00 | 21 | 6.44 | 14 | 0.6917 | 0.7948 | +14.90% | 0.917 |

- 全局光流扩张表示推进候选，收缩表示退镜候选。使用通过一致性检查的每秒对数缩放，±0.04 内沿用已确认方向。当前帧器械检测、高反光和低速近距高 VDI 依次优先。切换需连续至少 3 帧且驻留满 120 ms。初始为推进，按视频内相邻帧计切换。退镜净时长只累计已确认且方向相符、光流可信、无降质与快速扫查的源帧，每帧至多 1/FPS 秒，丢帧和旁路不补时。
- 异步队列复用原生 Laplacian 方差 L 和反光率 G，评分为 0.45 L/(L+100) + 0.25 (1−G) + 0.15 居中度 + 0.15 置信度。居中度由框中心到画面中心的归一化距离计算，缺少实测锁定框时后两项为零。帧分取该帧实测目标的最高分。每阶段及每个去重病灶独立择优，同帧合并，最多 24 张，满时优先保留阶段代表。队列忙时放弃候选并计数，本次丢弃 0 帧。
- 全帧和留图分别按帧数和不同留图数汇总。相对提升为留图均分除以全帧均分再减一。选图和评估使用同一启发式分数，无法证明诊断收益。耗时只覆盖原生状态机的单次更新，含计时开销，不含已有光流、推理、缩略图编码与 HTTP。
- `RtTelemetryP35` 为 4088 B，完整保留 P34 的 4072 B 前缀。`rt_engine_poll_latest_view_p35`、Schema 35 与实时包提供阶段、有效退镜秒数和留图数。阶段编号 0–4 依次为 `ADVANCEMENT`、`WITHDRAWAL_INSPECTION`、`CLOSEUP_VASCULAR`、`MUCOSAL_WASH`、`INTERVENTION`。留图数随后台处理更新，结束时排空队列。
- `GET /api/photodoc` 返回 `timeline`、评分统计及 `photos`，含阶段、源帧、时间戳、病灶 ID 和 `thumbnail_png_base64`。`POST /api/photodoc/reset` 清空当前画廊与评分，保留时间轴和计时。驾驶舱可预览，Export Summary HTML 内嵌 PNG。二进制 TID 1500 SR 与 FHIR R4 Bundle 以 99RT 本地编码写入数值，以 SR 文本和 DiagnosticReport 扩展记录阶段起点。仅供学习，未做完整标准符合性验证。四角遮蔽无法保证去标识化，分享前需复核。基准归档只保留数值与阶段信息。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av28.py
.venv/Scripts/python.exe experiments/run_ablation.py --av28-archive experiments/av28_20270102T045815072959Z.json
```

## 41. AV-29 / P36 器械交互与定量冻结

[逐帧数值归档](av29_20270102T073151661927Z.json)。InstrumentGuard 默认开启，使用纯 C++ 与已有 OpenCV，无需器械分割权重。金属高光与轴向几何启发式检测，未经真实手术器械像素真值标定。仅供教学研究，不能用于临床避碰或切除决策。

在 `102.mp4` 前 68 帧上，以 FFV1 无损保存同一段渐进伸入序列。第 37–59 帧加入水平金属杆、高光芯线和钳口，随后移除。关闭与开启各独立回放一次。两组取保护开启时的 11 个交互帧，用同一目标接触前最近的有效非低置信实测值（第 41 帧，从 0 计）作为共同基线。最大偏移为有效帧与该基线的最大绝对差，缺测不补零。抑制率为 1 减去开启与关闭时的偏移之比。冻结直接复用基线，零偏移只说明保持功能生效。运动和分割本身也会改变关闭组读数。

| 冻结窗口 | 关闭时最大偏移 | 开启时最大偏移 | 抑制率 | 有效帧 关 / 开 |
| --- | --- | --- | --- | --- |
| 投影面积 mm² | 9.465107 | 0.000000 | 100.00% | 7 / 11 |
| 不规则度 | 0.255923 | 0.000000 | 100.00% | 7 / 11 |
| VDI | 0.659836 | 0.000000 | 100.00% | 7 / 11 |

- 注入检出 23/23 帧，进入干预阶段 23 帧。尖端平均欧氏误差 2.000 px，最大 2.000 px。可测 22 帧，距离 MAE 0.0930 mm，最大 0.1200 mm。参考值由已知注入尖端到同帧输出轮廓的独立点到多边形计算获得。模拟内参 fx = fy = 500 px、主点 (280, 240)、零畸变、工作距离 30 mm。该比较无法衡量真实轮廓、深度或标定误差。
- 合成序列保护器均耗 980.17 µs/帧，整段回放关闭 3.870 s、开启 4.153 s。原生计时覆盖检测、交互判定、测距与基线维护。回放计时含逐帧推理、轮询、健康检查和 EOF 排空，不含启动和生成视频。两次单独回放的耗时差受调度和异步分割影响。
- 原始 LDPolypVideo 按无器械假设统计检出帧占比。四段均为 560×480、25 FPS，`polyp_best_int8_qdq.onnx`，CPU 双线程，阈值 0.15，逐帧推理。初次回放中 `103.mp4` 的弯曲亮带触发过一次误检。下表为增加方向矩形填充率筛选后的同集复测，四段参与调试，不能代表独立测试集性能。

| 原始视频 | 帧数 | 检出帧 | 表观误检率 | 冻结帧 | 保护器 µs/帧 | 回放耗时 s |
| --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 181 | 0 | 0.0000% | 0 | 910.33 | 9.400 |
| 102.mp4 | 242 | 0 | 0.0000% | 0 | 781.53 | 12.651 |
| 103.mp4 | 132 | 0 | 0.0000% | 0 | 749.37 | 5.552 |
| 117.mp4 | 59 | 0 | 0.0000% | 0 | 637.07 | 2.589 |
| all_4 | 614 | 0 | 0.0000% | 0 | 798.70 | 30.193 |

**接口与边界**

- 圆形视野内筛选低饱和亮芯线，检查边缘连通性、长宽比和沿轴高光连续性。可由调用方提供 `InstrumentHead` 接入可选 ONNX 头。暗色、偏色、弯曲、截断和多个器械均可能失检，强反光可能误检。器械在场驱动既有阶段机，连续至少 3 帧且满 120 ms 后进入 `INTERVENTION`（4）。
- 杆身穿过锁定框或尖端接近框边（芯线半宽至少 2 px，另加短边的 10%）立即冻结。框收缩时也检查仍相交的最近无遮挡框。暂停新 ROI 分割和 VDI 计算，复用同锁定 ID 的稳定形态量（含等效直径）和 VDI。无基线按原有缺测规则显示，换锁、换病例及旁路清空。VDI 冻结时 `frangi_roi_ms` 为 0。
- `tool_lesion_distance_mm` 是去径向畸变后在名义工作平面上到闭合轮廓各线段的最小无符号距离。尖端在内部时仍计算至边界的距离。无器械、无实测锁定、无有效配对轮廓或无内参时缺测。分割轮廓沿用已有的 12 帧时效限制。使用 `--camera-fx`、`--camera-fy`、`--camera-cx`、`--camera-cy`、`--camera-dist-k1`、`--camera-dist-k2`、`--working-dist-mm` 配置。
- `RtTelemetryP36` 4112 B 保留 P35 的 4088 B 前缀。`rt_engine_poll_latest_view_p36`、Schema 36 和帧包提供 `tool_present`、`tool_interaction_active`、`tool_tip_x`、`tool_tip_y` 与 `tool_lesion_distance_mm`。坐标按画面宽高归一化，缺测为 ABI −1、JSON null。驾驶舱准星与连线使用同帧投影端点，离线 Export Summary HTML 同步冻结状态。
- 二进制 TID 1500 SR 与 FHIR R4 Bundle 使用 99RT 本地数值编码。SR 省略缺测 NUM 并写入说明，FHIR 使用 `dataAbsentReason`。OpenIGTLink v3 在原 `PolypMemory` POINT 列表追加 `ToolTip`，组名 `Tool/Live/数值mm` 或 `Tool/Frozen/数值mm`，缺测写 `NAmm`，无器械时省略该点。位置沿用图像平面的近似 RAS 变换。此为研究扩展，未做完整标准符合性验证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av29.py
.venv/Scripts/python.exe experiments/run_ablation.py --av29-archive experiments/av29_20270102T073151661927Z.json
```

## 42. AV-30 / P37 管腔覆盖拼图与联合研究表型

[逐帧遥测与关键帧网格](av30_20270102T081509204427Z.json)。管腔拼图与 Paris/NICE 分级均为二维研究代理，未经病理切片金标准或双目几何标定验证。图像亮度梯度、色度和血管纹理不能确定真实隆起高度、黏膜面积或组织学性质。仅用于算法演示。

**四序列成对回放**

| 序列 | Mt | 帧 | 关键帧 | 末帧覆盖率 | Paris 1 / 2 | NICE 1 / 2 / 3 | 缺测 | 拼图 µs/帧 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 关 | 181 | 19 | 58.333% | 6 / 37 | 4 / 21 / 18 | 138 | 1.42 |
| 101.mp4 | 开 | 181 | 19 | 55.787% | 6 / 37 | 4 / 21 / 18 | 138 | 161.63 |
| 102.mp4 | 关 | 242 | 35 | 58.333% | 16 / 61 | 3 / 69 / 5 | 165 | 2.36 |
| 102.mp4 | 开 | 242 | 35 | 57.639% | 16 / 61 | 3 / 69 / 5 | 165 | 210.79 |
| 103.mp4 | 关 | 132 | 21 | 37.500% | 0 / 0 | 0 / 0 / 0 | 132 | 1.46 |
| 103.mp4 | 开 | 132 | 21 | 37.500% | 0 / 0 | 0 / 0 / 0 | 132 | 147.39 |
| 117.mp4 | 关 | 59 | 3 | 8.333% | 0 / 5 | 5 / 0 / 0 | 54 | 1.27 |
| 117.mp4 | 开 | 59 | 3 | 3.704% | 0 / 5 | 5 / 0 / 0 | 54 | 196.16 |
| 四段 | 关 | 614 | 78 | 40.625% | 22 / 103 | 12 / 90 / 23 | 489 | 1.79 |
| 四段 | 开 | 614 | 78 | 38.657% | 22 / 103 | 12 / 90 / 23 | 489 | 181.26 |

每组独立回放 LDPolypVideo 的同一批 614 帧（560×480，25 FPS），使用 `polyp_best_int8_qdq.onnx`、CPU 双线程、检测间隔 1、阈值 0.15。只切换拼图器的 Mt，既有运动质量门控、器械保护与表型计算保持启用。关闭时每个空间关键帧计满一圈。开启后四段末帧覆盖率等权均值变化 -1.97 个百分点。四段合计覆盖格数从 1404 变为 1336，未用真实覆盖标注评估准确率。117.mp4 关闭时取帧 [0, 36, 52]，开启时取帧 [1, 36, 52]（从 0 计）。

四段行的帧数、关键帧和分型计数为求和，覆盖率取各段末帧算术平均。时间为所有帧的原生拼图均耗，包括视野采样、关键帧判断与网格更新，排除检测、分级、网络及渲染。计时和异步轮廓可随调度变化。表型按帧计，含同一目标的重复观察。Mt 开启时 125 帧可分级，缺测不计入任何类别。

**算法与接口**

- 设计参考 [EndoGSLAM](https://github.com/Loping151/EndoGSLAM) 的曝光筛选和稀疏关键帧思路，以及 PICCOLO 和 [deep-learning-colonoscopy](https://github.com/sing-group/deep-learning-colonoscopy) 的形态与表面表型任务。此处不运行 SLAM 或训练分型网络。
- 圆形视野的环带按顺时针划分 36 个扇区。每区 6 条射线、12 个径向采样点，至少 80% 曝光有效且有效点中至少 1/8 有局部纹理。过滤黑边、过曝、严重模糊和冲洗，至少 4 个扇区有效才参与拼图。首个有效帧初始化，随后光流累计弧长增加视野短边的 5% 或名义深度变化 3 mm 才取帧。按相机累计转角反向配准，同格重复观察只计一次。
- 分母固定为 36 × 24 = 864 格。深度每 3 mm 一层，末层合并 ≥69 mm 的尾段。深度沿用光流估计，无法定位真实褶皱或推断全肠检查率。`lumen_grid` 每层一个 36 位整数，最低位对应图像右方。WebGL2 与 Canvas 2D 共用完整快照，支持拖动查看背面，离线 HTML 展开所有扇区。换源或换病例重置拼图。
- 匹配实测主目标与有效轮廓，剔除低置信度读数。轮廓内外均值亮度差的绝对值加一半内部平均梯度，达到 24 记 Paris 1（0-Ip/Is），否则记 2（0-IIa）。Frangi VDI 加两倍归一化红蓝色度差（加项上限 0.30），按 0.15、0.45 两个阈值分为 NICE 1、2、3。均为启发式阈值。`tool_interaction_active` 时保持同一目标最近的有效分级，无基线则缺测。旧版 NBI `nice_type` 独立保留。
- `RtTelemetryP37` 为 4128 B，保留 P36 的 4112 B 前缀。`rt_engine_poll_latest_view_p37`、Schema 37 健康接口与帧包输出 `lumen_coverage_pct`、`lumen_keyframes_count`、`paris_class_code`、`nice_class_code`。表型缺测使用 ABI 0、JSON null、页面 --。
- DICOM TID 1500 SR 和 FHIR R4 Bundle 使用 99RT 本地研究编码，表型缺测分别写空 Measured Value Sequence 加 Numeric Value Qualifier（NO-PHENOTYPE）和 `dataAbsentReason`。OpenIGTLink v3 的 `ProbeToRAS` TRANSFORM 元数据使用同名 ASCII 键，缺测为文本 `null`。已做本项目读回核对，未做完整标准符合性验证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av30.py
.venv/Scripts/python.exe experiments/run_ablation.py --av30-archive experiments/av30_20270102T081509204427Z.json
node tests/av29_playwright.cjs
# 可选，已有 Node Playwright 时用它启动本地 Chromium，沿用原 CDP 断言
$env:RT_TEST_PLAYWRIGHT = "1"
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

## 43. AV-31 / P38 镜面高光漫反射修复

[逐帧实测与误差统计](av31_20270102T094150930841Z.json)。镜面高光漫反射修复是基于有效邻域插值的实时几何代理，无法还原大面积饱和截断下的真实黏膜细节。仅用于算法演示，不能据此判断病理性质或真实血管密度。

**合成高光对照**

| 修复 | 帧 | 注入区 PSNR (dB) | 整帧 PSNR (dB) | 新增 Frangi 强响应像素 | LK 离群 / 参考 | 均耗 / P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 关 | 242 | 4.996 | 29.565 | 290612 | 11996 / 13319 | 0.000 / 0.000 |
| 开 | 242 | 14.111 | 37.670 | 165931 | 6984 / 13319 | 1.437 / 2.631 |

在 102.mp4 全部 242 帧上注入三处移动椭圆白斑与两层晕圈，保留注入前图像作配对参考，不再编码。按所有通道的总平方误差计算 PSNR。注入区（含晕圈）变化 +9.12 dB，整帧变化 +8.11 dB。原帧仍可能有天然反光，整帧误差也计入注入区以外的修复。

在注入区向外扩展 6 px 的范围内，参考 Frangi 响应低于 0.20、处理后达到 0.20 的像素计为新增强响应，数量变化 -42.90%。在前一原帧的相同范围内取最多 100 个角点，按相邻原帧 LK 成功跟踪的点配对，跟踪失败或与参考终点相差超过 3 px 计为离群，数量变化 -41.78%。两项均为注入扰动对照，参考光流也有估计误差。

**天然反光与视野 VDI**

| 原片 | 帧 | 累计修复像素 | 像素/帧 | 视野 VDI 均值（关 / 开） | 相邻帧平均绝对差（关 / 开） | 均耗 / P95 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 181 | 114711 | 633.76 | 0.180899 / 0.179482 | 0.0131230 / 0.0133308 | 1.138 / 2.239 |
| 102.mp4 | 242 | 34495 | 142.54 | 0.135968 / 0.135746 | 0.0114778 / 0.0114292 | 0.713 / 1.415 |
| 103.mp4 | 132 | 90871 | 688.42 | 0.268565 / 0.268057 | 0.0140908 / 0.0142230 | 1.543 / 4.946 |
| 117.mp4 | 59 | 10249 | 173.71 | 0.016835 / 0.016782 | 0.0039915 / 0.0039927 | 0.690 / 2.441 |
| 四段 | 614 | 250326 | 407.70 | 0.166272 / 0.165652 | 0.0118126 / 0.0118832 | 1.015 / 2.611 |

LDPolypVideo 四段共 614 帧，560×480，25 FPS。开关两支使用相同的解码帧，调用原生 `VesselnessAnalyzer`，在固定内接圆内计算 Frangi 强响应面积占比，避免轮廓切换影响配对。此处的视野 VDI 与驾驶舱的病灶轮廓内 VDI 取样范围不同。按每段内部的 610 对相邻帧合并计算，平均绝对差相对变化 +0.60%。各段变化方向不同，不能据此认定天然视频的 VDI 稳定性普遍改善。原片无高光像素真值，计数只表示实际改写量。

时间取 CPU AVX2 单线程原生修复器的墙钟时间，含掩码、插值、输出及光流灰度修补，排除解码、Frangi、LK 和传输。P95 取全组帧耗时的最近秩。关闭时绕过算子，计 0。逐帧统计不跨视频拼接光流。

**实现与接口**

- 根据 Endoscopic-Artifact-Inpainting 和 UnReflectAnything 的高光分离与修复思路独立实现。未使用预训练修复网络。内接圆内 BGR 最大值至少 236 且极差不超过 32 视为核心。仅向相邻高亮低色差像素羽化 2 px。沿八个方向各搜索最多 32 步，亮度按距离倒数、色差按距离平方倒数加权。有效方向少于三个时保留原值，核心超过全幅三分之一时保留整帧。
- `--specular-restore on|off` 默认开启。原图供检测、曝光质量、器械识别及拼图筛选使用。修复图进入光流、Frangi 和显示链。未注释的原始 BGR 借用视图仍保留原图。发生旁路时显示原图，修复读数归零。
- `RtTelemetryP38` 为 4144 B，保留 P37 的 4128 B 前缀。`rt_engine_poll_latest_view_p38`、Schema 38 健康接口及帧包发布 `specular_restore_active`、`specular_restored_pixels`、`specular_restore_ms`。向 `POST /api/config` 发送 `{"specular_restore":false}` 或 `{"specular_restore":true}` 可在下一帧切换。健康字段 `specular_restore` 表示请求状态，暂停时已发布帧的读数保持不变。
- 光学区的 Specular Restore 开关可用于对比。Export Summary HTML 保存当前帧状态、像素数与耗时。DICOM TID 1500 SR 与 FHIR R4 按 99RT 本地研究编码 SPEC-ACTIVE、SPEC-PIXELS、SPEC-MS 导出，已做项目内读回核验，未做完整标准符合性认证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av31.py
.venv/Scripts/python.exe experiments/run_ablation.py --av31-archive experiments/av31_20270102T094150930841Z.json
node tests/av29_playwright.cjs
```

## 44. AV-32 / P39 边界不确定性与尺寸分档

[逐帧记录与注入轮廓](av32_20270102T105654597595Z.json)。边界不确定性和 5 mm / 10 mm 尺寸分档是基于名义工作距离与二维图像梯度的研究代理，未经实体标定尺或离体病理测量验证。 分档只描述尺寸，不能据此判断病理风险。半宽是启发式误差带，没有统计置信水平。

**四段原片**

| 原片 | 帧 | 有效 | 评分均值 / P95 | 半宽 P05 / 中位 / P95 (mm) | 缺测 / <5 / 5–<10 / ≥10 mm | 均耗 / P95 (µs) |
| --- | --- | --- | --- | --- | --- | --- |
| 101.mp4 | 181 | 38 | 0.5462 / 0.6758 | 0.1218 / 0.1430 / 0.1719 | 143 / 28 / 10 / 0 | 10.31 / 55.90 |
| 102.mp4 | 242 | 165 | 0.6217 / 0.7647 | 0.1208 / 0.1680 / 0.1906 | 77 / 134 / 29 / 2 | 29.38 / 71.90 |
| 103.mp4 | 132 | 0 | — / — | — / — / — | 132 / 0 / 0 / 0 | 0.10 / 0.10 |
| 117.mp4 | 59 | 7 | 0.6884 / 0.7044 | 0.1647 / 0.1759 / 0.1779 | 52 / 7 / 0 / 0 | 5.77 / 47.00 |
| 四段 | 614 | 210 | 0.6103 / 0.7610 | 0.1211 / 0.1655 / 0.1898 | 404 / 169 / 39 / 2 | 15.19 / 65.60 |

LDPolypVideo 共 614 帧，560×480、25 FPS，CPU 两线程，每帧检测，置信度阈值 0.15。沿用 AV-29 名义参数，焦距 500 px、主点 (280, 240)、径向畸变系数为零、工作距离 30 mm。均值与分位数按有效帧合并，P05、P95 取最近秩。共 210 帧可用，404 帧缺测。缺测表示没有可用于该读数的配对观测，不能推断病灶不存在。耗时为原生估计器墙钟时间，计入缺测快速返回，排除解码、检测、轮廓细化和传输。

**局部边缘模糊与阴影抖动**

| 102.mp4 对照 | 共同有效帧 / 相邻帧对 | 平均评分 | 半宽中位数 (mm) | 中心位移标准差 (px) |
| --- | --- | --- | --- | --- |
| 原片，自适应 | 61 / 37 | 0.5773 | 0.1435 | 7.0176 |
| 注入，固定 R | 61 / 37 | 0.6920 | 0.1763 | 10.2186 |
| 注入，自适应 R | 61 / 37 | 0.6845 | 0.1730 | 6.6273 |

在 102.mp4 的 242 帧中，按原片的 165 个有效轮廓，在两侧各约 13 px 的窄带内施加 σ=5 px 高斯模糊及左右交替阴影，边界羽化后以 FFV1 无损保存。固定与自适应分支读取同一注入视频，只切换边界噪声倍率。固定分支沿用原有框尺度与置信度噪声模型。

三支均有有效测量、未冻结且两个注入中心分别距原片中心不超过 40 px 时纳入对照。仅使用各支内部轨迹 ID 均连续的相邻帧对。抖动按 sqrt(Var(Δx) + Var(Δy)) 计算，采用总体方差。注入后自适应分支评分相对原片变化 +0.1072，相对固定分支的抖动抑制率为 35.15%。位移包含真实运动，筛选排除了失配与断轨。该结果不衡量定位精度、召回率或其他视频上的抑制率。

**实现和读数**

- 参照 UACANet 与 BDG-Net 关注边界模糊区域的思路，独立实现 C++ 窄带采样。沿配对轮廓法向在 ±1 和 ±4 px 处双线性采样，按边长合并亮度与色差对比、局部锐度及高亮低色差残留。评分范围 0–1。半宽取 (0.5 + 3.5 × 评分) px，按同一轮廓的物理等效直径与像素等效直径之比换算。
- 当前帧先关联、再细化轮廓。同一主轨迹下一次关联门控与四状态卡尔曼更新使用相同倍率 1 + 15 × max(0, (评分 − 0.20) / 0.80)²。缺测和低分保留基础噪声。交互遮挡期间维持同一轨迹上一次可靠读数，换轨和重启清空。
- 尺寸编码 0 缺测、1 Diminutive（<5 mm）、2 Small（5 至不足 10 mm）、3 Large（≥10 mm）。区间跨阈值时按中心值编码并明确提示。在没有有效尺度时保留图像评分，毫米半宽为 −1，分档为 0。无有效轮廓时两项连续量均为 −1。
- `RtTelemetryP39` 为 4160 B，保留 P38 的 4144 B 前缀。`rt_engine_poll_latest_view_p39`、Schema 39 健康接口、帧包及 OpenIGTLink TRANSFORM 元数据提供 `boundary_uncertainty_score`、`contour_uncertainty_mm`、`size_risk_tier`。DICOM TID 1500 SR 与 FHIR R4 使用 99RT 本地研究编码 BND-SCORE、BND-HALF、SIZE-TIER。缺测在 SR 中使用空数值序列和限定码，在 FHIR 中使用 `dataAbsentReason`。已做项目内读回核验，未经完整标准符合性认证。
- 驾驶舱用紫色半透明带表示评分，显示宽度随分数变化。尺寸区间、分档和冻结状态同步写入离线 Export Summary HTML。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av32.py
.venv/Scripts/python.exe experiments/run_ablation.py --av32-archive experiments/av32_20270102T105654597595Z.json
node tests/av29_playwright.cjs
```

## 45. AV-33 / P40 光度校准、管腔约束与离线归档

[逐帧轨迹和打包耗时](av33_20270102T114555200164Z.json)。向心阻尼是名义管腔几何约束代理，未经真实电磁或光学空间定位仪标定。 偏心距表示探头横向位置到虚拟轴线的距离。该读数受算法约束，不能用来估算真实定位误差或声称临床精度。

**成对回放**

LDPolypVideo 四段视频每组 614 帧，560×480、25 FPS、CPU 双线程、INT8、每帧检测，阈值 0.15。每段单独归零。箭头左侧关闭向心阻尼，右侧开启。两组都做相同光度校准，并开启 P34 中心测量，亮度补偿强度为零。

| 原片 | 帧 | 末帧偏心距 (mm) | 峰值 (mm) | 平均增益 | 计算耗时 (µs/帧) | 阻尼次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 101.mp4 | 181 | 6.2867 → 0.7257 | 14.7685 → 3.5089 | 0.996353 | 73.67 → 67.50 | 145 |
| 102.mp4 | 242 | 4.8644 → 1.8552 | 15.6455 → 4.6217 | 0.999839 | 80.92 → 88.57 | 214 |
| 103.mp4 | 132 | 15.5189 → 2.8325 | 15.5668 → 4.1638 | 1.001509 | 90.87 → 113.45 | 124 |
| 117.mp4 | 59 | 1.9790 → 1.6613 | 1.9790 → 1.6613 | 0.999603 | 110.33 → 105.32 | 16 |

计算耗时为圆形视野采样、必要时灰度变换和位姿更新的原生墙钟时间，排除 LK 求解、P34 中心检测、模型推理和传输。两组各单次顺序回放，耗时受调度影响。176 帧应用非单位增益，65 帧的 P34 中心置信度达到 0.45。两组只隔离阻尼影响，不能从该对照单独估计光度校准的收益。

**观测与接口**

- 参考 [CoIVO](https://github.com/HNUicda/CoIVO) 与 [SimCol-Entry](https://github.com/ESandML/SimCol-Entry) 的研究方向，独立实现帧间亮度校准和名义管腔约束。相邻帧在视野内切圆采样，剔除灰度低于 17 或达到 240 的像素，以前帧与当前帧比值的中位数估计增益。增益限制在 0.5 至 2，样本不足 64 或接近单位增益时保留原图。仅全局 LK 读取校正灰度，历史帧保留原值。
- 横向积分复用有效扫查位移与原有尺度，缺少标定时使用每视野对角线 50 mm 的名义值。1 mm 内自由移动，超出后按距离增加回拉系数，最大 0.35，外半径限于 12 mm。P34 中心可信时移动弹性平衡点，否则回到轴心。退镜深度沿用已有估算。OpenIGTLink TRANSFORM 和驾驶舱轨迹共用绝对横向坐标。
- `RtTelemetryP40` 为 4176 B，前 4160 B 保留 P39。`rt_engine_poll_latest_view_p40` 追加 `odom_lcc_gain`、`odom_radial_offset_mm`、`odom_damped_steps`、`clinical_bundle_exports`。Schema 40 健康接口与帧包另含 `odom_x_mm`、`odom_y_mm` 和 `odom_compute_ns`。

**原生归档**

`GET /api/export/bundle` 返回 `application/zip`，使用内存 ZIP32 STORE 与已有 CRC32。`102.mp4` 末帧经 FastAPI TestClient 预热 1 次，再测 10 次，平均 18.968 ms、33874.3 bytes，范围 32454 至 35309 bytes。计时涵盖进程内 HTTP 请求、序列化和审计记录，解压校验单独执行。审计记录随导出增长，包大小也会变化。

归档包含 `report_tid1500.dcm`、`fhir_bundle.json`、`audit_chain.json`、`photodoc_manifest.json` 和 `clinical_summary.html`。每次读回复核五项 CRC、DICOM Part 10 与 FHIR 内容一致性、留图摘要、离线报告、SHA-256 链和另外四项成员摘要。审计链取自导出前快照，生成后记录本次 ZIP 的摘要。包内摘要用于一致性核对，未提供外部签名。仅做项目内读回，未经完整标准符合性认证。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av33.py
.venv/Scripts/python.exe experiments/run_ablation.py --av33-archive experiments/av33_20270102T114555200164Z.json
node tests/av29_playwright.cjs
```

## 46. AV-34 / P41 安全优先双阈值多病灶追踪

[逐帧观测、配对计时与输入摘要](av34_20270102T123007164674Z.json)。表中箭头均表示关闭 → 开启 Safety-First。低阈值关联可改善微小目标连续性，也可能引入短时低置信度候选波动，需结合时间持续性滤波综合判读。

**原始四段视频。** CPU 双线程、INT8 QDQ、560 × 480、25 FPS、检测间隔 1，检测置信度下限 0.15。每段原片各跑两次，交替先后顺序。有效追踪帧要求至少一个 P41 实测框，排除仅预测帧。挽救按低分关联成功的目标帧累加，同一目标可以重复计入。

| 原片 | 帧 | 有效追踪帧 | 覆盖率 | 增量 (百分点) | 挽救目标帧 | 平均匹配 IoU | 关联耗时 (µs/帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 101.mp4 | 181 | 96 → 109 | 53.04% → 60.22% | +7.18 | 13 | 0.852 → 0.840 | 1.6309 → 1.3315 |
| 102.mp4 | 242 | 95 → 128 | 39.26% → 52.89% | +13.64 | 33 | 0.793 → 0.789 | 1.0525 → 1.1529 |
| 103.mp4 | 132 | 2 → 3 | 1.52% → 2.27% | +0.76 | 1 | 无匹配 → 0.685 | 1.3106 → 0.8167 |
| 117.mp4 | 59 | 14 → 16 | 23.73% → 27.12% | +3.39 | 2 | 0.719 → 0.763 | 1.0458 → 1.0424 |
| 合计 | 614 | 207 → 256 | 33.71% → 41.69% | +7.98 | 49 | 0.819 → 0.810 | 1.2779 → 1.1226 |

按有效视野复核，49 次挽救中有 49 次符合面积 <4% 条件，其余 0 次仅满足短时模糊条件。平均 IoU 是关联前后两个实测框的交并比，按成功匹配次数加权，首帧新建不参与。耗时为 C++ 关联器内部逐帧计时的算术平均，排除推理、解码和网络。单次成对回放不能证明耗时优势。覆盖率没有使用病理或逐帧真实标签，不能解释为召回率、诊断准确率或新增独立病灶数。

**102.mp4 检测框注入。** 在每帧原始高分框旁加入一个移动的 16 × 16 微小框，每 12 帧先 5 帧 0.83，再 7 帧 0.32。两组共用输入和 C++ 关联器。以 IoU ≥ 0.5 确认注入目标，ID 变化比较相邻两次命中，包含断轨后重现。注入发生在检测后，仅考察关联连续性。

| 模式 | 命中帧 | 目标覆盖率 | ID 变化 | 挽救目标帧 | 同帧至少两个目标 |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 102/242 | 42.15% | 20 | 0 | 41 |
| on | 242/242 | 100.00% | 0 | 140 | 95 |

设计参考 [foroughm423/polyp-detection-safety-first](https://github.com/foroughm423/polyp-detection-safety-first) 的双阈值防漏检思路。以下为本项目的实现和口径。

- `SafetyFirstMultiTracker` 最多维护 8 条轨迹。按 IoU 从大到小一对一匹配，先用 ≥0.45 的框（IoU ≥0.20），再用 [0.25, 0.45) 的框（IoU ≥0.30）续接未匹配轨迹。低分框不能建轨。框与有效视野相交的面积严格小于视野的 4% 时可持续续接，其他框仅在模糊主导时最多连续续接两帧。两次观测源帧号差超过 3 时原 ID 失效。
- `--safety-first on|off` 默认 on。两种服务均接受 `POST /api/config` 的 `{"safety_first":false}` 或 on/off 字符串。Schema 41 的 `safety_first` 表示请求状态，`safety_first_active` 表示当前帧模式。启停不清零累计值，新会话或病例切换重置。上游置信度过滤和质量衰减仍生效。
- `RtTelemetryP41` 为 4192 B。保留 P8–P40 的 ABI，`rt_engine_poll_latest_view_p41` 在 4176 B 前缀后追加 `safety_first_active`、`active_lesion_count`、`small_lesion_rescued_count` 和零值 `tracker_reserved`。健康接口和帧包另含 `active_lesions`、`multi_tracker_mean_iou`、`multi_tracker_matches` 和 `multi_tracker_ns`。
- 主锁定与测量继续使用光流追踪器。次级框以虚线和独立 L 编号显示，LOW 表示低分续接。离线 HTML、研究用二进制 DICOM TID 1500 SR（99RT 文本项）及 FHIR R4 Bundle（DiagnosticReport 扩展）记录模式、活跃数和累计挽救目标帧。该演示仅用于算法学习。

构建 Release 并保留本地模型与测试视频后，可复跑基准。第二条命令重复发布现有归档时保留原有记录，发布新一次测量时换成新生成的文件名。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av34.py
.venv/Scripts/python.exe experiments/run_ablation.py --av34-archive experiments/av34_20270102T123007164674Z.json
```

## Engineering Limits

- Absolute latency results are host-dependent workstation measurements and were not collected under a hard real-time scheduler.
- Ring scheduling intentionally processes fewer frames than the source; the stale-drop rate is an explicit freshness trade-off.
- The validation mAP@50 uses the local LDPolypVideo-derived validation split and is not a clinical result.
- `tracemalloc` does not measure native library allocations. Process RSS and provider-specific memory behavior need separate profiling.
- Only four short test videos were used; the report does not establish clinical validity or generalization.
