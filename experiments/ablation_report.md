# Endoscope RT Engine Ablation Report

The report retains the architecture and tracking baselines and refreshes the native ring and quantization measurements. The four-video comparison uses `101.mp4`, `102.mp4`, `103.mp4`, and `117.mp4` sequentially, for 614 source frames.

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

## 3. Cross-Frame Tracking Ablation

| Strategy | Frames | ID Switches | Filtered transient noise (<3 frames) | Valid trajectory coverage (%) |
| --- | ---: | ---: | ---: | ---: |
| Detection only (frame-local temporary IDs) | 614 | 399 | 0 | 0.000 |
| Detection + PolypTrackerAnalyzer (ByteTrack) | 614 | 4 | 8 | 64.495 |

Tracking rows use `PolypTrackerAnalyzer` with `HIGH_CONF=0.45`, `LOW_CONF=0.15`, `MIN_HITS=3`, and `MAX_AGE=15`, evaluated sequentially on every source frame without ring-buffer frame dropping. Replacing frame-local detection IDs with ByteTrack association reduced ID switches from 399 to 4. The tracker allocated 15 IDs, confirmed 7 tracks, and filtered 8 short-lived IDs.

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

`rt_engine_cli.exe` accepts `--ep auto|cpu|openvino|dml`. Auto probes OpenVINO, DirectML, and CPU in that order and safely falls back to CPU when a provider is unavailable or session creation fails. The measured host exposed only `CPUExecutionProvider`, so `active_ep=CPUExecutionProvider` for all eight processes. Each process reported `io_binding=1` and `io_binding_fallback=0`. The input and output buffers are 64-byte aligned and bound to preallocated `Ort::Value` tensors; the implementation falls back to standard `session.Run` if an execution provider rejects prebound output.

## 6. Right-frame packing and WebSocket transfer

Run `.venv\Scripts\python.exe experiments\benchmark_rtfr.py` from the repository root with the Release DLL. The test uses `102.mp4` (560 x 480), Static QDQ INT8, `CPUExecutionProvider` and JPEG quality 75. Each of three sequential runs discards the first 10 of 242 frames, leaving 232 pairs per run. The 696 pairs cover 232 distinct frame indices. All paired JPEGs were byte-identical, averaging 33,719.5 bytes.

| Method | Mean pack (ms) | Median pack (ms) | Mean JPEG (ms) | Mean other (ms) | Message (B) | WebSocket (B) | WebSocket (KB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python JPEG + Base64 JSON | 3.912 | 3.865 | 2.083 | 1.829 | 49,972.7 | 49,976.8 | 49.977 |
| C++ JPEG + RTFR | 11.782 | 10.716 | 11.258 | 0.524 | 38,905.9 | 38,909.9 | 38.910 |

Each pair uses the same unannotated BGR frame and telemetry. Python times `cv2.imencode`, Base64, compact JSON and UTF-8 encoding. C++ `pack_ms` includes `cv::imencode`, header formatting and the final JPEG copy. Other time is total minus JPEG. Decode, inference, tracking, overlay drawing, replay and browser work are outside the timer. Per-run mean pack times were 3.530, 4.016, 4.190 ms for Python and 9.872, 13.495, 11.980 ms for C++.

The benchmark replays text and binary messages on a loopback WebSocket with compression disabled. It verifies each message and counts server-to-client socket bytes including WebSocket framing, excluding the handshake, lower-layer headers, controls and the left feed. KB is 1,000 bytes. RTFR reduced mean message size by 22.15% and WebSocket bytes by 22.14% at equal frame count. The UI's roughly 25% saving compares only JPEG with its Base64 representation.

Mean total packing time increased by 201.19% on this host. Less time spent on serialization did not offset the slower native JPEG encode. The C++ OpenCV 4.10.0 and Python OpenCV 4.14.0 builds differ, and the host was under load. These results measure the installed paths, not language speed or end-to-end playback latency.

## Engineering Limits

- Absolute latency results are host-dependent workstation measurements and were not collected under a hard real-time scheduler.
- Ring scheduling intentionally processes fewer frames than the source; the stale-drop rate is an explicit freshness trade-off.
- The validation mAP@50 uses the local LDPolypVideo-derived validation split and is not a clinical result.
- `tracemalloc` does not measure native library allocations. Process RSS and provider-specific memory behavior need separate profiling.
- Only four short test videos were used; the report does not establish clinical validity or generalization.
