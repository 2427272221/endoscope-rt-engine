# Endoscope RT Engine

面向内镜视频的实时息肉检测、跨帧追踪与 CPU 边缘推理演示。项目基于公开的 LDPolypVideo 数据集，服务于计算机考研复试中的工程实践练习，不是医疗器械软件，也不构成临床验证结果。

项目的核心问题是：当视频采集速度高于 CPU 单帧推理服务速度时，无界 FIFO 会让旧帧持续排队，用户看到的画面越来越陈旧；单帧检测又缺少稳定的跨帧身份，容易产生 ID 抖动和短时噪声。项目用 C++20 原生流水线、Python 控制服务、覆盖式环形缓冲区和 ByteTrack 风格追踪器演示这组取舍。

## 1. 工程目标与实现要点

- 用有界的覆盖式缓冲区优先保证画面新鲜度：新帧到达满槽位时覆盖最旧帧，而不是无限积压。
- 用 ByteTrack 风格的 `PolypTrackerAnalyzer` 关联检测框，维护稳定目标 ID、轨迹、卡尔曼预测、低置信度保持和短时噪声过滤。
- 保留 Python/ONNX Runtime 路径作为易读基线，并接入 C++20 `rt_core.dll` 作为原生三线程路径。
- C++ CLI 支持 `--ep auto|cpu|openvino|dml`，`auto` 按 OpenVINO、DirectML、CPU 探测并在会话创建失败时安全回退，输出实际 `active_ep`。
- C++ 推理热循环优先使用 `Ort::IoBinding` 绑定 64 字节对齐的预分配输入和输出张量；特定 EP 不接受预绑定输出时回退到标准 `session.Run`，并记录回退状态。
- C++ 侧通过 C ABI 暴露控制、遥测、追踪结构、光流向量和借用式 BGR 帧视图；Python bridge 使用 `ctypes` 读取借用帧，不额外复制像素。
- Web 控制台使用本地原生 HTML5、CSS3、Vanilla JS 和 `<canvas>`，提供引擎切换、暂停、单步、重置、分阶段耗时瀑布条、FOV/背景光流/卡尔曼预测图层开关、追踪事件流和 `Export Summary HTML`。

## 2. C++20 + Python 混合流水线

Python 进程负责 FastAPI、WebSocket、浏览器控制和基线对照；右侧 C++20 引擎负责解码、质量评估、推理、后处理和追踪。原生路径用三个工作线程与两个容量受限的 SPSC 覆盖环形缓冲区连接，满载时丢弃陈旧工作，而不是阻塞整条链路。

```text
                           browser: localhost:2001 or :1001
                                          |
                              FastAPI + WebSocket (Python)
                                          |
          +-------------------------------+-------------------------------+
          |                                                               |
          | baseline: Python FIFO                                  right: C++20 rt_core.dll
          |                                                               |
          |  capture -> unbounded FIFO -> ORT -> result                 C ABI control
          |             -> ByteTrack / metrics                              |
          |                                                               v
          |                                                    +-----------------------+
          |                                                    | T0 decode + quality   |
          |                                                    | cv::VideoCapture      |
          |                                                    +----------+------------+
          |                                                               |
          |                             input_ring: Lock-Free SPSC, cap=4|
          |                             newest publish overwrites oldest  |
          |                                                               v
          |                                                    +-----------------------+
          |                                                    | T1 AVX2 preprocess    |
          |                                                    | ORT inference + IoBinding |
          |                                                    +----------+------------+
          |                                                               |
          |                            output_ring: Lock-Free SPSC, cap=4|
          |                            newest result replaces stale result |
          |                                                               v
          |                                                    +-----------------------+
          |                                                    | T2 decode + tracker   |
          |                                                    | optical flow/Kalman   |
          |                                                    | telemetry + frame    |
          |                                                    +----------+------------+
          |                                                               |
          +------------------------------ WebSocket snapshot -------------+
                                          |
                            borrowed BGR view + JSON telemetry
                                          |
                              canvas overlay / charts / events
```

C++ `rt_engine_start()` 之后默认暂停。连续播放必须紧接着调用 `rt_engine_resume()`；暂停状态下 `rt_engine_step()` 等待并完成一帧，视频结束时返回 `RT_RC_ENDED`。`rt_engine_poll_latest_view()` 返回 `RT_RC_NEW_FRAME` 表示有新帧，返回 `RT_RC_OK` 表示当前没有新快照。

Python 侧关键实现位于 `engine/pipeline.py`、`engine/ring_buffer.py`、`engine/tracker_analyzer.py`、`engine/cpp_bridge.py` 和 `engine/web_server.py`；C++ 侧位于 `cpp_engine/include/` 与 `cpp_engine/src/`。

## 3. 四维消融实验实测结果

以下表格直接对齐 `experiments/ablation_report.md` 和 `experiments/ablation_summary.csv`。调度数据来自本轮四段测试视频 `101.mp4`、`102.mp4`、`103.mp4`、`117.mp4`；量化数据来自记录的 CPU 基准；追踪数据使用全部 614 个源帧。

### 3.1 调度架构消融

| Architecture | Captured / Results | Effective FPS | Avg E2E (ms) | P95 (ms) | P99 (ms) | Max (ms) | Stale drop (%) | Python peak increment (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial Baseline | 614 / 614 | 3.912 | 231.320 | 501.994 | 806.144 | 1564.174 | 0.000 | 7.790 |
| Multi-Thread FIFO Queue | 614 / 614 | 3.584 | 20177.933 | 57381.195 | 70713.740 | 71878.598 | 0.000 | 156.244 |
| Multi-Thread Overwrite Ring | 614 / 98 | 3.503 | 314.424 | 603.411 | 752.702 | 781.589 | 84.039 | 13.764 |
| C++20 Bounded FIFO | 614 / 614 | 6.872 | 851.010 | 1347.419 | 1747.328 | 1992.533 | 0.000 | N/A |
| C++20 Lock-Free Ring, FP32 refreshed run | 614 / 168 | 6.382 | 179.985 | 353.378 | 443.971 | 467.562 | 72.638 | N/A |
| Stage-1 serial reference (RT-DETR-L, 117.mp4 only) | 59 / 59 | 0.164 | 6101.259 | 16278.111 | 19965.152 | 20928.260 | 0.000 | not recorded |

定义：有效 FPS 为结果数除以各视频从首次采集到末次推理完成的时间跨度之和；E2E freshness latency 是采集时间到推理完成时间，不包含离线可视化；陈旧帧丢弃率为 `(captured - results) / captured * 100`。Python 峰值只统计 `tracemalloc`，不包含 C++ 原生分配和进程 RSS。Stage-1 使用不同的 RT-DETR-L 检测器，只作来源记录。

本轮 Python FIFO 平均 E2E 为 20177.933 ms，环形缓冲区为 314.424 ms，平均降低 98.44%；P99 从 70713.740 ms 降到 752.702 ms，降低 98.94%。刷新后的 C++20 FP32 Lock-Free Ring 平均 freshness 为 179.985 ms，输入覆盖/跳过计数为 `85 / 358`，输出覆盖/跳过计数为 `0 / 3`。

### 3.2 推理引擎与量化策略消融

| Model Variant | Frames | Avg Latency (ms) | P99 Latency (ms) | FPS | Val mAP@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 49 | 284.454 | 548.831 | 3.516 | 0.534372 |
| ONNX FP32 | 49 | 67.925 | 122.432 | 14.722 | 0.525502 |
| ONNX INT8 | 49 | 956.691 | 1709.667 | 1.045 | 0.474920 |
| ONNX Static QDQ INT8 | 49 | 58.857 | 81.368 | 16.990 | 0.505863 |

单视频基准使用 CPU、416 输入尺寸和 10 帧预热。ONNX Runtime FP32 相对 PyTorch FP32 平均延迟下降 76.12%，吞吐为 4.19 倍，Val mAP@50 差值为 -0.008870。Static QDQ INT8 相对 ONNX FP32 的平均延迟下降 13.35%，吞吐为 1.15 倍，Val mAP@50 下降 0.019638。当前动态 INT8 平均延迟是 ONNX FP32 的 14.09 倍，不能直接假定动态 INT8 更快。

四段测试视频上的 C++ ring 对比使用 `--mode ring --ep auto`，共 614 个源帧，进程顺序运行且 `Ort::IoBinding` 已启用：

| Model | Active EP | Captured / Results | Avg infer (ms) | Avg freshness (ms) | Effective FPS | Stale drop (%) | Val mAP@50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | CPUExecutionProvider | 614 / 168 | 148.681 | 179.985 | 6.382 | 72.638 | 0.525502 |
| Static QDQ INT8 | CPUExecutionProvider | 614 / 391 | 60.963 | 85.855 | 15.572 | 36.319 | 0.505863 |

Static QDQ INT8 相对刷新后的 FP32 ring 运行将平均单帧推理延迟降低 59.00%，有效 FPS 提升 2.44 倍，陈旧帧丢弃率从 72.638% 降到 36.319%。校准使用 128 帧，自动排除 17 个尾部坐标解码节点；最大置信度框 IoU 平均值为 0.814729，P05 为 0.000000，最小值为 0.000000。

### 3.3 跨帧追踪策略消融

| Strategy | Frames | ID Switches | Filtered transient noise (<3 frames) | Valid trajectory coverage (%) |
| --- | ---: | ---: | ---: | ---: |
| Detection only (frame-local temporary IDs) | 614 | 399 | 0 | 0.000 |
| Detection + PolypTrackerAnalyzer (ByteTrack) | 614 | 4 | 8 | 64.495 |

追踪参数为 `HIGH_CONF=0.45`、`LOW_CONF=0.15`、`MIN_HITS=3`、`MAX_AGE=15`，逐帧顺序评估，不启用环形缓冲区丢帧。ByteTrack 关联将 ID Switches 从 399 降到 4，过滤 8 个未达到确认门槛的短生命周期 ID，并在 64.495% 的源帧上维持已确认主轨迹。汇总分配 15 个 tracker ID，确认 7 条轨迹。

### 3.4 Python 与 C++20 系统端到端对比

| Implementation | Freshness avg (ms) | Result avg (ms) | Input overwritten / skipped | Output overwritten / skipped |
| --- | ---: | ---: | ---: | ---: |
| Python Multi-Thread FIFO Queue | 20177.933 | N/A | N/A | N/A |
| Python Multi-Thread Overwrite Ring | 314.424 | N/A | N/A | N/A |
| C++20 Bounded FIFO | 851.010 | 911.735 | 0 / 0 | 0 / 0 |
| C++20 Lock-Free Ring, FP32 | 179.985 | 266.893 | 85 / 358 | 0 / 3 |
| C++20 Lock-Free Ring, Static QDQ INT8 | 85.855 | 118.677 | 1 / 220 | 0 / 2 |

`rt_engine_cli.exe --mode fifo` 使用有界阻塞队列，与 Python 无界 FIFO 不是同一种内存策略；`--mode ring` 允许输入或输出覆盖。该表是流水线对比，不是单纯的语言基准；result latency 在追踪完成后结束，freshness latency 在推理完成后结束，CLI 也不等同于 Web DLL 或浏览器基准。

## 4. 环境、构建与启动

### 4.1 依赖

- Windows 11 x64，Python 3.12，建议使用项目根目录的 `.venv`。
- Python 依赖见 `requirements.txt`，包括 FastAPI、Uvicorn、OpenCV、NumPy、ONNX Runtime 等。
- C++20 编译需要 CMake 3.20 以上和 MSVC x64 工具链。需要启用 AVX2 的 MSVC 编译选项。
- `third_party/` 存放本地 OpenCV 和 ONNX Runtime 开发包，不纳入 Git。CMake 默认查找 `third_party/opencv/build` 和 `third_party/onnxruntime`；其中应分别提供 OpenCV CMake 配置、头文件、库文件以及运行时 DLL。
- `models/`、`data/` 和 `third_party/` 是本地资源目录，模型和视频不随仓库提交。

### 4.2 Python 环境与 C++20 构建

在 Visual Studio x64 Native Tools 命令行中，从项目根目录执行：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt

cmake -S cpp_engine -B cpp_engine/build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CXX_COMPILER=cl
cmake --build cpp_engine/build --parallel
```

如果使用 Visual Studio 生成器，可使用独立构建目录：

```powershell
cmake -S cpp_engine -B cpp_engine/build-vs -G "Visual Studio 17 2022" -A x64
cmake --build cpp_engine/build-vs --config Release --parallel
```

C++ 构建目标包括 `rt_engine_cli`、`rt_core`、`test_cpp_core` 和 `smoke_infer`。默认 Web bridge 查找 `cpp_engine/build/rt_core.dll`；使用 Visual Studio 多配置目录时，将 Release 目录中的 DLL 放到该位置，或在启动前按实际目录调整 bridge 的 DLL 路径。

### 4.3 全量测试与演示台

```powershell
.\cpp_engine\build\test_cpp_core.exe
.venv\Scripts\python.exe -m unittest discover -s tests -v

.venv\Scripts\python.exe engine\web_server.py
.venv\Scripts\python.exe -m http.server 1001 --directory web
```

后端默认监听 `localhost:2001`，同时挂载 `web/` 静态目录。浏览器可打开 `http://localhost:2001/` 直接使用完整服务；也可以打开 `http://localhost:1001/`，由静态服务器提供页面，页面自动把 `/api/videos` 和 `/ws/compare` 连接到 `localhost:2001`。两个进程分别在两个终端运行，结束演示后应停止两个进程并确认端口 `2001`、`1001` 已释放。

C++ CLI 的调度复现实验示例：

```powershell
.\cpp_engine\build\rt_engine_cli.exe `
  --mode ring `
  --ep auto `
  --model models\polyp_best.onnx `
  --video data\test_videos\102.mp4 `
  --capacity 4 `
  --warmup 3 `
  --metrics experiments\cpp_ring_metrics.csv `
  --trace experiments\cpp_ring_trace.json
```

```powershell
.venv\Scripts\python.exe tools\quantize_static_qdq.py
```

该命令从 `data/test_videos/*.mp4` 均匀抽取 128 帧校准，生成被 Git 忽略的 `models\polyp_best_int8_qdq.onnx`，并写入 `experiments\quantize_static_qdq_validation.csv` 与 `experiments\onnx_benchmark.csv`。

重新生成四维报告：

```powershell
.venv\Scripts\python.exe experiments\run_ablation.py
```

该命令生成 `experiments/ablation_summary.csv` 和 `experiments/ablation_report.md`。当前 Web 右侧默认请求 `C++20 Lock-Free Ring`，若 DLL 或本地依赖不可用，服务会报告原因并回退到 Python Ring。

## 5. CPU 边缘瓶颈与后续演进

当前瓶颈仍是 CPU 推理和其前后的张量内存路径，而不是 Python 条件变量本身。四段视频汇总中 C++20 FP32 Lock-Free Ring 的 freshness 平均 179.985 ms、结果平均 266.893 ms，输入覆盖/跳过了 85 / 358 帧；Static QDQ INT8 将 freshness 降至 85.855 ms、结果延迟降至 118.677 ms，输入覆盖/跳过为 1 / 220。环形缓冲区只能限制排队延迟，不能凭空提高检测器的消费能力。

动态 INT8 在本机卷积检测路径上明显退化：平均延迟 956.691 ms，只有 1.045 FPS，且 Val mAP@50 为 0.474920。Static QDQ INT8 单视频基准平均延迟为 58.857 ms、16.990 FPS，四段 C++ ring 的平均单帧推理延迟为 60.963 ms、有效 FPS 为 15.572，Val mAP@50 为 0.505863。`tracemalloc` 只反映 Python 堆，不包含 ONNX Runtime 原生内存池；绝对延迟也依赖 CPU、线程配置和短视频样本，不能外推到完整数据集或临床场景。

后续演进方向：

1. 在同一帧集上评估 TensorRT FP16，与 ONNX Runtime FP32 和 Static QDQ INT8 对比延迟、吞吐和 Val mAP@50。
2. 在 OpenVINO、DirectML 等目标硬件上复测 Static QDQ INT8，确认 EP 对预绑定输出的支持和实际收益后再调整默认调度策略。
3. 将预处理、推理输入和后处理进一步保持在 C++ 零拷贝路径，补充进程 RSS、原生内存池、线程亲和性和 PCIe 拷贝监测。
4. 在更长序列和更多视频上复测 P95/P99、新鲜度丢帧率、追踪覆盖率和 ID Switches，再按硬件配置调节环形容量与采样策略。

## 6. 项目结构

```text
engine/                 Python pipeline, tracker, WebSocket service, ctypes bridge
web/                    local HTML5/CSS3/Vanilla JS console
cpp_engine/include/     C++20 headers and C ABI declaration
cpp_engine/src/         native pipeline, tracker, preprocessing and C ABI
cpp_engine/tests/       native C++ unit tests
experiments/            ablation runner, CSV summary and Markdown report
tests/                  Python and C ABI integration tests
data/                   local LDPolypVideo-derived samples, ignored by Git
models/                 local model files, ignored by Git
third_party/            local OpenCV and ONNX Runtime SDKs, ignored by Git
```
