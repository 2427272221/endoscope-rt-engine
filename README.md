# Endoscope RT Engine

面向内镜视频的实时息肉检测、跨帧追踪与 CPU 边缘推理演示。项目基于公开的 LDPolypVideo 数据集，服务于计算机考研复试中的工程实践练习，不是医疗器械软件，也不构成临床验证结果。

项目的核心问题是：当视频采集速度高于 CPU 单帧推理服务速度时，无界 FIFO 会让旧帧持续排队，用户看到的画面越来越陈旧；单帧检测又缺少稳定的跨帧身份，容易产生 ID 抖动和短时噪声。项目用 C++20 原生流水线、Python 控制服务、覆盖式环形缓冲区和 ByteTrack 风格追踪器演示这组取舍。

## 1. 工程目标与实现要点

- 用有界的覆盖式缓冲区优先保证画面新鲜度：新帧到达满槽位时覆盖最旧帧，而不是无限积压。
- Python 基线用 `PolypTrackerAnalyzer` 做两阶段关联。C++ `OpticalFlowTracker` 用光流和 RANSAC 估计平移、旋转和等比缩放，内点不足 6 个时回退到中位平移。新轨迹确认时，结合位置与 16 × 8 色相、饱和度直方图恢复旧 ID。
- C++ 右路显示扫查速度、分级提示和 Re-ID 恢复次数。首检确认耗时（TTFD）和每分钟误报事件数（FPM）依赖标注，仅在离线回放中统计。
- 保留 Python/ONNX Runtime 基线。C++20 CLI 用于三线程调度实验，`rt_core.dll` 用于 Web 播放和逐帧控制。
- C++ CLI 支持 `--ep auto|cpu|openvino|dml`，`auto` 与 DLL 按 OpenVINO、DirectML、CPU 探测并在会话创建失败时回退，输出实际 `active_ep`。
- C++ 优先使用 `Ort::IoBinding` 绑定预分配输入和输出张量；EP 不接受预绑定输出时回退到标准 `session.Run`。
- DLL 提供独立的 BGR 和 RTFR 借用视图。Web 右路由 C++ 编码 JPEG，Python 不再重编码图像或拼装逐帧 JSON。
- Web 控制台使用本地 HTML5、CSS3、Vanilla JS 和 `<canvas>`，支持切换引擎及模型精度、暂停、单步、重置、查看分阶段耗时和报文大小、切换调试图层、导出 HTML 摘要。

## 2. C++20 + Python 混合流水线

FastAPI 在 `/ws/compare` 上复用一个连接。控制、状态和左路 Python FIFO 基线仍用 JSON。右路默认由 `rt_core.dll` 独立解码、推理、追踪并发布最新结果；选择 Python Ring 或 DLL 不可用时，右路改用 Python 覆盖环和 Base64 JSON。

右路模型优先使用 `models/polyp_best_int8_qdq.onnx`，缺失时使用 `models/polyp_best.onnx`。`start` 和 `config` 接受 `model_precision`，取值为 `int8_qdq` 或 `fp32`。运行中切换时先暂停原生工作线程，替换推理会话后恢复；已暂停时保持暂停。视频位置和追踪器不重置。

每个原生二进制消息为 `RTFR` 四字节标识、4 字节小端无符号 JSON 长度、UTF-8 JSON 头和 JPEG。头部包含帧号、执行提供方、各阶段耗时、跟踪框、轨迹、光流和 JPEG 字节数 `payload_bytes`。浏览器以 `ArrayBuffer` 接收，用 `DataView` 校验长度，异步 `createImageBitmap` 解码并在 Canvas 绘制图层。`RTFR packet` 显示整条消息大小，`JPEG saved vs Base64` 仅比较图像部分。

`rt_engine_start()` 默认暂停，`rt_engine_resume()` 连续播放，`rt_engine_step()` 等待一帧。`rt_engine_poll_latest_packet()` 返回 `RT_RC_NEW_FRAME` 时，`RtPacketView` 有效至下一次成功取包、重启或销毁。`RT_RC_OK` 表示暂无更新，`RT_RC_ENDED` 表示已读完。Python 用只读 `memoryview` 借用原生内存，等待 `send_bytes` 完成再轮询。零拷贝仅指桥接读取，不包括 WebSocket 协议栈和浏览器。`rt_engine_poll_latest_view()` 的 BGR 游标独立。

Python 侧关键实现位于 `engine/pipeline.py`、`engine/ring_buffer.py`、`engine/tracker_analyzer.py`、`engine/cpp_bridge.py` 和 `engine/web_server.py`；C++ 侧位于 `cpp_engine/include/` 与 `cpp_engine/src/`。

## 3. 消融实验与传输实测

调度和追踪数据来自 `101.mp4`、`102.mp4`、`103.mp4`、`117.mp4`，共 614 个源帧。3.3 为 P1 串行复测，其余表格保留 P0 实测。量化数据来自 CPU 基准，Web 传输单独使用 `102.mp4` 配对测试。详见[实验报告](experiments/ablation_report.md)和[逐视频数据](experiments/ablation_summary.csv)。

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

### 3.3 P1 追踪与扫查质控

CPU 上用 FP32 ONNX 逐帧检测一次，三组共用 NMS 后的检测框，顺序回放，不丢帧。两组 C++ 使用相同的高低阈值 `0.45/0.15`、`min_hits=3`、`max_age=45`。旧版 Python 基线（`max_age=15`，4 次切换）保留在 CSV 的 `tracking_legacy` 中，不作为 P1 对照。

| 指标 | 仅检测 | C++ 平移光流 | C++ 4-DoF 光流 + 外观 Re-ID |
| --- | ---: | ---: | ---: |
| 主轨迹 ID Switches | 399 | 2 | 0 |
| Re-ID Recoveries | 不适用 | 0 | 1 |
| 主轨迹覆盖率（含预测） | 不适用 | 65.472% | 65.472% |
| 阳性标注匹配帧 | 45/68 | 42/68 | 43/68 |
| 平均 TTFD（ms，均命中 3/4 段） | 426.667 | 640.000 | 640.000 |
| 标注阴性 FPM（0.44 s） | 136.364 | 0.000 | 0.000 |
| 合成阴性视频 FPM（10 s） | 6.000 | 0.000 | 0.000 |
| 注入短时误报 FPM（10 s） | 60.000 | 0.000 | 0.000 |
| 平均扫查速度（px/s） | 不适用 | 113.514 | 96.783 |
| NORMAL / CAUTION / RAPID（帧） | 不适用 | 455 / 159 / 0 | 498 / 116 / 0 |
| 进入 RAPID（次） | 不适用 | 0 | 0 |

ID Switches 按每段视频相邻非空主 ID 的变化计数，仅检测组逐帧分配临时 ID。两次切换都发生在 `101.mp4`，P1 在该段恢复了 1 条仍处于预测期的轨迹，过期库恢复为 0。外观阶段平均 0.1398 ms/帧，最大 25.7464 ms，4/614 帧超过 0.5 ms。

TTFD 从首个阳性标注到首次实测框匹配（IoU ≥ 0.5），追踪组还须已确认。按源帧计时，25 FPS、每 8 帧标注一次，分辨率为 320 ms。`103.mp4` 未命中，不按零耗时计入均值。

FPM 按连续阴性帧上的误报合并计次，除以阴性时长（分钟）。未标注帧和纯预测框不计。仅 11 帧有阴性标注，不能据此推断长期误报率。合成视频和 10 组短时误报注入分别统计，两组 C++ 都已滤除这些误报。

退镜扫查监测按光流内点位移和源帧间隔估算图像速度，结合清晰度分级。两组内点不同，读数降低不代表实际退镜变慢，也不能判断运动方向。独立的快速模糊平移测试末帧为 448.2 px/s，16 帧中 10 帧为 RAPID，触发 1 次告警。

### 3.4 Python 与 C++20 系统端到端对比

| Implementation | Freshness avg (ms) | Result avg (ms) | Input overwritten / skipped | Output overwritten / skipped |
| --- | ---: | ---: | ---: | ---: |
| Python Multi-Thread FIFO Queue | 20177.933 | N/A | N/A | N/A |
| Python Multi-Thread Overwrite Ring | 314.424 | N/A | N/A | N/A |
| C++20 Bounded FIFO | 851.010 | 911.735 | 0 / 0 | 0 / 0 |
| C++20 Lock-Free Ring, FP32 | 179.985 | 266.893 | 85 / 358 | 0 / 3 |
| C++20 Lock-Free Ring, Static QDQ INT8 | 85.855 | 118.677 | 1 / 220 | 0 / 2 |

`rt_engine_cli.exe --mode fifo` 使用有界阻塞队列，与 Python 无界 FIFO 不是同一种内存策略；`--mode ring` 允许输入或输出覆盖。该表是流水线对比，不是单纯的语言基准；result latency 在追踪完成后结束，freshness latency 在推理完成后结束，CLI 也不等同于 Web DLL 或浏览器基准。

### 3.5 右路 WebSocket 单帧打包与传输

`102.mp4`，560 x 480，Static QDQ INT8，CPU，JPEG 质量 75。每轮剔除前 10 帧，连续 3 轮各 232 对。两条路径使用同一未绘制标注的 BGR 帧和相同遥测字段，696 对 JPEG 均逐字节一致。

| 路径 | 平均打包 (ms) | 中位数 (ms) | JPEG 编码 (ms) | 其余打包 (ms) | 消息 (B/帧) | WebSocket (KB/帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python JPEG + Base64 JSON | 3.912 | 3.865 | 2.083 | 1.829 | 49,972.7 | 49.977 |
| C++ JPEG + RTFR | 11.782 | 10.716 | 11.258 | 0.524 | 38,905.9 | 38.910 |

相同帧率下，右路 WebSocket 带宽需求降低 22.14%。按本机回环连接实收字节统计，关闭消息压缩，含 WebSocket 帧头，不含握手、TCP/IP 头、左路和控制消息。1 KB = 1,000 B。

本机平均打包总耗时增加 201.19%。去掉 Base64 后，其余打包从 1.829 ms 降到 0.524 ms，但 C++ JPEG 编码更慢。两端 OpenCV 版本不同（C++ 4.10.0、Python 4.14.0），测试时主机负载较高。以上不含推理、网络等待和浏览器渲染，不能据此推断端到端延迟下降。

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

C++ 构建目标包括 `rt_engine_cli`、`rt_core`、`tracker_replay`、`test_cpp_core` 和 `smoke_infer`。Web bridge 默认查找 `cpp_engine/build/rt_core.dll`，消融脚本查找 `cpp_engine/build/tracker_replay.exe`。使用 Visual Studio 多配置目录时，将 Release 目录中的相应文件和运行时 DLL 放到 `cpp_engine/build/`。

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

单独复测 P1，保留其他实验表格。准备 `models/polyp_best.onnx`、`data/test_videos/` 下的四段视频和 `data/ldpolyp_yolo/labels/val/` 下对应的 `val_seq_*.txt` 标注。停止其他推理、编译和测试任务后运行：

```powershell
$env:OPENCV_FFMPEG_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
.venv\Scripts\python.exe experiments\run_ablation.py --tracking-only
```

重新生成调度、推理、追踪与系统对比报告：

```powershell
.venv\Scripts\python.exe experiments\run_ablation.py
```

`run_ablation.py` 会重写 `experiments/ablation_summary.csv` 和 `experiments/ablation_report.md`，不包含独立的 RTFR 实测。复测右路传输请单独运行以下命令，结果输出到终端：

```powershell
.venv\Scripts\python.exe experiments\benchmark_rtfr.py
```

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
