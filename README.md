# Endoscope RT Engine

面向内镜视频的实时息肉检测、跨帧追踪与 CPU 边缘推理原型。项目将输入采集、模型推理和结果输出拆成三个线程，重点对比无界 FIFO 队列与覆盖式环形缓冲区在“采集速率高于单帧推理服务速率”时的延迟表现。

> 本项目是工程与性能实验原型，只使用 4 段短测试视频，不构成医疗器械软件，也不代表临床验证结果。

## 1. 背景与解决的工程痛点

- 在 CPU 边缘机上，推理消费速度可能低于视频采集速度。若把采集帧全部堆进无界 FIFO 队列，端到端延迟会随排队持续增长，内镜画面越来越陈旧。
- 如果为了等待所有画面而保持严格顺序，系统无法同时保证低延迟与实时帧覆盖率。覆盖式环形缓冲区选择“丢弃陈旧帧、只取最新帧”，用受控的丢弃率换取有界的端到端新鲜度。
- 单帧检测输出只拥有帧内临时目标，没有跨帧身份。接入 ByteTrack 风格的 `PolypTrackerAnalyzer` 后，目标获得连续 ID，短时噪点也能在达到确认门槛之前被过滤。
- 在部署层面，项目保留 PyTorch 训练与 ONNX Runtime 推理两种路径，并记录 FP32 与动态 INT8 的真实对比，为 CPU 边缘端及后续硬件加速提供依据。

## 2. 三线程流水线与覆盖式环形缓冲区

```
 decoder_worker                      infer_worker                         result_worker
 (采集线程)                          (推理线程)                            (结果线程)
 +-------------------+               +----------------------+              +-------------------+
 | cv2.VideoCapture  |               | raw_buffer.get_...   |              | result_buffer.get |
 | capture_ns        |               | prepare_frame        |              | 收集 metrics 行   |
 | frame             |               | session.run (ORT)    |              | 可选绘制预览视频  |
 +---------+---------+               | decode_detections    |              +---------+---------+
           |                         | tracker.update       |                        ^
           | (frame_index, capture_ns, frame)                  | (row)                  |
           v                         +----------+-----------+                        |
 +----------------------+                        |                                    |
 | raw_buffer            |  ring: 覆盖最旧帧      |                                    |
 | mode=queue: Queue()   | -----------------------+                                    |
 | mode=ring : Ring(cap=4)|                                                     |
 +----------------------+                        |                                    |
                                                 v                                    |
                                        +------------------+                   |
                                        | result_buffer    | ------------------+
                                        | queue.Queue()    |
                                        +------------------+

EOF 终止信号沿 raw_buffer / result_buffer 向下传递；主线程等待并汇总状态。
```

调度模式：

- `--mode queue`：`decoder_worker` 将每一帧放入无界 `queue.Queue`，`infer_worker` 按 FIFO 顺序全部处理，不丢弃源帧。
- `--mode ring`：`decoder_worker` 将帧写入容量为 4 的 `OverwriteRingBuffer`。新帧到达时若槽位已满，就覆盖最旧槽位；`infer_worker` 始终读取最新帧，因此会出现陈旧帧丢弃。
- 关键代码位置：`engine/ring_buffer.py`、`engine/pipeline.py`、`engine/tracker_analyzer.py`。

## 3. 消融实验数据

以下数字直接引用 `experiments/ablation_report.md`。调度表由本轮 `python experiments/run_ablation.py` 生成；推理引擎表来自 `experiments/onnx_benchmark.csv`；Stage-1 参考行来自 `experiments/serial_metrics.csv`。完整记录见 `experiments/ablation_summary.csv`。

### 3.1 调度架构消融（4 段测试视频汇总）

| Architecture | Captured / Inferred | Effective FPS | Avg E2E (ms) | P95 (ms) | P99 (ms) | Max (ms) | Stale drop (%) | Peak memory increment (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Serial Baseline (same model, single-thread) | 614 / 614 | 13.769 | 64.791 | 92.820 | 125.137 | 243.517 | 0.000 | 7.784 |
| Multi-Thread FIFO Queue | 614 / 614 | 15.439 | 2376.944 | 5375.192 | 5809.133 | 5937.793 | 0.000 | 77.519 |
| Multi-Thread Overwrite Ring (capacity=4) | 614 / 392 | 15.825 | 83.158 | 117.036 | 145.148 | 191.553 | 36.156 | 12.215 |
| Stage-1 serial reference (RT-DETR-L, 117.mp4 only) | 59 / 59 | 0.164 | 6101.259 | 16278.111 | 19965.152 | 20928.260 | 0.000 | not recorded |

口径：

- 有效 FPS = 推理完成帧数 / 每段视频从首次采集到末次推理完成的时间跨度之和。
- E2E 新鲜度延迟 = `capture_ns` 到推理完成时刻；不包含离线标注和可视化。
- 陈旧帧丢弃率 = `(captured - inferred) / captured * 100`；串行与 FIFO 在内部不丢帧。
- 峰值内存增量是单进程 `tracemalloc` 峰值减去预热后基线，单位为 MiB；只反映 Python 分配，不包含 ONNX Runtime 原生内存池和进程 RSS。
- Stage-1 使用不同检测器（RT-DETR-L）且只有一段视频，仅作来源记录，不能与同模型 ONNX 行作受控对照。

观测：

- FIFO 队列平均 E2E 为 2376.944 ms（P99 5809.133 ms，最大 5937.793 ms）；环形缓冲区平均 83.158 ms（P99 145.148 ms，最大 191.553 ms），平均降低 96.50%，P99 降低 97.50%。
- 环形缓冲区丢弃 36.156% 的采集帧，以维持有界的新鲜度。这是明确的工程取舍：当采集速率超过推理消费速率时，不保证每一帧都进入推理。
- FIFO 峰值 Python 内存增量为 77.519 MiB，环形缓冲区为 12.215 MiB，串行基线为 7.784 MiB。FIFO 的增量与帧对象在较慢推理消费者之后持续堆积相符。
- FIFO 和环形缓冲区有效 FPS 分别为 15.439 和 15.825，均高于同模型串行基线的 13.769。

### 3.2 推理引擎与量化策略消融（117.mp4，49 帧）

| Model Variant | Frames | Avg Latency (ms) | P99 Latency (ms) | FPS | Val mAP@50 |
| --- | --- | --- | --- | --- | --- |
| PyTorch FP32 | 49 | 284.454 | 548.831 | 3.516 | 0.534372 |
| ONNX FP32 | 49 | 97.259 | 163.336 | 10.282 | 0.525502 |
| ONNX INT8 | 49 | 956.691 | 1709.667 | 1.045 | 0.474920 |

- ONNX Runtime FP32 平均延迟相对 PyTorch FP32 下降 65.81%，吞吐为 PyTorch 的 2.92 倍，Val mAP@50 差值为 -0.008870。
- 动态 INT8 平均延迟是 ONNX FP32 的 9.84 倍，吞吐降至 1.045 FPS，Val mAP@50 相对 ONNX FP32 下降 0.050582。
- 动态 INT8 的退化可归因于动态量化路径在卷积密集型算子上插入 `DynamicQuantizeLinear` 及反量化操作。动态激活尺度计算和额外内存流量可能抵消权重带宽收益。后续应评估静态 QDQ 校准、FP16 或硬件原生 INT8，而不是默认动态 INT8 对卷积检测器有利。
- 基准测试使用 CPU 执行、416 输入尺寸，并丢弃 10 帧预热；来源为 `experiments/onnx_benchmark.csv`。

### 3.3 跨帧追踪策略消融（4 段测试视频汇总）

| Strategy | Frames | ID Switches | Filtered transient noise (<3 frames) | Valid trajectory coverage (%) |
| --- | --- | --- | --- | --- |
| Detection only (frame-local temporary IDs) | 614 | 399 | 0 | 0.000 |
| Detection + PolypTrackerAnalyzer (ByteTrack) | 614 | 4 | 8 | 64.495 |

口径：

- 纯检测输出只有帧内临时 ID：每个非空帧都重新起算目标，因此 ID Switches 等于非空帧数减一，且不存在跨帧轨迹，有效轨迹覆盖率为 0%。
- 追踪行逐帧顺序评估，不启用环形缓冲区的丢帧。参数为 `HIGH_CONF=0.45`、`LOW_CONF=0.15`、`MIN_HITS=3`、`MAX_AGE=15`。
- 被过滤的瞬时噪点是分配后未达到 `MIN_HITS=3` 确认门槛的 tracker ID 数量；这些 ID 不会进入已确认输出。
- 有效轨迹覆盖率指存在已确认主轨迹的源帧百分比，包含短暂保持状态。仅测量状态的主轨迹覆盖率为 52.280%，原始单帧检测覆盖率为 65.635%。
- 汇总：分配 15 个 tracker ID，确认 7 条轨迹，过滤 8 个短生命周期 ID。

观测：

- 将帧内临时 ID 替换为 ByteTrack 关联后，ID Switches 从 399 降到 4。
- 追踪器在确认前移除了 8 个瞬时轨迹 ID，同时在本次测量中于 64.495% 的源帧上建立了已确认主轨迹。

## 4. 快速启动

以下命令在项目根目录执行。需要 Python 3.12 环境，并使用 `requirements.txt` 安装依赖；模型文件路径默认为 `models/polyp_best.onnx`，测试视频位于 `data/test_videos/`。

### 4.1 安装、测试与基准复现

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments/run_ablation.py
python experiments/profile_pipeline.py
```

- `python experiments/run_ablation.py` 重新运行 serial、queue、ring 调度对比及追踪对比，生成 `experiments/ablation_summary.csv` 与 `experiments/ablation_report.md`。
- `python experiments/profile_pipeline.py` 对 `data/test_videos/102.mp4` 的 ring 模式帧路径做 cProfile 剖析，生成 `experiments/profile_report.txt`。
- 历史阶段命令保留在本文档来源记录中：`python engine/serial_baseline.py` 生成 `experiments/serial_metrics.csv`；`python tools/benchmark_onnx.py --video data/test_videos/117.mp4 --imgsz 416 --workers 0 --device cpu` 生成 `experiments/onnx_benchmark.csv`。

### 4.2 本地推理与双端口演示台

```powershell
python engine/pipeline.py --mode ring --video data/test_videos/102.mp4 --model models/polyp_best.onnx --capacity 4 --metrics experiments/pipeline_ring_metrics.csv
python engine/pipeline.py --mode queue --video data/test_videos/102.mp4 --model models/polyp_best.onnx --metrics experiments/pipeline_queue_metrics.csv

python engine/web_server.py
python -m http.server 1001 --directory web
```

- 后端 FastAPI 与 WebSocket 监听 `2001`，并挂载 `web/` 静态目录。浏览器直接打开 `http://127.0.0.1:2001/` 即可使用演示台。
- 前端静态服务监听 `1001`；打开 `http://127.0.0.1:1001/` 时，页面会自动连接 `127.0.0.1:2001` 的 `/api/videos` 和 `/ws/compare`。
- 演示台提供 serial/queue/ring 对比、暂停与步进控制；接口与页面行为由 `tests/test_web_server.py` 覆盖。
- 数据库未启用：当前项目没有数据库连接配置，也没有数据库账号或密码。
- 端口分配：前端 `1001`，后端 `2001`；未使用数据库。

## 5. 性能剖析与工程局限

cProfile 剖析报告见 `experiments/profile_report.txt`，默认参数：ring 模式、`102.mp4`、242 帧、560x480、ORT `intra_op_num_threads=6`、预热 3 次。

- 剖析重放墙钟时间 `37.633 s`，profile 覆盖时间 `37.434 s`。
- `InferenceSession.run` 累计耗时 `35.944 s`，占 profile 覆盖时间的 `96.02%`，超过 80% 阈值。
- 线程同步方法 `Condition.wait/notify` 累计 `0.017 s`（972 次调用，`0.04%`）；环形缓冲区的 `put`、`get_latest`、`close` 自身耗时 `0.015 s`（486 次调用，`0.04%`）。当前剖析中没有看到 Python 级锁竞争成为主热点。
- 剖析范围为确定性的单线程帧路径回放：每帧经过真实 `OverwriteRingBuffer`，然后执行 `prepare_frame`、`session.run`、`decode_detections` 和 `PolypTrackerAnalyzer` 更新。解码线程与结果线程在该次剖析中未启动，原因是当前 Python 3.12 运行时中的 cProfile 会把所有存活线程的事件汇入同一调用树，导致 `InferenceSession.run` 归因错误；该范围限制已写入 `experiments/profile_report.txt` 报告头部。

### 当前瓶颈

- CPU 边缘环境下，推理本身是主要耗时。环形缓冲区已经把端到端延迟控制在较低范围，但在 4 段视频的汇总中仍需要丢弃 36.156% 的采集帧，有效 FPS 为 15.825，说明消费能力仍不足以无丢弃处理全部采集帧。
- 动态 INT8 在当前 CPU 执行路径上明显慢于 FP32，不能作为直接替换方案。
- 以上结果依赖本机 CPU 配置与短测试视频，未使用硬实时调度；`tracemalloc` 也不统计 ONNX Runtime 原生分配，因此不能外推到其他硬件、完整数据集或临床场景。

### 后续硬件加速路线

1. 尝试 TensorRT FP16 推理，并与当前 ONNX Runtime FP32 在相同帧集上做延迟、吞吐和 Val mAP@50 对照。
2. 评估静态 QDQ INT8 校准，分离动态量化尺度计算的额外开销，再决定是否在目标硬件上启用 INT8。
3. 规划 C++ 零拷贝推理路径，减少 Python 预处理与张量拷贝开销；同时补充原生内存与进程 RSS 监测，区分 Python 堆和运行时内存池。
4. 在多段视频和更长序列上复测丢帧率、P99 延迟和追踪覆盖率，再判断参数是否需要按硬件配置重新权衡。
