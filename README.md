# Endoscope RT Engine

面向内镜视频的实时息肉检测、跨帧追踪与 CPU 边缘推理演示。项目基于公开的 LDPolypVideo 数据集，服务于计算机考研复试中的工程实践练习，不是医疗器械软件，也不构成临床验证结果。

项目的核心问题是：当视频采集速度高于 CPU 单帧推理服务速度时，无界 FIFO 会让旧帧持续排队，用户看到的画面越来越陈旧；单帧检测又缺少稳定的跨帧身份，容易产生 ID 抖动和短时噪声。项目用 C++20 原生流水线、Python 控制服务、覆盖式环形缓冲区和 ByteTrack 风格追踪器演示这组取舍。

## 1. 工程目标与实现要点

- 用有界的覆盖式缓冲区优先保证画面新鲜度：新帧到达满槽位时覆盖最旧帧，而不是无限积压。
- Python 基线用 `PolypTrackerAnalyzer` 做两阶段关联。C++ `OpticalFlowTracker` 用光流和 RANSAC 估计平移、旋转和等比缩放，内点不足 6 个时回退到中位平移。新轨迹确认时，结合位置与 16 × 8 色相、饱和度直方图恢复旧 ID。
- C++ 右路显示扫查速度、分级提示和 Re-ID 恢复次数。首检确认耗时（TTFD）和每分钟误报事件数（FPM）依赖标注，仅在离线回放中统计。
- 保留 Python/ONNX Runtime 基线。C++20 CLI 支持调度实验、原生 Web 服务和 `.rtrec` 录放，`rt_core.dll` 用于 Python 网关的 Web 播放和逐帧控制。两者共用异步 ROI 精修器与 PID 负载控制器。
- C++ CLI 与 Python 网关的原生右路支持 `--ep auto|cpu|openvino|dml`。`auto` 依次尝试 DirectML、OpenVINO（GPU、CPU）和 ORT CPU。使用 `--list-eps` 查看原生运行库注册的 EP，通过 `active_ep`、`ep_device_label` 和 `ep_fallback` 核对检测器实际选择。
- CPU 路径优先使用 `Ort::IoBinding` 复用张量。AV-14 默认把符合条件的 YUV420P 直接转成 RGB NCHW，显式 `--gpu-preprocess d3d11` 可对照 AV-13 路径。`--detect-interval` 默认 `1`；`auto` 是实验选项。242 帧对照中，追踪中位耗时下降，但有效吞吐与标注覆盖率均下降，详见 2.19 节。
- AV-15 默认关闭 ORT 推理线程自旋，`--ort-spin 1` 用于对照。`auto` 按目标区域光流回环误差、尺度和置信度决定是否在当前帧回退全检。三组同轮实测及适用边界见 2.20 节。
- AV-16 默认启用四状态中心追踪器，`--kalman-track 0` 可对照旧路径。AVX2 反光与清晰度检测参与候选框置信度和 EQI。UDP 视频可用 `--fec-group 4` 启用分组异或校验；动态码率由已认证的 SRTCP 接收报告驱动。标注误差、漂移长尾和丢包恢复实测见 2.21 节。
- 工作站的 Active Case 可新建和切换脱敏病例。`--case-store` 指定 CRC32 追加账本；录像、关键帧路径和 EQI 按病例保存。七阶段延迟与独立的 Queue Wait 分位数可在工作站、离线 HTML 和研究型 DICOM-SR JSON 查看。
- DLL 提供独立的 BGR 和 RTFR 借用视图。Web 右路由 C++ `FastJpegEncoder` 优先使用 Windows WIC 编码 JPEG，Python 不再重编码图像或拼装逐帧 JSON。
- Web 工作站 Clinical Edge Cockpit 使用本地 HTML5、CSS3、Vanilla JS 和 `<canvas>`，支持切换引擎及模型精度、WLI/NBI/Auto 光学模态、暂停、单步、重置、导出离线 HTML 摘要和 Perfetto trace JSON。桌面采用双栏布局，窄屏按视频、图层、趋势和质控面板顺序排列。
- C++ 右路用四角框标注追踪目标，可独立开关 `FOV`、`Optical Flow`、`Kalman`、`Polyp Contour`。暂停后也可切换图层。将指针移到趋势图上，或聚焦图表后用左右方向键查看样本；`Samples` 切换到对应数据表。
- 页面 FPS 统计最近 2 秒播放时间内浏览器收到的不同帧，暂停及手动单步不计入；与下文离线实验的全程有效 FPS 口径不同。五段耗时条按解码、质控、预处理、推理、跟踪耗时的相对比例绘制，后处理和封包耗时单列，不把各段之和当作 E2E。

- AV-19 的 `frosted` 仅在四角取 4×4 块均值，在 1/4 宽高上做两轮水平、垂直盒式滤波，双线性放大后叠加深青灰底色与细粒噪声。AVX2 不可用时使用同一整数权重的标量路径。它是输出效果，不替代采集侧 PHI 处理或人工复核。
- `Trajectory Trail` 显示同一 ID 最近 16 帧的卡尔曼中心和运动方向；`Quadrant Radar` 显示上、下、左、右四区运动覆盖、退镜平稳度与 EQI。两层可独立切换。会话时间轴支持悬停查看帧时间、EQI 和事件；指标均为研究演示，不代表诊断或已验证的临床覆盖率。
- [AV-19 首轮试测](experiments/av19_20261231T111617965634Z.json)仅对升采样使用 AVX2，纯脱敏均值 1.1758 ms，P95 2.1484 ms。第 2.24 节与 CSV 使用降采样、盒式滤波也已向量化的最终版本，不混合两次观测。

## 2. C++20 + Python 混合流水线

FastAPI 在 `/ws/compare` 上复用一个连接。控制、状态和左路 Python FIFO 基线仍用 JSON。右路默认由 `rt_core.dll` 独立解码、推理、追踪并发布最新结果；选择 Python Ring 或 DLL 不可用时，右路改用 Python 覆盖环和 Base64 JSON。

右路模型优先使用 `models/polyp_best_int8_qdq.onnx`，缺失时使用 `models/polyp_best.onnx`。`start` 和 `config` 接受 `model_precision`，取值为 `int8_qdq` 或 `fp32`。运行中切换时先暂停原生工作线程，替换推理会话后恢复；已暂停时保持暂停。视频位置和追踪器不重置。

原生实时流默认优先 `RTAV`：四字节标识、4 字节小端无符号 JSON 长度、UTF-8 JSON 头、一个 Annex-B H.264 Access Unit，随后为可选的单声道 PCM16LE 合成提示音。编码器按实际打开与低延迟输出情况优先选择 libx264、QSV 备用，避免默认首帧等待同步硬件驱动探测；代价是实时流默认使用 CPU 编码（独立 MP4 录制仍硬件优先），失败自动回退 `RTFR` MJPEG。`--stream-codec mjpeg` 可显式使用旧协议；其布局仍为 `RTFR | uint32_le json_len | UTF-8 JSON | JPEG`。两种协议共享帧号、执行提供方、阶段耗时、跟踪框、轨迹、光流和 `payload_bytes`，浏览器校验长度后分别走 WebCodecs 或 `createImageBitmap`，不是 Base64 图传。

`rt_engine_start()` 默认暂停，`rt_engine_resume()` 连续播放，`rt_engine_step()` 等待一帧。`rt_engine_poll_latest_packet()` 返回 `RT_RC_NEW_FRAME` 时，`RtPacketView` 有效至下一次成功取包、重启或销毁。`RT_RC_OK` 表示暂无更新，`RT_RC_ENDED` 表示已读完。Python 用只读 `memoryview` 借用原生内存，等待 `send_bytes` 完成再轮询。零拷贝仅指桥接读取，不包括 WebSocket 协议栈和浏览器。`rt_engine_poll_latest_view()` 的 BGR 游标独立。

Python 侧关键实现位于 `engine/pipeline.py`、`engine/ring_buffer.py`、`engine/tracker_analyzer.py`、`engine/cpp_bridge.py` 和 `engine/web_server.py`；C++ 侧位于 `cpp_engine/include/` 与 `cpp_engine/src/`。

P4 原生服务在 `127.0.0.1:2002` 用 Winsock2 `WSAPoll` 托管 `web/`、`/api/videos` 和 `/api/trace/perfetto`。它只运行 C++ 右路，支持一个活动的 `/ws/compare` 连接。RFC 6455 文本帧传控制和状态，`WSASend` 直接发送帧头和借用的 RTFR，不需要 Python 进程。页面默认同源连接，保留 1001 静态页转到 2001 的行为。要同时查看左路 FIFO，使用原来的 FastAPI 服务。

### 2.1 异步轮廓与负载控制

Stage 1 只对当帧观测到的 `CONFIRMED` 主目标提交精修。它复制检测框向四边扩展后的 BGR 裁剪（启发式 10%，ONNX 12%，均限于有效视野），不借用原始帧槽。单槽位邮箱通过原子交换覆盖尚未消费的请求。Stage 2 在独立的低优先级线程上分割，按 ID 保存结果，原子发布结果表快照。主干不等待旁路；已开始的任务可以完成，未消费的任务可被丢弃。`stage2_runs` 是截至本帧发布时的完成次数，包含未找到有效前景的任务。

默认分割器用框外边缘估计局部黏膜背景，计算 LAB 色度、亮度和 HSV 饱和度对比，抑制高光和暗区，经高斯平滑、Otsu 阈值及形态学开闭处理后，在有效 FOV 内取框中最大的前景连通域。CLI 和 `engine/web_server.py` 可通过 `--seg-model path.onnx` 换用本地二值分割模型。要求单输入、单输出、静态 float32：RGB `[1,3,H,W]` 缩放至 `[0,1]`，输出 `[1,1,h,w]` 前景概率或 logits。P5 模型输出名为 `logits`，先做 sigmoid，再将概率图缩放回 ROI，在检测框内按 0.5 二值化并取最大连通域。模型由服务启动参数指定，不接收浏览器传入的路径。

- `mask_area_pct` 是像素数占有效 FOV 面积的百分比，按同一 ID 的新测量做 EMA（α=0.3）。`mask_raw_area_pct` 和 `mask_bbox_area_pct` 是来源帧的未平滑掩码和矩形面积占比。
- `mask_eq_diameter_pct` 为 `100 × sqrt(4A/π) / FOV 对角线`；`circularity` 为 `min(1, 4πA/P²)`，P 用完整外轮廓周长。`bbox_overestimation_pct` 为 `100 × (B-A)/B`，A、B 分别是掩码和裁剪后矩形的像素数。
- RTFR 的 `telemetry.contour` 最多含 24 个 `[x,y]` 点，按当前同 ID 实测框对齐后归一化到整帧。`mask_frame_index` 保留测量来源。无匹配、仅预测、超过 12 个源帧或暂停精修时不显示旧轮廓。右路 `Polyp Contour` 默认开启，关闭仅影响绘制。离线报告列出来源帧、面积、直径、圆度、框选高估率和负载档位。Python Ring 不提供原生指标，显示 `--`。
- `rt_engine_poll_latest_view_p2()` 提供同帧 BGR 和 `RtTelemetryP2`。旧的 `RtTelemetry`、`RtTelemetryEx` 布局与接口不变。C 端通过 `contour_count` 判断测量是否有效；RTFR 无效值为 `null` 和空数组。

控制器用最近 12 个发布结果的 E2E 均值与源帧缺口估计负载。CLI 的缺口包含输入和输出环上的覆盖与跳过；DLL 顺序解码，不把客户端漏轮询算作丢帧。误差取 `均值 / 目标 - 1` 与 `丢帧率 - 0.60` 的较大值，按帧计算 PID（增益 1、0.08、0.2，积分限幅 0 至 4）。默认目标 120 ms，正误差下依次越过 0.06 和 0.32 时降级。均值连续 6 次低于目标的 80% 且丢帧率不超过 60% 时恢复一级。决策从下一帧生效。

| governor_level | Stage 2 最小源帧间隔 | 光流角点上限 |
| --- | ---: | ---: |
| 0 FULL | 3 | 80 |
| 1 BALANCED | 8 | 40 |
| 2 DEGRADED | 暂停 | 40 |

负载档位与图像质量 `is_degraded` 相互独立。不能靠关掉精修消除主干推理本身的延迟。

### 2.2 飞行记录仪与四象限雷达

`--record` 在进入推理队列前复制 BGR 帧（P7 默认先做 PHI 边角脱敏；`--phi-mask off` 才保留未脱敏像素）。写线程顺序保存时间戳、长度、CRC32 和像素，队列最多 16 帧，满时等待而不丢帧。`--replay` 按记录的相对时间戳调度，使用有界 FIFO、固定光流预算，独立回放队列的像素预算为 160 MiB。长时间消费不足仍会阻塞；回放倍率控制源帧释放节拍，不保证推理能按时结束。

雷达将 4-DoF 背景光流内点按视野中心分为 36 个 10 度扇区，按位移、清晰度、眩光和源帧间隔累积并衰减。每 9 个扇区合为一组。`telemetry.quadrant_coverage` 为上、下、左、右四个百分数；仅 `RAPID` 且覆盖低于 35% 时设置 `blind_spot_mask` 对应的第 0 至 3 位。HUD、事件流和 `Export Summary HTML` 显示同一组数据。`rt_engine_poll_latest_view_p4()` 提供同帧 C 视图，旧版布局不变。这是图像运动代理指标，不是解剖覆盖率或临床判断。

### 2.3 P5 活检钳比例尺与尺寸估算

检测器按类别分别做 NMS：类别 0 进入息肉追踪，类别 1 仅提供活检钳候选框。没有器械框时，算法在已确认主目标附近搜索符合张开钳口几何特征的高亮低饱和度区域。`--forceps-span-mm` 指定完全张开时的钳尖间距（默认 7.0 mm）；离线 CLI 也可用 `--forceps-replay` 读取 `frame_index,span_px` 两列 CSV，按从 0 开始的源帧号提供参考距离。

比例尺样本为已知开口宽度除以钳尖像素间距，保留 0.015 至 0.45 mm/px 的样本并做 EMA（α=0.25）。更换主 ID 或距上次有效参考超过 75 个源帧时清除旧比例尺。令当前比例尺为 `k`，同 ID 的原始掩码像素数为 `N`，估算面积 `A = N × k²`，等效圆直径 `D = sqrt(4A/π)`，不是病灶最长径。

`rt_engine_poll_latest_view_p5()`、RTFR、右侧面板与离线 HTML 摘要同步提供分割后端、标定状态、比例尺和估算尺寸。当前目标未实测、缺少有效掩码或比例尺时，RTFR 的直径和面积为 `null`，界面显示 `--`。`CALIBRATED` 仅表示比例尺可用，不能证明器械与目标同焦平面。

### 2.4 P6 执行设备与相对深度测速

`--gpu-id N` 指定 DirectML 适配器（默认 0）。DirectML 禁用内存模式并使用顺序执行。原生引擎检查非默认 EP 的计算图节点归属；设备标签表示有节点分配给该后端，不代表整图都在 GPU 上运行。系统有 `DirectML.dll` 并不意味着项目的 ORT 包含 DirectML EP。

默认复用背景 4-DoF 光流的缩放分量，在视野内稀疏采样亮度，剔除暗边和过曝点，再结合径向光照衰减估计相对工作距离。`relative_depth` 限于 `[0.45, 2.20]`，光照证据不足时回到 `1.0`。`axial_motion_score` 为正表示背景收缩趋势，而非已确认退镜。也可用 `--depth-model models/endo_depth_lite.onnx` 加载独立单线程 CPU 网络。

`calibrated_sweep_speed = camera_sweep_px_s × relative_depth`。近壁时下调图像速率，远腔时上调。分级仍保留清晰度、光流点数与连续帧条件。`rt_engine_poll_latest_view_p6()` 写入独立的 616 B 结构，P5 仍为 560 B。RTFR、顶部设备徽标、Scan Speed QC 和离线 HTML 使用同一帧数据，旧包缺少深度时标记原始速率。倍率不等于毫米距离，校准速率也不是 mm/s。

### 2.5 P7 边角脱敏、困难样本与结构化报告

CLI 与 Python 网关支持 `--phi-mask auto|corners|off`，默认 `auto`：仅在中心内切圆 FOV 之外的四角范围检测高对比字符梯度，触发后用粗粒度马赛克覆盖；`corners` 无条件覆盖这些范围，`off` 不改像素。脱敏在入环及录像前、原生推流编码前执行，Python 对照画面入口也启用。中心圆及边界逐像素保护通过测试，但假设居中的圆形视野；非角落、低对比文字和偏心 FOV 不在保证范围，**不能视为完整去标识化**。

`--mine-dir data/hard_cases` 显式启用默认关闭的困难样本挖掘。独立低优先级 I/O 线程、有界队列和自有图像保存瞬时高置信高亮候选被时域门控过滤、以及 HSV 过期库实际找回事件的前中后帧与遥测；边界缺帧明确留空。实时队列满可丢弃任务，关闭时排空已接收任务并清理失败的 `.part` 目录。它挖掘的是待复核候选，不是已确认误报；`data/hard_cases/` 被 Git 忽略。

独立的 `rt_engine_poll_latest_view_p7()` 返回 648 B `RtTelemetryP7`，旧结构体尺寸及接口不变。RTFR 和质控面板同步显示 `phi_masked_regions`（当帧 0–4）与 `hard_cases_mined`（本次启动后成功落盘累计数）；异步写入可滞后，停止后查询最终统计。原有 94 个 DOM ID 全保留。

顶部 `Export DICOM-SR JSON` 在本地下载设备、退镜 QC、四象限运动覆盖、物理标定估计、隐私统计及病灶轮廓。按病灶配对观测，未知值为 `null`，不输出视频名、路径或自由文本事件。它是 **TID 1500-inspired 研究语义 JSON，不是经一致性验证的 DICOM 数据集或二进制 SR**，不用于临床判断或合规认证。

### 2.6 AV-1 原生媒体、fMP4 与离线图表

原生 CLI、DLL 和嵌入式服务默认使用 `--demuxer ffmpeg`。解复用、解码和 BGR 转换在独立有界线程队列执行；`--demuxer opencv` 保留原路径用于对照。CPU 张量直通优先用软件解码取得 YUV420P；GPU 路径在 Windows 优先尝试 D3D11VA，只有实际收到硬件帧才发布 `D3D11VA` / `hw_decode_active=true`；初始化或运行失败回退多线程 CPU，并发布 `FFmpeg-CPU`。顶部显示 `FFmpeg:D3D11VA`、`FFmpeg:CPU` 或 `OpenCV`，与检测器执行设备分开。视频时间戳 `pts_us` 为严格单调微秒序列；缺失、重复或倒退时间戳按帧率修正，不是墙钟时间。`demux_ms`、`media_decode_ms`、`sws_ms` 是媒体工作线程的阶段耗时，不应与主线程等待或旧的检测框解码耗时混同。

`--record-mp4 output.mp4` 在 PHI 处理后向独立有界队列提交自有 BGR 副本，不等待编码器或磁盘队列腾空；满时丢弃录制帧，并通过 `video_record_dropped` 如实计数，不阻塞推理。启动时按 `h264_nvenc`、`h264_qsv`、`h264_amf`、`libx264` 实际打开探测，`video_encoder_backend` 是打开成功的编码器。H.264 4:2:0 要求偶数宽高。停止/EOF 排空已接收任务并 flush。输出使用 `+frag_keyframe+empty_moov+default_base_moof`；截断最后片段后可能保留前面完整片段，但不是任意截断恢复、`fsync` 或硬件抗断电保证。P4 `--record output.rtrec` 与回放功能保留。

```bash
cpp_engine/build/rt_engine_cli.exe --video data/test_videos/102.mp4 --demuxer ffmpeg --record-mp4 output.mp4 --metrics cpp_engine/build/av1_frames.csv --trace cpp_engine/build/av1_trace.json
cpp_engine/build/rt_engine_cli.exe --serve --port 2002 --demuxer ffmpeg
.venv/Scripts/python.exe -m engine.web_server --right-only --demuxer ffmpeg
```

新接口 `rt_engine_configure_media()` 与 `rt_engine_poll_latest_view_p8()` 使用独立 768 B `RtTelemetryP8`；P7 及更旧结构仍为 648/616/560/536/512/264/216 B。BGR Poll 共用游标，RTFR 游标独立。Python `CppCoreEngine(..., demuxer="ffmpeg", record_mp4_path=...)` 与 `media_telemetry()` 对应同组字段；停止后轮询一次取得最终录制 drain 统计。

构建除 OpenCV/ORT 外需要 FFmpeg 共享开发 SDK 的 `include/`、MSVC import `lib/` 和 `bin/`，默认根目录为被忽略的 `third_party/ffmpeg/`，可用 CMake `-DFFmpeg_ROOT=...` 改写。本次使用 FFmpeg-Builds 的 n8.1 win64 GPL shared 发行包；构建自动把运行 DLL 复制到 `cpp_engine/build/`。SDK 和二进制不提交。带 libx264 的 FFmpeg 发行包适用其 GPL 许可，重新分发时需自行履行对应义务。

Web 使用已提交的 Apache ECharts 6.1.0 标准压缩发行文件 `web/vendor/echarts.min.js`，许可证和 NOTICE 同目录；来源为 Apache ECharts 官方 npm 发行包，不依赖 CDN。FastAPI 和嵌入式服务均托管该本地资源。趋势双 Y 轴支持面积 % / 标定等效直径 mm 与 E2E ms、联动缩放悬停、RAPID/DEGRADED 区间；雷达显示四象限图像运动覆盖。遥测图表最多 5 Hz，关闭动画，不改变主视频 Canvas 的绘制节拍。库不可用时回退原 Canvas/SVG。导出 HTML 内嵌库和数值白名单，可断网以 `file://` 缩放、悬停；不写入视频路径或自由文本事件，物理量未标定时保持未知。

`window.av1Performance()` 只读统计 rAF 回调、不同右侧接收帧、成功视频 Canvas 绘制及图表刷新批次。rAF FPS 不是接收 FPS，也不是屏幕呈现或医疗实时性保证。运行 `.venv/Scripts/python.exe experiments/benchmark_av1.py` 可完成 102.mp4 全 242 帧媒体对照、录制/截尾和真实无头 Chromium 验收；默认在 `experiments/av1_*.json` 独占创建实验归档，临时视频、录制、浏览器 profile 与子进程由实验清理。找不到本机 Chromium/Edge 时指定 `--browser-executable`。`--media-only` 仅用于诊断，不满足浏览器验收。

### 2.7 AV-2 帧级 SEI 与 WebCodecs

`H264SeiCodec` 在 type-6 SEI 中使用 payloadType 5 和固定 16 字节 UUID `ENSC-RT-AV2-SEI0`。JSON 字节经 RBSP 防竞争转义后注入 VCL 前，解析器支持三/四字节 Annex-B 起始码和 fMP4 解复用后的长度前缀 NAL。追踪完成后才提交录制任务，元数据与编码包按 PTS 关联；异步队列仍有界，生产默认队列满可丢弃录制帧，不能把实验的完整 242 帧推广为所有负载下零丢帧。

SEI 保留当帧框、轮廓来源、物理尺寸未知值和 QC。浏览器从 SPS 推导实际 AVC codec，使用 `VideoDecoder` 的低延迟与 `no-preference` 配置，以输出 `VideoFrame.timestamp` 匹配 SEI 快照后绘制。该配置不是硬件解码证明；API 缺失或连续配置、解码异常时发送控制指令切到 RTFR。安全上下文、浏览器和驱动支持决定能否使用 WebCodecs。最新包覆盖、重新订阅和解码器恢复需要 IDR 与 SPS/PPS，不能把独立 JPEG 的任意跳帧语义直接套给 P 帧。

独立 `RtTelemetryP9` 扩展提供实际 `stream_codec_label`、`stream_bitrate_kbps`、`sei_packets_injected` 和 `rtp_packets_sent`，旧 P8 及更早 ABI 不变。码率按源 FPS 折算，不等于推理受限时的实收吞吐。RFC 6184 打包器支持 Single NAL 与 FU-A，默认 1200 B 包括 12 B RTP 头；当前 RTAV 媒体走 WebSocket，重组环回不算网络发送，`rtp_packets_sent=0`。未安装可选 libdatachannel SDK 时，`/api/webrtc/offer` 明确返回不可用，不伪装成已建立的 WebRTC 媒体连接。

SEI 绑定的是保留下来的 H.264 Access Unit。转封装通常可保留，但转码器可能删除未知 SEI；本项目不保证跨任意转码链路无损保留。尺寸仍受比例尺与同焦平面假设限制，帧级关联正确不等于病灶识别或物理测量准确。

### 2.8 AV-3 音频、声学提示与同步

`--audio-source auto|wasapi|synthetic|off` 默认 `auto`。AV-4 中本地文件的 `FILE_PTS` 域使用源 PTS 驱动的合成音频；`LIVE_MASTER` 域在 Windows 实际打开 WASAPI 采集/播放设备，无法打开时回退 `synthetic`。遥测发布实际后端而非请求值。显式 `wasapi` 失败会报错，`off` 保留纯视频。`--audio-mute` 或顶部 `Audio Cue` 控制只静音声学提示，不关闭麦克风采集、环境音轨或语音能量打点。提示为首次 CONFIRMED 的 880/1174.66 Hz 双音和按图像退镜速度调制节拍的低频脉冲；不是经临床验证的诊断或防漏诊报警。

`AvSyncController` 共享 `steady_clock` 检查起点并校验两轨 PTS/DTS。偏移为视频 PTS 减音频 PTS，绝对值不大于 20 ms 标记 `IN_SYNC`；负超限为 `AUDIO_LEAD`，正超限为 `AUDIO_LAG`，禁用音频为 `VIDEO_ONLY`。时间戳校正计数不等于设备采样率补偿次数。文件回放按源 PTS 驱动，合成源由连续样本计数生成；这种对齐不能证明长时硬件漂移、声卡输出时延或浏览器扬声器同步。VAD 是自适应短时能量门控，不是语音识别；`voice_activity` 事件带 PCM PTS，不保存转写文本。

启用音频时，`--record-mp4` 写入 H.264 + UUID SEI 与单声道 AAC 48 kHz 双轨，独立样本时间基经 DTS 交织。默认录制队列仍然有界，不能保证所有负载下零丢帧。AAC 的尾部补齐与编码延迟单独计数；截尾验证只针对保留的完整片段，不是抗断电保证。原始麦克风音频可能包含个人信息，只应使用公开样本或本地合成数据；不要提交录制文件。

`RtTelemetryP10` 为独立 936 B 扩展，新增 `rt_engine_poll_latest_view_p10`、停止态 `rt_engine_configure_audio` 与线程安全 `rt_engine_set_audio_muted`。RTAV/RTFR JSON、Python 网关、右侧 `A/V Sync & Audio` 卡片和离线 HTML / research DICOM-SR JSON 同步发布后端、偏移、RMS、静音及计数；语义 JSON 仍非合规 DICOM-SR。AV-3 当时的 RTAV/RTFR 仅运送视频及遥测；AV-4 的 RTAV 提示音传输和浏览器播放见下一节，RTFR 仍不携带音频。

```bash
cpp_engine/build/rt_engine_cli.exe --serve --audio-source auto
cpp_engine/build/rt_engine_cli.exe --video data/test_videos/102.mp4 --mode fifo --audio-source synthetic --record-mp4 output.mp4
.venv/Scripts/python.exe -m engine.web_server --right-only --audio-source synthetic --audio-mute
.venv/Scripts/python.exe experiments/benchmark_av3.py
```

AV-3 实测归档：[av3_20261230T024230853510Z.json](experiments/av3_20261230T024230853510Z.json)。`102.mp4` 全 242 帧，实际视频编码器均为 `h264_qsv`，音频源显式选择 `synthetic`，AAC 48 kHz 单声道。配对输入为同一组解码帧和确定性诊断 SEI，不运行检测器，不可把计时直接与 AV-2 的检测/隐私处理/完整追踪快照实验比较。

| 实测项 | 纯视频 H.264 + SEI | 双轨 H.264 + SEI + AAC |
|---|---:|---:|
| 文件体积 B | 4753359 | 4831735 |
| 打开、编码、封装至 drain 总耗时 ms | 3784.9992 | 4094.0327 |
| 视频编码累计 ms | 1603.2573 | 1508.6799 |
| AAC 编码累计 ms | 0 | 569.2519 |
| 视频解码 / SEI 对齐帧 | 242 / 242 | 242 / 242 |
| 有效音频样本 / 尾部补齐样本 | 不适用 | 464640 / 256 |

双轨体积增加 **78376 B（1.648855%）**，总录制耗时增加 **309.0335 ms（8.164691%）**；一次顺序运行，非重复控制实验。合成源 242 次观测的偏移均值、P95 绝对值和最大绝对值均为 **0 ms**，20 次提示的首个非零 PCM 响应为 **0.021 ms**；AAC 解码提示阈值起点为 **1.291667 ms**，均非真实扬声器时延。共 5 个合成能量上升沿语音标记。截入最后媒体负载后仍解出 242 个视频帧与 463872 个音频样本，不等于任意断电恢复。

**硬件边界：**真实浏览器的 `auto` 路径激活了 `wasapi`，文件源视频 PTS 与实时麦克风检查时钟的单次观测为 **-460.766 ms / AUDIO_LEAD**，未满足 ±20 ms。界面及导出如实保留此状态；合成回放通过不代表实时硬件漂移校正或扬声器同步已经达标。当前无采样率漂移补偿/外设校准的长期临床验证。最终 Release 构建、51 项 C++ 和 145 项 Python 测试全部通过（**196/196，无跳过**）；真实 Chromium 静音控制、两种报告下载、离线 HTML、1440/1280/390 宽度无横向溢出及零外部页面请求均已检查。

### 2.9 AV-4 / P11 双时钟、浏览器提示音、原生 OSD 与 DICOM

`--clock-domain auto|file|live` 默认 `auto`：本地有限文件选择 `FILE_PTS`，合成音频按源 PTS 的绝对样本边界步进，不再将文件分析速度与 WASAPI 墙钟直接相减；`rtsp://`、`udp://`、`--live` 或 `--live-loop` 选择 `LIVE_MASTER`，以音频/单调时钟调度视频并丢弃落后帧。`--live-loop` 以源帧率循环文件，暂停与停止可中断等待。`--io-timeout-ms 2000` 限制 FFmpeg 打开、探测及读取操作，网络输入使用 TCP RTSP、低延迟选项和中断回调；网络恢复有界，不无限重试。网络源需显式使用 FFmpeg demuxer。

RTAV 保持 `RTAV | uint32_le json_len | UTF-8 JSON | Annex-B H.264 | PCM16LE`。`payload_bytes` 为视频与音频总长度，新增 `video_bytes`、`audio_bytes`、`audio_sample_rate` 和提示音起点 `audio_pts_us`。旧的 JSON/长度解析仍可读取，但旧 H.264 消费者若把整个载荷当视频，必须按新边界截取视频。RTFR 布局不变。仅合成提示音进入网络，麦克风数据不经 RTAV 发送；录制音轨与网络提示音的隐私边界不同。

浏览器初始静音，点击 `Audio Cue` 后在用户手势内激活本地 Web Audio。PCM 队列有界并按音频 PTS 调度；静音、断线、重置和暂停清理排队播放，禁用或受限的 AudioContext 安全静默。该控制不能证明声卡到扬声器的物理延迟，后台节流、丢包与离线快于实时的分析仍可导致浏览器重缓冲。

`--burn-osd` 或 `--burn-osd on` 开启原生四角框、半透明轮廓、WLI/NBI、设备标签、扫查速率条、四象限覆盖及物理尺寸 HUD，默认 `off`。仅在检测/追踪后渲染独立副本，再交给流编码器和 fMP4 录像；ONNX 与光流原图不被污染。物理尺寸只有有效标定时才标注 `CALIBRATED`，不表示临床测量准确。

`Export .DCM` 从两套服务的 `GET /api/export/dicom` 下载 `application/dicom` 附件 `endoscope_keyframe_sc.dcm`。纯 C++20 写出 DICOM Part 10、Explicit VR Little Endian、Secondary Capture SOP Class、匿名检查元数据、质控摘要及带 OSD 的 RGB 像素，未处理帧时返回 HTTP 409。无论录像是否烧录 OSD，SC 都使用独立叠加副本。`RtTelemetryP11` 为 952 B，保留原 936 B P10 前缀，增加时钟域、OSD 状态和单帧合成耗时；`rt_engine_configure_p11` 仅停止态可调用，`rt_engine_export_dicom_sc` 导出缓存关键帧。

SC 是研究演示影像，不是 DICOM-SR、PACS 互操作认证或医疗器械合规输出。边角遮挡不能保证图像完全去标识化；仅使用公开数据或合成样本，不提交真实患者图像、录音或临时导出文件。

```bash
cpp_engine/build/rt_engine_cli.exe --serve --burn-osd --clock-domain auto
cpp_engine/build/rt_engine_cli.exe --video rtsp://127.0.0.1:8554/demo --live --io-timeout-ms 2000 --burn-osd
cpp_engine/build/rt_engine_cli.exe --serve --live-loop --audio-source synthetic
.venv/Scripts/python.exe -m engine.web_server --right-only --burn-osd --clock-domain file
.venv/Scripts/python.exe experiments/benchmark_av4.py
```

AV-4 实测归档：[av4_20261230T033358828781Z.json](experiments/av4_20261230T033358828781Z.json)。两次均使用实际 QDQ 检测器、CPU 2 线程、`102.mp4` 全 242 帧及 560 × 480 原图；逐帧单步确保观测完整，负载目标放宽以固定光流预算。该设置不是持续实时吞吐试验。

| AV-4 实测项 | burn-osd off | burn-osd on |
|---|---:|---:|
| FILE_PTS 偏移均值 / P95 绝对值 / 最大绝对值，ms | 0 / 0 / 0 | 0 / 0 / 0 |
| OSD 单帧均值 / P95，ms | 0 / 0 | 7.364918 / 10.227380 |
| PCM16 网络载荷总量，B | 929280 | 929280 |
| PCM 相对不含 PCM 的 RTAV 字节开销 | 11.319442% | 11.361600% |
| fMP4 文件体积，B | 6526222 | 6495365 |
| SC 文件体积 / RGB 像素字节数，B | 808030 / 806400 | 808030 / 806400 |

242 对上游原始 BGR SHA-256 与检测/追踪框、置信度、ID 全部一致；标准播放器解码路径读出的录像首帧像素存在差异，证明 OSD 已写入视频。异步精修轮廓不属于确定性比较项。OSD 计时包含副本和绘制，不含编码；两次整管线耗时的波动不能作为 OSD 加速或减速结论。PCM 每帧 3840 B，48 kHz 单声道 16-bit，开销百分比不含新增 JSON 字段的额外成本，也不是实测 TCP 吞吐。

真实 Chromium 通过用户手势创建并运行 AudioContext，已调度 1920 个非零提示音样本，静音后队列清空，并实际下载、解析 `.dcm`；页面外部请求与控制台错误均为 0。该观测证明浏览器音频调度，不是扬声器声压或临床听觉验证。DICOM 用内置二进制解析核对魔数、Explicit VR、元信息长度、SOP UID 配对与完整 RGB 矩阵；本机未安装 pydicom，不宣称其解析通过。最终 Release 构建成功，C++ **54/54**、Python **157/157**，合计 **211/211，无跳过**；最后的浏览器观测字段调整后，AV-3/AV-4 Web 定向 **11/11** 及真实浏览器实验再次通过。

### 2.10 AV-5 / P12 定点 OSD、稳像 PiP、UDP/RTP 与健康探针

OSD 使用尺寸相关静态行跨度缓存、预烘焙 8×16 ASCII 字形和整数 `>> 8` Alpha 混合；输出仍为独立 BGR 图像，不修改推理/追踪原帧。`--pip-zoom [on|off]` 默认跟随 `--burn-osd`，也可独立启用。仅已确认病灶进入 PiP，以 0.25 增益平滑中心、外扩裁剪、双线性放大到 144×144；切换 ID、丢失目标、尺寸变化或空间不足时重置/隐藏，不把失锁区域继续显示为锁定病灶。

`--rtp-dst host:port` 打开真实非阻塞 UDP 发送器，复用 RFC 6184 单 NAL/FU-A、递增序列号和 90 kHz 时间戳。`--sdp-out` 可指定 SDP，否则写入 `stream.sdp`；收到编码器真实 SPS/PPS 后原子发布含 `sprop-parameter-sets` 的会话描述。RTP 只发送 H.264 + SEI，不发送麦克风或提示音；WebSocket 的 JPEG 回退不关闭独立 H.264/RTP。成功包/字节、丢弃和发送错误分别统计；UDP 无确认、重传或拥塞控制，不能据发送成功推断远端收到。SEI 内计数是封装前已完成发送量，外层 RTAV 和健康快照包含当前帧发送结果。

VAD 在 48 kHz 单声道上级联二阶 Butterworth 高通 300 Hz 和低通 3400 Hz，再联合带通能量与 20 ms ZCR（0.04–0.35）判定，保留去抖/挂起与提示音隔离。`vad_noise_suppressed` 统计原始能量阳性但联合判据拒绝的 20 ms 窗口，不是语音事件数；合成频段测试不能替代真实手术室录音评估。

`RtTelemetryP12` 为独立 1080 B 扩展，旧 P9/P10/P11 仍为 832/936/952 B。两套服务的 `GET /api/health` 返回状态、Windows 工作集（MiB）、实际工作/音频队列当前值与高水位、分阶段耗时、RTP 和 VAD 诊断；Python 非原生后端明确返回不可用原生项。详情面板和离线报告使用相同遥测。Windows 原生工作线程和 CLI 入口的 SEH 边界保留普通 C++ 展开，原生致命异常立即终止进程，不宣称故障后恢复或继续使用损坏状态。

```bash
cpp_engine/build/rt_engine_cli.exe --serve --burn-osd --rtp-dst 127.0.0.1:5004 --sdp-out stream.sdp
third_party/ffmpeg/bin/ffplay.exe -protocol_whitelist file,udp,rtp -i stream.sdp
cpp_engine/build/rt_engine_cli.exe --video data/test_videos/102.mp4 --pip-zoom on --rtp-dst 127.0.0.1:5004
.venv/Scripts/python.exe -m engine.web_server --right-only --burn-osd --pip-zoom on
.venv/Scripts/python.exe experiments/benchmark_av5.py
```

AV-5 正式归档：[av5_20261230T040909514290Z.json](experiments/av5_20261230T040909514290Z.json)。`102.mp4` 全 242 帧、560×480、CPU 2 线程、生产 DLL 单步，开启 HUD/PiP；计时包含输出副本、静态缓存首次构建和有目标时的 PiP，不含 H.264 编码。

| 实测项 | AV-4 历史基线 | AV-5 |
|---|---:|---:|
| OSD 均值 / P95，ms | 7.364918 / 10.227380 | 1.637455 / 3.851540 |
| 历史耗时 / 本次耗时，均值 / P95 | — | 4.497782 / 2.655400 |
| UDP 发出 / 收到包数 | 0 / 未测 | 6243 / 6243 |
| UDP 字节数 / 丢包率 | 未测 | 6591224 / 0% |
| RFC 6184 完整重组 / 同 PTS 视频载荷一致 / SEI 对齐 | 仅内存环回 | 242 / 242 / 242 |
| 接收端首末完整 AU 间重组帧率 | 未测 | 8.409556 FPS |
| 原始 SDP 的独立 FFmpeg 解码冒烟 | 未测 | 8 帧 RGB24 |
| 60 Hz 强噪声误标记，旧能量 / 新联合 VAD | 未测 | 5 / 0，两种相位均相同 |
| 调制 1 kHz 有效标记，旧 / 新 VAD | 未测 | 5 / 5 |

**本次未达到 OSD 均值 <1 ms 目标**；历史耗时比不是受控配对加速比。230 帧观测到确认轨迹；按渲染器准入条件推断 174 帧（71.900826%）满足 PiP 显示条件，该数量不是实际可见性遥测，真实裁剪/平滑像素由 C++ 测试验证。8.409556 FPS 受单步推理速度限制，不能解释为 UDP 网络容量；发送错误、丢弃、乱序、重复与序列缺口均为 0。FFmpeg 原封不动读取生成的 SDP，在独立不超过 16 源帧的冒烟中输出 8 帧。

健康快照显示调用进程工作集 231.804688 MiB、工作队列高水位 1；DLL 模式的进程包含 Python 和本机库，不是 DLL 独占内存。`stages_ms.total` 保留既有分析管线计时，OSD/stream_encode 单列，不是含编码的总端到端耗时。真实 Chromium 已验证 P12 详情、健康接口、视频像素及离线 HTML，在线页面与离线报告外部网络请求、控制台/脚本错误均为 0。Release 构建成功，C++ **58/58**、Python **176/176**，共 **234/234，无跳过**。原 167 条历史记录保留，新增 6 条 AV-5 记录；临时 SDP、媒体、浏览器配置与子进程均清理。

### 2.11 AV-6 / P13 SIMD OSD、异步媒体与 RTCP 自适应码率

OSD 按 CPU 与操作系统实际 AVX2 能力选择向量混合和 PiP 纵向插值；`--osd-simd off` 保留标量对照。`--async-media on|off` 控制有界媒体工作线程，默认开启；四个待处理槽位满时覆盖最旧任务，`encode_dropped_frames` 如实累计，停止/EOF 排空。任务拥有独立 BGR、音频及同帧追踪/遥测，不借用可复用推理 arena。旧 `step()` 保持编码完成语义，新增 `step_async()` 只等待推理结果发布；发布 FPS 不等于编码交付 FPS。

`--rtcp-port N` 是本地 RTCP 绑定端口，0 默认 RTP 目标端口加一；SR 发送到远端 RTP 端口加一，同机接收器需显式使用不同本地端口。真实 SR/SDES 和 RR 驱动码率：连续两份高丢包/抖动报告降档，连续八份低丢包低抖动报告增加 50 kbps，范围 450–1200 kbps。编码器下一帧安全重开并发 IDR。P13 独立追加 SIMD、RTCP/ABR 与媒体队列遥测，旧 ABI 不变。

实测归档：[av6_20261230T044856026648Z.json](experiments/av6_20261230T044856026648Z.json)。同一 `102.mp4` 全 242 帧配对、诊断 HUD/轮廓/雷达与实际可见 PiP：标量 OSD 均值/P95 **0.912717 / 1.294185 ms**，SIMD **0.755619 / 1.111200 ms**，配对耗时比 **1.207906 / 1.164673**；差异像素 **0**，最大通道误差 **0**。这组叠加是显式诊断输入，不是检测结果准确性评估；实际 CPU 两线程 QDQ 推理另测。

真实同步/异步推理发布吞吐 **17.310253 / 20.509999 FPS**，含媒体排空的输入吞吐 **17.301931 / 20.495598 FPS**，最终媒体丢弃 **0 / 16 帧**。单次顺序对照，不能当作统计性加速保证。

独立真实 UDP 接收器在前八个 AU 按每二十包丢弃三包，随后全部接受：实测应用层丢弃 **15.894040%**、非主动 UDP 缺失 **0 包**，SR/RR **4 / 242**，生产码率目标 **1200 → 450 → 1200 kbps**。完整逐帧码率/丢包/抖动时间线与每份 SR/RR 均在归档；这是本机应用层受控丢弃，不是 WAN 网络或临床验证。

```bash
.venv/Scripts/python.exe experiments/benchmark_av6.py --frames 4
.venv/Scripts/python.exe experiments/benchmark_av6.py --publish
```

默认全 242 帧只在构建与测试结束后运行；`--frames` 用于短检查。实验自动清理临时 JSON/SDP、UDP socket 与接收线程，沿用 `experiments/av6_<UTC>.json` 独占归档约定。已有 `experiments/results/` 时归档到该目录。`--publish` 仅在正式观测全部通过时追加六条 CSV 并刷新本节和报告，原 173 条历史记录及原始精度保留；也可用 `run_ablation.py --av6-archive PATH` 从既有成功归档发布而不重跑。

### 2.12 AV-7 / P14 RTSP 拉流、零分配 OSD、AVX2 色彩与双路 PiP

`--rtsp-port 8554` 开启默认关闭的 `/live` RTSP/1.0 服务，支持 OPTIONS、DESCRIBE、SETUP、PLAY、TEARDOWN；SDP 使用最新真实 SPS/PPS。每个客户端协商独立 RTP/RTCP UDP 端口，首帧等待新 IDR；断连释放会话。最多 16 个客户端、有界请求/响应和非阻塞发送。仅 IPv4 单播 UDP 媒体，不实现 RTP-over-RTSP/TCP、认证、TLS、音频或公网防护；仅在可信网络/本机使用。没有播放器按需鉴权，不能直接暴露至公网。

`--yuv-simd on|off` 控制 BT.601 limited-range YUV420P 的 16 像素 AVX2 定点内核；未标记矩阵/范围沿用 swscale 的 BT.601 limited 默认，检查 CPU/OS 能力后分派，非匹配色彩矩阵/范围/像素格式保留 swscale 回退。标量尾部支持奇数尺寸与独立步长。`OsdCompositor::render_into` 在尺寸预热后复用输出、裁剪和扫描缓冲；旧 `render` 仍返回独立所有权图像。零分配范围是预热的 OSD 渲染，不包含解码、编码和媒体任务快照。

`--aux-video <path|url>` 打开独立 FFmpeg 辅助源，按主源 PTS 采样、有限文件循环，左侧安全区显示 AUX FEED，和右侧病灶放大窗口错开；不是硬件 genlock 或跨设备同步保证。`--log-file <path>` 开启 1024 槽无锁 MPSC JSONL 后台日志，满队列丢弃并暴露计数，热路径无文件 I/O。Windows CLI 注册异常过滤器，致命 SEH 边界先尝试 MiniDump 再终止，不恢复损坏状态；按需快照接口供非崩溃测试。`.dmp` 含进程内存，须本地受控保存，禁止提交或随报告上传。

新增 1176 B `RtTelemetryP14`、`rt_engine_configure_p14` 和 `rt_engine_poll_latest_view_p14`，旧 ABI 尺寸不变。两套健康接口、详情面板、离线 HTML 和研究 SR JSON 同步 RTSP、双流、色彩分派与日志水位；未知值不伪造为零。

```bash
cpp_engine/build/rt_engine_cli.exe --video data/test_videos/102.mp4 --rtsp-port 8554 --aux-video data/test_videos/102.mp4 --burn-osd --yuv-simd on --log-file runtime.log
third_party/ffmpeg/bin/ffplay.exe -rtsp_transport udp rtsp://127.0.0.1:8554/live
.venv/Scripts/python.exe experiments/benchmark_av7.py --publish
```

实测归档：[av7_20261230T071215263063Z.json](experiments/av7_20261230T071215263063Z.json)；`102.mp4` 全 242 帧，OSD 预热后复用输出，合成诊断图层不是检测准确性评估。

| Measurement | AV7 observed |
| --- | --- |
| Warmed HUD + lesion PiP mean / P95, ms | 0.427643 / 0.599245 |
| Warmed HUD + dual PiP mean / P95, ms | 0.557528 / 0.809080 |
| YUV420P scalar / swscale / AVX2 mean, ms | 1.848964 / 0.180386 / 0.319807 |
| Scalar / AVX2 and swscale / AVX2 time ratio | 5.781492 / 0.564044 |
| Scalar / AVX2 max channel error, LSB | 0 |
| RTSP client decoded H264 / UUID SEI frames | 239 / 239 |
| Async log records / dropped / high-water | 244 / 0 / 1 |

均值/P95 <1 ms：**True / True**。较 AV6 历史 P95 1.111 ms 降低：**True**；历史 AV6 含首次缓存及独立输出分配，不作为配对加速比。swscale 是优化过的对照，不假设手写内核必然更快。真实本地 FFmpeg 拉流、ffprobe 解码、逐帧 UUID SEI 与辅助流闭环均单独校验，临时文件/进程自动清理。保留全部 179 条历史 CSV，每个新正式归档追加 6 条；详见实验报告第 19 节。

### 2.13 AV-8 / P15 双轨 RTSP、预触发事件录像与运行时控制

`--rtsp-port` now accepts independent TCP interleaved or UDP transports per track and up to 16 clients. Audio-enabled sessions advertise H264/90000 and MPEG4-GENERIC/48000/1 AAC-hbr with the actual AudioSpecificConfig. `--rtsp-auth <user:pass>` optionally challenges DESCRIBE/SETUP/PLAY with Basic realm EndoscopeRTSP. Basic is reversible encoding, not encryption: use an isolated trusted network or an authenticated encrypted tunnel; TCP traverses single-port policies, not arbitrary NAT routing or hospital security controls.

`--clip-dir` enables compressed H264+SEI/AAC GOP retention, first-confirmation and manual event triggers, pre5s plus post2s asynchronous remux. A manual event overlapping an active clip extends its post-roll without allocating another job; repeated automatic triggers remain rejected while collecting. The first retained frame is an IDR; history can extend to the preceding GOP, and startup/EOF cannot invent missing history. Retention and pending output are bounded; a slow disk can reject work and errors remain observable. No raw BGR history or video re-encoding is used for clips. Accepted jobs drain on stop; this is not fsync, crash recovery, clinical validation or a hard-real-time guarantee.

P15 appends a new telemetry structure without resizing P14 or older layouts. Both HTTP servers expose POST `/api/config` for confidence, ABR min/max, burn OSD and PiP, and POST `/api/clip/trigger`. Runtime changes are validated as one update and apply at frame/media boundaries without replacing the model or restarting the engine. The local cockpit preserves old IDs, adds Save Event Clip, event count and confidence controls; health and offline reports expose TCP/UDP and DVR counters. No new CDN dependency is introduced.

实测归档：[av8_20261230T083750872555Z.json](experiments/av8_20261230T083750872555Z.json)。`102.mp4` 全 242 帧，真实生产 DLL 与两个独立 FFmpeg 客户端。

| Measurement | TCP client | UDP client |
| --- | --- | --- |
| Decoded H264 / ordered UUID SEI frames | 239 / 239 | 239 / 239 |
| Decoded mono48k AAC samples | 459776 | 459776 |
| Receive FPS over common source-send window | 12.057107 | 12.057107 |
| Received container bytes | 3370835 | 3370835 |

Concurrent H264 and SEI equality: **True**; decoded audio payload equality: **True**. Saved clips **2**; manual clip decoded video / SEI **204 / 204**, AAC samples **390272**. Pre/post history **6.160 / 1.960 s**; trigger acceptance **0.012200 ms**. Full inference+media step mean / P95 / max **81.613473 / 98.125800 / 140.022700 ms**; media drops **0**. One CPU2 QDQ stepped localhost pass. Initial parameter-set frame and client negotiation excluded. Receive FPS uses shared source-send window, not link capacity. Trigger acceptance is timed separately from async mux/drain; no hard-real-time or statistically zero overhead claim. Temporary recordings and child processes cleaned.

```bash
cpp_engine/build/rt_engine_cli.exe --serve --rtsp-port 8554 --audio-source synthetic --clip-dir clips
third_party/ffmpeg/bin/ffplay.exe -rtsp_transport tcp rtsp://127.0.0.1:8554/live
.venv/Scripts/python.exe experiments/benchmark_av8.py --publish
```

CSV 原有 185 条记录逐字段保留，新增三条 AV-8 实测记录；重复发布同一归档不增行。

### 2.14 AV-9 / P16 原生 WebCodecs、RTSP 恢复与共享内存

Source: [av9_20261230T090328107069Z.json](experiments/av9_20261230T090328107069Z.json). One actual 242-frame source pass; separate short actual-UI acceptance.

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

### 2.15 AV-10 / P17 冷启动实测、HTTP HLS 与病例回看

Source: [av10_20261230T104156851381Z.json](experiments/av10_20261230T104156851381Z.json). Actual 242-frame source, separate full-source browser / HTTP acceptance.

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

### 2.16 AV-11 / P18 SRTP、多码率 HLS 与录像 SEI 同步回放

Source: [av11_20261230T113433895866Z.json](experiments/av11_20261230T113433895866Z.json).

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

### 2.17 AV-12 / P19 控制面保护、GPU 预处理与 EQI

[242-frame archive and EQI curve](experiments/av12_20261230T125801839369Z.json)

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

### 2.18 AV-13 / P20 YUV 异步回读、病例恢复与全链路延迟

[102.mp4: 242-frame archive](experiments/av13_20261231T023358873391Z.json)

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

### 2.19 AV-14 / P21 运动感知调度与 CPU 直通张量

[242-frame paired measurements](experiments/av14_20261231T042155266221Z.json) · effective FPS change **-29.45%**.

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

The [serialized pilot](experiments/av14_20261231T040418404384Z.json) regressed from 6.666 to 5.629 FPS. The final scheduler hands the tracker back after association so that the next flow decision and inference can overlap OSD and encoding. The CLI uses one OpenCV thread for half-scale LK to avoid nested worker contention. These are combined changes, not isolated effects. Compare tails as well as medians; host load and order are uncontrolled.

The AV13 column is a fresh control run, not the historical 11.42 FPS archive. Both use FIFO capacity 4, three warmups, two CPU threads, QDQ INT8, FFmpeg file clock, synthetic audio, SIMD OSD and synchronous H.264 event output; no governor, stage 2 or PHI masking on this public clip. Control: `--detect-interval 1 --flow-scale 1 --flow-reuse off --hsv-stride 1 --gpu-preprocess d3d11 --gpu-async on`. AV14: `--detect-interval auto` with half-scale LK, cached background points, 2×2 HSV sampling and CPU YUV input. Effective FPS uses processed frames from first capture through last inference decision, not display FPS. E2E includes encode completion. Percentiles are independent nearest ranks over the last 256 samples; skipped CPU preprocessing and inference contribute zero. Tracking includes the motion gate. The median does not measure the cost of a CNN call when most frames skip it.

416×416 AVX2 YUV420P → RGB NCHW FP32: **4.721213 ms/frame**, maximum absolute difference from scalar **0** across all 242 tensors. This excludes decode and verification. CPU inference prefers software planar decoding; BGR remains necessary for quality, display and appearance. Redacted images use masked BGR. An explicit D3D11 selection retains the GPU route.

`--detect-interval 1` remains the default. Fixed `2`/`3` are periodic controls. `auto` requires confident confirmed tracks, stable current flow and no rapid withdrawal, and skips at most twice. A new lesion cannot be discovered by CNN until the next keyframe. `POST /api/config` accepts `{"detect_interval":"auto"}` or 1–3. Schema 21 and the offline HTML / research SR JSON report skipped frames, reused points per processed frame and the last tensor path. `rt_engine_poll_latest_view_p21` returns 2296 bytes with the original 2272-byte P20 prefix.

```bash
.venv/Scripts/python.exe experiments/benchmark_av14.py
.venv/Scripts/python.exe experiments/run_ablation.py --av14-archive experiments/av14_20261231T042155266221Z.json
```

All 206 historical rows are retained. Each distinct AV14 archive adds three rows once.

### 2.20 AV-15 / P22 ORT 自旋、队列等待与外推回退

[Paired 102.mp4 measurements](experiments/av15_20261231T074329074398Z.json) · A → B → C, 242 consecutive outputs each, no FIFO or encoder drops. With full detection, disabling ORT spinning changed Infer P95 by **-6.857 ms** and P99 by **-25.605 ms** (B − A). Single sequential A/B/C round. Only A vs B isolates spinning; C changes scheduling, flow, HSV and tensor path too. Primary-only localization on sparse labels, not clinical sensitivity or a real-time guarantee.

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

### 2.21 AV-16 / P23 轨迹、伪影与抗丢包实测

[102.mp4 observations](experiments/av16_20261231T090731862873Z.json) · A0 → C0 → A1 → C1, 242 consecutive FIFO outputs each. A and C reuse the AV-15 settings above. `--kalman-track 0` keeps the prior tracker, `1` (default) enables the four-state constant-velocity center filter. Both use the same artifact policy. Single sequential round; sparse single-lesion annotations; primary predictions are not detections. Synthetic artifacts and local loss injection are not clinical or WAN validation.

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

[Earlier C1 trial](experiments/av16_20261231T083555078158Z.json): fixed process noise, one stripe, tail P95 35.972 px, artifact mean 0.7031 ms. The revised filter adds bounded position uncertainty for camera sweep, larger for rejected warps. The detector splits large tracker frames into four independent row ranges and joins their seams. This is same-clip tuning, not held-out validation.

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

### 2.22 AV-17 / P24 融合前端与多片段实测

[Archived frame observations](experiments/av17_20261231T095747402252Z.json) · One workstation, two counterbalanced paired rounds on the same clip, four sparse-label sources, and two modeled stress cases. This is not a clinical validation or prevalence estimate.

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

### 2.23 AV-18 / P25 光学脱敏与精密 HUD 实测

[Archived frame observations](experiments/av18_20261231T103737537997Z.json) · One sequential round on one workstation and clip; synthetic glyph attenuation is not OCR, clinical validation or a guarantee of de-identification.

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

### 2.24 AV-19 / P26 毛玻璃脱敏与轨迹、雷达实测

[AV-19 observations](experiments/av19_20261231T115426765525Z.json) · [AV-18 historical reference](experiments/av18_20261231T103737537997Z.json) · One sequential pair on one workstation and clip. Synthetic glyph attenuation is not OCR, a de-identification guarantee or clinical validation.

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

### 2.25 AV-20 / P27 剧院驾驶舱与关键帧对比

[AV-20 browser observations](experiments/av20_20261231T125549647845Z.json) · One local headless replay; Canvas draws are not display presents, clinical imaging or native throughput.

**Theater Focus (F).** Toggle the enlarged viewport and glass HUD. Cyan indicates scanning, amber indicates glare or withdrawal caution, and red indicates a confirmed observed primary track. The default 2.5× loupe samples only a local region of the decoded right feed on hover or lock. Its green/blue contrast is simulated, not acquired NBI. Tick marks are angular; a 1 mm reference appears only with a valid scale and sufficient space. The independent 95% ellipse uses the predicted center and native position covariance, not box size. Spatial Contours is a geometric attention proxy with optical-flow particles, not a probability map.

**Frame review.** Pipeline Waterfall shows decode, quality, preprocess, infer, postprocess, track and encode costs against 40 ms / 25 FPS. Hatched rows indicate skipped inference; stage sums are not E2E latency. Scrolling uses animation frames while visible, not a fixed 60 FPS guarantee. The filmstrip retains up to 16 decoded lock/suppression events. Wipe compares the same received frame before and after browser contrast, never a different FIFO timestamp. Export HTML embeds event images and interactive sliders; avoid sharing sensitive content. Reset clears the session collection.

**P27.** `rt_engine_poll_latest_view_p27` and `/api/health` schema 27 add `kalman_cov_rx`, `kalman_cov_ry` (one-sigma semiaxes in pixels; zero when unavailable natively), `kalman_cov_angle_rad`, `last_frame_infer_ms`, `last_frame_track_ms` and `frame_infer_skipped`. `RtTelemetryP27` is 2456 bytes with the original 2416-byte P26 prefix. P8–P26 polls remain available. No extra image transmission.

**Replay.** Chrome/159.0.8154.113, 1440×960, embedded server, CPU INT8 QDQ, two threads, detect interval 2, `102.mp4`. Theater, loupe, ellipse and spatial contours enabled. Over 4.433 s after startup: 18 received (4.06 FPS), 18 successful right Canvas draws (4.06 FPS), 17.82 animation callbacks/s. Full run: 111 skipped-inference samples, 2 retained events. Live/offline split moved to 78% / 79%; 0 console errors, 0 external requests, 0 offline network requests.

```bash
.venv/Scripts/python.exe experiments/benchmark_av20.py
.venv/Scripts/python.exe experiments/run_ablation.py --av20-archive experiments/av20_20261231T125549647845Z.json
```

### 2.26 AV-21 / P28 三维扫查与浏览器视觉层配对实测

[AV-21 原始记录](experiments/av21_20261231T135343043608Z.json) · `Chrome/159.0.8154.113` headless，1440×960，单个浏览器和本地嵌入式服务，`102.mp4`，CPU INT8 QDQ、2 线程、检测间隔 2。按表序各回放一次，固定剧场布局、滚动位置与鼠标位置。在源帧索引 16–220 内，取两组共同观测到的最早与最晚帧为相同边界，以实际计数差和单调时钟计算。只切换 Effects，不改变原生处理、解码、遥测和图表。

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

### 2.27 AV-22 / P29 帧工作区、熔断与跨线程追踪

[AV-22 实测记录](experiments/av22_20270101T043115751884Z.json)。三组均使用 LDPolypVideo `102.mp4`（25 帧/秒）和 `polyp_best_int8_qdq.onnx`，每组独立进程。FIFO 容量 1，CPU INT8 QDQ，ORT 2 线程，预热 3 次，逐帧请求检测，关闭二阶段与负载调节，启用 OSD 与 H.264，提交媒体后等待编码。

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

### 2.28 AV-23 / P30 物理量估算、结构化导出与安全联锁

[AV-23 逐帧实测记录](experiments/av23_20270101T091805113547Z.json)。在 `102.mp4`（560 × 480）上用 `polyp_best_int8_qdq.onnx` 逐帧运行 Release DLL，CPU 预处理，ORT 2 线程，每帧请求检测，启用启发式轮廓，使用同步 MJPEG，关闭音频，看门狗超时 1000 ms。连续读取 242 帧，有效 164 帧，缺测 78 帧。统计仅含有效帧，同一目标可出现多次，跟踪可能沿用历史轮廓。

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

### 2.29 AV-24 / P31 多尺度 Frangi 与四序列 FROC、TTFD

[逐帧实测数据](experiments/av24_20270101T102221085346Z.json) · [风险与回归双向追溯](docs/IEC_62304_TRACEABILITY.md)。本项目为公开数据研究原型，未经临床验证或 IEC 62304 认证。VDI 是图像纹理代理，不能用于诊断或推断真实微血管密度。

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

[逐序列工作点](experiments/ablation_report.md)及 [CSV](experiments/ablation_summary.csv) 保留各阈值结果。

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

### 2.30 AV-25 / P32 折皱遮挡记忆与清洁度代理

[逐帧实测归档](experiments/av25_20270101T110303839389Z.json)。每格按关闭 / 开启记忆排列。两组均使用 CPU、2 线程、逐帧推理、置信度阈值 0.15、25 fps。同一序列的实测框与清洁度逐帧一致。合计 614 帧，独立事件由 9 个变为 8 个，召回 1 次。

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

### 2.31 AV-26 / P33 OpenIGTLink v3 导航推流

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

[本轮原始计时与计数](experiments/av26_20270101T120032716295Z.json)。在 `102.mp4` 上按无订阅、单订阅顺序各回放 242 帧，CPU 双线程、INT8 QDQ、逐帧推理、同步 MJPEG、音频关闭。序列化计时含 BGR 转 RGB、封包与 CRC，不含推理、姿态计算和 socket 写入。端到端从首个 step 前计至末帧处理和 TCP 接收均完成，按十进制 Mbit/s 计，独立客户端随后逐包校验。无订阅时未生成报文。单次配对 FPS 变化为 **+18.10%**，受顺序与系统负载影响。点数按逐帧记录累计，同一目标可多次出现。此结果只覆盖本机回放。

```powershell
.venv/Scripts/python.exe experiments/benchmark_av26.py
.venv/Scripts/python.exe experiments/run_ablation.py --av26-archive experiments/av26_20270101T120032716295Z.json
```

### 2.32 AV-27 / P34 径向照度与肠腔中心

[逐帧实测归档](experiments/av27_20270102T024122637210Z.json)。LDPolypVideo `102.mp4`，560×480，`polyp_best_int8_qdq.onnx`，CPU 双线程，阈值 0.15，逐帧推理，同步 MJPEG，关闭音频和导航服务。每组 4 轮 × 242 帧，交替模式并平衡开关先后顺序。先各预热 12 帧，正式轮次各建独立会话，保留每轮首帧。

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

### 2.33 AV-28 / P35 工作流阶段与自动留图

[逐帧实测归档](experiments/av28_20270102T045815072959Z.json)。LDPolypVideo 四段短视频，560×480、25 FPS，CPU 双线程，`polyp_best_int8_qdq.onnx`，阈值 0.15，每段独立启动原生 DLL，逐帧同步推理，MJPEG，关闭音频、导航与光照补偿。检查阶段是基于运动与光学特征的启发式时序代理，未经完整解剖部位标注验证。四段中未触发冲洗、干预，相应分支仅有合成测试证据。阶段占比不能解释为识别准确率。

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

### 2.34 AV-29 / P36 器械交互与定量冻结

[逐帧数值归档](experiments/av29_20270102T073151661927Z.json)。InstrumentGuard 默认开启，使用纯 C++ 与已有 OpenCV，无需器械分割权重。金属高光与轴向几何启发式检测，未经真实手术器械像素真值标定。仅供教学研究，不能用于临床避碰或切除决策。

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

### 2.35 AV-30 / P37 管腔覆盖拼图与联合研究表型

[逐帧遥测与关键帧网格](experiments/av30_20270102T081509204427Z.json)。管腔拼图与 Paris/NICE 分级均为二维研究代理，未经病理切片金标准或双目几何标定验证。图像亮度梯度、色度和血管纹理不能确定真实隆起高度、黏膜面积或组织学性质。仅用于算法演示。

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

### 2.36 AV-31 / P38 镜面高光漫反射修复

[逐帧实测与误差统计](experiments/av31_20270102T094150930841Z.json)。镜面高光漫反射修复是基于有效邻域插值的实时几何代理，无法还原大面积饱和截断下的真实黏膜细节。仅用于算法演示，不能据此判断病理性质或真实血管密度。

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

### 2.37 AV-32 / P39 边界不确定性与尺寸分档

[逐帧记录与注入轮廓](experiments/av32_20270102T105654597595Z.json)。边界不确定性和 5 mm / 10 mm 尺寸分档是基于名义工作距离与二维图像梯度的研究代理，未经实体标定尺或离体病理测量验证。 分档只描述尺寸，不能据此判断病理风险。半宽是启发式误差带，没有统计置信水平。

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

### 2.38 AV-33 / P40 光度校准、管腔约束与离线归档

[逐帧轨迹和打包耗时](experiments/av33_20270102T114555200164Z.json)。向心阻尼是名义管腔几何约束代理，未经真实电磁或光学空间定位仪标定。 偏心距表示探头横向位置到虚拟轴线的距离。该读数受算法约束，不能用来估算真实定位误差或声称临床精度。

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

### 2.39 AV-34 / P41 安全优先双阈值多病灶追踪

[逐帧观测、配对计时与输入摘要](experiments/av34_20270102T123007164674Z.json)。表中箭头均表示关闭 → 开启 Safety-First。低阈值关联可改善微小目标连续性，也可能引入短时低置信度候选波动，需结合时间持续性滤波综合判读。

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

## 3. 消融实验与传输实测

调度和追踪数据来自 `101.mp4`、`102.mp4`、`103.mp4`、`117.mp4`，共 614 个源帧。3.3 为 P1 串行复测，3.5 为 P3 打包对照，3.6 为 P2 消融，3.7 为 P4 实际服务对照，3.8 为 P5 分割、合成标定与异步计时，3.9 为 P6 后端探测与相对深度测速，其余表格保留 P0 实测。量化数据来自 CPU 基准，Web 传输单独使用 `102.mp4` 配对测试。详见[实验报告](experiments/ablation_report.md)和[逐视频数据](experiments/ablation_summary.csv)。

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

P1 的未校准扫查监测按光流内点位移和源帧间隔估算图像速度，结合清晰度分级。两组内点不同，读数降低不代表实际退镜变慢，也不能判断运动方向。独立的快速模糊平移测试末帧为 448.2 px/s，16 帧中 10 帧为 RAPID，触发 1 次告警。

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

`102.mp4`，560 x 480，Static QDQ INT8，CPU，JPEG 质量 75。每轮剔除前 10 帧，连续 3 轮各 232 对。两条路径使用同一未绘制标注的 BGR 帧和相同遥测字段；Windows WIC 与 Python OpenCV 的 JPEG 字节流不同，但覆盖相同 232 个源帧。

| 路径 | 平均打包 (ms) | 中位数 (ms) | JPEG 编码 (ms) | 其余打包 (ms) | 消息 (B/帧) | WebSocket (KB/帧) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python JPEG + Base64 JSON | 6.772 | 5.607 | 3.573 | 3.199 | 48,759.8 | 48.764 |
| C++ WIC JPEG + RTFR | 10.920 | 7.049 | 10.080 | 0.841 | 37,393.9 | 37.398 |

相同帧率下，右路 WebSocket 带宽需求降低 23.31%。按本机回环连接实收字节统计，关闭消息压缩，含 WebSocket 帧头，不含握手、TCP/IP 头、左路和控制消息。1 KB = 1,000 B。

本机平均打包总耗时增加 61.25%。去掉 Base64 后，C++ 其余打包从 Python 的 3.199 ms 降到 0.841 ms，但原生 WIC JPEG 编码更慢。以上不含推理、网络等待和浏览器渲染，不能据此推断端到端延迟下降。

### 3.6 P2 异步精修、形态学与负载保护

四段视频各跑一次开关对照，按视频交替顺序。两组均为 CPU、4 个 ORT 线程、Static QDQ INT8、IoBinding、容量 4 的 ring，用 `--no-governor` 固定光流上限 80。精修开启时最短间隔为 3 个源帧。

| 旁路 | 采集 / 发布 | 平均 freshness (ms) | 平均结果 E2E (ms) | 有效 FPS | 精修完成次数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 关闭 | 614 / 231 | 219.095 | 259.099 | 5.748 | 0 |
| 异步开启 | 614 / 318 | 138.499 | 174.962 | 9.033 | 68 |

主干只交换任务与结果，不等待分割。两组的主机负载和实际处理帧集合不同，不能把延迟下降或 FPS 上升归因于开启了精修。另用有界 FIFO 不丢帧回放，614 帧上主干调用精修器平均耗时 **0.012860 ms**，P95 **0.051515 ms**。计时包含查表、触发时的裁剪与投递，也包含未触发帧，不含旁路线程计算或其 CPU 竞争。

| 样本来源 | 有效配对 | 矩形 / FOV | 掩码 / FOV | 掩码 EMA | 等效直径 / 对角线 | 平均框选高估率 | 平均圆度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ring 异步开启 | 67 | 4.624% | 1.109% | 1.022% | 7.571% | 76.768% | 0.323 |
| FIFO 全帧回放 | 100 | 4.014% | 0.998% | 0.993% | 7.363% | 73.790% | 0.345 |

全帧回放完成 102 次精修，按视频、ID 和来源帧去重后，四段分别得到 39、58、0、3 个成功合并的测量。没有有效掩码不按零面积计入。高估率先在同一帧用未平滑面积计算，再对样本取均值。**这里比较的是框与算法掩码，不是人工真值。** 色度阈值可能只分出病灶的一部分，也可能选中背景，不能据此认定检测框的真实误差或分割准确率。

压力测试在预热后第 4 至 8 次推理内注入等待。默认 120 ms 目标、每次加 200 ms 时，四段均进入 `DEGRADED`，259 个结果中 243 个处于该档，片尾前均未恢复。部分降级在注入前已经开始。另用 240 ms 目标、每次加 400 ms 测试恢复余量：`101.mp4` 在源帧 15、26 逐级降级，在 93、102 逐级恢复至 `FULL`，其余三段结束前未完全恢复。注入模拟服务时间变长，不等同于实际 CPU 抢占。逐段变化见[报告第 7 节](experiments/ablation_report.md#7-p2-asynchronous-roi-and-load-control)。

### 3.7 P4 原生推流与确定性回放

`102.mp4`，560 × 480，CPU、Static QDQ INT8、4 个 ORT 线程、JPEG 75。FastAPI 只转发 DLL 的 RTFR，关闭左路。按网关、原生、原生、网关串行运行，四轮各收到 242 帧，每轮去掉前 10 帧，每条路径统计 464 帧。单位为 ms/帧。

| 路径 | 平均 E2E | P95 E2E | 原生主干 | JPEG + RTFR | 剩余耗时 | 服务进程 CPU 时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FastAPI 转发 | 122.727 | 173.859 | 97.910 | 7.875 | 16.942 | 312.365 |
| C++20 直推 | 128.025 | 213.289 | 111.249 | 7.840 | 8.937 | 334.388 |

E2E 从解码前到回环客户端收完整消息，不含浏览器绘制。剩余耗时为 E2E 减主干和打包，含快照、轮询、发送和接收调度，不是纯网络时间。原生路径这部分少 8.005 ms，但主干多 13.339 ms，平均 E2E 反而多 5.298 ms。CPU 是整个服务进程树的累计用户态和内核态时间，包含推理。两条路径共用 C++ 打包器，不能据此认定直推降低了总延迟或 CPU。

录制 242 帧共 195,152,712 字节，CRC32 全部通过。1.0x / 0.25x 回放的首末帧跨度为 11.375 / 45.370 s，目标 11.341 / 45.363 s。两档重录文件均与原件逐字节一致。上、下、左、右平均覆盖率分别为 65.681%、24.038%、86.138%、19.855%，本片没有盲区告警；合成快速模糊扫查触发四位掩码 `0x0F`。详见[报告第 8 节](experiments/ablation_report.md#8-p4-native-streaming-and-replay)。

### 3.8 P5 异步分割与活检钳标定

本地 LitePolypUNet 用 640 个框内椭圆弱标签和 256 个合成样本训练 320 步，导出的 ONNX 为 99,805 字节。三种方法共用给定框，直接比较原生分割像素，不用显示用的 24 点轮廓反推掩码。每组 128 个 ROI，下表为逐 ROI 均值，边界带宽取裁剪图对角线的 2%。

| 参考掩码 | 方法 | Dice | 前景 mIoU | Boundary IoU |
| --- | --- | ---: | ---: | ---: |
| 验证集 Weak-GrabCut | BOX | 0.27215 | 0.18331 | 0.01845 |
| 验证集 Weak-GrabCut | HEURISTIC_ROI | 0.27879 | 0.19466 | 0.09281 |
| 验证集 Weak-GrabCut | ONNX_SEG | 0.31838 | 0.22442 | 0.03164 |
| 合成像素真值 | BOX | 0.76915 | 0.62715 | 0.03510 |
| 合成像素真值 | HEURISTIC_ROI | 0.98756 | 0.97599 | 0.83871 |
| 合成像素真值 | ONNX_SEG | 0.91690 | 0.84786 | 0.29114 |

**Weak-GrabCut 是框约束、中心播种的弱参考，不是人工像素真值。** 光照和纹理会影响其边界。ONNX 与该参考的 Dice 和前景 mIoU 更高，但 Boundary IoU 低于启发式方法（0.03164 对 0.09281）。在有像素真值的合成样本上，启发式方法三项指标均更高。不能据此认定 ONNX 改善了真实病灶的边界精度。

**标定前提**：合成视频用固定框定位器、7.0 mm 全开钳口和圆形目标，假设钳尖与目标位于同一焦平面、局部放大率相同。首轮比例尺平均绝对百分比误差（MAPE）为 **1.0584%**，不是直径或面积误差，也未验证真实器械检出。钳口倾斜、未完全张开、深度差、镜头畸变或比例尺保留期间的工作距离变化均可使换算失效。

| 合成标定复测 | 后端 | 有效组 | 比例尺 MAPE | 等效直径 MAE (mm) | 面积 MAE (mm²) |
| --- | --- | ---: | ---: | ---: | ---: |
| 整套评测 | HEURISTIC_ROI | 4/6 | 1.0553% | 0.0948 | 1.4228 |
| 整套评测 | ONNX_SEG | 4/6 | 1.0330% | 0.4919 | 8.2823 |
| 单独复测标定 | HEURISTIC_ROI | 6/6 | 1.0584% | 0.1184 | 2.3719 |
| 单独复测标定 | ONNX_SEG | 6/6 | 1.0584% | 0.5804 | 11.9038 |

六档钳尖间距为 36、48、60、70、84、96 px，每档只取 48 帧内首个有效尺寸。整套复测中两种后端各有两档未取得有效尺寸，不按零误差计入；单独复测得到完整六档，复现了首轮比例尺误差。相同比例尺下，掩码差异仍会影响尺寸估计。

**异步开销**：首轮 ONNX 主干派发增量为 **0.0189 ms/帧**，旁路任务平均耗时 **78.9047 ms/次**。前者包含未触发帧上的查表，不含比例尺计算；后者包含分割和后处理。两者分母不同，不能据此推断端到端加速比。

另用 `102.mp4` 复测：FP32 检测器、FIFO、CPU 4 个 ORT 线程、关闭调速器，各后端按正序和逆序各跑一次，每次 242 帧。表中为两次运行的均值，P95 也先分轮计算再取平均。

| 后端 | 任务数/轮 | 平均派发 (ms/帧) | 派发 P95 (ms/帧) | 旁路 (ms/次) | Stage 1 推理 (ms/帧) |
| --- | ---: | ---: | ---: | ---: | ---: |
| DISABLED | 0 | 0.0010 | 0.0014 | 不适用 | 312.0883 |
| HEURISTIC_ROI | 59.5 | 0.0233 | 0.0783 | 207.1992 | 289.6276 |
| ONNX_SEG | 62 | 0.4242 | 0.0716 | 158.7314 | 216.6055 |

本次 ONNX 平均派发比关闭旁路多 0.4232 ms/帧，均值高于两轮 P95 的平均值。首轮开销不是稳定上限，主干推理耗时变化也不能归因于分割后端。三组在这段真实视频上的有效标定帧均为 0。详见[报告第 9 节](experiments/ablation_report.md#9-p5-segmentation-and-forceps-calibration)。

### 3.9 P6 后端探测与相对深度测速

Windows 11、i5-1135G7、Iris Xe。项目的原生和 Python ORT 1.32.0 仅列出 Azure、CPU；目标本地后端中只有 `CPU:AVX2` 可用。实测 `117.mp4` 上 `auto`、`dml`、`openvino` 全部回退到 `CPUExecutionProvider`。**没有 GPU 实测数据，也未验证 GPU 零拷贝。**

四段视频每组 614 个源帧，Static QDQ INT8、Ring、4 个 ORT 线程。下表为最终复测，历史基线见 3.2。

| CPU 路径 | 结果帧 | 平均推理 / P95 (ms) | 有效 FPS | 陈旧帧丢弃率 | 深度代理平均 / P95 / 最大 (ms) | ≥ 0.2 ms |
|---|---:|---:|---:|---:|---:|---:|
| 常规 Run | 355 | 67.7642 / 98.1747 | 14.0974 | 42.1824% | 0.014494 / 0.019890 / 0.296800 | 2/355 |
| IoBinding | 349 | 68.8513 / 103.6322 | 13.8228 | 43.1596% | 0.013742 / 0.026320 / 0.082000 | 0/349 |

本轮 IoBinding 未显示稳定加速。首次压测两组平均推理分别为 102.6559 和 105.3844 ms，主机运行波动明显。最终深度代理 702/704 帧低于 0.2 ms，不能保证最坏耗时。采样网格调整不能解释检测器耗时的全部变化。

下表统计合成流中的 **RAPID 帧**，每个场景 3 个随机种子、每段 32 帧，计入初始化及连续帧确认。原始与校准判定复用同一份光流及模糊评分。

| 场景与指标 | 原始像素测速 | 深度代理 | ONNX 深度网络 |
|---|---:|---:|---:|
| 近壁微颤误报率 | 75/96（78.13%） | 0/96（0.00%） | 0/96（0.00%） |
| 远腔快速退镜检出率 | 0/96（0.00%） | 76/96（79.17%） | 76/96（79.17%） |

代理将近壁平均速率从 332.9454 降到 237.0172 px/s，将远腔平均速率从 192.6358 提到 357.9634 px/s。远腔仍有 20 帧未达 RAPID。网络（67,780 B）拟合的是合成光照先验，没有真实内镜深度监督。曝光、反射率、镜面高光、光学模式和组织形变都会干扰估计。四段真实视频用于性能测量，不用于证明退镜速度准确性。

### 3.10 P7 三梯度混沌压测与隐私边界

原始归档：[p7_chaos_20261229T103303462835Z.jsonl](experiments/p7_chaos_20261229T103303462835Z.jsonl)。每组完整顺序处理 `102.mp4` 的 242 帧，共 13 组、3146 次处理；CPU:AVX2、Static QDQ INT8、4 个推理线程、Governor 目标 60 ms、自动脱敏和挖掘开启。不按源帧率限速，不剔除预热帧。主干计时不含 JPEG/RTFR 与浏览器接收，不能当作 Web E2E。模糊、脉冲高光和 CPU 注入窗口为 `[44,108)`；全像素水柱替换从帧 44 起持续 16/48/64 帧，不沿用原病灶阳性标签。强度依次为模糊水平核像素、高光半径像素、水柱帧数、CPU 负载进程数。

| 场景 | 强度 | 质量退化/窗口帧 | 匹配/阳性标注帧 | 窗口候选过滤 | 主干 P50 / P95 (ms) | 观测轨迹恢复（帧） | 保存样本 |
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

“观测轨迹恢复”是扰动结束后首次连续 3 帧有实测轨迹的起始延迟，不要求原 ID 或标注病灶匹配。仅轻度模糊和轻度高光在 14 帧后连续恢复原 ID，但没有 HSV 事件。**13 组 HSV Re-ID 与过期库找回均为 0**，不能据此宣称长遮挡找回通过。质量评分在所有窗口结束后即恢复，三档水柱窗口均无实测轨迹误报。

每组仅有 **0.08 s** 明确标注的真实阴性，0 次事件不能证明长期低误报率；非水柱扰动窗口没有明确阴性标签，FPM 为 N/A。合成水柱分别为 0/0.64 s、0/1.92 s、0/2.56 s，合成 FPM 均为 0，不与真实数据混合。窗口候选过滤数不等于经标注确认的误报数。累计保存 3 例候选，丢弃/错误均为 0，临时挖掘图像已清理。

| PHI 调用帧数 | P50 (ms) | P95 (ms) | P99 (ms) | 最大 (ms) | ≥0.15 ms |
|---:|---:|---:|---:|---:|---:|
| 3146 | 0.139150 | 0.562500 | 4.115180 | 219.298600 | 1358（43.17%） |

**中位数达到 0.15 ms 级别，不代表逐帧预算或尾延迟达标。** 主机在对照组已接近 100% CPU；全部条件 Governor 的注入前/窗口峰值/最终档位均为 **2/2/2**，未恢复 FULL。耗时不单调，无法独立归因于新增 CPU 负载，不能包装为严格实时或自愈性能通过。完整定义见[报告第 11 节](experiments/ablation_report.md#11-p7-privacy-hard-example-mining-and-chaos-replay)。实现验收为 C++ 45/45、Python 106/106，共 **151/151，无跳过**；此后新增的归档保护测试单独统计。

### 3.11 P0-P8 全链路架构演进

下列证据来自不同轮次、主机负载和帧集合，描述能力演进，不能相加为累计加速曲线。CSV 原样保留截至 P7 的 150 条历史记录（其中 14 条 P7、8 条架构记录），AV-1 再新增 5 条实测与 1 条 P8 架构记录，共 156 条；架构记录是定性汇总，不是新增实测样本。

| 阶段 | 能力 | 归档证据 | 限制 |
| --- | --- | --- | --- |
| P0 | 覆盖环、C++20 主干、Static QDQ INT8 | 历史四视频推理均值 60.963 ms；15.572 有效 FPS | CPU 实测；丢帧 36.319%；量化 mAP@50 下降 0.019638 |
| P1 | 4-DoF 光流、时域门控、HSV 外观 Re-ID | 历史主 ID 切换 0；阳性匹配 43/68；预测期找回 1 | 过期库找回 0；稀疏标注，不证明长遮挡恢复 |
| P2 | 低优先级异步精修与负载控制 | FIFO 派发均值/P95 0.012860/0.051515 ms | 不含旁路计算；240 ms 对照仅一段恢复 FULL |
| P3 | 原生 JPEG、RTFR 与借用内存桥接 | 配对 WebSocket 字节减少 23.31% | 本机平均打包增加 61.25%，非端到端加速 |
| P4 | 原生 WebSocket、录放与运动雷达 | 242 帧 CRC 通过；两档回放重录字节一致 | 原生平均 E2E 多 5.298 ms；覆盖率为图像运动代理 |
| P5 | 本地 ONNX 分割与活检钳比例尺 | 弱参考 Dice 0.31838；单独合成标定 MAPE 1.0584% | 非人工像素真值；需全开、同焦平面；比例尺误差不是尺寸误差 |
| P6 | EP 探测与相对深度测速 | 实际仅 CPU:AVX2；合成远腔 RAPID 76/96 | 无 GPU 实测；深度为合成光照先验，不是物理距离 |
| P7 | 角落脱敏、异步挖掘、研究 SR JSON 与混沌回放 | 151/151 实现测试；13 组/3146 帧；保存候选 3；保留 94 ID | PHI 尾延迟超预算；HSV 恢复 0；Governor 2/2/2；非合规 DICOM SR |
| P8 / AV-1 | 原生 FFmpeg、有界 fMP4 H.264 录制、本地 ECharts 与离线交互报告 | 解码/录制均 242 帧；实际 QSV 编码；断网报告缩放与缺库降级通过 | 本机 CPU 解码；截尾非抗断电；图表限频不代表零开销 |

### 3.12 AV-1 原生媒体与离线驾驶舱实测

原始归档：[av1_20261229T120809702631Z.json](experiments/av1_20261229T120809702631Z.json)，完整口径见[报告第 13 节](experiments/ablation_report.md#13-av-1--p8-native-media-and-offline-cockpit)。102.mp4 全 242 帧、560 × 480、25 FPS、默认 PHI；解码不做推理或播放限速，录制另跑一遍，不把编码开销混入解码对照。

| 解码请求 / 实际后端 | 帧数 | 打开至 EOF (ms) | 平均 decode (ms) | 平均 demux / swscale (ms) |
|---|---:|---:|---:|---:|
| OpenCV / OpenCV | 242 | 1650.5937 | 6.425450（含转换） | 未暴露 |
| FFmpeg CPU / FFmpeg-CPU | 242 | 768.3305 | 1.017475 | 0.409468 / 1.513945 |
| FFmpeg 优先硬解 / FFmpeg-CPU | 242 | 802.5705 | 0.934288 | 0.285209 / 1.781473 |

本机实际硬解帧数 **0**，不宣称 D3D11VA 加速；PTS 全部严格递增。上表是顺序单次工作站测量，打开至 EOF 包括 PHI 和队列消费，不能作为多轮受控结论或推理 E2E 加速比。

录制实际打开并使用 `h264_qsv`，242 帧编码、0 丢帧。RTRC 为 **195152712 B**，H.264 fMP4 为 **5004608 B**，体积比 **38.994605×**；H.264 有损，不替代 RTRC 的像素/CRC 契约。编码器 send/receive 平均 **13.157596 ms/帧**，MP4 入队复制 **0.738274 ms/帧**；RTRC append **13.500984 ms/帧** 可能包含队列等待，二者不是同口径编码耗时。完整 MP4 经标准解码器返回 242 帧；在最后 mdat 内截到 4826459 B 后，保留 9 个前置完整片段，解码器返回 233 帧（包含残片可读部分），预期会报告尾部 NAL/partial-file 错误。不能由此推导任意截断、文件系统损坏或掉电恢复保证。

真实无头 Chromium 的 4.2204 秒观测中，rAF 回调 **195 次 / 46.204151 Hz**、不同右侧接收帧 **16 帧 / 3.791110 FPS**、图表刷新 **14 批 / 3.317221 Hz**，console error 与外网请求均为 **0**。图表满足 5 Hz 上限但没有持续达到 5 Hz，rAF 也没有达到 60 Hz；没有 Canvas-only 配对对照，不能声称零额外开销。实测通过本地双轴趋势渲染/滚轮缩放、真实 HTML 下载、全网络阻断的 `file://` 报告缩放，以及阻断 vendor 后原 Canvas 降级与视频绘制。

最终源码与布局修改后，Release 构建成功，`node --check` 与 Python `py_compile` 通过；C++ **45/45**、Python **115/115** 全量通过，共 **160/160，无跳过**。含真实浏览器与离线导出、旧 ABI canary、94 个既有 DOM ID、原生/Python 网关和三条归档保留入口。1365/1280/390 CSS 像素宽度的实际页面检查无趋势选择器与 Samples 重叠、无页面横向溢出。截尾用例的解码尾部错误为预期损坏诊断，不是完整文件失败。

### 3.13 AV-2 / P9 实测

归档：[av2_20261229T133102620374Z.json](experiments/av2_20261229T133102620374Z.json)。`102.mp4` 全 242 帧、25 源 FPS，实际检测后同一 BGR 帧配对编码；不是两次推理，也不剔除预热。

| 路径 | 实际编码器 | 消息 B/帧 | WebSocket B/帧 | 25 FPS 等效 kbps | 编码封包 ms/帧 |
|---|---|---:|---:|---:|---:|
| RTFR MJPEG | WIC JPEG Q75 | 33914.128 | 33918.128 | 6783.626 | 7.005931 |
| RTAV H.264 + SEI | h264_qsv | 29151.186 | 29155.186 | 5831.037 | 28.512824 |

含 WebSocket 帧头的字节数减少 **14.0425%**；不含 TCP/IP、控制及重传。码率按源 FPS 折算，非推理受限时的实收速率。QSV 在本轮编码封包更慢，不能声称降低 E2E 延迟。计时含转换、编码、SEI 与封包，首帧含初始化，不含推理、网络和浏览器。

fMP4 实际同为 QSV，5887744 B，标准解码 242 帧；直接解复用得到 **242/242 帧 SEI、PTS 和帧号一致**，其中 230 帧带轨迹。RFC 6184 环回恢复 242/242 AU，5734 个 1200 B MTU 内的包，开销 **1.272672%**；没有 RTP 网络发送。浏览器实际 `avc1.64001e` 的前五个输出帧 SEI 全匹配、零错误/恢复/丢弃；缺失 `VideoDecoder` 的独立真实会话自动切换 RTFR 并绘图。两次会话均无外部请求/控制台错误，离线报告包含 AV-2 指标；不能据 `prefer-hardware` 断言浏览器已使用 GPU 硬解。

```powershell
.venv\Scripts\python.exe experiments\benchmark_av2.py
.\cpp_engine\build\rt_engine_cli.exe --serve --stream-codec h264
.venv\Scripts\python.exe -m engine.web_server --stream-codec mjpeg
```

最终 Release 构建、JS 语法检查与全量回归通过：C++ **49/49**、Python **128/128**，共 **177/177，无跳过**。包含 PPS-only 连续性、旧 ABI、SEI/fMP4、RTP 重组、双协议降级、真实浏览器/离线报告与归档重跑保留。详见实验报告第 14 节的计时、转码和 WebRTC 边界。

## 4. 环境、构建与启动

### 4.1 依赖

- Windows 11 x64，Python 3.12，建议使用项目根目录的 `.venv`。
- Python 依赖见 `requirements.txt`，包括 FastAPI、Uvicorn、OpenCV、NumPy、ONNX Runtime 等。
- C++20 编译需要 CMake 3.20 以上和 MSVC x64 工具链。需要启用 AVX2 的 MSVC 编译选项。
- `third_party/` 存放本地 OpenCV 和 ONNX Runtime 开发包，不纳入 Git。CMake 默认查找 `third_party/opencv/build` 和 `third_party/onnxruntime`；其中应分别提供 OpenCV CMake 配置、头文件、库文件以及运行时 DLL。P6 使用 ORT 1.24 起提供的计算图归属接口，头文件和运行库需匹配，实测版本为 1.32.0。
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

C++ 构建目标包括 `rt_engine_cli`、`rt_core`、`tracker_replay`、`segmentation_replay`、`test_cpp_core` 和 `smoke_infer`。Web bridge 默认查找 `cpp_engine/build/rt_core.dll`，追踪与分割消融分别使用同目录的 `tracker_replay.exe` 和 `segmentation_replay.exe`。使用 Visual Studio 多配置目录时，将 Release 目录中的相应文件和运行时 DLL 放到 `cpp_engine/build/`。

### 4.3 全量测试与演示台

```powershell
.\cpp_engine\build\test_cpp_core.exe
.venv\Scripts\python.exe -m unittest discover -s tests -v

.venv\Scripts\python.exe engine\web_server.py
.venv\Scripts\python.exe -m http.server 1001 --directory web
```

后端默认监听 `localhost:2001`，同时挂载 `web/` 静态目录。浏览器可打开 `http://localhost:2001/` 直接使用完整服务；也可以打开 `http://localhost:1001/`，由静态服务器提供页面，页面自动把 `/api/videos` 和 `/ws/compare` 连接到 `localhost:2001`。两个进程分别在两个终端运行，结束演示后应停止两个进程并确认端口 `2001`、`1001` 已释放。

单独启动 P4 原生服务，打开 `http://127.0.0.1:2002/`，结束时按 Ctrl+C：

```powershell
.\cpp_engine\build\rt_engine_cli.exe --serve --port 2002 --web-dir web
```

离线录放与复测。下面的录放命令把输出写入本地构建目录，避免改写历史实验。`benchmark_p4.py` 自行启停服务并清理临时目录，运行前释放端口 2001、2002，停止其他测试和推理。可加 `--only stream` 或 `--only replay`。

```powershell
$cli = ".\cpp_engine\build\rt_engine_cli.exe"
$model = "models\polyp_best_int8_qdq.onnx"
$rec = "cpp_engine\build\102.rtrec"
& $cli --model $model --video data\test_videos\102.mp4 --record $rec --metrics cpp_engine\build\record.csv --trace cpp_engine\build\record.json
foreach ($speed in "1.0", "0.25") {
    & $cli --model $model --replay $rec --replay-speed $speed --no-stage2 --metrics "cpp_engine\build\replay-$speed.csv" --trace "cpp_engine\build\replay-$speed.json"
}
.venv\Scripts\python.exe experiments\benchmark_p4.py
```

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

单独复测 P2 需准备 Static QDQ INT8 检测器和四段视频，不需要分割权重。停止并行的编译和测试后运行：

```powershell
$env:OPENCV_FFMPEG_THREADS = "1"
$env:OPENCV_FOR_THREADS_NUM = "1"
$env:OPENBLAS_NUM_THREADS = "1"
.venv\Scripts\python.exe experiments\run_ablation.py --p2-only
```

单独复测 P5：准备本地 PyTorch、ONNX、`data/ldpolyp_yolo/` 的 train/val 图像与框标注、`models/polyp_best.onnx` 和 `102.mp4`。已有 `models/polyp_seg_lite.onnx` 时跳过第一条训练导出命令。评测使用临时目录，结果输出到终端；有人工像素标注时，可加 `--mask-dir` 指向与验证图像同名的整帧二值 PNG 目录。

```powershell
.venv\Scripts\python.exe tools\export_lite_seg_onnx.py
$env:OPENCV_FFMPEG_THREADS = "1"
$env:OPENCV_FOR_THREADS_NUM = "1"
$env:OPENBLAS_NUM_THREADS = "1"
.venv\Scripts\python.exe experiments\eval_segmentation.py --count 128 --repeats 2
.\cpp_engine\build\rt_engine_cli.exe --serve --port 2002 --web-dir web --seg-model models\polyp_seg_lite.onnx --forceps-span-mm 7.0
```

单独复测 P6：准备四段视频和 `models/polyp_best_int8_qdq.onnx`。若深度模型已存在，跳过导出命令。脚本仅输出到终端，`--only ep` 和 `--only qc` 可分别测量后端与合成流。P6 验收通过 41 项 C++ 和 92 项 Python 测试。

```powershell
.\cpp_engine\build\rt_engine_cli.exe --list-eps
.venv\Scripts\python.exe tools\export_lite_depth_onnx.py
$env:OPENCV_FFMPEG_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
.venv\Scripts\python.exe experiments\benchmark_p6.py --threads 4 --gpu-id 0
```

单独复测 P7：准备 `102.mp4`、Static QDQ INT8 模型和已编译 P7 DLL；停止其他构建、测试及推理以减少负载干扰。脚本创建独占的新时间戳 JSONL，默认保留逐帧曲线；`--output` 指定已有文件会拒绝覆盖。运行结束自动清理临时视频、挖掘目录与 CPU 子进程，归档日志不含样本图像。

```powershell
.venv\Scripts\python.exe experiments\benchmark_chaos.py
.venv\Scripts\python.exe engine\web_server.py --phi-mask auto --mine-dir data\hard_cases
```

第二条命令仅在需要主动收集本地候选时启用落盘，结束演示后停止服务；不得把真实患者图像或元数据加入仓库。

CLI 用 `--no-stage2` 关闭旁路，`--no-governor` 固定 FULL。CLI 和 `engine/web_server.py` 均可用 `--latency-target-ms N` 调整目标。CLI 的 `--inject-infer-ms N` 仅用于实验，在预热后的第 4 至 8 次推理各额外等待 N 毫秒。完整消融命令：

```powershell
.venv\Scripts\python.exe experiments\run_ablation.py
```

`run_ablation.py` 只更新 `experiments/ablation_report.md` 中本次复测的章节。`experiments/ablation_summary.csv` 保留 AV-13 之前的 203 条历史记录和新增的 3 条 AV-13 记录，按 CSV 输出精度追加不同的测量行；相同结果重复发布不增行。`--tracking-only` 和 `--p2-only` 遵循同一规则。单独记录的 QDQ ring、RTFR、P4–P7、AV-1 至 AV-13 与架构汇总不会重新测量。复测右路传输请单独运行以下命令，结果输出到终端：

```powershell
.venv\Scripts\python.exe experiments\benchmark_rtfr.py
```

## 5. CPU 边缘瓶颈与后续演进

当前瓶颈仍是 CPU 推理和其前后的张量内存路径，而不是 Python 条件变量本身。四段视频汇总中 C++20 FP32 Lock-Free Ring 的 freshness 平均 179.985 ms、结果平均 266.893 ms，输入覆盖/跳过了 85 / 358 帧；Static QDQ INT8 将 freshness 降至 85.855 ms、结果延迟降至 118.677 ms，输入覆盖/跳过为 1 / 220。环形缓冲区只能限制排队延迟，不能凭空提高检测器的消费能力。

动态 INT8 在本机卷积检测路径上明显退化：平均延迟 956.691 ms，只有 1.045 FPS，且 Val mAP@50 为 0.474920。Static QDQ INT8 单视频基准平均延迟为 58.857 ms、16.990 FPS，历史四段 C++ ring 的平均单帧推理延迟为 60.963 ms、有效 FPS 为 15.572，Val mAP@50 为 0.505863。`tracemalloc` 只反映 Python 堆，不包含 ONNX Runtime 原生内存池；绝对延迟也依赖 CPU、线程配置和短视频样本，不能外推到完整数据集或临床场景。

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
