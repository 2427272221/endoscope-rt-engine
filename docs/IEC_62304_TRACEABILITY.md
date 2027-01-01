# IEC 62304 风险控制双向追溯矩阵

本表记录学习原型 AV-24 的软件风险控制和验证证据。编号由本仓库定义。范围限于本地视频回放、传输和研究导出，未进行医疗器械安全分级、临床确认或 IEC 62304 符合性评定。风险是否可接受仍需独立评审。

## 从危险情形到回归测试

每行给出触发条件、可能后果、控制、实现入口和可观察字段。字段名取自 C ABI，包含嵌套的历史前缀。测试 ID 对应下表的原生注册函数。

| 危险 ID | 危险情形及可能后果 | 控制 ID 与措施 | C++ 实现 | 遥测字段 | 测试 ID |
| --- | --- | --- | --- | --- | --- |
| H01 | 推理阻塞或异常导致画面冻结 | C01 看门狗限时等待，旁路显示原图，半开探测恢复 | `clinical_watchdog.cpp::ClinicalWatchdog::infer` | `watchdog_state` `watchdog_trip_count` `bypass_active` | T01 T02 |
| H02 | 帧率跌落或处理积压使叠加信息滞后 | C02 累计连续超时，处理延迟超目标时提示 AI 受限 | `clinical_watchdog.cpp::ClinicalWatchdog::observe_pipeline` `clinical_interop.cpp::ClinicalInterlock::observe` | `bypass_frames` `clinical_interlock_active` | T01 T02 |
| H03 | 强反光形成高置信误报 | C03 计算饱和区域占比，衰减置信度并重新过滤 | `artifact_detector.cpp::ArtifactDetector::analyze` `detection_decoder.cpp::DetectionScratch::attenuate_polyps` | `glare_ratio` `artifact_suppressed_frames` | T03 |
| H04 | 运动模糊导致定位不稳或漏检 | C04 清晰度参与置信度衰减，连续三帧严重伪影触发联锁 | `artifact_detector.cpp::FrameFrontEndFuser::analyze` `clinical_interop.cpp::ClinicalInterlock::observe` | `blur_suppressed_frames` `clinical_interlock_active` | T02 T03 |
| H05 | RTP 丢包造成远端视频缺损 | C05 XOR-FEC 单包恢复，多丢包请求重传 | `rtp_fec.cpp::RtpFecReceiver::receive` `rtp_fec.cpp::RtpFecReceiver::pending_nack` | `fec_recovered_packets` `rtp_retransmitted_packets` | T04 |
| H06 | 传输被篡改或重放导致失真 | C06 启用 SRTP 时鉴别媒体和修复包，拒绝无效认证及重放 | `srtp_cipher.cpp::SrtpCipher::unprotect_rtp` | `srtp_active` `srtp_auth_failures` | T05 |
| H07 | 审计记录被改写导致事件无法复核 | C07 前向 SHA-256 链，校验内容和相邻链接 | `audit_ledger.cpp::AuditLedger::verify_entries` | `audit_chain_length` | T06 T07 |
| H08 | 无效轮廓被当成零密度或沿用上帧结果 | C08 当前帧缺测哨兵，导出缺测说明和独立观测状态 | `vesselness_analyzer.cpp::VesselnessAnalyzer::analyze` `clinical_interop.cpp::encode_dicom_sr` `clinical_interop.cpp::encode_fhir_bundle` | `vascular_density_index` `frangi_roi_ms` | T08 T09 |
| H09 | 边缘越界或 SIMD 尾部误差引起纹理偏差 | C09 限定掩膜、反射边界、标量尾部与合成对照 | `vesselness_analyzer.cpp::VesselnessAnalyzer::analyze_roi` `vesselness_avx2.cpp::frangi_avx2` | `vascular_density_index` | T08 T10 T11 |

## 从回归测试到风险控制

| 测试 ID | 原生注册函数 | 危险 ID | 控制 ID |
| --- | --- | --- | --- |
| T01 | `test_av22.cpp::test_av22_watchdog` | H01 H02 | C01 C02 |
| T02 | `test_av23.cpp::test_av23_interlock` | H01 H02 H04 | C01 C02 C04 |
| T03 | `test_av16_vision.cpp::test_av16_vision` | H03 H04 | C03 C04 |
| T04 | `test_av16_network.cpp::test_av16_network` | H05 | C05 |
| T05 | `test_av11_srtp.cpp::test_av11_srtp` | H06 | C06 |
| T06 | `test_av23.cpp::test_av23_sha256` | H07 | C07 |
| T07 | `test_av23.cpp::test_av23_audit` | H07 | C07 |
| T08 | `test_av24.cpp::test_av24_roi` | H08 H09 | C08 C09 |
| T09 | `test_av24.cpp::test_av24_export` | H08 | C08 |
| T10 | `test_av24.cpp::test_av24_simd` | H09 | C09 |
| T11 | `test_av24.cpp::test_av24_tubes` | H09 | C09 |

## 复核与限制

- H01–H02 使用时延和超时次数作为降级依据。它们不能保证最低显示帧率。联锁是提示，旁路才跳过 AI。核对 `tests/test_av22.py` 的旁路字节和恢复轨迹。
- H03–H04 的伪影抑制可能减少真阳性。严重伪影按置信系数不高于 0.625 判定。图像质量不足时应回看原始输入。
- H05–H06 需分别启用保护。多包同时丢失、修复包缺失或超过重传窗口仍可能导致缺帧。发送端恢复计数依赖接收方反馈。
- H07 可通过 `GET /api/audit/verify` 检查当前会话。长度本身不能证明完整性。内存链没有外部可信锚点，无法排除整链替换或尾部截断。
- H08–H09 中的 VDI 是暗线纹理代理。皱襞、阴影、压缩和异步轮廓都可能改变结果。`tests/test_av23.py` 还逐帧比对包、健康接口、DICOM SR 和 FHIR。
- 修改控制或接口时同步更新两个表，执行 `test_cpp_core` 和 `python -m unittest discover -s tests -v`。`tests/test_av24.py` 校验正反关系、实现符号、字段和测试注册。静态链接校验无法证明控制的临床有效性。
