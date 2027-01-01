import ctypes
import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from engine import cpp_bridge as bridge


class TrackingTelemetryTests(unittest.TestCase):
    def test_telemetry_preserves_v1_offsets(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetry), 216)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryEx), 264)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP2), 512)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP7), 648)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP8), 768)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP9), 832)
        self.assertEqual(bridge.RtTelemetryP9.stream_codec_label.offset, 768)
        self.assertEqual(bridge.RtTelemetryP9.stream_bitrate_kbps.offset, 800)
        self.assertEqual(bridge.RtTelemetryP9.sei_packets_injected.offset, 808)
        self.assertEqual(bridge.RtTelemetryP9.rtp_packets_sent.offset, 816)
        self.assertEqual(bridge.RtTelemetryP9.stream_keyframe.offset, 824)
        self.assertEqual(bridge.RtTelemetryP8.demuxer_backend.offset, 648)
        self.assertEqual(bridge.RtTelemetryP8.pts_us.offset, 712)
        self.assertEqual(bridge.RtTelemetryP8.demux_ms.offset, 720)
        self.assertEqual(bridge.RtTelemetryP8.video_encode_ms.offset, 760)
        self.assertEqual(bridge.RtTelemetryP4.quadrant_coverage.offset, 512)
        self.assertEqual(bridge.RtTelemetryEx.cam_scale.offset, 216)
        self.assertEqual(bridge.RtTelemetryEx.last_total_ms.offset, 208)
        self.assertEqual(bridge.RtTelemetryEx.norm_area_pct.offset, 88)
        self.assertEqual(bridge.RtTelemetryEx.reserved_padding.offset, 156)

    def test_p2_view_matches_rtfr_and_resets_with_onnx_roi(self):
        import cv2
        import numpy as np
        import onnx
        from onnx import helper, numpy_helper

        if not bridge.DEFAULT_DLL_PATH.is_file():
            self.skipTest("Build rt_core.dll first")
        self.assertEqual(bridge.RtTelemetryP2.governor_level.offset, ctypes.sizeof(bridge.RtTelemetryEx))

        def constant_model(path, size, data):
            node = helper.make_node("Constant", [], ["out"], value=numpy_helper.from_array(data))
            graph = helper.make_graph([node], "fixture", [
                helper.make_tensor_value_info("rgb", onnx.TensorProto.FLOAT, [1, 3, size, size])
            ], [helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, data.shape)])
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                                        ir_version=8), path)

        with tempfile.TemporaryDirectory() as tmp:
            detector, seg, clip = (Path(tmp) / name for name in ("det.onnx", "seg.onnx", "clip.avi"))
            boxes = np.zeros((1, 5, 3549), np.float32)
            boxes[0, :, 0] = (208, 208, 208, 208, 0.98)
            constant_model(detector, 416, boxes)
            mask = np.zeros((1, 1, 32, 32), np.float32)
            cv2.circle(mask[0, 0], (16, 16), 10, 1.0, -1)
            constant_model(seg, 32, mask)
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"FFV1"), 25, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(48):
                    writer.write(np.full((120, 160, 3), 110, np.uint8))
            finally:
                writer.release()
            with bridge.CppCoreEngine(detector, 160, 120, seg_model=seg, latency_target_ms=1000,
                                      stream_codec="mjpeg") as core:
                core.start(clip)
                for _ in range(48):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    core.poll_latest_view()
                    view = core.telemetry()
                    packet = core.poll_latest_packet()
                    length = struct.unpack_from("<I", packet, 4)[0]
                    t = json.loads(bytes(packet[8:8 + length]))["telemetry"]
                    if t["contour"]:
                        break
                    time.sleep(0.025)
                else:
                    self.fail("No ONNX contour received on constant-color input")
                self.assertEqual(view.mask_track_id, view.primary_track_id)
                self.assertGreater(view.stage2_runs, 0)
                self.assertIn(view.governor_level, range(3))
                self.assertTrue(3 <= len(view.contour) <= 24)
                self.assertEqual(len(view.contour), len(t["contour"]))
                for xy, point in zip(view.contour, t["contour"]):
                    for v, w in zip(xy, point):
                        self.assertAlmostEqual(v, w, delta=1e-6)
                        self.assertTrue(0.25 <= v <= 0.75)
                for name in ("governor_level", "stage2_runs", "mask_track_id", "mask_frame_index",
                             "mask_area_pct", "mask_eq_diameter_pct", "circularity", "bbox_overestimation_pct"):
                    self.assertAlmostEqual(getattr(view, name), t[name], places=4)
                core.stop()
                core.start(clip)
                core.step()
                core.poll_latest_view()
                self.assertEqual((view.governor_level, view.stage2_runs, view.contour), (0, 0, []))
                packet = core.poll_latest_packet()
                length = struct.unpack_from("<I", packet, 4)[0]
                self.assertIsNone(json.loads(bytes(packet[8:8 + length]))["telemetry"]["mask_area_pct"])
            with bridge.CppCoreEngine(detector, 160, 120, latency_target_ms=0.001) as core:
                core.start(clip)
                for _ in range(6):
                    core.step()
                core.poll_latest_view()
                self.assertEqual(core.telemetry().governor_level, 2)
                self.assertEqual(core.telemetry().contour, [])
            with bridge.CppCoreEngine(detector, 160, 120, seg_model=detector) as core:
                with self.assertRaisesRegex(bridge.CppCoreError, "seg-model"):
                    core.start(clip)

    def test_scan_qc_matches_rtfr_through_skipped_polls_and_restart(self):
        import cv2
        import numpy as np

        model = bridge.PROJECT_ROOT / "models/polyp_best.onnx"
        if not bridge.DEFAULT_DLL_PATH.is_file() or not model.is_file():
            self.skipTest("Build rt_core.dll and provide the local model")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sweep.avi"
            source = np.random.default_rng(13).integers(0, 256, (240, 320), dtype=np.uint8)
            blurred = cv2.GaussianBlur(source, (9, 9), 2.5)
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(16):
                    gray = np.roll(blurred, 18 * i, axis=1)
                    writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
            finally:
                writer.release()
            with bridge.CppCoreEngine(model, 320, 240, render_annotations=False, stream_codec="mjpeg") as core:
                # 扫查速度验证需要每帧经过跟踪器，旁路测试单独注入延迟。
                core.configure_watchdog(1000)
                core.start(path)
                last_pts_us = -1
                for i in range(16):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    if i not in (0, 2, 15):
                        continue
                    packet = core.poll_latest_packet()
                    magic, length = struct.unpack_from("<4sI", packet)
                    self.assertEqual(magic, b"RTFR")
                    header = json.loads(bytes(packet[8:8 + length]))
                    self.assertEqual(header["frame_index"], core.poll_latest_view().frame_index)
                    data = core.telemetry()
                    media = core.media_telemetry()
                    self.assertGreater(media["pts_us"], last_pts_us)
                    last_pts_us = media["pts_us"]
                    self.assertIn(media["demuxer_backend"], ("D3D11VA", "FFmpeg-CPU"))
                    self.assertEqual(media["hw_decode_active"], media["demuxer_backend"] == "D3D11VA")
                    for key, value in media.items():
                        self.assertEqual(header["telemetry"][key], value)
                    for name, _ in bridge.RtTelemetryEx._fields_:
                        self.assertAlmostEqual(header["telemetry"][name], getattr(data, name), places=4)
                    radar = header["telemetry"]
                    self.assertEqual(len(radar["quadrant_coverage"]), 4)
                    for value, expected in zip(data.quadrant_coverage, radar["quadrant_coverage"]):
                        self.assertAlmostEqual(value, expected, places=4)
                    self.assertEqual(data.blind_spot_mask, radar["blind_spot_mask"])
                    self.assertTrue(0.849 <= data.cam_scale <= 1.181)
                    self.assertEqual(data.reid_recoveries, 0)
                self.assertEqual(data.bypass_frames, 0)
                self.assertEqual(data.withdrawal_status, 2)
                self.assertGreater(data.blind_spot_mask, 0)
                self.assertEqual(data.blind_spot_mask, sum(
                    1 << i for i, value in enumerate(data.quadrant_coverage) if value < 35))
                self.assertEqual(data.rapid_events, 1)
                self.assertGreater(data.rapid_frames, 1)
                self.assertAlmostEqual(data.camera_sweep_px_s, 450, delta=45)
                print(f"\nSynthetic sweep: {data.camera_sweep_px_s:.1f} px/s, "
                      f"RAPID {data.rapid_frames}/16, entries={data.rapid_events}")
                core.stop()
                core.start(path)
                core.step()
                core.poll_latest_view()
                self.assertEqual(list(core.telemetry().quadrant_coverage), [0] * 4)
                self.assertEqual(core.telemetry().blind_spot_mask, 0)
                self.assertEqual(core.telemetry().rapid_events, 0)
                self.assertEqual(core.telemetry().camera_sweep_px_s, 0)


class CppBridgeTests(unittest.TestCase):
    def setUp(self):
        # A v1 DLL has no optional exports. Unconstrained Mock invents them
        # during capability negotiation and no longer models a legacy library.
        self.lib = Mock(spec=[
            "rt_engine_create", "rt_engine_destroy", "rt_engine_last_error",
            "rt_engine_start", "rt_engine_pause", "rt_engine_resume",
            "rt_engine_step", "rt_engine_stop", "rt_engine_poll_latest_view",
            "rt_engine_poll_latest_packet", "rt_engine_set_model",
            "rt_engine_active_ep", "rt_engine_set_jpeg_quality",
        ])
        self.lib.rt_engine_poll_latest_view_p16 = None
        self.lib.rt_engine_configure_p16 = None
        self.lib.rt_engine_poll_latest_view_p15 = None
        self.lib.rt_engine_configure_p15 = None
        self.lib.rt_engine_update_runtime_config = None
        self.lib.rt_engine_trigger_event_clip = None
        self.lib.rt_engine_poll_latest_view_p14 = None
        self.lib.rt_engine_configure_p14 = None
        self.lib.rt_engine_poll_latest_view_p13 = None
        self.lib.rt_engine_configure_p13 = None
        self.lib.rt_engine_step_async = None
        self.lib.rt_engine_poll_latest_view_p12 = None
        self.lib.rt_engine_poll_latest_view_p11 = None
        self.lib.rt_engine_poll_latest_view_p10 = None
        self.lib.rt_engine_configure_audio = None
        self.lib.rt_engine_set_audio_muted = None
        self.lib.rt_engine_poll_latest_view_p9 = None
        self.lib.rt_engine_poll_latest_view_p8 = None
        self.lib.rt_engine_poll_latest_view_p7 = None
        self.lib.rt_engine_poll_latest_view_p6 = None
        self.lib.rt_engine_poll_latest_view_p5 = None
        self.lib.rt_engine_poll_latest_view_p4 = None
        self.lib.rt_engine_poll_latest_view_p2 = None
        self.lib.rt_engine_poll_latest_view_ex = None  # Previous v1 library.
        self.lib.rt_engine_create.return_value = 17
        self.lib.rt_engine_last_error.return_value = b"native error"
        for action in ("start", "pause", "resume", "stop"):
            getattr(self.lib, f"rt_engine_{action}").return_value = bridge.RT_RC_OK
        with patch.object(bridge, "_get_library", return_value=Mock(lib=self.lib)):
            self.core = bridge.CppCoreEngine.create(
                "model.onnx", 2, 1, render_annotations=False
            )
        self.addCleanup(self.core.destroy)

    def test_control_codes_and_idempotent_destroy(self):
        self.lib.rt_engine_step.side_effect = [bridge.RT_RC_OK, bridge.RT_RC_ENDED]
        self.core.start("101.mp4")
        self.core.resume()
        self.core.pause()
        self.assertEqual(self.core.step(), bridge.RT_RC_OK)
        self.assertEqual(self.core.step(), bridge.RT_RC_ENDED)
        self.core.close()
        self.core.destroy()
        self.assertFalse(self.core.alive)
        self.assertEqual(
            self.lib.method_calls,
            [
                call.rt_engine_create(b"model.onnx", 2, 1, 4, 0),
                call.rt_engine_start(17, b"101.mp4"),
                call.rt_engine_resume(17),
                call.rt_engine_pause(17),
                call.rt_engine_step(17),
                call.rt_engine_step(17),
                call.rt_engine_stop(17),
                call.rt_engine_destroy(17),
            ],
        )
        with self.assertRaises(bridge.CppCoreError):
            self.core.poll_latest_view()

    def test_borrowed_frame_and_empty_poll(self):
        pixels = (ctypes.c_uint8 * 6)(1, 2, 3, 4, 5, 6)

        def publish(
            handle, telemetry, tracks, nt, track_count, flow, nf, flow_count, view
        ):
            ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetry))[
                0
            ].frame_index = 9
            ctypes.cast(view, ctypes.POINTER(bridge.RtFrameView))[0] = (
                bridge.RtFrameView(pixels, 6, 6)
            )
            ctypes.cast(track_count, ctypes.POINTER(ctypes.c_int32))[0] = 1
            ctypes.cast(flow_count, ctypes.POINTER(ctypes.c_int32))[0] = 1
            tracks[0].id = 12
            flow[0].dx = -3
            return bridge.RT_RC_NEW_FRAME

        poll = self.lib.rt_engine_poll_latest_view
        poll.side_effect = publish
        frame = self.core.poll_latest_view()
        self.assertEqual(
            (frame.frame_index, frame.stride_bytes, frame.size_bytes), (9, 6, 6)
        )
        self.assertEqual(frame.address, ctypes.addressof(pixels))
        self.assertTrue(frame.readonly_bytes().readonly)
        self.assertEqual(bytes(frame.readonly_bytes()), bytes(pixels))
        self.assertEqual([t.id for t in self.core.tracks()], [12])
        self.assertEqual([v.dx for v in self.core.flow_vectors()], [-3])
        poll.side_effect = [bridge.RT_RC_OK, -1]
        self.assertIsNone(self.core.poll_latest_view())
        with self.assertRaisesRegex(bridge.CppCoreError, "native error"):
            self.core.poll_latest_view()
        poll.side_effect = [bridge.RT_RC_ENDED]
        self.assertIsNone(self.core.poll_latest_view())
        self.assertTrue(self.core.view_ended)

    def test_packet_borrows_readonly_buffer_and_reports_eof(self):
        raw = b"RTFR\x02\0\0\0{}\xff\xd8\xff\xd9"
        data = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)

        def publish(handle, view):
            ctypes.cast(view, ctypes.POINTER(bridge.RtPacketView))[0] = (
                bridge.RtPacketView(data, len(raw), 2, 4)
            )
            return bridge.RT_RC_NEW_FRAME

        poll = self.lib.rt_engine_poll_latest_packet
        poll.side_effect = publish
        packet = self.core.poll_latest_packet()
        self.assertTrue(packet.readonly)
        self.assertEqual(packet, raw)
        self.assertEqual(ctypes.addressof(packet.obj), ctypes.addressof(data))
        poll.side_effect = [bridge.RT_RC_OK, bridge.RT_RC_ENDED]
        self.assertIsNone(self.core.poll_latest_packet())
        self.assertFalse(self.core.packet_ended)
        self.assertIsNone(self.core.poll_latest_packet())
        self.assertTrue(self.core.packet_ended)
        self.core.start("102.mp4")
        self.assertFalse(self.core.packet_ended)

    def test_packet_rejects_inconsistent_length(self):
        data = (ctypes.c_uint8 * 14)()

        def publish(handle, view):
            ctypes.cast(view, ctypes.POINTER(bridge.RtPacketView))[0] = (
                bridge.RtPacketView(data, 14, 2, 5)
            )
            return bridge.RT_RC_NEW_FRAME

        self.lib.rt_engine_poll_latest_packet.side_effect = publish
        with self.assertRaisesRegex(bridge.CppCoreError, "invalid RTAV/RTFR"):
            self.core.poll_latest_packet()

    def test_missing_library_is_unavailable(self):
        self.assertFalse(bridge.cpp_core_available(Path(__file__) / "missing.dll"))

    def test_new_frame_requires_pixels(self):
        self.lib.rt_engine_poll_latest_view.return_value = bridge.RT_RC_NEW_FRAME
        with self.assertRaisesRegex(bridge.CppCoreError, "null frame"):
            self.core.poll_latest_view()
