import ctypes
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from engine import cpp_bridge as bridge


class TrackingTelemetryTests(unittest.TestCase):
    def test_telemetry_preserves_v1_offsets(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetry), 216)
        self.assertEqual(bridge.RtTelemetryEx.cam_scale.offset, 216)
        self.assertEqual(bridge.RtTelemetryEx.last_total_ms.offset, 208)
        self.assertEqual(bridge.RtTelemetryEx.norm_area_pct.offset, 88)
        self.assertEqual(bridge.RtTelemetryEx.reserved_padding.offset, 156)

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
            with bridge.CppCoreEngine(model, 320, 240, render_annotations=False) as core:
                core.start(path)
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
                    for name, _ in bridge.RtTelemetryEx._fields_:
                        self.assertAlmostEqual(header["telemetry"][name], getattr(data, name), places=4)
                    self.assertTrue(0.849 <= data.cam_scale <= 1.181)
                    self.assertEqual(data.reid_recoveries, 0)
                self.assertEqual(data.withdrawal_status, 2)
                self.assertEqual(data.rapid_events, 1)
                self.assertGreater(data.rapid_frames, 1)
                self.assertAlmostEqual(data.camera_sweep_px_s, 450, delta=45)
                print(f"\nSynthetic sweep: {data.camera_sweep_px_s:.1f} px/s, "
                      f"RAPID {data.rapid_frames}/16, entries={data.rapid_events}")
                core.stop()
                core.start(path)
                core.step()
                core.poll_latest_view()
                self.assertEqual(core.telemetry().rapid_events, 0)
                self.assertEqual(core.telemetry().camera_sweep_px_s, 0)


class CppBridgeTests(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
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
        with self.assertRaisesRegex(bridge.CppCoreError, "invalid RTFR"):
            self.core.poll_latest_packet()

    def test_missing_library_is_unavailable(self):
        self.assertFalse(bridge.cpp_core_available(Path(__file__) / "missing.dll"))

    def test_new_frame_requires_pixels(self):
        self.lib.rt_engine_poll_latest_view.return_value = bridge.RT_RC_NEW_FRAME
        with self.assertRaisesRegex(bridge.CppCoreError, "null frame"):
            self.core.poll_latest_view()
