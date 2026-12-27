import ctypes
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from engine import cpp_bridge as bridge


class CppBridgeTests(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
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

    def test_missing_library_is_unavailable(self):
        self.assertFalse(bridge.cpp_core_available(Path(__file__) / "missing.dll"))

    def test_new_frame_requires_pixels(self):
        self.lib.rt_engine_poll_latest_view.return_value = bridge.RT_RC_NEW_FRAME
        with self.assertRaisesRegex(bridge.CppCoreError, "null frame"):
            self.core.poll_latest_view()
