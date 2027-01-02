"""P28 sweep ABI, legacy negotiation, and native source-time trajectory replay."""
import ctypes
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av12_p19 import P19Library


IDLE = {"sweep_depth_mm": 0.0, "sweep_arc_length_px": 0.0, "uncovered_quadrant_mask": 15,
        "sweep_dx_px": 0.0, "sweep_dy_px": 0.0}


class P28BridgeTests(unittest.TestCase):
    def test_full_precision_sweep_tail_after_p27(self):
        self.assertTrue(issubclass(bridge.RtTelemetryP28, bridge.RtTelemetryP27))
        for name, offset in zip(IDLE, (2456, 2464, 2472, 2476, 2480), strict=True):
            self.assertEqual(getattr(bridge.RtTelemetryP28, name).offset, offset, name)
        raw = bytearray(b"\xa5" * 2488)
        values = (1 / 7, 8192 + 1 / 11, 0b1010, -2.75, 1.25)
        struct.pack_into("<fiddIff", raw, 2448, -0.375, 1, *values)
        view = bridge.RtTelemetryP28.from_buffer(raw)
        self.assertEqual(view.av20_dict()["kalman_cov_angle_rad"], -0.375)
        self.assertIs(view.av20_dict()["frame_infer_skipped"], True)
        self.assertEqual(view.av21_dict(), dict(zip(IDLE, values, strict=True)))
        self.assertIs(bridge.RtTelemetryP28._fields_[2][1], ctypes.c_uint32)

    def test_idle_probe_is_distinct_from_an_unsupported_backend(self):
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], 38)
            self.assertEqual({key: health[key] for key in IDLE}, IDLE)
            for key in IDLE:
                self.assertEqual(client.post("/api/config", json={key: 1}).status_code, 422)
        gateway = CompareEngine()
        gateway._ctx.active_engine, gateway._ctx.state = "python", "running"
        health = gateway.health()
        self.assertEqual({key: health[key] for key in IDLE}, dict.fromkeys(IDLE))

    def test_p27_poll_and_health_keep_frame_data_without_inventing_sweep(self):
        fixture = P19Library()
        poll19 = fixture.lib.rt_engine_poll_latest_view_p19
        tail = fixture.lib.rt_engine_poll_latest_view.argtypes[2:]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP27), *tail)
        def poll27(handle, telemetry, *args):
            rc = poll19(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP19)), *args)
            telemetry.contents.last_frame_track_ms = 1.25
            return rc

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        def health27(handle):
            fixture.health_buffer.value = json.dumps({"schema_version": 27, "state": "paused",
                                                      "last_frame_track_ms": 1.25}).encode()
            return ctypes.addressof(fixture.health_buffer)

        fixture.lib.rt_engine_poll_latest_view_p27 = poll27
        fixture.lib.rt_engine_get_health_json = health27
        fixture.bound._bind()
        with fixture.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP27)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av20_telemetry()["last_frame_track_ms"], 1.25)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av21_telemetry()
            self.assertEqual(core.health()["schema_version"], 27)
            gateway = CompareEngine()
            gateway._ctx.native_engine = core
            health = gateway.health()
            self.assertEqual(health["schema_version"], 38)
            self.assertEqual(health["last_frame_track_ms"], 1.25)
            self.assertEqual({key: health[key] for key in IDLE}, dict.fromkeys(IDLE))


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P28NativeTests(unittest.TestCase):
    def test_two_axis_sweep_matches_packet_and_health_then_restarts_at_origin(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        model, store, video = directory / "detector.onnx", directory / "cases.jsonl", directory / "sweep.avi"
        fixture_detector(model, channels=5)
        # Sharp, low-glare texture. The right-angle turn distinguishes path length from net displacement.
        texture = np.random.default_rng(28).integers(35, 206, (240, 320), dtype=np.uint8)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (320, 240))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(33):
                gray = np.roll(texture, (-4 * max(i - 16, 0), 4 * min(i, 16)), axis=(0, 1))
                writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        finally:
            writer.release()

        gateway = CompareEngine(case_store=store)
        with bridge.CppCoreEngine.create(model, 320, 240, ep="cpu", threads=1, gpu_preprocess="cpu",
                render_annotations=False, async_media=False, audio_source="off", stream_codec="mjpeg",
                phi_mask="off", case_store=store) as core, TestClient(create_app(case_store=store)) as client:
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            view = core.telemetry()
            self.assertIsInstance(view, bridge.RtTelemetryP28)
            self.assertEqual(core.av21_telemetry(), IDLE)
            core.start(video)
            depth = arc = 0.0
            mask = 15
            for index in range(33):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                sweep = core.av21_telemetry()
                if index == 0:
                    self.assertEqual(sweep, IDLE)
                if index == 16:
                    self.assertAlmostEqual(view.sweep_dx_px, 4, delta=0.5)
                step = math.hypot(view.sweep_dx_px, view.sweep_dy_px)
                arc += step
                if step:
                    # 50 mm per FOV diagonal, integrated over a 40 ms source interval.
                    depth += 50 * view.calibrated_sweep_speed / math.hypot(view.fov_width, view.fov_height) / 25
                for bit, coverage in enumerate(view.quadrant_coverage):
                    if coverage >= 35:
                        mask &= ~(1 << bit)
                self.assertAlmostEqual(view.sweep_depth_mm, depth, delta=1e-5)
                self.assertAlmostEqual(view.sweep_arc_length_px, arc, delta=1e-5)
                self.assertEqual(view.uncovered_quadrant_mask, mask)
                if index in (0, 16, 32):
                    packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                    self.assertEqual(packet["frame_index"], index)
                    for snapshot in (packet, core.health(), client.get("/api/health").json()):
                        self.assertEqual(snapshot["schema_version"], 38)
                        self.assertIs(type(snapshot["uncovered_quadrant_mask"]), int)
                        for key, value in sweep.items():
                            self.assertAlmostEqual(snapshot[key], value, delta=1e-5, msg=key)
            self.assertAlmostEqual(view.sweep_dy_px, -4, delta=0.5)
            self.assertGreater(depth, 0)
            self.assertGreater(arc, 100)
            self.assertLessEqual(mask.bit_count(), 2)
            core.stop()
            core.start(video)
            self.assertEqual(view.av21_dict(), IDLE)
            self.assertEqual(core.step(), bridge.RT_RC_OK)
            self.assertEqual(core.poll_latest_view().frame_index, 0)
            self.assertEqual(core.av21_telemetry(), IDLE)
            packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
            for snapshot in (packet, client.get("/api/health").json()):
                self.assertEqual({key: snapshot[key] for key in IDLE}, IDLE)


if __name__ == "__main__":
    unittest.main()
