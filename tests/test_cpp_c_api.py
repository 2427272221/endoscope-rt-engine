import ctypes
import json
import math
import os
import time
import unittest
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_uint8,
    c_void_p,
)
from pathlib import Path
from typing import Any

import cv2


ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "cpp_engine" / "build"
DLL_PATH = BUILD_DIR / "rt_core.dll"
MODEL_PATH = ROOT / "models" / "polyp_best.onnx"
VIDEO_PATH = ROOT / "data" / "test_videos" / "102.mp4"

RT_CORE_API_VERSION = 1
RT_MAX_TRACKS = 64
RT_MAX_FLOW_VECTORS = 80
RT_MAX_TRAIL_POINTS = 30
RT_RC_OK = 0
RT_RC_NEW_FRAME = 1
RT_RC_ERR_ARGUMENT = -1


class RtFrameView(Structure):
    _fields_ = [
        ("data", POINTER(c_uint8)),
        ("stride_bytes", c_int32),
        ("size_bytes", c_int32),
    ]


class RtTrackInfo(Structure):
    _fields_ = [
        ("id", c_int32),
        ("state", c_int32),
        ("x1", c_float),
        ("y1", c_float),
        ("x2", c_float),
        ("y2", c_float),
        ("predicted_x1", c_float),
        ("predicted_y1", c_float),
        ("predicted_x2", c_float),
        ("predicted_y2", c_float),
        ("confidence", c_float),
        ("observed", c_int32),
        ("low_conf", c_int32),
        ("hits", c_int32),
        ("missed", c_int32),
        ("age", c_int32),
        ("duration_sec", c_double),
        ("norm_area_pct", c_float),
        ("eq_diameter_pct", c_float),
        ("aspect_ratio", c_float),
        ("velocity_px_s", c_float),
        ("trail_count", c_int32),
        ("trail_x", c_float * RT_MAX_TRAIL_POINTS),
        ("trail_y", c_float * RT_MAX_TRAIL_POINTS),
    ]


class RtFlowVec(Structure):
    _fields_ = [
        ("x", c_float),
        ("y", c_float),
        ("dx", c_float),
        ("dy", c_float),
    ]


class RtTelemetry(Structure):
    _fields_ = [
        ("api_version", c_int32),
        ("frame_index", c_int32),
        ("frame_gap", c_int32),
        ("frame_width", c_int32),
        ("frame_height", c_int32),
        ("frame_channels", c_int32),
        ("has_frame", c_int32),
        ("is_degraded", c_int32),
        ("tentative_tracks", c_int32),
        ("active_tracks", c_int32),
        ("confirmed_tracks", c_int32),
        ("coasting_tracks", c_int32),
        ("id_switches", c_int32),
        ("filtered_noise", c_int32),
        ("primary_track_id", c_int32),
        ("primary_track_measured", c_int32),
        ("primary_low_conf", c_int32),
        ("track_count", c_int32),
        ("flow_count", c_int32),
        ("capacity", c_int32),
        ("render_annotations", c_int32),
        ("reserved", c_int32),
        ("norm_area_pct", c_double),
        ("eq_diameter_pct", c_double),
        ("aspect_ratio", c_double),
        ("velocity_px_s", c_double),
        ("blur_score", c_float),
        ("glare_ratio", c_float),
        ("fov_x", c_float),
        ("fov_y", c_float),
        ("fov_width", c_float),
        ("fov_height", c_float),
        ("fov_area", c_float),
        ("cam_dx", c_float),
        ("cam_dy", c_float),
        ("reserved_padding", c_int32),
        ("last_preprocess_ms", c_double),
        ("last_quality_ms", c_double),
        ("last_infer_ms", c_double),
        ("last_decode_ms", c_double),
        ("last_postprocess_ms", c_double),
        ("last_tracker_ms", c_double),
        ("last_total_ms", c_double),
    ]


class CppCApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DLL_PATH.is_file():
            raise unittest.SkipTest(f"Build rt_core.dll first: {DLL_PATH}")
        if not MODEL_PATH.is_file():
            raise unittest.SkipTest(f"Model not found: {MODEL_PATH}")
        if not VIDEO_PATH.is_file():
            raise unittest.SkipTest(f"Video not found: {VIDEO_PATH}")

        cls._dll_dir_handle: Any = None
        if hasattr(os, "add_dll_directory"):
            cls._dll_dir_handle = os.add_dll_directory(str(BUILD_DIR))
        cls.lib = ctypes.CDLL(str(DLL_PATH))

        cls.lib.rt_engine_create.argtypes = [
            c_char_p,
            c_int32,
            c_int32,
            c_int32,
            c_int32,
        ]
        cls.lib.rt_engine_create.restype = c_void_p
        cls.lib.rt_engine_destroy.argtypes = [c_void_p]
        cls.lib.rt_engine_destroy.restype = None
        cls.lib.rt_engine_last_error.argtypes = [c_void_p]
        cls.lib.rt_engine_last_error.restype = c_char_p
        cls.lib.rt_engine_configure_watchdog.argtypes = [c_void_p, c_int32, c_int32]
        cls.lib.rt_engine_configure_watchdog.restype = c_int32
        cls.lib.rt_engine_get_health_json.argtypes = [c_void_p]
        cls.lib.rt_engine_get_health_json.restype = c_char_p
        cls.lib.rt_engine_start.argtypes = [c_void_p, c_char_p]
        cls.lib.rt_engine_start.restype = c_int32
        cls.lib.rt_engine_pause.argtypes = [c_void_p]
        cls.lib.rt_engine_pause.restype = c_int32
        cls.lib.rt_engine_resume.argtypes = [c_void_p]
        cls.lib.rt_engine_resume.restype = c_int32
        cls.lib.rt_engine_step.argtypes = [c_void_p]
        cls.lib.rt_engine_step.restype = c_int32
        cls.lib.rt_engine_stop.argtypes = [c_void_p]
        cls.lib.rt_engine_stop.restype = c_int32
        cls.lib.rt_engine_poll_latest.argtypes = [
            c_void_p,
            POINTER(RtTelemetry),
            POINTER(RtTrackInfo),
            c_int32,
            POINTER(c_int32),
            POINTER(RtFlowVec),
            c_int32,
            POINTER(c_int32),
            POINTER(c_uint8),
            c_int32,
        ]
        cls.lib.rt_engine_poll_latest.restype = c_int32
        cls.lib.rt_engine_poll_latest_view.argtypes = [
            *cls.lib.rt_engine_poll_latest.argtypes[:-2],
            POINTER(RtFrameView),
        ]
        cls.lib.rt_engine_poll_latest_view.restype = c_int32

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "_dll_dir_handle", None) is not None:
            cls._dll_dir_handle.close()

    def last_error(self, engine):
        raw = self.lib.rt_engine_last_error(engine)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def test_create_rejects_non_boolean_flags(self):
        create = self.lib.rt_engine_create_p6
        create.argtypes = [c_char_p, c_int32, c_int32, c_int32, c_int32, c_char_p,
                           c_int32, c_int32, c_int32, c_char_p]
        create.restype = c_void_p
        for render, binding in ((-1, 0), (2, 1), (1, -1), (0, 2)):
            with self.subTest(render=render, binding=binding):
                handle = create(bytes(MODEL_PATH), 560, 480, 4, render, b"cpu", 0, binding, 1, b"")
                if handle:
                    self.lib.rt_engine_destroy(handle)
                self.assertIsNone(handle)
                self.assertIn("0 or 1", self.last_error(None))

    def configure_full_inference(self, engine):
        # FP32 逐帧验证要求完整推理；默认 150 ms 的故障旁路由 AV-22 单独覆盖。
        self.assertEqual(self.lib.rt_engine_configure_watchdog(engine, 1000, 0), RT_RC_OK)

    def assert_no_bypass(self, engine):
        health = json.loads(self.lib.rt_engine_get_health_json(engine))
        self.assertEqual(health['bypass_frames'], 0)
        self.assertEqual(health['watchdog_trip_count'], 0)

    def test_borrowed_frame_during_playback_and_restart(self):
        lib = self.lib
        for render in (0, 1):
            with self.subTest(render=render):
                engine = lib.rt_engine_create(bytes(MODEL_PATH), 560, 480, 4, render)
                self.assertTrue(engine, self.last_error(None))
                try:
                    self.configure_full_inference(engine)
                    self.assertEqual(
                        lib.rt_engine_start(engine, bytes(VIDEO_PATH)), RT_RC_OK
                    )
                    telemetry = RtTelemetry()
                    view = RtFrameView()
                    tracks = (RtTrackInfo * RT_MAX_TRACKS)()
                    flows = (RtFlowVec * RT_MAX_FLOW_VECTORS)()
                    nt, nf = c_int32(), c_int32()
                    args = (
                        engine,
                        byref(telemetry),
                        tracks,
                        len(tracks),
                        byref(nt),
                        flows,
                        len(flows),
                        byref(nf),
                    )
                    self.assertEqual(
                        lib.rt_engine_poll_latest_view(*args, byref(view)), 0
                    )
                    self.assertEqual(lib.rt_engine_step(engine), RT_RC_OK)
                    self.assertEqual(
                        lib.rt_engine_poll_latest_view(*args, None), RT_RC_ERR_ARGUMENT
                    )
                    for slot in (2, 5):
                        bad = list(args)
                        bad[slot] = None
                        self.assertEqual(
                            lib.rt_engine_poll_latest(*bad, None, 0), RT_RC_ERR_ARGUMENT
                        )
                        self.assertEqual(
                            lib.rt_engine_poll_latest_view(*bad, byref(view)),
                            RT_RC_ERR_ARGUMENT,
                        )
                    self.assertEqual(
                        lib.rt_engine_poll_latest(*args, None, 1), RT_RC_ERR_ARGUMENT
                    )
                    self.assertEqual(
                        lib.rt_engine_poll_latest_view(*args, byref(view)),
                        RT_RC_NEW_FRAME,
                    )
                    self.assertEqual(
                        (telemetry.frame_index, telemetry.render_annotations),
                        (0, render),
                    )
                    self.assertEqual(
                        (view.stride_bytes, view.size_bytes), (560 * 3, 560 * 480 * 3)
                    )
                    self.assertTrue(view.data)
                    addr = ctypes.addressof(view.data.contents)
                    pixels = (
                        memoryview((c_uint8 * view.size_bytes).from_address(addr))
                        .cast("B")
                        .toreadonly()
                    )
                    first = bytes(pixels)
                    self.assertTrue(any(first))
                    if not render:
                        raw_first = first
                    else:
                        self.assertNotEqual(
                            first, raw_first, "missing native annotations"
                        )
                    self.assertEqual(
                        lib.rt_engine_poll_latest_view(*args, byref(view)), 0
                    )
                    self.assertEqual(ctypes.addressof(view.data.contents), addr)
                    self.assertEqual(lib.rt_engine_resume(engine), RT_RC_OK)
                    deadline = time.monotonic() + 10.0
                    while telemetry.frame_index < 4 and time.monotonic() < deadline:
                        time.sleep(0.01)
                        rc = lib.rt_engine_poll_latest(*args, None, 0)
                        self.assertIn(rc, (RT_RC_OK, RT_RC_NEW_FRAME))
                    self.assertEqual(lib.rt_engine_pause(engine), RT_RC_OK)
                    self.assertGreaterEqual(telemetry.frame_index, 4)
                    self.assertEqual(
                        pixels, first, "publication overwrote the borrowed frame"
                    )
                    pixels.release()
                    self.assertEqual(lib.rt_engine_step(engine), RT_RC_OK)
                    self.assertEqual(
                        lib.rt_engine_poll_latest_view(*args, byref(view)),
                        RT_RC_NEW_FRAME,
                    )
                    self.assertNotEqual(ctypes.addressof(view.data.contents), addr)
                    self.assertEqual(
                        (nt.value, nf.value),
                        (telemetry.track_count, telemetry.flow_count),
                    )
                    self.assert_no_bypass(engine)
                    self.assertGreater(nf.value, 0)
                    self.assertEqual(lib.rt_engine_stop(engine), RT_RC_OK)
                    self.assertEqual(
                        lib.rt_engine_start(engine, bytes(VIDEO_PATH)), RT_RC_OK
                    )
                    self.assertEqual(
                        lib.rt_engine_poll_latest(*args, None, 0), RT_RC_OK
                    )
                    self.assertEqual(lib.rt_engine_step(engine), RT_RC_OK)
                    buf = (c_uint8 * len(first))()
                    self.assertEqual(
                        lib.rt_engine_poll_latest(*args, buf, len(buf) - 1),
                        RT_RC_ERR_ARGUMENT,
                    )
                    self.assertEqual(
                        lib.rt_engine_poll_latest(*args, buf, len(buf)), RT_RC_NEW_FRAME
                    )
                    self.assertEqual(telemetry.frame_index, 0)
                    self.assert_no_bypass(engine)
                    self.assertEqual(
                        bytes(buf), first, "borrowed and copied BGR differ"
                    )
                    self.assertEqual(
                        lib.rt_engine_poll_latest_view(*args, byref(view)), RT_RC_OK
                    )
                finally:
                    lib.rt_engine_stop(engine)
                    lib.rt_engine_destroy(engine)

    def test_start_step_poll_latest_stop_destroy(self):
        capture = cv2.VideoCapture(str(VIDEO_PATH))
        self.assertTrue(capture.isOpened(), f"Unable to open video: {VIDEO_PATH}")
        try:
            width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
            height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        finally:
            capture.release()
        self.assertGreater(width, 0)
        self.assertGreater(height, 0)
        self.assertGreater(frame_count, 16)

        engine = self.lib.rt_engine_create(
            str(MODEL_PATH).encode("utf-8"), width, height, 4, 1
        )
        self.assertIsNotNone(
            engine,
            f"rt_engine_create failed: {self.last_error(None)}",
        )

        stopped = False
        try:
            self.configure_full_inference(engine)
            start_rc = self.lib.rt_engine_start(engine, str(VIDEO_PATH).encode("utf-8"))
            self.assertEqual(start_rc, RT_RC_OK, self.last_error(engine))

            telemetry = RtTelemetry()
            tracks = (RtTrackInfo * RT_MAX_TRACKS)()
            flows = (RtFlowVec * RT_MAX_FLOW_VECTORS)()
            track_count = c_int32()
            flow_count = c_int32()
            frame_bytes = width * height * 3
            frame_buffer = (c_uint8 * frame_bytes)()

            saw_flow = False
            saw_confirmed = False
            saw_measured = False
            saw_track_structure = False

            for step_index in range(20):
                step_rc = self.lib.rt_engine_step(engine)
                self.assertEqual(step_rc, RT_RC_OK, self.last_error(engine))

                poll_rc = self.lib.rt_engine_poll_latest(
                    engine,
                    byref(telemetry),
                    tracks,
                    RT_MAX_TRACKS,
                    byref(track_count),
                    flows,
                    RT_MAX_FLOW_VECTORS,
                    byref(flow_count),
                    frame_buffer,
                    frame_bytes,
                )
                self.assertEqual(
                    poll_rc,
                    RT_RC_NEW_FRAME,
                    f"step {step_index}: {self.last_error(engine)}",
                )
                self.assertEqual(telemetry.api_version, RT_CORE_API_VERSION)
                self.assertEqual(telemetry.frame_index, step_index)
                self.assertEqual(telemetry.frame_width, width)
                self.assertEqual(telemetry.frame_height, height)
                self.assertEqual(telemetry.frame_channels, 3)
                self.assertEqual(telemetry.has_frame, 1)
                self.assertEqual(telemetry.render_annotations, 1)
                self.assertEqual(telemetry.capacity, 4)
                self.assertIn(telemetry.frame_gap, (1,))
                self.assertGreaterEqual(telemetry.track_count, 0)
                self.assertLessEqual(telemetry.track_count, RT_MAX_TRACKS)
                self.assertGreaterEqual(telemetry.flow_count, 0)
                self.assertLessEqual(telemetry.flow_count, RT_MAX_FLOW_VECTORS)
                self.assertEqual(track_count.value, telemetry.track_count)
                self.assertEqual(flow_count.value, telemetry.flow_count)

                self.assertTrue(
                    math.isfinite(telemetry.last_preprocess_ms)
                    and telemetry.last_preprocess_ms > 0.0
                )
                self.assertTrue(
                    math.isfinite(telemetry.last_infer_ms)
                    and telemetry.last_infer_ms > 0.0
                )
                self.assertTrue(
                    math.isfinite(telemetry.last_postprocess_ms)
                    and telemetry.last_postprocess_ms > 0.0
                )
                self.assertTrue(
                    math.isfinite(telemetry.last_tracker_ms)
                    and telemetry.last_tracker_ms > 0.0
                )
                self.assertTrue(
                    math.isfinite(telemetry.last_total_ms)
                    and telemetry.last_total_ms > 0.0
                )
                self.assertGreater(telemetry.fov_area, 0.0)
                self.assertGreater(telemetry.fov_width, 0.0)
                self.assertGreater(telemetry.fov_height, 0.0)

                if telemetry.flow_count > 0:
                    saw_flow = True
                    for index in range(telemetry.flow_count):
                        vector = flows[index]
                        self.assertTrue(
                            math.isfinite(vector.x)
                            and math.isfinite(vector.y)
                            and math.isfinite(vector.dx)
                            and math.isfinite(vector.dy)
                        )
                if telemetry.confirmed_tracks > 0:
                    saw_confirmed = True
                if telemetry.primary_track_measured:
                    saw_measured = True
                    self.assertGreater(telemetry.primary_track_id, 0)
                    self.assertGreater(telemetry.norm_area_pct, 0.0)
                    self.assertGreater(telemetry.eq_diameter_pct, 0.0)
                    self.assertTrue(math.isfinite(telemetry.aspect_ratio))
                    self.assertTrue(math.isfinite(telemetry.velocity_px_s))

                for index in range(telemetry.track_count):
                    track = tracks[index]
                    self.assertGreater(track.id, 0)
                    self.assertGreaterEqual(track.state, 0)
                    self.assertTrue(
                        track.x2 > track.x1 and track.y2 > track.y1,
                        f"step {step_index}: invalid track box",
                    )
                    self.assertTrue(math.isfinite(track.confidence))
                    self.assertGreaterEqual(track.trail_count, 0)
                    self.assertLessEqual(track.trail_count, RT_MAX_TRAIL_POINTS)
                    self.assertTrue(
                        math.isfinite(track.norm_area_pct)
                        and math.isfinite(track.eq_diameter_pct)
                        and math.isfinite(track.aspect_ratio)
                        and math.isfinite(track.velocity_px_s)
                    )
                    saw_track_structure = True

                raw = bytes(frame_buffer)
                self.assertEqual(len(raw), frame_bytes)
                self.assertNotEqual(raw, b"\x00" * len(raw))

            self.assert_no_bypass(engine)
            self.assertTrue(saw_flow, "expected LK flow vectors after first frame")
            self.assertTrue(
                saw_confirmed, "expected a confirmed track within 20 frames"
            )
            self.assertTrue(saw_measured, "expected measured primary morphology")
            self.assertTrue(
                saw_track_structure, "expected exposed confirmed track data"
            )

            duplicate_rc = self.lib.rt_engine_poll_latest(
                engine,
                byref(telemetry),
                tracks,
                RT_MAX_TRACKS,
                byref(track_count),
                flows,
                RT_MAX_FLOW_VECTORS,
                byref(flow_count),
                frame_buffer,
                frame_bytes,
            )
            self.assertEqual(duplicate_rc, 0)

            self.assertEqual(self.lib.rt_engine_pause(engine), RT_RC_OK)
            self.assertEqual(self.lib.rt_engine_resume(engine), RT_RC_OK)
            self.assertEqual(self.lib.rt_engine_pause(engine), RT_RC_OK)

            stop_rc = self.lib.rt_engine_stop(engine)
            stopped = True
            self.assertEqual(stop_rc, RT_RC_OK)
        finally:
            if not stopped:
                self.lib.rt_engine_stop(engine)
            self.lib.rt_engine_destroy(engine)

        self.assertTrue(stopped)
        print(
            f"\nrt_core ctypes lifecycle ok: {width}x{height} frames=20 "
            f"flow={saw_flow} confirmed={saw_confirmed}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
