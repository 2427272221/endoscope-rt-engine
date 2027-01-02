"""Native AV-1 media lifecycle, compatibility and actual browser acceptance."""
import ctypes
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from engine import cpp_bridge as bridge
from experiments.benchmark_av1 import (ROOT, PROBE, browser_benchmark, browser_directory, decoded_count,
                                       native_probe, truncate_recording)
from experiments.eval_segmentation import fixture_detector


def video_fixture(directory, count=61):
    path = directory / "source.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (160, 120))
    if not writer.isOpened():
        raise RuntimeError("FFV1 fixture encoder unavailable")
    rng = np.random.default_rng(804)
    frame = rng.integers(20, 210, (120, 160, 3), dtype=np.uint8)
    try:
        for index in range(count):
            writer.write(np.roll(frame, index, axis=1))
    finally:
        writer.release()
    return path


class AV1MediaTests(unittest.TestCase):
    def test_pts_cpu_fallback_and_opencv_frame_agreement(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 17)
            for backend in ("opencv", "cpu", "ffmpeg"):
                with self.subTest(backend=backend):
                    result = native_probe(directory, backend, video=source)
                    self.assertEqual(result["total_frames"], 17)
                    pts = [frame["pts_us"] for frame in result["frames"]]
                    self.assertTrue(all(b > a for a, b in zip(pts, pts[1:])))
                    self.assertEqual(pts, [index * 40000 for index in range(17)])
                    # FFV1 has no D3D11VA path. Prefer-hardware must truthfully
                    # fall back rather than labelling a successful device probe.
                    self.assertEqual(result["hw_decode_frames"], 0)
                    self.assertEqual(result["demuxer_backend"], "OpenCV" if backend == "opencv" else "FFmpeg-CPU")
                    for frame in result["frames"]:
                        self.assertFalse(frame["hw_decode_active"])
                        for field in ("demux_ms", "decode_ms", "sws_ms"):
                            self.assertGreaterEqual(frame[field], 0)

    def test_fmp4_flush_and_abrupt_last_fragment_cut(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory)
            result = native_probe(directory, "ffmpeg", record=True, video=source)
            self.assertEqual((result["encoded"], result["dropped"], result["rtrec_frames"]), (61, 0, 61))
            self.assertIn(result["video_encoder_backend"], ("h264_nvenc", "h264_qsv", "h264_amf", "libx264"))
            self.assertEqual(decoded_count(directory / "record.mp4"), 61)
            cut = truncate_recording(directory / "record.mp4", directory / "cut.mp4")
            self.assertGreaterEqual(cut["complete_fragments_before_cut"], 1)
            self.assertGreater(decoded_count(directory / "cut.mp4"), 0)

    def test_invalid_input_and_overwrite_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 1)
            original = source.read_bytes()
            commands = (["--video", source, "--record-mp4", source],
                        ["--video", directory / "missing.avi"],
                        ["--video", source, "--capacity", "0"],
                        ["--video", source, "--backend", "invalid"])
            for arguments in commands:
                with self.subTest(arguments=arguments):
                    result = subprocess.run([str(PROBE), *map(str, arguments)], cwd=ROOT,
                                            capture_output=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(source.read_bytes(), original)

    def test_p8_abi_packet_pts_and_recorder_restart(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP7), 648)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP8), 768)
        self.assertEqual(bridge.RtTelemetryP8.demuxer_backend.offset, 648)
        self.assertEqual(bridge.RtTelemetryP8.pts_us.offset, 712)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 3)
            detector = directory / "detector.onnx"
            fixture_detector(detector, channels=5)
            for backend in ("ffmpeg", "opencv"):
                target = directory / f"{backend}.mp4"
                with bridge.CppCoreEngine(detector, 160, 120, threads=1, ep="cpu", demuxer=backend,
                                          record_mp4_path=target) as core:
                    core.start(source)
                    previous = -1
                    for index in range(3):
                        self.assertEqual(core.step(), bridge.RT_RC_OK)
                        self.assertIsNotNone(core.poll_latest_view())
                        packet = core.poll_latest_packet()
                        self.assertEqual(bytes(packet[:4]), b"RTAV")
                        length = struct.unpack_from("<I", packet, 4)[0]
                        telemetry = json.loads(bytes(packet[8:8 + length]))["telemetry"]
                        self.assertGreater(telemetry["pts_us"], previous)
                        previous = telemetry["pts_us"]
                        self.assertEqual(telemetry["demuxer_backend"], "FFmpeg-CPU" if backend == "ffmpeg" else "OpenCV")
                        self.assertFalse(telemetry["hw_decode_active"])
                        self.assertIn(telemetry["video_encoder_backend"], ("h264_nvenc", "h264_qsv", "h264_amf", "libx264"))
                    core.step()  # Drain decoder EOF and recorder before checking the file.
                    core.stop()
                    self.assertEqual(decoded_count(target), 3)
                    core.start(source)
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    core.stop()
                    self.assertEqual(decoded_count(target), 1)


class AV1BrowserTests(unittest.TestCase):
    def test_fastapi_serves_offline_vendor(self):
        from fastapi.testclient import TestClient
        from engine.web_server import create_app
        with TestClient(create_app(web_dir=ROOT / "web")) as client:
            response = client.get("/vendor/echarts.min.js")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, (ROOT / "web/vendor/echarts.min.js").read_bytes())

    def test_headless_local_echarts_video_and_offline_export(self):
        with browser_directory("av1-") as directory:
            result = browser_benchmark(directory)
        self.assertEqual(result["console_errors"], 0)
        self.assertEqual(result["external_requests"], 0)
        self.assertGreater(result["video_frames"], 0)
        self.assertGreater(result["raf_frames"], 0)
        self.assertGreater(result["chart_refreshes"], 0)
        self.assertLessEqual(result["chart_hz"], 5.3)
        self.assertTrue(result["report_interactive"])
        self.assertTrue(result["canvas_fallback"])
        self.assertLessEqual(result["first_eight_seconds"], 30)
        self.assertTrue(result["confidence_applied"])
        self.assertTrue(result["manual_clip_queued"])
        self.assertGreater(result["clips_saved_count"], 0)
        self.assertEqual(result["responsive_widths"], [390, 1280])


if __name__ == "__main__":
    unittest.main()
