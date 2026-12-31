"""P11 ABI, real Secondary Capture pixels, gateway/native HTTP and clock controls."""
import ctypes
import json
from pathlib import Path
import tempfile
import time
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2
import numpy as np
from fastapi.testclient import TestClient
from websockets.sync.client import connect

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av1 import CLI, child, free_port, wait_http
from experiments.benchmark_av4 import dicom_elements, inspect_dicom, unpack_packet
from experiments.eval_segmentation import fixture_detector

ROOT = Path(__file__).resolve().parents[1]


class Av4NativeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.model = self.directory / "fixture.onnx"
        fixture_detector(self.model)
        self.source = self.directory / "clip.avi"
        writer = cv2.VideoWriter(str(self.source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 80))
        self.assertTrue(writer.isOpened())
        try:
            for value in (40, 70, 100):
                writer.write(np.full((80, 96, 3), value, dtype=np.uint8))
        finally:
            writer.release()

    def engine(self, **options):
        return bridge.CppCoreEngine(self.model, 96, 80, ep="cpu", threads=1,
                                    render_annotations=False, case_store=self.directory / "cases.jsonl", **options)

    def test_p11_prefix_and_failed_stopped_only_configuration(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP10), 936)
        self.assertEqual(bridge.RtTelemetryP11.clock_domain.offset, 936)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP11), 952)
        with self.engine(audio_source="off") as core:
            self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP11)
            for args in (("invalid", False, False, 2000), ("auto", 1, False, 2000),
                         ("auto", False, False, 0), ("auto", False, False, True)):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    core.configure_p11(*args)
            with self.assertRaises(bridge.CppCoreError):
                core.export_dicom_sc()
            core.start(self.source)
            with self.assertRaises(bridge.CppCoreError):
                core.configure_p11("file", True)

    def test_file_auto_pcm_and_dicom_pixels_roundtrip(self):
        with self.engine(audio_source="auto", stream_codec="h264") as core:
            core.start(self.source)
            for index in range(3):
                core.step()
                frame = core.poll_latest_view()
                self.assertIsNotNone(frame)
                telemetry = core.telemetry()
                self.assertEqual(telemetry.clock_domain, 0)
                self.assertFalse(telemetry.osd_enabled)
                self.assertLessEqual(abs(telemetry.av_sync_offset_ms), 20)
                header, video, pcm = unpack_packet(core.poll_latest_packet())
                self.assertGreater(len(video), 4)
                self.assertEqual(header["telemetry"]["clock_domain"], "FILE_PTS")
                self.assertEqual(header["audio_sample_rate"], 48000)
                self.assertEqual(len(pcm), 3840)
                self.assertEqual(header["frame_index"], index)
            raw = bytes(frame.readonly_bytes())
            data = core.export_dicom_sc()
            summary = inspect_dicom(data)
            self.assertEqual((summary["width"], summary["height"]), (96, 80))
            tags = dicom_elements(data)
            pixels = bytes(tags[(0x7fe0, 0x10)][1])
            rgb = np.frombuffer(pixels, np.uint8).reshape(80, 96, 3)
            bgr = np.frombuffer(raw, np.uint8).reshape(80, 96, 3)
            self.assertTrue(np.any(rgb[:, :, ::-1] != bgr), "SC must include native OSD even with burn off")
            self.assertEqual(bytes(frame.readonly_bytes()), raw, "Export mutated the inference buffer")
            text = lambda tag: bytes(tags[tag][1]).rstrip(b"\0 ")
            self.assertEqual(text((0x10, 0x10)), b"ANONYMOUS")
            self.assertNotIn(str(self.directory).encode(), data)
            self.assertNotIn(self.source.name.encode(), data)
            core.stop()
            inspect_dicom(core.export_dicom_sc())

    def test_burn_on_leaves_upstream_observations_unchanged(self):
        results = []
        for burn in (False, True):
            with self.engine(audio_source="synthetic", stream_codec="mjpeg", burn_osd=burn) as core:
                core.start(self.source)
                core.step()
                frame = core.poll_latest_view()
                telemetry = core.telemetry()
                header, jpeg, pcm = unpack_packet(core.poll_latest_packet())
                self.assertEqual(bool(telemetry.osd_enabled), burn)
                self.assertEqual(header["telemetry"]["osd_enabled"], burn)
                self.assertEqual(len(pcm), 0)
                decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                self.assertIsNotNone(decoded)
                results.append((bytes(frame.readonly_bytes()), decoded, header["tracks"]))
        self.assertEqual(results[0][0], results[1][0])
        self.assertEqual(results[0][2], results[1][2])
        self.assertTrue(np.any(results[0][1] != results[1][1]))

    def test_live_loop_uses_live_master_and_stops_after_reopen(self):
        with self.engine(audio_source="synthetic", stream_codec="mjpeg", live_loop=True) as core:
            core.start(self.source)
            core.resume()
            observed = []
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if core.poll_latest_view() is not None:
                    telemetry = core.telemetry()
                    self.assertEqual(telemetry.clock_domain, 1)
                    observed.append((int(telemetry.frame_index), int(telemetry.pts_us)))
                    if telemetry.frame_index >= 4:
                        break
                time.sleep(.005)
            self.assertGreaterEqual(observed[-1][0] if observed else -1, 4)
            self.assertTrue(all(b[1] > a[1] for a, b in zip(observed, observed[1:])))
            core.pause()
            core.step()
            self.assertIsNotNone(core.poll_latest_view())
            start = time.monotonic()
            core.stop()
            self.assertLess(time.monotonic() - start, 1)

    def test_gateway_exports_real_binary_and_retains_after_close(self):
        compare = CompareEngine(right_only=True)
        app = create_app(engine_factory=lambda: compare)
        app.state.active_engine = compare
        with TestClient(app) as client:
            self.assertEqual(client.get("/api/export/dicom").status_code, 409)
            core = self.engine(audio_source="off")
            compare._ctx.native_engine = core
            core.start(self.source)
            core.step()
            response = client.get("/api/export/dicom")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "application/dicom")
            self.assertIn('filename="endoscope_keyframe_sc.dcm"', response.headers["content-disposition"])
            inspect_dicom(response.content)
            with compare._ctx.condition:
                compare._close_native(compare._ctx)
            retained = client.get("/api/export/dicom")
            self.assertEqual(retained.status_code, 200)
            inspect_dicom(retained.content)
            compare.reset()
            self.assertEqual(client.get("/api/export/dicom").status_code, 409)

    def test_native_http_binary_and_no_frame_error(self):
        port = free_port()
        origin = f"http://127.0.0.1:{port}"
        command = [CLI, "--serve", "--port", port, "--model", self.model,
                   "--case-store", self.directory / "cases.jsonl",
                   "--audio-source", "synthetic", "--burn-osd", "--stream-codec", "mjpeg"]
        with child(command) as process:
            wait_http(origin + "/api/videos", process)
            with self.assertRaises(HTTPError) as no_frame:
                urlopen(origin + "/api/export/dicom", timeout=2)
            self.assertEqual(no_frame.exception.code, 409)
            with connect(f"ws://127.0.0.1:{port}/ws/compare", compression=None, close_timeout=2) as ws:
                ws.recv(timeout=5)
                ws.send(json.dumps({"action": "start", "video": "102.mp4", "model_precision": "fp32",
                                    "stream_codec": "mjpeg"}))
                for _ in range(50):
                    packet = ws.recv(timeout=5)
                    if isinstance(packet, bytes):
                        break
                    self.assertNotEqual(json.loads(packet)["type"], "error")
                else:
                    self.fail("No native frame arrived")
                with urlopen(origin + "/api/export/dicom", timeout=5) as response:
                    self.assertEqual(response.headers.get_content_type(), "application/dicom")
                    self.assertIn("endoscope_keyframe_sc.dcm", response.headers["Content-Disposition"])
                    summary = inspect_dicom(response.read())
                    self.assertEqual((summary["width"], summary["height"]), (560, 480))
                ws.send('{"action":"reset"}')


if __name__ == "__main__":
    unittest.main()
