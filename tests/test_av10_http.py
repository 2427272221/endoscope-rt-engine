"""AV10 HTTP resources: real files, byte ranges, and optional real native media."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import tempfile
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector


class ClipHttpTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.clips = self.root / "clips"
        self.clips.mkdir()
        self.data = bytes(range(256)) * 7
        (self.clips / "event fixture.mp4").write_bytes(self.data)
        (self.clips / "empty.mp4").write_bytes(b"")
        (self.clips / "private.txt").write_bytes(b"private data")
        (self.clips / "directory.mp4").mkdir()
        (self.root / "outside.mp4").write_bytes(b"outside configured root")
        self.client = TestClient(create_app(clip_dir=str(self.clips), web_dir=self.root / "no-web"))
        self.addCleanup(self.client.close)
        self.url = "/api/clips/event%20fixture.mp4"

    def test_list_and_full_bytes_are_safe_and_unfabricated(self):
        response = self.client.get("/api/clips")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        clips = {item["filename"]: item for item in response.json()["clips"]}
        self.assertEqual(set(clips), {"event fixture.mp4", "empty.mp4"})
        item = clips["event fixture.mp4"]
        self.assertEqual(item["size_bytes"], len(self.data))
        self.assertEqual(item["url"], self.url)
        self.assertIsNone(item["duration_seconds"])
        self.assertFalse(item["metadata"]["available"])
        self.assertIsNone(item["metadata"]["lesion_frames"])
        self.assertIsNone(item["metadata"]["max_diameter_mm"])
        self.assertNotIn(str(self.root), response.text)
        response = self.client.get(item["url"])
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "video/mp4")
        self.assertEqual(response.content, self.data)
        self.assertEqual(response.headers["accept-ranges"], "bytes")
        # A changed file must not retain a stale size/cache record.
        (self.clips / "event fixture.mp4").write_bytes(b"replacement")
        item = next(item for item in self.client.get("/api/clips").json()["clips"]
                    if item["filename"] == "event fixture.mp4")
        self.assertEqual(item["size_bytes"], len(b"replacement"))
        self.assertEqual(self.client.get(item["url"]).content, b"replacement")

    def test_closed_open_suffix_and_clamped_ranges(self):
        size = len(self.data)
        for value, start, end in (("bytes=4-13", 4, 13), ("bytes=10-", 10, size - 1),
                                  ("bytes=-11", size - 11, size - 1),
                                  ("bytes=0-9999999", 0, size - 1),
                                  ("bytes=-9999999", 0, size - 1),
                                  (f"bytes={size - 1}-{size - 1}", size - 1, size - 1)):
            with self.subTest(value=value):
                response = self.client.get(self.url, headers={"Range": value})
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.content, self.data[start:end + 1])
                self.assertEqual(response.headers["content-length"], str(end - start + 1))
                self.assertEqual(response.headers["content-range"], f"bytes {start}-{end}/{size}")
                self.assertEqual(response.headers["accept-ranges"], "bytes")
        for value in (f"bytes={size}-", "bytes=999999999-", "bytes=-0"):
            response = self.client.get(self.url, headers={"Range": value})
            self.assertEqual(response.status_code, 416)
            self.assertEqual(response.headers["content-range"], f"bytes */{size}")
            self.assertEqual(response.content, b"")
        empty = self.client.get("/api/clips/empty.mp4", headers={"Range": "bytes=0-"})
        self.assertEqual(empty.status_code, 416)
        self.assertEqual(empty.headers["content-range"], "bytes */0")

    def test_malformed_single_range_never_sends_the_full_clip(self):
        for value in ("bytes=nope", "bytes=-", "bytes=9-3", "bytes=--1", "bytes=1-x", "bytes=" + "1" * 256 + "-"):
            with self.subTest(value=value):
                response = self.client.get(self.url, headers={"Range": value})
                self.assertEqual(response.status_code, 416)
                self.assertEqual(response.headers["content-range"], f"bytes */{len(self.data)}")
                self.assertEqual(response.content, b"")

    def test_unsupported_units_and_multiple_ranges_are_ignored_and_head_has_no_body(self):
        for value in ("bytes=0-1,4-5", "items=0-1"):
            with self.subTest(value=value):
                response = self.client.get(self.url, headers={"Range": value})
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("content-range", response.headers)
                self.assertEqual(response.content, self.data)
        response = self.client.head(self.url, headers={"Range": "bytes=1-3"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"")
        self.assertEqual(response.headers["content-length"], str(len(self.data)))
        self.assertEqual(response.headers["accept-ranges"], "bytes")

    def test_large_file_tiny_range(self):
        path = self.clips / "large.mp4"
        with path.open("wb") as stream:
            stream.write(b"0123456789")
            stream.truncate(64 * 1024 * 1024)
        response = self.client.get("/api/clips/large.mp4", headers={"Range": "bytes=2-4"})
        self.assertEqual(response.status_code, 206)
        self.assertEqual(response.content, b"234")
        self.assertEqual(response.headers["content-range"], "bytes 2-4/67108864")

    def test_traversal_percent_backslash_ads_and_non_mp4_rejected(self):
        for path in ("%2e%2e%2foutside.mp4", "%252e%252e%252foutside.mp4", "..%5coutside.mp4",
                     "%5coutside.mp4", "C%3aoutside.mp4", "event%20fixture.mp4%3a%3a%24DATA",
                     "private.txt", "directory.mp4", "event%20fixture.mp4%00", "event%20fixture.mp4%20"):
            with self.subTest(path=path):
                response = self.client.get("/api/clips/" + path)
                self.assertEqual(response.status_code, 404)
                self.assertNotIn(b"outside configured root", response.content)

    def test_symlinks_are_never_listed_or_served(self):
        try:
            (self.clips / "linked.mp4").symlink_to(self.root / "outside.mp4")
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # An unprivileged Windows worker can still exercise the real
            # reparse-point check by replacing the clip root with a junction.
            import _winapi
            outside = self.root / "outside"
            outside.mkdir()
            (outside / "linked.mp4").write_bytes(b"outside configured root")
            self.clips.rename(self.root / "original")
            _winapi.CreateJunction(str(outside), str(self.clips))
            self.assertTrue(self.clips.is_junction())
            self.assertEqual((self.clips / "linked.mp4").read_bytes(), b"outside configured root")
        self.assertEqual(self.client.get("/api/clips/linked.mp4").status_code, 404)
        self.assertNotIn("linked.mp4", self.client.get("/api/clips").text)

    def test_unavailable_transport_and_export_status(self):
        reply = self.client.post("/api/webrtc/offer")
        self.assertEqual(reply.status_code, 501)
        self.assertFalse(reply.json()["available"])
        self.assertEqual(reply.json()["protocols"], ["RTAV", "RTFR"])
        self.assertEqual(self.client.get("/api/export/dicom").status_code, 409)
        with self.assertRaises(bridge.CppCoreStateError):
            CompareEngine().export_dicom_sc()

    def test_hls_unavailable_and_validation_do_not_invent_native_success(self):
        for name in ("stream.m3u8", "init.mp4", "seg_0.m4s"):
            response = self.client.get("/live/" + name)
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(self.client.get("/live/seg_bad.m4s").status_code, 404)
        for values in ({"enhance_vascular": "bad"}, {"enhance_vascular": None},
                       {"enhance_vascular": True}, {"enhance_vascular": []},
                       {"enhance_vascular": "on", "conf_threshold": -1}):
            self.assertEqual(self.client.post("/api/config", json=values).status_code, 422)
        self.assertEqual(self.client.post("/api/config", json={"enhance_vascular": "on"}).status_code, 409)
        for factory in (CompareEngine, create_app):
            with self.assertRaises(ValueError):
                factory(enhance_vascular="invalid")


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file() and os.name == "nt", "Built Windows native DLL required")
class NativeHlsHttpTests(unittest.TestCase):
    def test_real_hls_bytes_hot_configuration_and_recorded_sei_catalog(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            clips = directory / "clips"
            clips.mkdir()
            model, video = directory / "fixture.onnx", directory / "fixture.avi"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 4, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(33):
                    writer.write(np.full((80, 96, 3), 50 + index * 5, dtype=np.uint8))
            finally:
                writer.release()
            app = create_app(clip_dir=str(clips), web_dir=directory / "no-web")
            gateway = CompareEngine(enhance_vascular="off")
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1, stream_codec="h264",
                                       audio_source="off", async_media=False, enhance_vascular="off",
                                       record_mp4_path=clips / "recorded.mp4") as core, TestClient(app) as client:
                self.assertTrue(core.supports_vascular_enhancement)
                core.start(video)
                # A real paused native session, without a background replay thread.
                gateway._ctx.native_engine = core
                gateway._ctx.state = "paused"
                gateway._ctx.active_engine = "cpp"
                app.state.active_engine = gateway
                self.assertEqual(client.get("/live/stream.m3u8").status_code, 503)
                old_threshold = core.health()["active_conf_threshold"]
                response = client.post("/api/config", json={"enhance_vascular": "on", "abr_min_kbps": 3000})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(core.health()["active_conf_threshold"], old_threshold)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                first_header, _, _ = unpack_packet(core.poll_latest_packet())
                self.assertFalse(first_header["telemetry"]["vascular_enhance_active"])
                response = client.post("/api/config", json={"enhance_vascular": "on", "conf_threshold": 0.3})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["updated"], {"enhance_vascular": "on", "conf_threshold": 0.3})
                headers = [first_header]
                for index in range(1, 8):
                    if index % 4 == 0:
                        core.request_keyframe()
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    packet = core.poll_latest_packet()
                    header, _, _ = unpack_packet(packet)
                    headers.append(header)
                    self.assertTrue(header["telemetry"]["vascular_enhance_active"])
                playlist = client.get("/live/stream.m3u8")
                self.assertEqual(playlist.status_code, 200)
                self.assertEqual(playlist.headers["content-type"], "application/vnd.apple.mpegurl")
                self.assertEqual(playlist.headers["cache-control"], "no-store")
                self.assertIn("#EXTM3U", playlist.text)
                segment = re.search(r"^seg_[0-9]+\.m4s$", playlist.text, re.M)
                self.assertIsNotNone(segment)
                init = client.get("/live/init.mp4")
                media = client.get("/live/" + segment.group())
                self.assertEqual(init.status_code, 200)
                self.assertEqual(init.headers["content-type"], "video/mp4")
                self.assertEqual(init.content[4:8], b"ftyp")
                self.assertEqual(media.status_code, 200)
                self.assertEqual(media.headers["content-type"], "video/iso.segment")
                self.assertIn(b"moof", media.content)
                self.assertIn(b"mdat", media.content)
                head = client.head("/live/init.mp4")
                self.assertEqual(head.status_code, 200)
                self.assertEqual(head.content, b"")
                self.assertEqual(int(head.headers["content-length"]), len(init.content))
                self.assertEqual(client.get("/live/seg_999999.m4s").status_code, 404)

                # Exercise the gateway's serialized native borrow/copy during rolling eviction.
                paths = ["/live/high/seg_0.m4s", "/live/low/seg_0.m4s"]
                initial = [client.get(path) for path in paths]
                self.assertTrue(all(r.status_code == 200 and b"moof" in r.content for r in initial))
                self.assertNotEqual(initial[0].content, initial[1].content)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for index in range(8, 33):
                        pending = [pool.submit(client.get, path) for path in paths]
                        if index % 4 == 0:
                            core.request_keyframe()
                        self.assertEqual(core.step(), bridge.RT_RC_OK)
                        header, _, _ = unpack_packet(core.poll_latest_packet())
                        headers.append(header)
                        for original, future in zip(initial, pending):
                            result = future.result(timeout=5)
                            if result.status_code == 200:
                                self.assertEqual(result.content, original.content)
                            else:
                                self.assertGreaterEqual(index, 28)
                                self.assertEqual(result.status_code, 404)
                for path in paths:
                    self.assertEqual(client.get(path).status_code, 404)
                core.stop()
                catalog = client.get("/api/clips").json()["clips"]
                self.assertEqual([item["filename"] for item in catalog], ["recorded.mp4"])
                item = catalog[0]
                self.assertGreater(item["duration_seconds"], 0)
                metadata = item["metadata"]
                self.assertTrue(metadata["available"])
                self.assertGreater(metadata["sei_frames"], 0)
                self.assertLessEqual(metadata["sei_frames"], len(headers))
                observed_ids = {track["id"] for header in headers for track in header["tracks"] if track["observed"]}
                self.assertTrue(set(metadata["track_ids"]).issubset(observed_ids))
                self.assertLessEqual(metadata["lesion_frames"], metadata["sei_frames"])
                response = client.get(item["url"], headers={"Range": "bytes=0-31"})
                self.assertEqual(response.status_code, 206)
                with (clips / "recorded.mp4").open("rb") as stream:
                    self.assertEqual(response.content, stream.read(32))
                gateway._ctx.native_engine = None


if __name__ == "__main__":
    unittest.main()
