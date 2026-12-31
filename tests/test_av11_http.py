"""AV11 packet-timed clip metadata, safe routing and adaptive HLS resources."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import (
    CompareEngine, HEALTH_SCHEMA_VERSION, PROJECT_ROOT, _avcc_sei_records, _ffprobe_bytes, _read_clip_sei, create_app,
)


def sei_packet(record, length_size=4):
    payload = b"ENSC-RT-AV2-SEI0" + json.dumps(record, separators=(",", ":")).encode()
    length = bytes([255]) * (len(payload) // 255) + bytes([len(payload) % 255])
    rbsp = b"\x05" + length + payload + b"\x80"
    encoded = bytearray(b"\x06")
    zeros = 0
    for value in rbsp:
        if zeros >= 2 and value <= 3:
            encoded.append(3)
            zeros = 0
        encoded.append(value)
        zeros = zeros + 1 if value == 0 else 0
    return len(encoded).to_bytes(length_size, "big") + encoded


def probe_dump(data):
    lines = []
    for offset in range(0, len(data), 16):
        raw = data[offset:offset + 16]
        groups = " ".join(raw[index:index + 2].hex() for index in range(0, len(raw), 2))
        lines.append(f"{offset:08x}: {groups:<39}  " + "".join(chr(c) if 32 <= c < 127 else "." for c in raw))
    return "\n" + "\n".join(lines) + "\n"


class ClipTimelineHttpTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.clips = self.directory / "clips"
        self.clips.mkdir()
        (self.clips / "event frame.mp4").write_bytes(b"encoded fixture")
        (self.directory / "outside.mp4").write_bytes(b"outside configured root")
        (self.clips / "directory.mp4").mkdir()
        self.app = create_app(clip_dir=str(self.clips), web_dir=self.directory / "no-web")
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)
        self.record = {"pts_us": 9000000, "frame_index": 225,
                       "telemetry": {"primary_track_id": 7, "physical_diameter_mm": 6.25, "nice_type": 2,
                                     "contour": [[.1, .2], [.3, .2], [.2, .4]]},
                       "tracks": [{"id": 7, "box": [6, 9, 30, 32], "observed": True}]}
        self.url = "/api/clips/event%20frame.mp4/sei"

    def probe(self, packets=None, start="5.0"):
        stream = {"codec_name": "h264", "width": 64, "height": 48, "duration": "0.6",
                  "extradata": probe_dump(bytes([1, 100, 0, 40, 253]))}
        if start is not None:
            stream["start_time"] = start
        if packets is None:
            packets = [{"pts_time": "5.4", "data": probe_dump(sei_packet(self.record, 2))},
                       {"pts_time": "5.0", "data": probe_dump(sei_packet(self.record, 2))},
                       {"pts_time": "5.2", "data": probe_dump(sei_packet(self.record, 2))}]
        completed = subprocess.CompletedProcess([], 0, json.dumps({"streams": [stream], "packets": packets}).encode(), b"")
        return patch("engine.web_server.subprocess.run", return_value=completed)

    def test_endpoint_rebases_packet_pts_preserves_observations_and_never_decodes_pixels(self):
        with self.probe() as run, patch("engine.web_server.shutil.which", return_value="ffprobe"), \
                patch("engine.web_server.cv2.VideoCapture", side_effect=AssertionError("Metadata must not decode pixels")):
            response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        timeline = response.json()
        self.assertEqual((timeline["filename"], timeline["width"], timeline["height"]), ("event frame.mp4", 64, 48))
        for actual, expected in zip(timeline["frames"], (0, .2, .4), strict=True):
            self.assertAlmostEqual(actual["pts_sec"], expected)
            self.assertEqual(actual["metadata"], self.record)
        command = run.call_args.args[0]
        self.assertIn("-show_packets", command)
        self.assertNotIn("-show_frames", command)
        self.assertEqual(command[command.index("-protocol_whitelist") + 1], "file,pipe")
        self.assertEqual(command[-1], str(self.clips / "event frame.mp4"))

    def test_pts_fallback_includes_video_packets_without_sei_and_omits_missing_pts_preroll_and_bad_sei(self):
        packets = [{"pts_time": "10", "data": probe_dump(b"\x00\x02\x65\x80")},
                   {"pts_time": "10.2", "data": probe_dump(sei_packet(self.record, 2))},
                   {"data": probe_dump(sei_packet(self.record, 2))},
                   {"pts_time": "10.3", "data": probe_dump(b"\x00\x09\x06\x05\x80")}]
        with self.probe(packets, start=None), patch("engine.web_server.shutil.which", return_value="ffprobe"):
            result = self.client.get(self.url).json()
        self.assertEqual(len(result["frames"]), 1)
        self.assertAlmostEqual(result["frames"][0]["pts_sec"], .2)
        with self.probe(packets, start="10.1"), patch("engine.web_server.shutil.which", return_value="ffprobe"):
            result = self.client.get(self.url).json()
        self.assertAlmostEqual(result["frames"][0]["pts_sec"], .1)

    def test_empty_and_unreadable_metadata_are_distinct_from_unavailable_reader(self):
        with self.probe([]), patch("engine.web_server.shutil.which", return_value="ffprobe"):
            response = self.client.get(self.url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["frames"], [])
        with patch("engine.web_server._read_clip_sei", side_effect=ValueError("private parser internals")):
            response = self.client.get(self.url)
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("private parser", response.text)
        with patch("engine.web_server._read_clip_sei", side_effect=bridge.CppCoreUnsupportedError("unavailable")):
            self.assertEqual(self.client.get(self.url).status_code, 503)

    def test_missing_sei_uses_native_error_schema(self):
        response = self.client.get("/api/clips/missing.mp4/sei")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Clip not found"})
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_traversal_null_separators_residual_encoding_and_symlinks_never_reach_reader(self):
        invalid = ["%2e%2e%2foutside.mp4", "%252e%252e%252foutside.mp4", "..%5coutside.mp4", "C%3aoutside.mp4",
                   "event%20frame.mp4%00", "%00event.mp4", "event%20frame.mp4/other.mp4", "directory.mp4", "x.txt"]
        with patch("engine.web_server._read_clip_sei", side_effect=AssertionError("Unsafe filename reached reader")):
            for filename in invalid:
                with self.subTest(filename=filename):
                    self.assertEqual(self.client.get("/api/clips/" + filename + "/sei").status_code, 404)
        try:
            (self.clips / "linked.mp4").symlink_to(self.directory / "outside.mp4")
        except OSError:
            return  # Windows symlink privilege is optional; other guards still run.
        with patch("engine.web_server._read_clip_sei", side_effect=AssertionError("Symlink reached reader")):
            self.assertEqual(self.client.get("/api/clips/linked.mp4/sei").status_code, 404)

    def test_adaptive_hls_allowlist_and_content_types_preserve_old_route(self):
        class Resources:
            def get_hls_resource(self, name):
                return ("#EXTM3U\n" + name).encode() if name.endswith("m3u8") else b"local media bytes"
        valid = ["master.m3u8", "high/stream.m3u8", "low/stream.m3u8", "high/init.mp4", "low/seg_7.m4s", "stream.m3u8"]
        for name in valid:
            self.assertEqual(self.client.get("/live/" + name).status_code, 503)
        self.app.state.active_engine = Resources()
        for name in valid:
            response = self.client.get("/live/" + name)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["cache-control"], "no-store")
            expected = "application/vnd.apple.mpegurl" if name.endswith("m3u8") else "video/mp4" if name.endswith("mp4") else "video/iso.segment"
            self.assertEqual(response.headers["content-type"], expected)
            head = self.client.head("/live/" + name)
            self.assertEqual(head.status_code, 200)
            self.assertEqual(head.content, b"")
            self.assertEqual(int(head.headers["content-length"]), len(response.content))
        for name in ["mid/stream.m3u8", "high/low/init.mp4", "high/%2e%2e/init.mp4", "low/seg_bad.m4s", "high%5cinit.mp4"]:
            self.assertEqual(self.client.get("/live/" + name).status_code, 404)

    def test_health_unavailable_fields_are_null_and_invalid_srtp_is_rejected_without_echo(self):
        health = self.client.get("/api/health").json()
        self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
        for field in ("srtp_active", "srtp_protected_packets", "srtp_auth_failures", "hls_variant_count"):
            self.assertIsNone(health[field])
        for factory in (CompareEngine, create_app):
            with self.assertRaises(ValueError):
                factory(srtp_key="not-key-material")

    def test_ffprobe_hexdump_and_sei_parser_ignore_foreign_or_malformed_records(self):
        raw = bytes(range(256)) + b" abcdef  0123 "
        self.assertEqual(_ffprobe_bytes(probe_dump(raw)), raw)
        for length_size in range(1, 5):
            record = {"telemetry": {"nice_type": 2}, "tracks": []}
            packet = sei_packet(record, length_size)
            self.assertEqual(list(_avcc_sei_records(packet, length_size)), [record])
            with self.assertRaises(ValueError):
                list(_avcc_sei_records(packet[:-1], length_size))
        packet = sei_packet(self.record).replace(b"ENSC-RT-AV2-SEI0", b"foreign-project!")
        self.assertEqual(list(_avcc_sei_records(packet, 4)), [])


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file() and os.name == "nt", "Built Windows native DLL required")
class RealClipTimelineTests(unittest.TestCase):
    def test_recorded_mp4_uses_clip_pts_not_original_metadata_pts(self):
        import cv2
        import numpy as np
        from experiments.eval_segmentation import fixture_detector
        from experiments.benchmark_av4 import unpack_packet
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video, clip = directory / "model.onnx", directory / "video.avi", directory / "recorded.mp4"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(4):
                    writer.write(np.full((80, 96, 3), 40 + index * 10, dtype=np.uint8))
            finally:
                writer.release()
            records = []
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1, audio_source="off",
                                      stream_codec="h264", async_media=False, record_mp4_path=clip) as core:
                core.start(video)
                for _ in range(4):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    header, _, _ = unpack_packet(core.poll_latest_packet())
                    records.append(header)
                core.stop()
            timeline = _read_clip_sei(clip)
            self.assertEqual((timeline["width"], timeline["height"]), (96, 80))
            self.assertEqual(len(timeline["frames"]), 4)
            for index, frame in enumerate(timeline["frames"]):
                self.assertAlmostEqual(frame["pts_sec"], index * .2, places=5)
                self.assertEqual(frame["metadata"]["frame_index"], records[index]["frame_index"])
                self.assertEqual(frame["metadata"]["tracks"], records[index]["tracks"])


if __name__ == "__main__":
    unittest.main()
