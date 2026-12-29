"""AV-2 native media binding, loss recovery and frame annotation round trips."""
import ctypes
import json
from pathlib import Path
import struct
import tempfile
import unittest

from engine import cpp_bridge as bridge
from experiments.benchmark_av2 import analyze, native_probe
from experiments.eval_segmentation import fixture_detector
from test_av1 import video_fixture


def unpack(packet):
    magic, length = struct.unpack_from("<4sI", packet)
    return magic, json.loads(bytes(packet[8:8 + length])), bytes(packet[8 + length:])


class AV2NativeTests(unittest.TestCase):
    def fixture(self, directory, frames=9):
        source = video_fixture(directory, frames)
        detector = directory / "detector.onnx"
        fixture_detector(detector, channels=5)
        return source, detector

    def test_annotated_fmp4_demux_pts_boxes_and_rtp_round_trip(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, detector = self.fixture(directory)
            raw, _ = native_probe(directory, source, detector)
            result = analyze(raw, 9)
        self.assertEqual(result["recording"]["sei_aligned_frames"], 9)
        self.assertEqual(result["recording"]["alignment_pct"], 100)
        self.assertEqual(result["rtp"]["loopback_frames"], 9)
        self.assertGreater(result["rtp"]["packets_packetized"], 9)
        # At least one fixture annotation must survive: empty-object metadata is
        # not sufficient evidence for lossless lesion-coordinate preservation.
        self.assertGreater(result["recording"]["frames_with_tracks"], 0)
        for sample in raw["samples"]:
            self.assertEqual(sample["header"]["tracks"], sample["sei"]["tracks"])
            self.assertIn("contour", sample["sei"]["telemetry"])
            self.assertIn("physical_area_mm2", sample["sei"]["telemetry"])

    def test_p9_abi_and_live_codec_switch(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP7), 648)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP8), 768)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP9), 832)
        self.assertEqual(bridge.RtTelemetryP9.stream_codec_label.offset, 768)
        self.assertEqual(bridge.RtTelemetryP9.stream_bitrate_kbps.offset, 800)
        with tempfile.TemporaryDirectory() as temporary:
            source, detector = self.fixture(Path(temporary), 4)
            with bridge.CppCoreEngine(detector, 160, 120, threads=1, ep="cpu", stream_codec="h264") as core:
                core.start(source)
                for requested, expected in (("h264", b"RTAV"), ("mjpeg", b"RTFR"), ("h264", b"RTAV")):
                    core.set_stream_codec(requested)
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    magic, header, payload = unpack(core.poll_latest_packet())
                    self.assertEqual(magic, expected)
                    self.assertTrue(payload)
                    self.assertEqual(header["payload_bytes"], len(payload))
                    if expected == b"RTAV":
                        self.assertTrue(header["keyframe"])
                        self.assertGreater(header["telemetry"]["sei_packets_injected"], 0)
                    else:
                        self.assertEqual(payload[:2], b"\xff\xd8")
                with self.assertRaises(ValueError):
                    core.set_stream_codec("invalid")

    def test_latest_packet_overwrite_recovers_with_idr(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, detector = self.fixture(Path(temporary), 5)
            with bridge.CppCoreEngine(detector, 160, 120, threads=1, ep="cpu", stream_codec="h264") as core:
                core.start(source)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                first = unpack(core.poll_latest_packet())[1]
                for _ in range(3):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                magic, latest, _ = unpack(core.poll_latest_packet())
                self.assertEqual((magic, latest["frame_index"]), (b"RTAV", 3))
                self.assertTrue(first["keyframe"])
                self.assertTrue(latest["keyframe"], "latest-only overwrite must not strand a P-frame consumer")
                self.assertEqual(latest["telemetry"]["rtp_packets_sent"], 0)


if __name__ == "__main__":
    unittest.main()
