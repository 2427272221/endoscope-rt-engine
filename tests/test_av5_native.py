"""P12 production ABI, UDP integration and native health lifecycle."""
import ctypes
import socket
import subprocess
import unittest

import cv2
import numpy as np

from engine import cpp_bridge as bridge
from tests import test_av4_native as av4_native
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av1 import CLI


class Av5NativeTests(unittest.TestCase):
    setUp = av4_native.Av4NativeTests.setUp
    engine = av4_native.Av4NativeTests.engine

    def test_health_lifecycle_and_legacy_canary(self):
        class OldBuffer(ctypes.Structure):
            _fields_ = [("telemetry", bridge.RtTelemetryP11), ("guard", ctypes.c_ubyte * 32)]

        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP12), 1080)
        with self.engine(audio_source="synthetic", burn_osd=True) as core:
            self.assertEqual(core.health()["state"], "idle")
            core.start(self.source)
            self.assertEqual(core.health()["state"], "paused")
            core.step()
            old = OldBuffer()
            old.guard[:] = [0xA5] * 32
            view = bridge.RtFrameView()
            code = core._lib.rt_engine_poll_latest_view_p11(
                core._handle, ctypes.byref(old.telemetry), None, 0, None, None, 0, None, ctypes.byref(view))
            self.assertEqual(code, bridge.RT_RC_NEW_FRAME)
            self.assertEqual(bytes(old.guard), bytes([0xA5]) * 32)
            packet = core.poll_latest_packet()
            header, _, _ = unpack_packet(packet)
            t = header["telemetry"]
            self.assertTrue(t["pip_enabled"])
            self.assertGreater(t["working_set_mb"], 0)
            self.assertIn("bandpass_rms_dbfs", t)
            health = core.health()
            self.assertTrue(health["healthy"])
            self.assertEqual(health["queues"]["worker"]["current"], 0)
            self.assertGreaterEqual(health["queues"]["worker"]["high_water"], 1)
            self.assertGreater(health["stages_ms"]["infer"], 0)
            with self.assertRaises(bridge.CppCoreError):
                core.configure_p12(True)
            core.step()
            core.step()
            self.assertEqual(core.step(), bridge.RT_RC_ENDED)
            ended = core.health()
            self.assertEqual(ended["state"], "ended")
            self.assertGreater(ended["stages_ms"]["total"], 0)
            core.stop()
            self.assertEqual(core.health()["state"], "stopped")

    def test_stop_releases_feedback_port_before_destroy(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        with self.engine(audio_source="off", rtp_dst="127.0.0.1:5004", rtcp_port=port,
                         sdp_out=self.directory / "feedback.sdp") as core:
            for _ in range(2):
                core.start(self.source)
                core.stop()
                core.stop()
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                    probe.bind(("127.0.0.1", port))
                    self.assertEqual(probe.getsockname()[1], port)

    def test_rtp_survives_independent_web_jpeg_selection(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(2)
            destination = f"127.0.0.1:{receiver.getsockname()[1]}"
            sdp = self.directory / "stream.sdp"
            with self.engine(audio_source="off", stream_codec="mjpeg", pip_zoom=True,
                             rtp_dst=destination, sdp_out=sdp) as core:
                core.start(self.source)
                core.step()
                core.poll_latest_view()
                packet = core.poll_latest_packet()
                self.assertEqual(bytes(packet[:4]), b"RTFR")
                received, total = [], 0
                while True:
                    datagram = receiver.recv(65536)
                    received.append(datagram)
                    total += len(datagram)
                    self.assertEqual(datagram[0], 0x80)
                    self.assertEqual(datagram[1] & 127, 96)
                    if datagram[1] & 128:
                        break
                health = core.health()
                self.assertEqual(health["rtp"]["packets_sent"], len(received))
                self.assertEqual(health["rtp"]["bytes_sent"], total)
                self.assertEqual(health["rtp"]["packets_dropped"], 0)
                self.assertTrue(health["pip_enabled"])
                text = sdp.read_text()
                self.assertIn(f"m=video {receiver.getsockname()[1]} RTP/AVP 96", text)
                self.assertIn("sprop-parameter-sets=", text)
                self.assertIn("a=rtpmap:96 H264/90000", text)

    def test_offline_cli_pip_and_automatic_sdp(self):
        video = self.directory / "offline.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (560, 480))
        self.assertTrue(writer.isOpened())
        try:
            for shade in (40, 70, 100):
                writer.write(np.full((480, 560, 3), shade, dtype=np.uint8))
        finally:
            writer.release()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
            receiver.bind(("127.0.0.1", 0))
            receiver.settimeout(2)
            run = subprocess.run([
                str(CLI), "--model", str(self.model), "--video", str(video), "--ep", "cpu",
                "--threads", "1", "--warmup", "0", "--mode", "fifo", "--capacity", "1",
                "--no-stage2", "--no-flow", "--audio-source", "off", "--pip-zoom", "on",
                "--rtp-dst", f"127.0.0.1:{receiver.getsockname()[1]}",
                "--metrics", str(self.directory / "metrics.csv"),
                "--trace", str(self.directory / "trace.json"),
            ], cwd=self.directory, capture_output=True, text=True, timeout=15)
            self.assertEqual(run.returncode, 0, run.stderr)
            counts = dict(part.split("=", 1) for part in run.stdout.split() if "=" in part)
            self.assertEqual(int(counts["inferred"]), 3)
            sent = int(counts["rtp_packets_sent"])
            self.assertGreater(sent, 0)
            packets = [receiver.recv(65536) for _ in range(sent)]
            self.assertEqual(sum(bool(p[1] & 128) for p in packets), 3)
            self.assertEqual(sum(map(len, packets)), int(counts["rtp_bytes_sent"]))
            self.assertEqual(int(counts["rtp_packets_dropped"]), 0)
            self.assertIn("sprop-parameter-sets=", (self.directory / "stream.sdp").read_text())

    def test_failed_media_start_is_unhealthy(self):
        with self.engine(audio_source="off", rtp_dst="127.0.0.1:5004",
                         sdp_out=self.directory / "missing" / "stream.sdp") as core:
            with self.assertRaises(bridge.CppCoreError):
                core.start(self.source)
            health = core.health()
            self.assertEqual(health["state"], "error")
            self.assertFalse(health["healthy"])
            self.assertEqual(health["rtp"]["packets_sent"], 0)


if __name__ == "__main__":
    unittest.main()
