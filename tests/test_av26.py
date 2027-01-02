"""AV-26. Independent OpenIGTLink v3 TCP and append-only P33 checks."""
import ctypes
import json
import math
from pathlib import Path
import socket
import tempfile
import unittest

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av26 import ROOT, VIDEO_DIR, engine, snapshot, start, validate
from experiments.igtl_client import connect, crc64, decode, receive, verify_landmarks, wait_clients
import test_av4_web


class OpenIgtlTests(unittest.TestCase):
    def core(self, port=-1):
        directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(directory.cleanup)
        return self.enterContext(engine(Path(directory.name), port))

    def test_abi_and_idle(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032,
                 2272, 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056)
        for version, expected in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), expected, version)
            for key, _ in cls._fields_:
                self.assertEqual(getattr(bridge.RtTelemetryP33, key).offset, getattr(cls, key).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP33, k).offset for k in bridge.AV26_FIELDS],
                         [4032, 4036, 4040, 4048])
        core = self.core(0)
        for bad in (-2, 65536, True, "18944", 1.25):
            with self.assertRaises(ValueError):
                core.configure_igtl(bad)
        self.assertEqual(start(core), 0)
        self.assertEqual(core._lib.rt_engine_configure_igtl(None, 18944), bridge.RT_RC_ERR_ARGUMENT)
        with self.assertRaises(bridge.CppCoreStateError):
            core.configure_igtl(-1)
        self.assertEqual(core.step(), bridge.RT_RC_OK)
        self.assertEqual(core.poll_latest_view().frame_index, 0)
        self.assertEqual(core.av26_telemetry(), dict.fromkeys(bridge.AV26_FIELDS, 0))
        with TestClient(create_app()) as client:
            idle = client.get("/api/health").json()
            self.assertEqual(idle["schema_version"], 40)
            for k in bridge.AV26_FIELDS:
                self.assertEqual(idle[k], 0)

    def test_stream_pixels_pose_ghost_and_recall(self):
        self.assertEqual(crc64(b"123456789"), 0x6C40DF5F0B497347)
        core = self.core()
        # This test checks payloads across the full recall sequence. The timed 102.mp4
        # experiment keeps its own watchdog and governor budget.
        core.configure_stage2(latency_target_ms=5000)
        core.configure_watchdog(5000)
        # IMAGE carries the display frame. Keep this raw BGR to RGB comparison unfiltered.
        core.configure_specular_restore(False)
        # Exercise the legacy unbounded translation against exact sweep deltas.
        core.configure_odom_damping(False)
        core.update_runtime_config(conf_threshold=.15)
        core.start(VIDEO_DIR / "101.mp4")
        port = core.health()["igtl_port"]
        previous, ghosts, recalled = {}, set(), set()
        # Retain same-frame copies. Python CRC verification must not pace the inference worker.
        samples = []
        tx = ty = 0.
        with connect(port) as sock:
            wait_clients(core, 1)
            for index in range(112):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                frame = core.poll_latest_view()
                self.assertEqual(frame.frame_index, index)
                bundle = receive(sock)
                t = core.telemetry()
                self.assertFalse(t.bypass_active or t.frame_infer_skipped or t.governor_level,
                                 (index, t.bypass_active, t.frame_infer_skipped, t.governor_level, t.last_total_ms))
                diagonal = math.hypot(t.fov_width, t.fov_height) or math.hypot(frame.width, frame.height)
                expected_spacing = t.scale_mm_per_px if t.scale_calibrated else 50 / diagonal
                bgr = bytes(frame.readonly_bytes()) if index in (0, 60, 108) else None
                samples.append((bundle, bgr, expected_spacing, t.sweep_dx_px, t.sweep_dy_px, snapshot(core)))
            self.assertGreater(core.health()["igtl_packets_sent"], 330)
        self.assertEqual(wait_clients(core, 0)["igtl_port"], port)
        core.stop()
        for index, (bundle, bgr, expected_spacing, dx, dy, memory) in enumerate(samples):
            rgb, spacing, matrix, points = decode(bundle, index)
            if index == 0:
                bundle[1][1][14] ^= 1
                with self.assertRaisesRegex(ValueError, "CRC64"):
                    decode(bundle, index)
            if bgr is not None:
                self.assertEqual(bytes(rgb[::3]), bgr[2::3])
                self.assertEqual(bytes(rgb[1::3]), bgr[1::3])
                self.assertEqual(bytes(rgb[2::3]), bgr[::3])
            self.assertAlmostEqual(spacing, expected_spacing, places=6)
            tx -= spacing * dx
            ty += spacing * dy
            depth, observed, dormant = memory
            for row, value in zip(matrix, (tx, ty, depth)):
                self.assertAlmostEqual(row[3], value, delta=.0001)
            verify_landmarks(matrix, spacing, points, observed, dormant, previous)
            ghosts.update(dormant)
            recalled.update(ghosts.intersection(observed))
        self.assertTrue(previous and ghosts and recalled)

    def test_slow_reader_disconnect_and_live_health(self):
        core = self.core()
        port = start(core)
        gateway = CompareEngine()
        gateway._ctx.native_engine = core
        gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
        with TestClient(create_app()) as client, connect(port) as fast, connect(port) as slow:
            client.app.state.active_engine = gateway
            wait_clients(core, 2)
            stats = client.get("/api/health").json()
            self.assertEqual((stats["schema_version"], stats["igtl_port"], stats["igtl_connected_clients"]),
                             (40, port, 2))
            fast.settimeout(5)
            for index in range(24):
                if index == 16:
                    slow.close()
                    wait_clients(core, 1)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                self.assertEqual(core.av26_telemetry()["igtl_connected_clients"], 2 if index < 16 else 1)
                messages = receive(fast)
                if index in (0, 15, 16, 23):
                    decode(messages, index)
                if index == 0:
                    self.assertEqual(messages, receive(slow))
                    slow.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
            self.assertEqual(core.health()["igtl_frames_serialized"], 24)
            self.assertGreaterEqual(core.health()["igtl_packets_sent"], 3 * 25)
        before = wait_clients(core, 0)
        self.assertEqual(core.step(), bridge.RT_RC_OK)
        self.assertEqual(core.health()["igtl_serialization_ns"], before["igtl_serialization_ns"])
        core.stop()
        self.assertEqual(core.health()["igtl_port"], 0)

    def test_web_badge_and_summary(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
rightView={update(){},updatePacket(){},reset(){}};socketConnected=true;appState='paused';
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
assert.equal(dom.igtlState.dataset.state,"unavailable");
const telemetry={igtl_port:18944,igtl_connected_clients:2,igtl_packets_sent:27,igtl_bytes_sent:7260624};
updateClinical({...telemetry,igtl_port:0,igtl_connected_clients:0});
assert.equal(dom.igtlState.dataset.state,"off");
updateClinical({...telemetry,igtl_connected_clients:0});
assert.equal(dom.igtlState.dataset.state,"listening");
handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{frame_index:1,telemetry}}));
assert.equal(dom.igtlState.dataset.state,"connected");
assert.match(dom.igtlDetail.textContent,/18944.*2.*27/);
assert.equal(dom.igtlSent.textContent,"27 / 7260624");
await dom.exportBtn.click();
const html=await blobs.at(-1).text();
assert.match(html,/OpenIGTLink v3[\s\S]*Port 18944.*Clients 2[\s\S]*Packets 27.*Bytes 7260624/);
assert.equal(navigationReadout({...telemetry,igtl_port:"<bad>"}).state,"unavailable");
""")

    def test_archive(self):
        archives = sorted((ROOT / "experiments").glob("av26_*.json"))
        self.assertTrue(archives)
        data = json.loads(archives[-1].read_text(encoding="utf-8"))
        validate(data)
        data["runs"][1]["received"] -= 1
        with self.assertRaises(ValueError):
            validate(data)
