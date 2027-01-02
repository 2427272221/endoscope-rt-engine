"""P40 ABI, navigation, binary archives and guarded controls."""
import ctypes
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av26 import ROOT, engine, start
from experiments.benchmark_av33 import validate, verify_bundle
from experiments.igtl_client import connect, decode, receive, wait_clients
from experiments.run_ablation import read_csv_rows, SUMMARY_PATH
import test_av4_web


class OdometryTests(unittest.TestCase):
    def test_abi_idle_and_counters(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272,
                 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056,
                 4072, 4088, 4112, 4128, 4144, 4160, 4176)
        cls = bridge.RtTelemetryP40
        for version, size in enumerate(sizes, 8):
            base = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(base), size)
            for key, _ in base._fields_:
                self.assertEqual(getattr(cls, key).offset, getattr(base, key).offset)
        self.assertEqual([getattr(cls, name).offset for name in bridge.AV33_FIELDS], [4160, 4164, 4168, 4172])
        with TestClient(create_app()) as client:
            h = client.get("/api/health").json()
            self.assertEqual(h["schema_version"], 41)
            self.assertEqual({k: h[k] for k in bridge.AV33_FIELDS}, bridge.AV33_IDLE)
            self.assertEqual(client.get("/api/export/bundle").status_code, 409)

    def test_bundle_readback_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp), 0) as core, TestClient(create_app()) as client:
            gateway = CompareEngine(case_store=Path(tmp) / "gateway.jsonl")
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            with self.assertRaises(ValueError):
                core.configure_odom_damping(1)
            start(core)
            with self.assertRaises(bridge.CppCoreStateError):
                core.configure_odom_damping(False)
            self.assertEqual(client.get("/api/export/bundle").status_code, 409)
            self.assertEqual(core.health()["clinical_bundle_exports"], 0)
            for i in range(16):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, i)
            for count in (1, 2):
                before = core.verify_audit()
                response = client.get("/api/export/bundle")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], "application/zip")
                self.assertIn("clinical_bundle.zip", response.headers["content-disposition"])
                self.assertIn("no-store", response.headers["cache-control"])
                audit = verify_bundle(response.content)
                self.assertEqual({k: audit[k] for k in before}, before)
                self.assertEqual(core.verify_audit()["chain_length"], before["chain_length"] + 1)
                self.assertEqual(client.get("/api/health").json()["clinical_bundle_exports"], count)
                self.assertIsNone(core.poll_latest_view())
                self.assertEqual(core.telemetry().clinical_bundle_exports, count)
                if count == 1:
                    digest = sha256(response.content).hexdigest()
                    continue
                self.assertEqual(audit["entries"][-1]["payload_digest"], digest)
                # Repacking fixes ZIP CRCs but must not hide a broken audit hash.
                with ZipFile(BytesIO(response.content)) as original, BytesIO() as damaged:
                    audit["entries"][0]["payload_digest"] = "0" * 64
                    with ZipFile(damaged, "w") as out:
                        for name in original.namelist():
                            out.writestr(name, json.dumps(audit) if name == "audit_chain.json" else original.read(name))
                    with self.assertRaisesRegex(ValueError, "entry hash"):
                        verify_bundle(damaged.getvalue())
            core.stop()
            start(core)
            self.assertEqual(core.health()["clinical_bundle_exports"], 0)
            self.assertEqual(core.step(), bridge.RT_RC_OK)
            core.poll_latest_view()
            self.assertEqual(core.av33_telemetry(), bridge.AV33_IDLE)

    def test_pose_matches_transport(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp)) as core:
            core.configure_optics(True, 0.)
            port = start(core, "101.mp4")
            with connect(port) as sock:
                wait_clients(core, 1)
                for i in range(36):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    self.assertEqual(core.poll_latest_view().frame_index, i)
                    metadata = {}
                    _, _, matrix, _ = decode(receive(sock), i, metadata=metadata)
                    h = core.health()
                    p = unpack_packet(core.poll_latest_packet())[0]
                    self.assertEqual(p["schema_version"], 41)
                    for k, v in core.av33_telemetry().items():
                        self.assertEqual(h[k], p[k])
                        self.assertAlmostEqual(h[k], v, places=5)
                        if k.startswith("odom_"):
                            self.assertEqual(json.loads(metadata[k]), h[k])
                    x, y = matrix[0][3], matrix[1][3]
                    self.assertAlmostEqual(x, p["odom_x_mm"], places=5)
                    self.assertAlmostEqual(y, p["odom_y_mm"], places=5)
                    self.assertAlmostEqual(math.hypot(x, y), p["odom_radial_offset_mm"], places=5)
                    self.assertLessEqual(math.hypot(x, y), 12.001)
                self.assertGreater(h["odom_damped_steps"], 0)

    def test_cockpit_absolute_pose(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
const sample = {odom_lcc_gain:1.25,odom_radial_offset_mm:5,odom_damped_steps:4,
 odom_x_mm:-3,odom_y_mm:4,sweep_depth_mm:2,sweep_arc_length_px:44,uncovered_quadrant_mask:15,
 sweep_dx_px:20,sweep_dy_px:20,audit_chain_length:3};
updateClinical(sample);
assert.equal(dom.odomLccGain.textContent,"1.2500×");
assert.equal(dom.odomRadialOffset.textContent,"5.000 mm");
assert.equal(dom.clinicalBundleBtn.disabled,false);
recordSweep(sample);recordSweep(sample);
assert.deepEqual(sweepPath.map(p=>[p.x,p.y]),[[-3,4],[-3,4]]);
assert.match(odometryReport(sample),/5\.000 mm/);
updateClinical(null);
assert.equal(dom.clinicalBundleBtn.disabled,true);
assert.equal(dom.odomLccGain.textContent,"--");
""")

    def test_av33_archive(self):
        path = sorted((ROOT / "experiments").glob("av33_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        saved = [r for r in read_csv_rows(SUMMARY_PATH) if r["source"] == "experiments/" + path.name]
        self.assertEqual(len(saved), 9)
        for row, measured in zip(saved, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in measured}, {k: str(v) for k, v in measured.items()})
        data["frames"]["101.mp4"]["constrained"][1][3] += 1
        with self.assertRaises(ValueError):
            validate(data)
