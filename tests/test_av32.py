"""AV-32. P39 ABI, physical and pixel-only observations, exports and archive."""
import ctypes
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av26 import ROOT, engine, start
from experiments.benchmark_av29 import CAMERA, synthetic
from experiments.benchmark_av32 import validate
from experiments.igtl_client import connect, decode, receive, wait_clients
from experiments.run_ablation import read_csv_rows, SUMMARY_PATH
from experiments.validate_av23 import BOUNDARY_METRICS, compare_exports, validate_fhir, validate_sr
import test_av4_web


class BoundaryTests(unittest.TestCase):
    def test_p39_prefix_and_missing(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272,
                 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056,
                 4072, 4088, 4112, 4128, 4144, 4160)
        cls = bridge.RtTelemetryP39
        for version, size in enumerate(sizes, 8):
            parent = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(parent), size, version)
            for name, _ in parent._fields_:
                self.assertEqual(getattr(parent, name).offset, getattr(cls, name).offset)
        self.assertEqual([getattr(cls, k).offset for k, _ in cls._fields_], [4144, 4148, 4152, 4156])
        with TestClient(create_app()) as client:
            h = client.get("/api/health").json()
            self.assertEqual(h["schema_version"], 40)
            self.assertEqual({k: h[k] for k in bridge.AV32_FIELDS}, bridge.AV32_IDLE)
            self.assertEqual(h["boundary_estimator_ns"], 0)

    def test_guard_navigation_and_binary_exports(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp)) as core, TestClient(create_app()) as client:
            path = Path(tmp) / "guard.avi"
            synthetic(path)
            store = Path(tmp) / "cases.jsonl"
            gateway = CompareEngine(case_store=store)
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            core.configure_camera_intrinsics(*CAMERA)
            with self.assertRaises(ValueError):
                core.configure_boundary_adaptation(1)
            core.configure_boundary_adaptation(True)
            self.assertEqual(core.av32_telemetry(), bridge.AV32_IDLE)
            port = start(core, path)
            with self.assertRaises(bridge.CppCoreStateError):
                core.configure_boundary_adaptation(False)
            stable = None
            checked = set()
            with connect(port) as sock:
                wait_clients(core, 1)
                for i in range(57):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    self.assertEqual(core.poll_latest_view().frame_index, i)
                    bundle = receive(sock)
                    t = core.telemetry()
                    self.assertEqual(t.boundary_reserved, 0)
                    obs = core.av32_telemetry()
                    if t.tool_interaction_active:
                        self.assertEqual((t.primary_track_id, obs), stable)
                        state = "frozen"
                    elif t.size_risk_tier and not t.primary_low_conf:
                        stable = t.primary_track_id, obs
                        state = "measured"
                    elif i == 0:
                        self.assertEqual(obs, bridge.AV32_IDLE)
                        state = "missing"
                    else:
                        continue
                    if state in checked:
                        continue
                    checked.add(state)
                    h = client.get("/api/health").json()
                    packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                    self.assertEqual(packet["schema_version"], 40)
                    self.assertEqual(packet["boundary_estimator_ns"], h["boundary_estimator_ns"])
                    meta = {}
                    decode(bundle, i, metadata=meta)
                    for key, value in obs.items():
                        self.assertEqual(h[key], packet[key])
                        self.assertAlmostEqual(h[key], value, places=6)
                        self.assertEqual(json.loads(meta[key]), h[key])
                    sr = client.get("/api/export/dicom-sr-dcm").content
                    fhir = client.get("/api/export/fhir").json()
                    telemetry = core.av23_telemetry() | core.av24_telemetry() | core.av25_telemetry() | obs
                    values = compare_exports(sr, fhir, telemetry)
                    if state == "missing":
                        self.assertEqual(sr.count(b"NO-BOUNDARY"), 3)
                        observations = [e["resource"] for e in fhir["entry"] if e["resource"]["id"] in BOUNDARY_METRICS]
                        self.assertEqual(len(observations), 3)
                        self.assertTrue(all("dataAbsentReason" in item and "valueQuantity" not in item for item in observations))
                        del observations[0]["dataAbsentReason"]
                        with self.assertRaises(ValueError):
                            validate_fhir(fhir)
                    else:
                        self.assertLessEqual(BOUNDARY_METRICS.keys(), values.keys())
                        self.assertGreater(values["contour-uncertainty-mm"], 0)
                        d = t.lesion_diameter_mm
                        self.assertEqual(values["size-risk-tier"], 1 if d < 5 else 2 if d < 10 else 3)
                        with self.assertRaises(ValueError):
                            validate_sr(sr.replace(b"BND-SCORE", b"BAD-SCORE", 1))
            self.assertEqual(checked, {"missing", "measured", "frozen"})
            self.assertEqual(bridge.cases_json(store, "create", "next")[0], 200)
            idle = core.health()
            self.assertEqual({k: idle[k] for k in bridge.AV32_FIELDS}, bridge.AV32_IDLE)
            core.stop()
            core.configure_boundary_adaptation(False)
            start(core, path)
            self.assertEqual(core.av32_telemetry(), bridge.AV32_IDLE)

    def test_score_without_physical_scale(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp), 0) as core:
            start(core)
            for _ in range(90):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                core.poll_latest_view()
                t = core.telemetry()
                if t.boundary_uncertainty_score >= 0:
                    self.assertGreaterEqual(t.boundary_uncertainty_score, 0)
                    self.assertLessEqual(t.boundary_uncertainty_score, 1)
                    self.assertEqual((t.contour_uncertainty_mm, t.size_risk_tier), (-1, 0))
                    break
            else:
                self.fail("no image observation")

    def test_cockpit_interval_band_and_missing(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
const edge = {lesion_diameter_mm:5,lesion_area_mm2:19.63,boundary_uncertainty_score:.5,
              contour_uncertainty_mm:.3,size_risk_tier:2};
updateClinical(edge);
assert.equal(dom.lesionDiameter.textContent, "5.00 ± 0.30 mm");
assert.equal(dom.sizeRiskTier.textContent, "Small");
assert.match(dom.boundaryNote.textContent, /跨 5 mm/);
assert.match(boundaryReport(edge), /0.500/);
assert.match(boundaryReport({...edge,lesion_diameter_mm:10,size_risk_tier:3}), /Large/);
assert.match(boundaryReport({...edge,lesion_diameter_mm:4,size_risk_tier:1}), /Diminutive/);
const widths=[],ctx={save(){},restore(){},stroke(){widths.push(this.lineWidth)}};
for (const v of [-1,NaN,0,.3,.6,2]) drawBoundaryBand(ctx,{boundary_uncertainty_score:v},560);
assert.equal(widths.length,2);
assert.equal(widths[0]*2,widths[1]);
const view = Object.create(VideoView.prototype);
view.overlay = {...edge,osd_enabled:1,primary_track_id:7,primary_track_measured:1,mask_track_id:7,
                frame_index:4,mask_frame_index:4,contour:[[0,0],[.3,.6],[.2,.4]]};
let paths = 0;
Object.assign(ctx,{beginPath(){paths++},moveTo(){},lineTo(){},closePath(){}});
view.drawOverlay(ctx,0,0,1,560,480);
assert.equal(paths,1);
assert.equal(widths.length,3);
assert.equal(widths[2],.5*560*.035);
view.overlay.bypass_active = 1;
view.drawOverlay(ctx,0,0,1,560,480);
assert.equal(paths,1);
assert.equal(widths.length,3);
updateClinical({...edge,boundary_uncertainty_score:-1,size_risk_tier:0});
assert.equal(dom.sizeRiskTier.textContent,"--");
assert.equal(dom.boundaryScore.textContent,"--");
updateClinical(null);
assert.equal(dom.lesionDiameter.textContent,"--");
""")

    def test_archive_recomputed(self):
        path = sorted((ROOT / "experiments").glob("av32_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        saved = [r for r in read_csv_rows(SUMMARY_PATH) if r["source"] == "experiments/" + path.name]
        self.assertEqual(len(saved), 8)
        for row, measured in zip(saved, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in measured}, {k: str(v) for k, v in measured.items()})
        total = data["results"][4]
        self.assertEqual(sum(total[f"size_tier_{i}_frames"] for i in range(4)), 614)
        clean, fixed, adaptive = data["results"][-3:]
        self.assertGreater(adaptive["boundary_score_mean"], clean["boundary_score_mean"])
        self.assertLess(adaptive["center_jitter_px"], fixed["center_jitter_px"])
        data["adaptive"][0][6] = 4
        with self.assertRaises(ValueError):
            validate(data)
