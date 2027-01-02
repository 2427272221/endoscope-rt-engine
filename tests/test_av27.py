"""P34 frame consistency, ABI, optical controls and offline cockpit."""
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
from experiments.benchmark_av27 import validate
from experiments.validate_av23 import compare_exports, OPTICS_METRICS
import test_av4_web


class LumenTests(unittest.TestCase):
    def test_prefixes(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032,
                 2272, 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576,
                 4032, 4056, 4072)
        for version, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), size)
            for key, _ in cls._fields_:
                self.assertEqual(getattr(cls, key).offset, getattr(bridge.RtTelemetryP34, key).offset)
        offsets = [getattr(bridge.RtTelemetryP34, k).offset for k in bridge.AV27_FIELDS]
        self.assertEqual(offsets, [4056, 4060, 4064, 4068])

    def test_health_and_ranges(self):
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], 37)
            self.assertEqual({k: health[k] for k in bridge.AV27_FIELDS}, bridge.AV27_IDLE)
            self.assertIs(health["optics_enabled"], False)
            for key, value in (("optics_enabled", 1), ("optics_strength", True), ("optics_strength", -1),
                               ("optics_strength", 1.01), ("optics_enabled", "off"), ("optics_strength", None)):
                self.assertEqual(client.post("/api/config", json={key: value}).status_code, 422)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, engine(Path(temp), 0) as core:
            for value in (float("nan"), float("inf"), -0.01, 1.1):
                with self.assertRaises(ValueError):
                    core.configure_optics(True, value)
                self.assertEqual(core._lib.rt_engine_configure_optics(core._handle, 1, value),
                                 bridge.RT_RC_ERR_ARGUMENT)

    def test_frame_health_packet_and_exports(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, engine(Path(temp), 0) as core, TestClient(create_app()) as client:
            gateway = CompareEngine(case_store=Path(temp) / "cases.jsonl")
            start(core)
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            for i, patch in enumerate(({"optics_enabled": True}, {"optics_strength": 0.4},
                                       {"optics_enabled": False})):
                response = client.post("/api/config", json=patch)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, i)
                frame = core.av27_telemetry()
                health = client.get("/api/health").json()
                packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                for data in (health, packet):
                    self.assertEqual(data["schema_version"], 37)
                    self.assertIs(data["optics_enabled"], i < 2)
                    self.assertAlmostEqual(data["optics_strength"], 0.7 if not i else 0.4)
                    for k, v in frame.items():
                        self.assertAlmostEqual(data[k], v, places=5)
                if i < 2:
                    self.assertGreater(frame["optics_comp_ms"], 0)
                    self.assertFalse(core.telemetry().yuv_direct_preprocess_active)
                else:
                    self.assertEqual(frame, bridge.AV27_IDLE)
                values = compare_exports(core.export_dicom_sr(), core.export_fhir(),
                                         core.av23_telemetry() | core.av24_telemetry() | core.av25_telemetry() | frame)
                self.assertEqual(values.keys() & OPTICS_METRICS.keys(), set(OPTICS_METRICS) if i < 2 else set())

    def test_replay_deadlines_and_integrity(self):
        archive = sorted((ROOT / "experiments").glob("av27_*.json"))[-1]
        data = json.loads(archive.read_text(encoding="utf-8"))
        validate(data)
        self.assertTrue(all(r["frames_captured"] == 4 * 242 for r in data["results"]))
        data["results"][0]["response_p999_ms"] += 1
        with self.assertRaises(ValueError):
            validate(data)
        data["runs"][0]["samples"][1][0] = 0
        with self.assertRaisesRegex(ValueError, "invalid clock"):
            validate(data)

    def test_cross_and_report(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
const sample = {optics_enabled:true,optics_strength:.7,lumen_center_x:.75,lumen_center_y:.25,
                lumen_confidence:.82,optics_comp_ms:1.253};
const points = [];
const ctx = {save(){}, restore(){}, beginPath(){}, arc(x,y){points.push([x,y])}, moveTo(){},lineTo(){},stroke(){}};
drawLumenCross(ctx,lumenSnapshot(sample),10,40,320,240);
drawLumenCross(ctx,lumenSnapshot({...sample,optics_enabled:false}),0,0,320,240);
assert.deepEqual(points,[[250,100]]);
assert.equal(lumenSnapshot({...sample,lumen_center_x:1.1}),null);
assert.match(lumenReport(sample),/0.750 \/ 0.250/);
assert.match(lumenReport(sample),/1.253 ms/);
assert.match(lumenReport({...sample,lumen_confidence:0}),/fallback/);
updateLumen(sample);
assert.equal(dom.opticsToggle.checked,true);
assert.equal(dom.opticsCost.textContent,"1.253 ms");
rightView={update(){},updatePacket(){},reset(){}};socketConnected=true;appState="paused";
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve("");
handlePacket(envelope({protocol:"RTFR",legacy:true,patch:{frame_index:1,telemetry:sample}}));
await dom.exportBtn.click();
const html=await blobs.at(-1).text();
assert.match(html,/Lumen · 2D optical proxy[\s\S]*1.253 ms[\s\S]*0.750 \/ 0.250/);
""")
