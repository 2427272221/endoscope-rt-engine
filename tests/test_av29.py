"""P36 ABI and complete native instrument frame through navigation, reports and cockpit."""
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
from experiments.benchmark_av29 import CAMERA, H, W, synthetic, validate
from experiments.igtl_client import connect, decode, receive, wait_clients
from experiments.run_ablation import SUMMARY_PATH, read_csv_rows
from experiments.validate_av23 import compare_exports
import test_av4_web


class InstrumentTests(unittest.TestCase):
    def test_layout_and_idle(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272,
                 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056,
                 4072, 4088, 4112)
        for version, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), size)
            for key, _ in cls._fields_:
                self.assertEqual(getattr(cls, key).offset, getattr(bridge.RtTelemetryP36, key).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP36, k).offset for k in bridge.AV29_FIELDS],
                         [4088, 4092, 4096, 4100, 4104])
        with TestClient(create_app()) as client:
            h = client.get("/api/health").json()
            self.assertEqual(h["schema_version"], 39)
            self.assertEqual({k: h[k] for k in bridge.AV29_FIELDS}, bridge.AV29_IDLE)

    def test_native_reports_health_packet_and_point(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, engine(Path(tmp)) as core, TestClient(create_app()) as client:
            path = Path(tmp) / "av29.avi"
            synthetic(path)
            gateway = CompareEngine(case_store=Path(tmp) / "cases.jsonl")
            core.configure_camera_intrinsics(*CAMERA)
            port = start(core, path)
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            self.assertEqual(core._lib.rt_engine_configure_instrument_guard(core._handle, 0), bridge.RT_RC_ERR_STATE)

            def advance(i):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, i)

            def compare_frame():
                frame = core.av29_telemetry()
                h = client.get("/api/health").json()
                packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                for obj in (h, packet):
                    self.assertEqual(obj["schema_version"], 39)
                    for k, v in frame.items():
                        if v is None:
                            self.assertIsNone(obj[k])
                        else:
                            self.assertAlmostEqual(obj[k], v, places=6)
                sr = client.get("/api/export/dicom-sr-dcm").content
                fhir = client.get("/api/export/fhir").json()
                return compare_exports(sr, fhir, core.av23_telemetry() | core.av24_telemetry() |
                                       core.av25_telemetry() | frame)

            advance(0)
            values = compare_frame()
            self.assertEqual(values["tool-present"], 0)
            self.assertNotIn("tool-lesion-distance-mm", values)
            self.assertNotIn("tool-tip-x", values)
            for i in range(1, 49):
                advance(i)
            with connect(port) as sock:
                wait_clients(core, 1)
                found = False
                for i in range(49, 56):
                    advance(i)
                    tools = []
                    _, spacing, matrix, _ = decode(receive(sock), i, tools=tools)
                    self.assertEqual(len(tools), 1)
                    xyz, frozen, distance = tools[0]
                    t = core.telemetry()
                    self.assertEqual(frozen, bool(t.tool_interaction_active))
                    uv = ((t.tool_tip_x - .5) * W * spacing, (.5 - t.tool_tip_y) * H * spacing, 0, 1)
                    for row, coordinate in zip(matrix, xyz):
                        self.assertAlmostEqual(sum(a*b for a, b in zip(row, uv)), coordinate, places=4)
                    if t.tool_lesion_distance_mm < 0:
                        self.assertIsNone(distance)
                        continue
                    self.assertAlmostEqual(distance, t.tool_lesion_distance_mm, places=6)
                    if frozen:
                        self.assertEqual(t.workflow_phase, 4)
                        self.assertGreater(t.lesion_area_mm2, 0)
                        self.assertIsNotNone(core.av24_telemetry()["vascular_density_index"])
                        values = compare_frame()
                        self.assertEqual(values["tool-interaction-active"], 1)
                        self.assertAlmostEqual(values["tool-lesion-distance-mm"], distance, places=6)
                        found = True
                        break
                self.assertTrue(found, "expected paired frozen tool and contour")

    def test_archive(self):
        path = sorted((ROOT / "experiments").glob("av29_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        rows = [r for r in read_csv_rows(SUMMARY_PATH) if r["source"] == "experiments/" + path.name]
        self.assertEqual(len(rows), 7)
        for row, result in zip(rows, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in result}, {k: str(v) for k, v in result.items()})
        self.assertEqual(data["results"][-1]["frames_captured"], 614)
        frozen = next(s for s in data["pair"][1]["samples"] if s["frozen"])
        frozen["area"] += 1
        with self.assertRaisesRegex(ValueError, "baseline drift"):
            validate(data)

    def test_overlay_and_summary(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
rightView={update(){},updatePacket(){},reset(){}}; socketConnected=true;appState="paused";
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve("");
const telemetry={tool_present:1,tool_interaction_active:1,tool_tip_x:.45,tool_tip_y:.6,
  tool_lesion_distance_mm:0,vascular_density_index:.27,frangi_roi_ms:0,lesion_area_mm2:15.1,
  lesion_diameter_mm:4.4,lesion_irregularity_index:.2};
handlePacket(envelope({protocol:"RTFR",legacy:true,patch:{frame_index:20,telemetry}}));
assert.equal(dom.toolFreeze.hidden,false);
assert.equal(dom.toolDistance.textContent,"0.00 mm");
assert.equal(dom.vascularDensityIndex.textContent,"27.00%");
assert.equal(instrumentReadout({...telemetry,tool_lesion_distance_mm:-1}).distance,"--");
assert.equal(instrumentReadout({...telemetry,tool_tip_x:NaN}).distance,"--");
assert.equal(instrumentReadout({...telemetry,bypass_active:1}).frozen,false);
await dom.exportBtn.click();
const html=await blobs.at(-1).text();
assert.match(html,/器械与病灶边距[\s\S]*0.00 mm[\s\S]*器械遮挡保护：形态学读数已冻结[\s\S]*15.10 mm²/);
clearTelemetry();assert.equal(dom.toolFreeze.hidden,true);assert.equal(dom.toolDistance.textContent,"--");
""")
