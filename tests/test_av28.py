"""P35 telemetry, gallery, structured reports and four-video archive."""
import base64
import ctypes
import json
from pathlib import Path
import tempfile
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av26 import ROOT, engine, start
from experiments.benchmark_av28 import validate
from experiments.run_ablation import SUMMARY_PATH, read_csv_rows
from experiments.validate_av23 import compare_exports, validate_fhir, validate_sr
import test_av4_web


class WorkflowTests(unittest.TestCase):
    def test_layout(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272, 2296,
                 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056, 4072, 4088)
        for version, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), size)
            for key, _ in cls._fields_:
                self.assertEqual(getattr(cls, key).offset, getattr(bridge.RtTelemetryP35, key).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP35, k).offset for k in bridge.AV28_FIELDS],
                         [4072, 4076, 4080])

    def test_idle(self):
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], 35)
            self.assertEqual({k: health[k] for k in bridge.AV28_FIELDS}, bridge.AV28_IDLE)
            self.assertEqual(client.get("/api/photodoc").json()["photos"], [])
            self.assertEqual(client.post("/api/photodoc/reset").json()["timeline"], [])

    def test_gallery_timeline_reset_and_structured_exports(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, engine(Path(tmp), 0) as core, TestClient(create_app()) as client:
            gateway = CompareEngine(case_store=Path(tmp) / "cases.jsonl")
            start(core, "117.mp4")
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            for i in range(59):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, i)
            self.assertEqual(core.step(), bridge.RT_RC_ENDED)
            self.assertIsNone(core.poll_latest_view())
            response = client.get("/api/photodoc")
            self.assertEqual(response.headers["cache-control"], "no-store")
            doc = response.json()
            health = client.get("/api/health").json()
            for key, value in core.av28_telemetry().items():
                self.assertEqual(doc[key], value)
                self.assertEqual(health[key], value)
            self.assertEqual((doc["evaluated_frames"], doc["dropped_frames"]), (59, 0))
            self.assertTrue(0 < len(doc["photos"]) == doc["autodoc_captured_count"] <= 24)
            self.assertGreater(len(doc["timeline"]), 1)
            self.assertGreater(doc["effective_withdrawal_sec"], 0)
            for p in doc["photos"]:
                raw = base64.b64decode(p["thumbnail_png_base64"], validate=True)
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (192, 224, 3))
                self.assertTrue(np.all(image[0, 0] == image[0, 0, 0]))
                self.assertTrue(0 <= p["quality_score"] <= 1)
            sr = client.get("/api/export/dicom-sr-dcm").content
            fhir = client.get("/api/export/fhir").json()
            values = compare_exports(sr, fhir, core.av23_telemetry() | core.av24_telemetry() |
                                     core.av25_telemetry() | core.av28_telemetry())
            self.assertEqual(values["autodoc-captured-count"], len(doc["photos"]))
            for reader, payload in ((validate_sr, sr), (validate_fhir, fhir)):
                starts = []
                reader(payload, starts)
                self.assertEqual(starts, [(t["phase_name"], t["frame_index"], t["pts_us"]) for t in doc["timeline"]])
            reset = client.post("/api/photodoc/reset").json()
            self.assertEqual(reset["timeline"], doc["timeline"])
            self.assertEqual(reset["effective_withdrawal_sec"], doc["effective_withdrawal_sec"])
            self.assertEqual(reset["photos"], [])
            self.assertEqual(client.get("/api/health").json()["autodoc_captured_count"], 0)
            self.assertEqual(validate_sr(core.export_dicom_sr())["autodoc-captured-count"], 0)

    def test_four_sequence_archive(self):
        path = sorted((ROOT / "experiments").glob("av28_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        rows = [r for r in read_csv_rows(SUMMARY_PATH) if r["source"] == "experiments/" + path.name]
        self.assertEqual(len(rows), 5)
        for row, result in zip(rows, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in result}, {k: str(v) for k, v in result.items()})
        self.assertEqual(data["results"][-1]["frames_captured"], 614)
        data["runs"][0]["photos"][0]["quality"] = -1
        with self.assertRaisesRegex(ValueError, "frame score"):
            validate(data)

    def test_gallery_js_and_offline_summary(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
rightView={update(){},updatePacket(){},reset(){}}; socketConnected=true;appState="paused";
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve("");
const telemetry={workflow_phase:1,effective_withdrawal_sec:60.23,autodoc_captured_count:1};
handlePacket(envelope({protocol:"RTFR",legacy:true,patch:{frame_index:20,telemetry}}));
const start={workflow_phase:1,frame_index:8,pts_us:320000};
const photo={...start,lesions:[{unique_lesion_id:4}],quality_score:.75,thumbnail_png_base64:"iVBORw0KGgo="};
const doc={...telemetry,timeline:[start],photos:[photo]};
assert.throws(()=>photoData({...doc,photos:[{...photo,thumbnail_png_base64:'invalid"'}]}));
assert.equal(dom.workflowPhase.textContent,"退镜筛查");
assert.equal(dom.withdrawalTimer.textContent,"01:00.23");
globalThis.fetch=async(url,init)=>{
  assert.equal(url,"http://localhost:2001/api/photodoc"+(init.method==="POST"?"/reset":""));
  return {ok:true,json:async()=>init.method==="POST"?{...doc,photos:[],autodoc_captured_count:0}:doc};
};
await refreshPhotos();
dom.photodocPreview.showModal=()=>dom.photodocPreview.open=true;
dom.photodocPreview.close=()=>dom.photodocPreview.open=false;
dom.photodocGallery.children[0].click();
assert.equal(dom.photodocPreview.open,true);
assert.match(dom.photodocImage.src,/^data:image\/png;base64,/);
await dom.exportBtn.click();
const html=await blobs.at(-1).text();
assert.match(html,/检查阶段与自动留图[\s\S]*01:00.23[\s\S]*data:image\/png;base64,iVBORw0KGgo=[\s\S]*#4/);
await dom.photodocReset.click();
assert.equal(dom.photodocGallery.children.length,0);
assert.equal(dom.withdrawalTimer.textContent,"01:00.23");
assert.equal(dom.photodocPreview.open,false);
await refreshPhotos();
assert.equal(dom.photodocGallery.children.length,1);
updateWorkflow({...telemetry,active_case_id:"CASE-20270102-ABCD"});
updateWorkflow({...telemetry,active_case_id:"CASE-20270102-FFFF"});
assert.equal(dom.photodocGallery.children.length,0);
clearTelemetry();
assert.equal(photoSnapshot,null);
""")
