"""AV-25. Append-only telemetry, event accounting and cockpit behavior."""
import ctypes
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import create_app
from experiments.benchmark_av25 import MODEL, ROOT, VIDEO_DIR, classify, validate
from experiments.validate_av23 import compare_exports
import test_av4_web


class P32Tests(unittest.TestCase):
    def test_abi(self):
        sizes = [768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032,
                 2272, 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032]
        for version, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), size, version)
            for field, _ in cls._fields_:
                self.assertEqual(getattr(bridge.RtTelemetryP32, field).offset, getattr(cls, field).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP32, name).offset for name, _ in bridge.RtTelemetryP32._fields_],
                         [2576, 2580, 2584, 2592, 2596, 2600, 2608, 2616])

    def test_idle_and_threshold(self):
        with TestClient(create_app()) as client:
            data = client.get("/api/health").json()
            self.assertEqual(data["schema_version"], 39)
            self.assertEqual({k: data[k] for k in bridge.AV25_FIELDS},
                             bridge.RtTelemetryP32(bbps_score=-1).av25_dict())
        for score, low in ((-1, None), (0, True), (1.499, True), (1.5, False), (3, False), (3.5, None)):
            self.assertIs(bridge.RtTelemetryP32(bbps_score=score).av25_dict()["low_cleanliness"], low)

    def test_native_recall_health_and_reports(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, bridge.CppCoreEngine.create(
                MODEL, 560, 480, ep="cpu", threads=2, detect_interval=1, render_annotations=False,
                gpu_preprocess="cpu", async_media=False, stream_codec="mjpeg", audio_source="off",
                latency_target_ms=1000, case_store=Path(temp) / "cases.jsonl") as core:
            with self.assertRaises(ValueError):
                core.configure_polyp_memory(True, 0)
            core.configure_polyp_memory(True, 8)
            core.configure_watchdog(1000)
            core.update_runtime_config(conf_threshold=0.15)
            core.start(VIDEO_DIR / "101.mp4")
            ghosts = set()
            for index in range(181):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                e = core.av25_telemetry()
                health = core.health()
                self.assertEqual(health["schema_version"], 39)
                for field in ("bbps_score", "unique_lesion_count", "reid_recall_count", "lesion_links"):
                    self.assertEqual(e[field], health[field])
                for g in e["ghost_anchors"]:
                    ghosts.add(g["unique_lesion_id"])
                    self.assertIn(g["unique_lesion_id"], [a["unique_lesion_id"] for a in health["ghost_anchors"]])
                    self.assertGreaterEqual(g["seconds_away"], 0.32)
                if e["reid_recall_count"]:
                    self.assertTrue(ghosts.intersection(a["unique_lesion_id"] for a in e["lesion_links"]))
                    values = compare_exports(core.export_dicom_sr(), core.export_fhir(),
                                             core.av23_telemetry() | core.av24_telemetry() | e)
                    self.assertEqual(values["reid-recall-count"], 1)
                    return
            self.fail("expected a native recall in 101.mp4")

    def test_event_classification(self):
        box = [1, 1, 11, 11]
        frames = [dict(observations=[[1, 1, box], [2, 2, box]]),
                  dict(observations=[[3, 3, box]]), dict(observations=[[4, 1, box], [2, 2, box]])]
        self.assertEqual(classify(frames, {0: box, 2: None}),
                         dict(matched_events=1, false_positive_events=1, unknown_events=1))

    def test_archive_recomputes_paired_events(self):
        archives = sorted((ROOT / "experiments").glob("av25_*.json"))
        self.assertTrue(archives)
        data = json.loads(archives[-1].read_text(encoding="utf-8"))
        validate(data)
        totals = [r for r in data["results"] if r["video"] == "all_4"]
        self.assertEqual([r["frames_captured"] for r in totals], [614, 614])
        self.assertEqual(totals[0]["unique_lesion_count"],
                         totals[1]["unique_lesion_count"] + totals[1]["reid_recall_count"])
        data["runs"][0]["frames"][-1]["recalls"] += 1
        with self.assertRaises(ValueError):
            validate(data)

    def test_canvas_and_badge(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
const calls = [];
const ctx = {save(){},restore(){},setLineDash(d){calls.push(d)},measureText(){return {width:110}},
             strokeRect(...a){calls.push(a)},fillRect(){},fillText(s){calls.push(s)}};
const g = {state:"GHOST_MEMORY",unique_lesion_id:1,box:[4,3,20,25],seconds_away:1.2};
drawGhosts(ctx,[g,{...g,seconds_away:15.1},{...g,box:[0,1,NaN,3]}],(x,y)=>[2*x+1,2*y+2],100,100);
assert.deepEqual(calls,[[6,4],[9,8,32,44],"#1 GHOST · 1.2 s"]);
updateClinical({unique_lesion_count:2,reid_recall_count:1,bbps_score:1.49});
assert.equal(dom.uniqueLesionCount.textContent,"2");
assert.equal(dom.reidRecallCount.textContent,"1");
assert.equal(dom.cleanlinessAlert.hidden,false);
updateClinical({bbps_score:1.5});
assert.equal(dom.cleanlinessAlert.hidden,true);
updateClinical(null);
assert.equal(dom.bbpsScore.textContent,"--");
""")

    def test_summary_uses_last_frame(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
rightView={update(){},updatePacket(){},reset(){}};socketConnected=true;appState='paused';
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
const telemetry={unique_lesion_count:6,reid_recall_count:3,bbps_score:1.25};
handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{frame_index:1,telemetry}}));
await dom.exportBtn.click();
const html=await blobs.at(-1).text();
assert.match(html,/Unique Lesions <strong>6.*Re-ID Recalls <strong>3/);
assert.match(html,/BBPS Proxy <strong>1.25 \/ 3.*Low cleanliness/);
""")
