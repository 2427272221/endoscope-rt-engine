"""P20 binary compatibility, native case replay and both workstation gateways."""
import ctypes
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zlib

from fastapi.testclient import TestClient
import httpx

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, HEALTH_SCHEMA_VERSION, create_app
from experiments.benchmark_av1 import CLI, child, free_port, wait_http
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av1 import video_fixture
from test_av12_p19 import P19Library
import test_av4_web


STAGES = ("decode", "preprocess", "infer", "track", "osd", "encode", "e2e")
QUANTILES = ("p50", "p95", "p99")


class P20BridgeTests(unittest.TestCase):
    def test_p8_through_p20_prefixes_and_ordered_matrix(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272)
        for version, size in enumerate(sizes, 8):
            layout = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(layout), size, version)
            self.assertTrue(issubclass(bridge.RtTelemetryP20, layout))
            self.assertEqual(getattr(layout, layout._fields_[0][0]).offset,
                             648 if version == 8 else sizes[version - 9], version)
        for field, offset in (("latency_ms", 2032), ("active_case_id", 2200),
                              ("total_cases_count", 2232), ("gpu_transfer_mode", 2240)):
            self.assertEqual(getattr(bridge.RtTelemetryP20, field).offset, offset)
        data = bridge.RtTelemetryP20()
        data.eqi_score = 73.125
        data.total_cases_count = 2**45 + 17
        data.active_case_id = b"CASE-20260101-00AF"
        data.gpu_transfer_mode = b"D3D11-AsyncPingPong"
        for i in range(7):
            data.latency_ms[i][:] = (i + .125, i + .25, i + .75)
        result = data.av13_dict()
        self.assertEqual(result["latency_ms"], {
            stage: {"p50": i + .125, "p95": i + .25, "p99": i + .75} for i, stage in enumerate(STAGES)})
        self.assertEqual(result["gpu_transfer_mode"], "D3D11-AsyncPingPong")
        self.assertEqual(result["active_case_id"], "CASE-20260101-00AF")
        self.assertEqual(result["total_cases_count"], 2**45 + 17)
        self.assertEqual(data.av12_dict()["eqi_score"], 73.125)

    def test_legacy_dll_stays_on_p19_but_rejects_explicit_p20_options(self):
        fixture = P19Library()
        with fixture.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP19)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av13_telemetry()
        for options in ({"gpu_async": False}, {"case_store": "catalog.jsonl"}):
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(**options)
        for factory in (fixture.create, CompareEngine, create_app):
            for options in ({"gpu_async": 1}, {"gpu_async": "off"}, {"case_store": b"path"},
                            {"case_store": "bad\0path"}, {"case_store": ""}):
                with self.subTest(factory=factory, options=options), self.assertRaises(ValueError):
                    factory(**options)
        with patch.object(bridge, "_get_library", return_value=fixture.bound), TestClient(create_app()) as client:
            self.assertEqual(client.get("/api/cases").status_code, 503)
            self.assertEqual(client.post("/api/cases", json={"note": "test"}).status_code, 503)
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
            self.assertEqual({key: health[key] for key in bridge.AV13_FIELDS}, dict.fromkeys(bridge.AV13_FIELDS))


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P20NativeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.store = self.directory / "case catalog.jsonl"
        self.model = self.directory / "fixture.onnx"
        fixture_detector(self.model)

    def exercise_cases(self, client):
        self.assertEqual(client.get("/api/cases").json(), {"active_case_id": "", "cases": []})
        note = '复查 "A" \\ first\nline'
        response = client.post("/api/cases", json={"note": note})
        self.assertEqual(response.status_code, 200, response.text)
        first = response.json()["active_case_id"]
        self.assertRegex(first, r"^CASE-\d{8}-[A-F0-9]{4}$")
        self.assertEqual(response.json()["cases"], [{"id": first, "note": note, "clips": [],
                                                    "dicoms": [], "eqi_score": 0, "keyframe_count": 0}])
        second = client.post("/api/cases", json={"note": ""}).json()["active_case_id"]
        self.assertNotEqual(second, first)
        selected = client.post("/api/cases/select", json={"id": first}).json()
        self.assertEqual(selected["active_case_id"], first)
        self.assertEqual({case["id"] for case in selected["cases"]}, {first, second})
        for raw in (b'{', b'[]', b'{}', b'{"note":true}', b'{"note":"a","note":"b"}',
                    b'{"note":"bad\\u0000tail"}', b'{"note":"\xff"}', b'{"note":"x","id":"y"}',
                    json.dumps({"note": "中" * 342}).encode()):
            with self.subTest(raw=raw[:32]):
                result = client.post("/api/cases", content=raw, headers={"Content-Type": "application/json"})
                self.assertEqual(result.status_code, 400, result.text)
        for value, status in ((None, 400), ("../case", 400), ("CASE-20000101-FFFF", 404)):
            result = client.post("/api/cases/select", json={"id": value})
            self.assertEqual(result.status_code, status, result.text)
        self.assertEqual(client.get("/api/cases").json(), selected)
        health = client.get("/api/health").json()
        self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
        self.assertEqual((health["active_case_id"], health["total_cases_count"]), (first, 2))
        return selected

    def test_both_http_servers_before_stream_and_crc_replay_across_processes(self):
        with TestClient(create_app(case_store=self.store)) as gateway:
            self.exercise_cases(gateway)
        path = self.directory / "embedded.jsonl"
        command = [CLI, "--serve", "--model", self.model, "--case-store", path,
                   "--gpu-async", "off", "--audio-source", "off", "--port"]
        port = free_port()
        origin = f"http://127.0.0.1:{port}"
        with child([*command, port]) as process, httpx.Client(base_url=origin, trust_env=False) as embedded:
            wait_http(origin + "/api/videos", process)
            selected = self.exercise_cases(embedded)
            embedded.post("/api/cases", json={"note": "corrupt-me"}).raise_for_status()
            last = embedded.post("/api/cases", json={"note": "survives"}).json()["active_case_id"]
        raw = path.read_bytes()
        for line in raw.splitlines():
            self.assertEqual(json.loads(line)["crc32"], zlib.crc32(line.split(b',"event":', 1)[1][:-1]))
        # Keep the JSON syntactically valid. Only its checksum is wrong.
        path.write_bytes(raw.replace(b"corrupt-me", b"altered-it") + b'{"torn":')
        with TestClient(create_app(case_store=path)) as gateway:
            restored = gateway.get("/api/cases").json()
            self.assertEqual(restored["active_case_id"], last)
            self.assertEqual([c for c in restored["cases"] if c["id"] != last], selected["cases"])
            self.assertEqual(next(c["note"] for c in restored["cases"] if c["id"] == last), "survives")
            resumed = gateway.post("/api/cases/select", json={"id": selected["active_case_id"]}).json()
        port = free_port()
        with child([*command, port]) as process:
            self.assertEqual(json.loads(wait_http(f"http://127.0.0.1:{port}/api/cases", process)), resumed)

    def assert_matrix(self, matrix):
        self.assertEqual(set(matrix), set(STAGES))
        for stage, row in matrix.items():
            self.assertEqual(set(row), set(QUANTILES))
            self.assertTrue(all(math.isfinite(v) for v in row.values()), stage)
            self.assertTrue(0 <= row["p50"] <= row["p95"] <= row["p99"], stage)

    def test_live_view_packet_health_and_persistent_asset_ownership(self):
        video = video_fixture(self.directory, 10)
        clips = self.directory / "clips"
        clips.mkdir()
        app = create_app(case_store=self.store, clip_dir=clips)
        with TestClient(app) as client:
            first = client.post("/api/cases", json={"note": "one"}).json()["active_case_id"]
            with bridge.CppCoreEngine.create(self.model, 160, 120, ep="cpu", threads=1, gpu_preprocess="cpu",
                    case_store=self.store, gpu_async=False, async_media=False, stream_codec="h264",
                    burn_osd=True, audio_source="off", clip_dir=clips) as core:
                self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP20)
                gateway = CompareEngine(case_store=self.store)
                gateway._ctx.native_engine = core
                app.state.active_engine = gateway
                core.start(video)
                with self.assertRaises(bridge.CppCoreStateError):
                    core.configure_p20(self.store)
                infer = []
                for index in range(8):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    self.assertEqual(core.poll_latest_view().frame_index, index)
                    infer.append(core.telemetry().last_infer_ms)
                    view = core.av13_telemetry()
                    self.assert_matrix(view["latency_ms"])
                    self.assertEqual(view["active_case_id"], first)
                    self.assertEqual(view["total_cases_count"], 1)
                    self.assertTrue(view["gpu_transfer_mode"].startswith("CPU"))
                    packet = unpack_packet(core.poll_latest_packet())[0]
                    self.assertEqual(packet["active_case_id"], first)
                    self.assertEqual(packet["gpu_transfer_mode"], view["gpu_transfer_mode"])
                    self.assert_matrix(packet["latency_ms"])
                health = client.get("/api/health").json()
                self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
                self.assert_matrix(health["latency_ms"])
                for stage in STAGES:
                    for percentile in QUANTILES:
                        self.assertAlmostEqual(view["latency_ms"][stage][percentile],
                                               health["latency_ms"][stage][percentile], places=5)
                for key, rank in zip(QUANTILES, (50, 95, 99)):
                    self.assertEqual(view["latency_ms"]["infer"][key], sorted(infer)[(len(infer) * rank - 1) // 100])
                self.assertGreater(view["latency_ms"]["e2e"]["p50"], 0)
                self.assertTrue(core.trigger_event_clip())
                second = client.post("/api/cases", json={"note": "two"}).json()["active_case_id"]
                self.assertEqual(core.health()["active_case_id"], second)
                # The displayed frame and already queued clip both belong to the first examination.
                capture = client.get("/api/export/dicom")
                self.assertEqual(capture.status_code, 200)
                self.assertEqual(capture.content[128:132], b"DICM")
                core.stop()
        status, body = bridge.cases_json(self.store)
        self.assertEqual(status, 200)
        restored = {item["id"]: item for item in json.loads(body)["cases"]}
        self.assertEqual(restored[first]["keyframe_count"], 1)
        self.assertEqual(Path(restored[first]["dicoms"][0]).read_bytes(), capture.content)
        self.assertTrue(restored[first]["clips"])
        for path in restored[first]["clips"]:
            self.assertEqual(Path(path).suffix, ".mp4")
            with Path(path).open("rb") as stream:
                self.assertEqual(stream.read(8)[4:], b"ftyp")
        self.assertAlmostEqual(restored[first]["eqi_score"], health["eqi_score"], places=5)
        self.assertEqual((restored[second]["dicoms"], restored[second]["clips"]), ([], []))


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class P20CockpitTests(unittest.TestCase):
    def test_case_picker_and_offline_exports(self):
        test_av4_web.Av4JavascriptTests.run_app(r'''
bindEvents();
const a={id:'CASE-20261001-0001',note:'<b>sample</b>',clips:['one.mp4'],dicoms:['one.dcm'],eqi_score:79.5,keyframe_count:1};
const b={id:'CASE-20261001-0002',note:'next',clips:[],dicoms:[],eqi_score:0,keyframe_count:0};
const calls=[];
globalThis.fetch=async(url,options)=>{
 const body=options.body?JSON.parse(options.body):null;
 calls.push([new URL(url).pathname,options.method||'GET',body]);
 return {ok:true,json:async()=>({active_case_id:body?.note?b.id:a.id,cases:body?[a,b]:[a]})};
};
await dom.refreshCasesBtn.click();
assert.equal(dom.activeCaseSelect.value,a.id);assert.equal(dom.activeCaseNote.textContent,a.note);
assert.equal(dom.caseClips.textContent,'one.mp4');assert.equal(dom.caseDicoms.textContent,'one.dcm');
dom.caseNote.value=b.note;await dom.createCaseForm.listeners.submit({preventDefault(){}});
assert.equal(dom.activeCaseSelect.value,b.id);assert.ok(!dom.caseClips.textContent.includes('one.mp4'));
dom.activeCaseSelect.value=a.id;await dom.activeCaseSelect.listeners.change();
assert.deepEqual(calls,[['/api/cases','GET',null],['/api/cases','POST',{note:b.note}],['/api/cases/select','POST',{id:a.id}]]);
const stages=['decode','preprocess','infer','track','osd','encode','e2e'];
const matrix=Object.fromEntries(stages.map((key,i)=>[key,{p50:i+.125,p95:i+.25,p99:i+.875}]));
const right={active_case_id:a.id,total_cases_count:2,gpu_transfer_mode:'D3D11-AsyncPingPong',latency_ms:matrix};
updateInspectorMetrics(right);assert.equal(dom.activeCaseId.textContent,a.id);
const sr=buildDicomSr(right,[]), html=buildAv13Report(right);
assert.equal(sr.active_case_id,a.id);assert.deepEqual(sr.latency_ms,matrix);
for(const text of [a.id,right.gpu_transfer_mode,...stages,'0.125','6.875'])assert.ok(html.includes(text),text);
assert.ok(!html.includes(a.note)&&!html.includes('one.dcm'));
const bad={active_case_id:'<script>bad</script>',gpu_transfer_mode:'<img src=x>',latency_ms:{decode:{p50:NaN,p95:-1,p99:'99'}}};
assert.deepEqual(buildDicomSr(bad,[]).latency_ms.decode,{p50:null,p95:null,p99:null});
assert.ok(!buildAv13Report(bad).includes('<script>')&&!buildAv13Report(bad).includes('<img'));
''')


if __name__ == "__main__":
    unittest.main()
