"""P41 双阈值关联、帧边界热切换、导出和回放。"""
import csv
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av26 import ROOT, MODEL, VIDEO_DIR, engine, start
from experiments.benchmark_av34 import inject, validate
from experiments.run_ablation import CPP_CLI, SUMMARY_PATH, read_csv_rows
from experiments.validate_av23 import validate_fhir, validate_sr
import test_av4_web


class SafetyFirstTests(unittest.TestCase):
    def test_abi_chain_and_idle(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272,
                 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056,
                 4072, 4088, 4112, 4128, 4144, 4160, 4176, 4192)
        cls = bridge.RtTelemetryP41
        for version, size in enumerate(sizes, 8):
            base = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(base), size)
            for key, _ in base._fields_:
                self.assertEqual(getattr(cls, key).offset, getattr(base, key).offset)
        self.assertEqual([getattr(cls, k).offset for k, _ in cls._fields_], [4176, 4180, 4184, 4188])
        with TestClient(create_app()) as client:
            idle = client.get("/api/health").json()
            self.assertEqual(idle["schema_version"], 41)
            self.assertEqual({k: idle[k] for k in bridge.AV34_FIELDS}, bridge.AV34_IDLE)
            self.assertEqual(idle["active_lesions"], [])
            self.assertEqual(client.post("/api/config", json={"safety_first": False}).status_code, 409)
            for invalid in (None, 0, 1, "true", "ON", []):
                self.assertEqual(client.post("/api/config", json={"safety_first": invalid}).status_code, 422)

    def test_frame_boundary_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp), 0) as core, TestClient(create_app()) as client:
            gateway = CompareEngine(case_store=Path(tmp) / "gateway.jsonl")
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            self.assertEqual(core._lib.rt_engine_configure_safety_first(core._handle, 2), bridge.RT_RC_ERR_ARGUMENT)
            start(core)
            self.assertEqual(core.av34_telemetry(), bridge.AV34_IDLE)
            total = 0
            for i in range(75):
                if i in (0, 10, 42, 44):
                    mode = {0: "off", 10: True, 42: False, 44: "on"}[i]
                    response = client.post("/api/config", json={"safety_first": mode})
                    self.assertEqual(response.status_code, 200)
                    health = response.json()["health"]
                    enabled = mode in ("on", True)
                    self.assertIs(health["safety_first"], enabled)
                    if i:
                        self.assertIs(health["safety_first_active"], not enabled)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, i)
                self.assertEqual(core.telemetry().tracker_reserved, 0)
                actual = core.av34_telemetry()
                packet = unpack_packet(core.poll_latest_packet())[0]
                health = client.get("/api/health").json()
                self.assertEqual(health["schema_version"], 41)
                self.assertIs(actual["safety_first_active"], enabled)
                for key, value in actual.items():
                    self.assertEqual(health[key], value)
                    self.assertEqual(packet[key], value)
                self.assertEqual(health["active_lesions"], packet["active_lesions"])
                observed = packet["active_lesions"]
                self.assertEqual(len(observed), actual["active_lesion_count"])
                self.assertEqual(len(observed), len({a["id"] for a in observed}))
                delta = sum(a["rescued"] for a in observed)
                self.assertTrue(enabled or delta == 0)
                total += delta
                self.assertEqual(total, actual["small_lesion_rescued_count"])
                if i in (8, 41, 43, 74):
                    sr, fhir = {}, {}
                    raw = client.get("/api/export/dicom-sr-dcm").content
                    self.assertEqual(raw[128:132], b"DICM")
                    validate_sr(raw, multi=sr)
                    validate_fhir(client.get("/api/export/fhir").json(), multi=fhir)
                    self.assertEqual(sr, actual)
                    self.assertEqual(fhir, actual)
            self.assertGreater(total, 0)
            core.stop()
            start(core)
            self.assertEqual(core.av34_telemetry(), bridge.AV34_IDLE)
            self.assertEqual(core.health()["active_lesions"], [])

    def test_cli_mode_and_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            result = subprocess.run([CPP_CLI, "--mode", "fifo", "--model", MODEL, "--video", VIDEO_DIR / "117.mp4",
                "--warmup", "1", "--metrics", base / "frames.csv", "--trace", base / "trace.json",
                "--case-store", base / "cases.jsonl", "--ep", "cpu", "--threads", "2", "--gpu-preprocess", "cpu",
                "--latency-target-ms", "5000", "--watchdog-timeout-ms", "5000", "--detect-interval", "1",
                "--igtl-port", "0", "--safety-first", "off"], cwd=ROOT, capture_output=True, timeout=120, check=True)
            final = json.loads(next(line[5:] for line in result.stdout.splitlines() if line.startswith(b"AV34 ")))
            self.assertEqual(final["schema_version"], 41)
            self.assertIs(final["safety_first_active"], False)
            with (base / "frames.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 59)
            self.assertTrue(all(r["safety_first_active"] == r["small_lesion_rescued_count"] == "0" for r in rows))
            self.assertTrue(any(int(r["active_lesion_count"]) > 0 for r in rows))
            for field in (*bridge.AV34_FIELDS, "multi_tracker_mean_iou", "multi_tracker_ns"):
                self.assertAlmostEqual(float(rows[-1][field]), final[field], places=4)

    def test_dom_ids_and_overlay(self):
        ids = re.findall(' id="([^"]+)"', (ROOT / "web/index.html").read_text(encoding="utf-8"))
        added = {"safetyFirstToggle", "safetyFirstHint", "activeLesionCount", "smallLesionRescuedCount", "multiTrackerIou"}
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(added.issubset(ids))
        legacy = sorted(set(ids) - added)
        self.assertEqual(len(legacy), 342)
        self.assertEqual(sha256("\n".join(legacy).encode()).hexdigest(),
                         "61086dcb90e9702aa00885963f60a0e3923bc8c2b062a97fdb25595090ccb631")
        test_av4_web.Av4JavascriptTests.run_app(r"""
const frame = {safety_first_active:true, active_lesion_count:2, small_lesion_rescued_count:15,
  multi_tracker_matches:2, multi_tracker_mean_iou:.82, active_lesions:[
    {id:3,box:[10,10,100,100],primary:true},{id:5,box:[120,60,140,80],primary:false,rescued:true}]};
const labels=[], lines=[], rects=[];
const ctx={save(){},restore(){},setLineDash(v){lines.push(v)},strokeRect(...r){rects.push(r)},
  measureText(){return {width:38}},fillRect(){},fillText(s){labels.push(s)}};
showMulti(frame);
assert.equal(dom.activeLesionCount.textContent,"2");
assert.equal(dom.smallLesionRescuedCount.textContent,"15");
assert.equal(dom.multiTrackerIou.textContent,"0.820");
assert.match(multiReport(frame),/Safety-First ON.*活跃病灶 2.*挽救 15/);
drawSecondaryLesions(ctx,frame,(x,y)=>[x*2+10,y*2+5],560,480);
assert.deepEqual(lines,[[6,4]]);
assert.deepEqual(rects,[[250,125,40,40]]);
assert.deepEqual(labels,["L5 LOW"]);
drawSecondaryLesions(ctx,{...frame,bypass_active:true},(x,y)=>[x,y],560,480);
assert.equal(labels.length,1);
showMulti(null);
assert.equal(dom.activeLesionCount.textContent,"--");
""")

    def test_two_targets_with_persistent_low_confidence(self):
        rows = []
        for i in range(12):
            second = .32 if 0 < i < 11 else .45
            rows.append(f"2 0 0 160 120 10 10 60 60 .9 100 80 110 90 {second}")
        p = subprocess.run([ROOT / "cpp_engine/build/av34_probe.exe"], input="\n".join(rows) + "\n",
                           text=True, capture_output=True, timeout=10, check=True)
        self.assertEqual(len(p.stdout.splitlines()), 24)
        for line in p.stdout.splitlines():
            frame, enabled, count, total, _, _, *boxes = line.split()
            ids = [int(value) for value in boxes[::6]]
            self.assertEqual(int(count), len(ids))
            if int(enabled):
                self.assertEqual(ids, [1, 2])
                self.assertEqual(int(total), min(int(frame), 10))
            else:
                self.assertEqual(ids, {0: [1, 2], 11: [1, 3]}.get(int(frame), [1]))
                self.assertEqual(int(total), 0)

    def test_archive_and_cpp_replay(self):
        path = sorted((ROOT / "experiments").glob("av34_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        self.assertEqual(inject(data["frames"]["102.mp4"]["off"]), data["injected"])
        off, on = data["results"][:2]
        self.assertEqual((off["tracked_frames"], on["tracked_frames"]), (102, 242))
        self.assertEqual((off["injected_id_switches"], on["injected_id_switches"]), (20, 0))
        self.assertEqual(on["small_lesion_rescued_count"], 140)
        saved = [r for r in read_csv_rows(SUMMARY_PATH) if r["source"] == "experiments/" + path.name]
        self.assertEqual(len(saved), 12)
        for row, result in zip(saved, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in result}, {k: str(v) for k, v in result.items()})
        hit = next(r for r in data["frames"]["102.mp4"]["on"] if r[3])
        original = hit[4]
        hit[4] = original / 2
        with self.assertRaisesRegex(ValueError, "matched IoU"):
            validate(data)
        hit[4] = original
        data["frames"]["102.mp4"]["on"][12][2] += 1
        with self.assertRaises(ValueError):
            validate(data)
