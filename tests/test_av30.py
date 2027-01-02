"""P37 native grid, paired missingness, interoperability and archive checks."""
import csv
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from fastapi.testclient import TestClient
from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av26 import MODEL, ROOT, VIDEO_DIR, engine, start
from experiments.benchmark_av29 import synthetic
from experiments.benchmark_av30 import validate
from experiments.igtl_client import connect, decode, receive, wait_clients
from experiments.run_ablation import CPP_CLI, read_csv_rows, SUMMARY_PATH
from experiments.validate_av23 import compare_exports, validate_sr
import test_av4_web


class LumenTests(unittest.TestCase):
    def test_abi_and_idle(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272,
                 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576, 4032, 4056,
                 4072, 4088, 4112, 4128)
        for i, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{i}")
            self.assertEqual(ctypes.sizeof(cls), size)
            for key, _ in cls._fields_:
                self.assertEqual(getattr(cls, key).offset, getattr(bridge.RtTelemetryP37, key).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP37, k).offset for k in bridge.AV30_FIELDS],
                         [4112, 4116, 4120, 4124])
        with TestClient(create_app()) as client:
            h = client.get("/api/health").json()
            self.assertEqual(h["schema_version"], 41)
            self.assertEqual(h["lumen_grid"], [0] * 24)
            self.assertEqual({k: h[k] for k in bridge.AV30_FIELDS}, bridge.AV30_IDLE)

    def test_frozen_and_missing_across_exports_and_navigation(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, engine(Path(tmp)) as core, TestClient(create_app()) as client:
            path = Path(tmp) / "guard.avi"
            synthetic(path)
            gateway = CompareEngine(case_store=Path(tmp) / "cases.jsonl")
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            with self.assertRaises(ValueError):
                core.configure_lumen_mt(1)
            core.configure_lumen_mt(True)
            port = start(core, path)
            with self.assertRaises(bridge.CppCoreStateError):
                core.configure_lumen_mt(False)
            baseline, locked, frozen = None, 0, 0
            grids = [0] * 24
            with connect(port) as sock:
                wait_clients(core, 1)
                for i in range(57):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    self.assertEqual(core.poll_latest_view().frame_index, i)
                    bundle = receive(sock)
                    t = core.telemetry()
                    obs = core.av30_telemetry()
                    h = client.get("/api/health").json()
                    packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                    self.assertEqual(h["schema_version"], 41)
                    self.assertEqual(packet["schema_version"], 41)
                    self.assertEqual(h["lumen_grid"], packet["lumen_grid"])
                    self.assertEqual(h["lumen_mosaic_ns"], packet["lumen_mosaic_ns"])
                    self.assertTrue(h["lumen_mt_enabled"])
                    for old, new in zip(grids, h["lumen_grid"], strict=True):
                        self.assertEqual(old | new, new)
                    grids = h["lumen_grid"]
                    self.assertAlmostEqual(t.lumen_coverage_pct, sum(r.bit_count() for r in grids)*100/864, places=5)
                    for key, value in obs.items():
                        self.assertEqual(h[key], packet[key])
                        if value is None:
                            self.assertIsNone(h[key])
                        else:
                            self.assertAlmostEqual(value, h[key], places=5)
                    codes = (t.paris_class_code, t.nice_class_code)
                    if t.tool_interaction_active:
                        self.assertEqual(t.primary_track_id, locked)
                        self.assertEqual(codes, baseline)
                        frozen += 1
                    elif codes[0]:
                        self.assertIn(codes[0], (1, 2))
                        self.assertIn(codes[1], (1, 2, 3))
                        baseline, locked = codes, t.primary_track_id
                    if i and not (frozen == 1 and t.tool_interaction_active):
                        continue
                    meta = {}
                    decode(bundle, i, metadata=meta)
                    fields = set(obs) | set(core.av32_telemetry()) | {k for k in bridge.AV33_FIELDS if k.startswith("odom_")}
                    self.assertEqual({k: json.loads(v) for k, v in meta.items()}, {k: h[k] for k in fields})
                    sr = client.get("/api/export/dicom-sr-dcm").content
                    fhir = client.get("/api/export/fhir").json()
                    values = compare_exports(sr, fhir, core.av23_telemetry() | core.av24_telemetry() |
                                             core.av25_telemetry() | obs)
                    self.assertEqual(values["lumen-keyframes-count"], t.lumen_keyframes_count)
                    if not i:
                        self.assertEqual(codes, (0, 0))
                        self.assertEqual(sr.count(b"NO-PHENOTYPE"), 2)
                        with self.assertRaises(ValueError):
                            validate_sr(sr.replace(b"NO-PHENOTYPE", b"XX-PHENOTYPE", 1))
                        for key in ("paris-class-code", "nice-class-code"):
                            self.assertNotIn(key, values)
                            item = next(e["resource"] for e in fhir["entry"] if e["resource"]["id"] == key)
                            self.assertIn("dataAbsentReason", item)
                            self.assertNotIn("valueQuantity", item)
                    else:
                        self.assertEqual((values["paris-class-code"], values["nice-class-code"]), baseline)
            self.assertGreater(frozen, 1)
            self.assertGreater(t.lumen_keyframes_count, 1)
            self.assertLess(t.lumen_keyframes_count, 57)

    def test_case_change_and_source_restart(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, engine(Path(tmp), 0) as core:
            store = Path(tmp) / "cases.jsonl"
            self.assertEqual(bridge.cases_json(store, "create", "first")[0], 200)
            start(core)
            for _ in range(20):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                core.poll_latest_view()
            self.assertGreater(core.telemetry().lumen_keyframes_count, 1)
            self.assertEqual(bridge.cases_json(store, "create", "second")[0], 200)
            idle = core.health()
            self.assertEqual(idle["lumen_grid"], [0] * 24)
            self.assertEqual({k: idle[k] for k in bridge.AV30_FIELDS}, bridge.AV30_IDLE)
            self.assertEqual(core.step(), bridge.RT_RC_OK)
            core.poll_latest_view()
            self.assertEqual(core.telemetry().lumen_keyframes_count, 1)
            core.stop()
            core.configure_lumen_mt(False)
            start(core, "117.mp4")
            self.assertEqual(core.av30_telemetry(), bridge.AV30_IDLE)
            self.assertFalse(core.health()["lumen_mt_enabled"])
            self.assertEqual(core.step(), bridge.RT_RC_OK)
            core.poll_latest_view()
            self.assertEqual(core.health()["lumen_grid"], [2**36 - 1] + [0] * 23)

    def test_pipeline_cli_fifo(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            result = subprocess.run([CPP_CLI, "--mode", "fifo", "--model", MODEL, "--video", VIDEO_DIR / "117.mp4",
                "--warmup", "1", "--metrics", base / "frames.csv", "--trace", base / "trace.json",
                "--case-store", base / "cases.jsonl", "--ep", "cpu", "--threads", "2", "--gpu-preprocess", "cpu",
                "--latency-target-ms", "5000", "--watchdog-timeout-ms", "5000", "--detect-interval", "1",
                "--igtl-port", "0"], cwd=ROOT, capture_output=True, timeout=120, check=True)
            final = json.loads(next(line[5:] for line in result.stdout.splitlines() if line.startswith(b"AV30 ")))
            with (base / "frames.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual((len(rows), final["schema_version"], len(final["lumen_grid"])), (59, 37, 24))
            p38 = json.loads(next(line[5:] for line in result.stdout.splitlines() if line.startswith(b"AV31 ")))
            self.assertEqual(p38["schema_version"], 38)
            p39 = json.loads(next(line[5:] for line in result.stdout.splitlines() if line.startswith(b"AV32 ")))
            self.assertEqual(p39["schema_version"], 39)
            p40 = json.loads(next(line[5:] for line in result.stdout.splitlines() if line.startswith(b"AV33 ")))
            self.assertEqual(p40["schema_version"], 40)
            for field in (*bridge.AV33_FIELDS, "odom_x_mm", "odom_y_mm", "odom_compute_ns"):
                self.assertAlmostEqual(float(rows[-1][field]), p40[field], places=4)
            for field in (*bridge.AV32_FIELDS, "boundary_estimator_ns"):
                self.assertAlmostEqual(float(rows[-1][field]), p39[field], places=4)
            self.assertTrue(any(float(r["boundary_uncertainty_score"]) >= 0 for r in rows))
            self.assertTrue(all(int(r["size_risk_tier"]) == 0 for r in rows))
            self.assertTrue(p38["specular_restore_active"])
            self.assertEqual(int(rows[-1]["specular_restored_pixels"]), p38["specular_restored_pixels"])
            self.assertTrue(all(float(r["specular_restore_ms"]) > 0 for r in rows))
            self.assertEqual(int(rows[-1]["lumen_keyframes_count"]), final["lumen_keyframes_count"])
            self.assertGreater(final["lumen_keyframes_count"], 0)
            pct = [float(r["lumen_coverage_pct"]) for r in rows]
            self.assertEqual(pct, sorted(pct))
            self.assertAlmostEqual(pct[-1], final["lumen_coverage_pct"], places=4)
            for field in ("paris_class_code", "nice_class_code"):
                self.assertEqual(rows[-1][field], str(final[field] or ""))

    def test_archive(self):
        path = sorted((ROOT / "experiments").glob("av30_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        rows = [row for row in read_csv_rows(SUMMARY_PATH) if row["source"] == "experiments/" + path.name]
        self.assertEqual(len(rows), 10)
        for row, result in zip(rows, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in result}, {k: str(v) for k, v in result.items()})
        for row in data["results"][-2:]:
            self.assertEqual(row["frames_captured"], 614)
            self.assertEqual(row["paris_1_frames"] + row["paris_2_frames"] + row["phenotype_missing_frames"], 614)
        data["runs"][0]["grids"][0][0] = 2**36
        with self.assertRaisesRegex(ValueError, "grid regression"):
            validate(data)

    def test_readout_and_offline_grid(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
const f = {paris_class_code:1,nice_class_code:3,tool_present:1,tool_interaction_active:1,
  lumen_coverage_pct:12.5,lumen_keyframes_count:4,lumen_grid:[2**36-1,...Array(23).fill(0)]};
updateClinical(f);
assert.equal(dom.lumenCoveragePct.textContent,"12.50%");
assert.equal(dom.lumenKeyframesCount.textContent,"4");
assert.equal(dom.parisClassCode.textContent,"0-Ip/Is");
assert.equal(dom.niceClassCode.textContent,"NICE-3");
assert.equal(dom.niceClassCode.dataset.frozen,"true");
assert.match(mosaicReport(f),/12.50%[\s\S]*0-Ip\/Is[\s\S]*NICE-3[\s\S]*M0 175h13/);
assert.equal(mosaicGrid({...f,lumen_grid:Array(24).fill(2**36)}),null);
assert.equal(mosaicReadout({...f,bypass_active:1}).paris,"--");
assert.equal(mosaicReadout({...f,paris_class_code:2}).paris,"0-IIa");
for(const v of [0,null,4,NaN,"1"]) {
  updateClinical({...f,nice_class_code:v});
  assert.equal(dom.niceClassCode.textContent,"--");
  assert.equal(dom.parisClassCode.textContent,"--");
}
updateClinical(null);
assert.equal(dom.lumenCoveragePct.textContent,"--");
assert.equal(dom.lumenKeyframesCount.textContent,"--");
""")
