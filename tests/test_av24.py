"""AV-24 measurement, replay and traceability contracts."""
import ctypes
import re
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import create_app
from experiments.benchmark_av21 import MODEL, VIDEO
from experiments.benchmark_av24 import pooled, score, vessel_stats
from experiments.validate_av23 import VDI, compare_exports
import test_av4_web

ROOT = Path(__file__).resolve().parents[1]


class P31Tests(unittest.TestCase):
    def test_prefixes(self):
        sizes = [768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032,
                 2272, 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560, 2576]
        for version, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), size, version)
            self.assertTrue(issubclass(bridge.RtTelemetryP31, cls))
            for field, _ in cls._fields_:
                self.assertEqual(getattr(bridge.RtTelemetryP31, field).offset, getattr(cls, field).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP31, k).offset for k in bridge.AV24_FIELDS], [2560, 2568])

    def test_idle_and_measured_zero(self):
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], 36)
            self.assertEqual({k: health[k] for k in bridge.AV24_FIELDS}, dict.fromkeys(bridge.AV24_FIELDS))
        value = bridge.RtTelemetryP31(vascular_density_index=0, frangi_roi_ms=.125)
        self.assertEqual(value.av24_dict(), dict(vascular_density_index=0, frangi_roi_ms=.125))
        for bad in (-1, 1.01, float("nan")):
            value.vascular_density_index = bad
            self.assertEqual(value.av24_dict(), dict.fromkeys(bridge.AV24_FIELDS))

    def test_vdi_without_scale_and_after_loss(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, bridge.CppCoreEngine.create(
                MODEL, 560, 480, ep="cpu", threads=2, detect_interval=1, render_annotations=False,
                gpu_preprocess="cpu", async_media=False, stream_codec="mjpeg", audio_source="off",
                latency_target_ms=1000, case_store=Path(temp) / "cases.jsonl") as core:
            core.configure_watchdog(1000)
            core.start(VIDEO)
            states = []
            for index in range(242):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                self.assertFalse(core.telemetry().bypass_active)
                t = core.av23_telemetry() | core.av24_telemetry() | core.av25_telemetry()
                valid = t["vascular_density_index"] is not None
                if states and states[-1] == valid:
                    continue
                states.append(valid)
                self.assertEqual(t["lesion_area_mm2"], 0)
                sr, fhir = core.export_dicom_sr(), core.export_fhir()
                values = compare_exports(sr, fhir, t)
                self.assertEqual(set(values) - {"unique-lesion-count", "reid-recall-count", "bbps-score"},
                                 {VDI} if valid else set())
                obs = next(e["resource"] for e in fhir["entry"] if e["resource"]["id"] == VDI)
                self.assertEqual("dataAbsentReason" in obs, not valid)
                if valid:
                    self.assertGreater(t["frangi_roi_ms"], 0)
                    # 主动停止接受检测，验证上一帧轮廓和 VDI 不会延用。
                    core.update_runtime_config(conf_threshold=1.0)
                    obs["valueQuantity"]["value"] = 1.5
                    with self.assertRaises(ValueError):
                        compare_exports(sr, fhir, t)
                    with self.assertRaises(ValueError):
                        compare_exports(sr.replace(b"VDI ", b"BAD ", 1), core.export_fhir(), t)
                else:
                    self.assertIsNone(t["frangi_roi_ms"])
                    self.assertIn(b"VDI unavailable.", sr)
                if len(states) == 3:
                    break
            self.assertEqual(states, [False, True, False])

    def test_offline_html_uses_latest_packet(self):
        test_av4_web.Av4JavascriptTests.run_app(r'''
rightView={update(){},updatePacket(){},reset(){}};socketConnected=true;appState='paused';
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
function pushVessel(frame_index, vascular_density_index, frangi_roi_ms) {
  const telemetry = {vascular_density_index, frangi_roi_ms};
  handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{frame_index,telemetry}}));
}
pushVessel(0, .218, .125);
await dom.exportBtn.click();
const first = await blobs.at(-1).text();
assert.match(first, /VDI <strong>21\.80%<\/strong>.*Frangi <strong>0\.125 ms/);
pushVessel(1, null, null);
await dom.exportBtn.click();
const second = await blobs.at(-1).text();
assert.match(second, /VDI <strong>--<\/strong>.*Frangi <strong>--/);
assert.doesNotMatch(second, /VDI <strong>21\.80%/);
''')

    def test_readout_and_report(self):
        test_av4_web.Av4JavascriptTests.run_app(r'''
const measured = {vascular_density_index:0, frangi_roi_ms:.215};
updateClinical(measured);
assert.equal(dom.vascularDensityIndex.textContent, "0.00%");
assert.equal(dom.frangiRoiMs.textContent, "0.215 ms");
assert.match(dom.loupeVessels.textContent, /ROI VDI 0\.00%/);
assert.match(vesselReport(measured), /0\.00%.*0\.215 ms/);
for(const value of [null, -1, 2, NaN, "0.4"]) {
  const absent = {...measured, vascular_density_index:value};
  updateClinical(absent);
  assert.equal(dom.vascularDensityIndex.textContent, "--");
  assert.equal(dom.frangiRoiMs.textContent, "--");
  assert.doesNotMatch(vesselReport(absent), /0\.00%|0\.215 ms/);
}
''')


class BenchmarkTests(unittest.TestCase):
    def test_sparse_denominator_duplicate_and_negative(self):
        box = [0, 0, 10, 10]
        duplicate = [[1, True, box], [2, True, box]]
        frames = [dict(tracks=duplicate)] * 4
        row = score(frames, {0: box, 2: box, 3: None})
        self.assertEqual((row["matched_frames"], row["false_positives"], row["ttfd_ms"]), (2, 4, 80))
        self.assertEqual(row["fp_per_frame"], 4 / 3)
        self.assertEqual(row["sensitivity"], 1)

    def test_lock_requires_confirmed_contiguous_same_id_and_matched_endpoint(self):
        box = [0, 0, 10, 10]
        frames = [dict(tracks=[[i, c, box]]) for i, c in [(1, True), (2, True), (2, True), (2, False),
                                                            (2, True), (2, True), (2, True), (2, True)]]
        labels = {1: box, 3: box, 6: [15, 15, 25, 25]}
        self.assertIsNone(score(frames, labels)["ttfd_ms"])
        labels[6] = box
        self.assertEqual(score(frames, labels)["ttfd_ms"], 200)
        self.assertIsNone(score(frames, {1: None})["sensitivity"])
        self.assertIsNone(score(frames, {})["fp_per_frame"])

    def test_pooled_counts_and_missing_roi(self):
        box = [0, 0, 10, 10]
        frames = [dict(tracks=[[1, True, box]], vdi=0, ms=.2), dict(tracks=[], vdi=None, ms=None)]
        row = pooled([score(frames, {0: box, 1: box}), score(frames[:1], {0: box})], frames + frames[:1])
        self.assertEqual(row["sensitivity"], 2 / 3)
        self.assertEqual(row["valid_vdi_frames"], 2)
        self.assertEqual(row["vascular_density_index_mean"], 0)
        self.assertIsNone(row["ttfd_ms"])
        self.assertIsNone(vessel_stats(frames[1:])["frangi_roi_ms_mean"])


class TraceabilityTests(unittest.TestCase):
    def test_bidirectional_controls_and_registered_symbols(self):
        doc = (ROOT / "docs/IEC_62304_TRACEABILITY.md").read_text(encoding="utf-8")
        cpp = ROOT / "cpp_engine"
        abi = (cpp / "include/rt_c_api.h").read_text(encoding="utf-8")
        registry = (cpp / "tests/test_cpp_core.cpp").read_text(encoding="utf-8")
        risks, reverse, controls = {}, {}, {}
        for line in doc.splitlines():
            if not re.match(r"^\| [HT]\d", line):
                continue
            cells = [x.strip() for x in line.strip("|").split("|")]
            key = cells[0]
            if key.startswith("H"):
                hazard, detail, control, functions, fields, tests = cells
                self.assertNotIn(hazard, risks)
                controls[hazard] = control.split()[0]
                risks[hazard] = set(tests.split())
                self.assertTrue(detail and risks[hazard] and functions and fields)
                for ref in functions.split():
                    source, symbol = ref.strip("`").split("::", 1)
                    body = (cpp / "src" / source).read_text(encoding="utf-8")
                    self.assertRegex(body, r"\b" + re.escape(symbol) + r"\s*\([^;{}]*\)[^{;]*\{")
                for ref in fields.split():
                    field = re.escape(ref.strip("`"))
                    self.assertRegex(abi, r"\b" + field + r"\s*;")
                    self.assertTrue(hasattr(bridge.RtTelemetryP31, ref.strip("`")))
            else:
                test, ref, hazards, links = cells
                self.assertNotIn(test, reverse)
                source, function = ref.strip("`").split("::")
                body = (cpp / "tests" / source).read_text(encoding="utf-8")
                self.assertRegex(body, rf"\bvoid {function}\(\)\s*\{{")
                self.assertRegex(registry, rf'\{{"[^"]+",\s*{function}\}}')
                reverse[test] = set(hazards.split())
                self.assertEqual(set(links.split()), {controls[h] for h in reverse[test]})
        self.assertEqual(set(risks), {f"H{i:02}" for i in range(1, 10)})
        self.assertEqual(set(reverse), {f"T{i:02}" for i in range(1, 12)})
        self.assertEqual(set(controls.values()), {f"C{i:02}" for i in range(1, 10)})
        self.assertEqual({(h, t) for h, tests in risks.items() for t in tests},
                         {(h, t) for t, hazards in reverse.items() for h in hazards})
