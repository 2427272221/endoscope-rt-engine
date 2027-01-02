"""P30 ABI, local clinical exports, health and cockpit checks."""
import copy
import ctypes
import struct
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av21 import MODEL, ROOT, VIDEO
from experiments.validate_av23 import compare_exports, validate_fhir, validate_sr
import test_av4_web


class P30Tests(unittest.TestCase):
    def test_legacy_sizes_and_prefix_offsets(self):
        sizes = [768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032,
                 2272, 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560]
        for version, size in enumerate(sizes, 8):
            cls = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(cls), size, version)
            self.assertTrue(issubclass(bridge.RtTelemetryP30, cls))
            for field, _ in cls._fields_:
                self.assertEqual(getattr(bridge.RtTelemetryP30, field).offset, getattr(cls, field).offset)
        self.assertEqual([getattr(bridge.RtTelemetryP30, f).offset for f in bridge.AV23_FIELDS],
                         [2528, 2532, 2536, 2544, 2552])

    def test_idle_has_no_export(self):
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], 41)
            self.assertEqual({k: health[k] for k in bridge.AV23_FIELDS}, bridge.RtTelemetryP30().av23_dict())
            for path in ("export/dicom-sr-dcm", "export/fhir", "audit/verify"):
                r = client.get("/api/" + path)
                self.assertEqual(r.status_code, 409)
                self.assertEqual(r.headers["cache-control"], "no-store")

    def test_cockpit_interlock_and_missing_measurements(self):
        test_av4_web.Av4JavascriptTests.run_app(r'''
updateClinical({clinical_interlock_active:1, audit_chain_length:7, lesion_area_mm2:9.3,
                lesion_diameter_mm:3.44, lesion_irregularity_index:0});
assert.equal(dom.interlockAlert.hidden,false);
assert.equal(dom.interlockState.textContent,"AI 受限");
assert.equal(dom.lesionDiameter.textContent,"3.44 mm");
assert.equal(dom.lesionArea.textContent,"9.30 mm²");
assert.equal(dom.lesionIrregularity.textContent,"0.000");
assert.equal(dom.dicomBinaryBtn.disabled,false);
updateClinical({clinical_interlock_active:false,lesion_area_mm2:0,lesion_diameter_mm:0,lesion_irregularity_index:0});
assert.equal(dom.interlockAlert.hidden,true);
for(const key of ['lesionDiameter','lesionArea','lesionIrregularity'])assert.equal(dom[key].textContent,'--');
assert.equal(dom.fhirBtn.disabled,true);
assert.equal(dom.auditVerifyBtn.disabled,true);
assert.equal(clinicalSnapshot({lesion_area_mm2:NaN,lesion_diameter_mm:3}).lesion_diameter_mm,null);
assert.equal(clinicalSnapshot({lesion_area_mm2:1,lesion_diameter_mm:3,lesion_irregularity_index:2}).lesion_irregularity_index,null);
''')


class ClinicalExports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(dir=ROOT, prefix="av23-test-")
        cls.addClassCleanup(temp.cleanup)
        store = Path(temp.name) / "cases.jsonl"
        gateway = CompareEngine(case_store=store)
        cls.samples = {}
        with bridge.CppCoreEngine.create(MODEL, 560, 480, ep="cpu", threads=2, gpu_preprocess="cpu",
                render_annotations=False, async_media=False, audio_source="off", stream_codec="mjpeg",
                detect_interval=1, latency_target_ms=1000, case_store=store) as core, TestClient(create_app(case_store=store)) as client:
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            for bad in ((0, 500, 280, 240, 0, 0, 30), (500, 500, 280, 240, float("nan"), 0, 30)):
                try:
                    core.configure_camera_intrinsics(*bad)
                except ValueError:
                    continue
                raise AssertionError("invalid camera accepted")
            core.configure_camera_intrinsics(500, 500, 280, 240, -.08, .01, 30)
            core.configure_watchdog(1000, 0)
            core.start(VIDEO)
            for index in range(242):
                if core.step() != bridge.RT_RC_OK or core.poll_latest_view().frame_index != index:
                    raise AssertionError(f"missing source frame {index}")
                telemetry = core.av23_telemetry() | core.av24_telemetry() | core.av25_telemetry()
                measured = telemetry["lesion_area_mm2"] > 0
                if measured in cls.samples:
                    continue
                packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                health = client.get("/api/health").json()
                sr = client.get("/api/export/dicom-sr-dcm")
                fhir = client.get("/api/export/fhir")
                audit = client.get("/api/audit/verify")
                cls.samples[measured] = telemetry, sr, fhir, audit, packet, health
                if len(cls.samples) == 2:
                    break
            if len(cls.samples) != 2:
                raise AssertionError("expected a missing and a measured frame")

    def test_same_frame_telemetry_and_audit(self):
        for telemetry, sr, fhir, audit, packet, health in self.samples.values():
            for response, mime in ((sr, "application/dicom"), (fhir, "application/fhir+json"),
                                   (audit, "application/json")):
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], mime)
                self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertIn(".dcm", sr.headers["content-disposition"])
            self.assertIn(".json", fhir.headers["content-disposition"])
            for source in (packet, health):
                self.assertEqual(source["schema_version"], 41)
                for key, value in telemetry.items():
                    if isinstance(value, list):
                        self.assertEqual(source[key], value)
                    elif value is None:
                        self.assertIsNone(source[key])
                    else:
                        self.assertAlmostEqual(source[key], value, places=5, msg=key)
            result = audit.json()
            self.assertIs(result["valid"], True)
            self.assertEqual(result["chain_length"], telemetry["audit_chain_length"] + 2)
            self.assertRegex(result["head_hash"], "^[a-f0-9]{64}$")

    def test_tid1500_and_fhir_match_p32(self):
        for measured, (telemetry, sr, fhir, *_) in self.samples.items():
            values = compare_exports(sr.content, fhir.json(), telemetry)
            self.assertEqual(len(values), 7 if measured else 3)
            self.assertEqual("vascular-density-index" in values, measured)

    def test_strict_binary_rejection(self):
        for measured, (_, sr, *_) in self.samples.items():
            raw = sr.content
            item = raw.index(b"\xfe\xff\x00\xe0")
            # 随机 UID 也可能含有 1500。精确定位模板标识符 (0040,DB00) 的 CS 值。
            tid = struct.pack("<HH2sH", 0x0040, 0xdb00, b"CS", 4)
            self.assertEqual(raw.count(tid + b"1500"), 1)
            corrupt = [raw[:-1], raw + b"\0\0", raw[:140] + bytes(4) + raw[144:],
                       raw[:item+4] + struct.pack("<I", 0xfffffffe) + raw[item+8:],
                       raw.replace(tid + b"1500", tid + b"1509", 1), raw.replace(b"DICM", b"DCIM", 1),
                       raw.replace(b"LESION-COUNT", b"LESION-ERROR", 1),
                       raw.replace(b"LESION-RESCUE", b"LESION-FAILED", 1)]
            if measured:
                corrupt.extend([raw.replace(b"UCUM", b"FAKE", 1), raw.replace(b"mm2 ", b"cm2 ", 1),
                                raw.replace(b"\x40\0\x0a\xa3DS", b"\x40\0\x0a\xa3LO", 1)])
            else:
                corrupt.append(raw.replace(b"No quantitative", b"XX quantitative", 1))
            for index, sample in enumerate(corrupt):
                with self.subTest(measured=measured, corruption=index):
                    self.assertNotEqual(sample, raw)
                    with self.assertRaises(ValueError):
                        validate_sr(sample)

    def test_r4_rejects_dangling_or_mixed_values(self):
        for _, _, fhir, *_ in self.samples.values():
            bundle = fhir.json()
            broken = copy.deepcopy(bundle)
            broken["entry"][0]["resource"]["result"][1]["reference"] = "urn:oid:2.25.1"
            with self.assertRaises(ValueError):
                validate_fhir(broken)
            obs = bundle["entry"][1]["resource"]
            obs["dataAbsentReason"] = {}
            obs["valueQuantity"] = {"value": 0}
            with self.assertRaises(ValueError):
                validate_fhir(bundle)
