"""AV-31 fixed-frame integration, ABI, exports and archive."""
import csv
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.benchmark_av26 import MODEL, ROOT, engine, start
from experiments.benchmark_av31 import validate
from experiments.igtl_client import connect, decode, receive, wait_clients
from experiments.run_ablation import CPP_CLI, SUMMARY_PATH, read_csv_rows
from experiments.validate_av23 import compare_exports, validate_fhir, validate_sr
import test_av4_web


def highlight_frame():
    frame = np.full((480, 560, 3), (80, 95, 150), dtype=np.uint8)
    cv2.ellipse(frame, (280, 240), (15, 9), 30, 0, 360, (251, 252, 255), -1)
    return frame


def fixture(directory):
    frame = highlight_frame()
    path = directory / "highlight.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (560, 480))
    try:
        if not writer.isOpened():
            raise RuntimeError("FFV1 writer")
        for _ in range(6):
            writer.write(frame)
    finally:
        writer.release()
    return path, int(np.count_nonzero(frame[:, :, 0] == 251))


class SpecularTests(unittest.TestCase):
    def test_p38_prefix_and_idle(self):
        cls = bridge.RtTelemetryP38
        self.assertEqual(ctypes.sizeof(cls), 4144)
        self.assertEqual([getattr(cls, key).offset for key in bridge.AV31_FIELDS], [4128, 4132, 4136])
        for version in range(8, 38):
            parent = getattr(bridge, f"RtTelemetryP{version}")
            for key, _ in parent._fields_:
                self.assertEqual(getattr(parent, key).offset, getattr(cls, key).offset)
        for requested in (True, False):
            with TestClient(create_app(specular_restore=requested)) as client:
                h = client.get("/api/health").json()
                self.assertEqual(h["schema_version"], 38)
                self.assertIs(h["specular_restore"], requested)
                self.assertEqual({k: h[k] for k in bridge.AV31_FIELDS}, bridge.AV31_IDLE)
                self.assertEqual(client.post("/api/config", json={"specular_restore": False}).status_code, 409)
                for invalid in (None, 0, 1, "auto", "ON", []):
                    self.assertEqual(client.post("/api/config", json={"specular_restore": invalid}).status_code, 422)

    def test_hot_switch_packets_and_structured_exports(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp), 0) as core, TestClient(create_app()) as client:
            path, area = fixture(Path(tmp))
            gateway = CompareEngine(case_store=Path(tmp) / "cases.jsonl")
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            start(core, path)
            self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP38)
            self.assertEqual(core._lib.rt_engine_configure_specular_restore(core._handle, 2),
                             bridge.RT_RC_ERR_ARGUMENT)
            self.assertTrue(core.health()["specular_restore"])
            for i, option in enumerate((None, False, "on", "off", True)):
                enabled = i % 2 == 0
                if option is not None:
                    request = client.post("/api/config", json={"specular_restore": option})
                    self.assertEqual(request.status_code, 200)
                    h = request.json()["health"]
                    self.assertIs(h["specular_restore"], enabled)
                    self.assertIs(h["specular_restore_active"], not enabled)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, i)
                stats = core.av31_telemetry()
                self.assertIs(stats["specular_restore_active"], enabled)
                self.assertEqual(stats["specular_restored_pixels"], area if enabled else 0)
                self.assertEqual(stats["specular_restore_ms"] > 0, enabled)
                if not enabled:
                    self.assertEqual(stats, bridge.AV31_IDLE)
                packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                for data in (packet, client.get("/api/health").json()):
                    self.assertEqual(data["schema_version"], 38)
                    self.assertEqual({k: data[k] for k in bridge.AV31_FIELDS}, stats)
                sr = client.get("/api/export/dicom-sr-dcm").content
                fhir = client.get("/api/export/fhir").json()
                expected = core.av23_telemetry() | core.av24_telemetry() | core.av25_telemetry() | stats
                exported = compare_exports(sr, fhir, expected)
                self.assertEqual(exported["specular-restored-pixels"], stats["specular_restored_pixels"])
                self.assertAlmostEqual(exported["specular-restore-ms"], stats["specular_restore_ms"])
                self.assertEqual(exported["specular-restore-active"], int(enabled))
                if i == 0:
                    with self.assertRaises(ValueError):
                        validate_sr(sr.replace(b"SPEC-PIXELS", b"SPEC-INVALID"[:11], 1))
                    obs = next(e["resource"] for e in fhir["entry"] if e["resource"]["id"] == "specular-restore-ms")
                    obs["valueQuantity"]["code"] = "s"
                    with self.assertRaises(ValueError):
                        validate_fhir(fhir)
            core.stop()
            core.start(path)
            self.assertEqual(core.av31_telemetry(), bridge.AV31_IDLE)
            self.assertEqual(core.health()["specular_restored_pixels"], 0)

    def test_igtl_restores_display_and_preserves_raw_view(self):
        with tempfile.TemporaryDirectory() as tmp, engine(Path(tmp)) as core:
            path, area = fixture(Path(tmp))
            original = highlight_frame()
            # Every donor around the highlight has the same background color.
            restored = np.full_like(original, original[0, 0])
            with connect(start(core, path)) as sock:
                wait_clients(core, 1)
                for index, enabled in enumerate((True, False, True)):
                    if index:
                        core.configure_specular_restore(enabled)
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    frame = core.poll_latest_view()
                    self.assertEqual(frame.frame_index, index)
                    rgb, *_ = decode(receive(sock), index)
                    self.assertEqual(core.av31_telemetry()["specular_restored_pixels"], area if enabled else 0)
                    self.assertEqual(bytes(frame.readonly_bytes()), original.tobytes())
                    display = restored if enabled else original
                    self.assertEqual(bytes(rgb), display[:, :, ::-1].tobytes())

    def test_cli_paired_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            path, area = fixture(base)
            args = [CPP_CLI, "--mode", "fifo", "--model", MODEL, "--video", path,
                    "--warmup", "1", "--metrics", base / "frames.csv", "--trace", base / "trace.json",
                    "--case-store", base / "cases.jsonl", "--ep", "cpu", "--threads", "2",
                    "--gpu-preprocess", "cpu", "--latency-target-ms", "5000", "--watchdog-timeout-ms", "5000",
                    "--detect-interval", "1", "--igtl-port", "0", "--specular-restore"]
            for value in ("off", "on", "invalid"):
                run = subprocess.run([*args, value], cwd=base, capture_output=True, timeout=90)
                if value == "invalid":
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(b"--specular-restore", run.stderr + run.stdout)
                    continue
                self.assertEqual(run.returncode, 0, run.stderr[-500:])
                result = json.loads(next(line[5:] for line in run.stdout.splitlines() if line.startswith(b"AV31 ")))
                with (base / "frames.csv").open(encoding="utf-8") as stream:
                    frames = list(csv.DictReader(stream))
                self.assertEqual(len(frames), 6)
                self.assertEqual(result["schema_version"], 38)
                self.assertIs(result["specular_restore_active"], value == "on")
                for row in frames:
                    self.assertEqual(int(row["specular_restore_active"]), int(value == "on"))
                    self.assertEqual(int(row["specular_restored_pixels"]), area if value == "on" else 0)
                    self.assertEqual(float(row["specular_restore_ms"]) > 0, value == "on")

    def test_cockpit_and_offline_states(self):
        test_av4_web.Av4JavascriptTests.run_app(r"""
const active = {specular_restore_active:true, specular_restored_pixels:227, specular_restore_ms:1.2345};
updateClinical(active);
assert.equal(dom.specularRestoredPixels.textContent, "227");
assert.equal(dom.specularRestoreMs.textContent, "1.234 ms");
assert.match(specularReport(active), /Specular Restore.*ON.*227.*1.234 ms/);
for (const pixels of [-1, "9", null, Infinity, 3.5]) {
  assert.equal(specularSnapshot({...active, specular_restored_pixels:pixels}), null);
}
assert.equal(specularReport(null), "");
const off = {specular_restore_active:false,specular_restored_pixels:0,specular_restore_ms:0};
updateClinical(off);
assert.equal(dom.specularRestoreToggle.checked, false);
assert.match(specularReport(off), /OFF/);
assert.match(specularReport({...off,bypass_active:true}), /BYPASS/);
updateClinical(null);
assert.equal(dom.specularRestoredPixels.textContent, "--");
""")

    def test_archive_recomputed(self):
        path = sorted((ROOT / "experiments").glob("av31_*.json"))[-1]
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        saved = [r for r in read_csv_rows(SUMMARY_PATH) if r["source"] == "experiments/" + path.name]
        self.assertEqual(len(saved), 12)
        for row, measured in zip(saved, data["results"], strict=True):
            self.assertEqual({k: row[k] for k in measured}, {k: str(v) for k, v in measured.items()})
        off, on = data["results"][:2]
        self.assertGreater(on["highlight_psnr_db"], off["highlight_psnr_db"])
        self.assertLess(on["frangi_false_pixels"], off["frangi_false_pixels"])
        self.assertEqual(data["results"][-1]["vdi_adjacent_pairs"], 610)
        data["injected"][0][10] += 1
        with self.assertRaises(ValueError):
            validate(data)
