"""AV12 archive integrity: historic strings, full trajectories and hardware evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_ablation as archive


def observation():
    return {"experiment": "av12", "source_clip": "102", "requested_frames": 242,
            "native": {"frames": 242, "adapter": "Test GPU", "width": 560, "height": 480, "side": 416,
                       "cpu_ms": 0.73123456789, "gpu_ms": 1.2, "compute_ms": .18, "upload_ms": .1,
                       "readback_ms": 1.0, "max_abs_error": 5e-8, "sr": 242, "rr": 244, "nack": 242,
                       "rejected": 726, "srtcp_auth_failures": 726, "abr_initial": 1200,
                       "abr_after_invalid": 1200, "abr_after_valid_loss": 750},
            "curve": [{"frame_index": i, "pts_us": i * 40000, "eqi_effective_seconds": i / 25,
                       **dict.fromkeys(archive.AV12_SCORES, i / 4)} for i in range(242)],
            "dicom_eqi": 241 / 4,
            "ui": {"external_requests": 0, "console_errors": 0, "exports_verified": True, "gpu_active": True},
            "boundaries": {"gpu": "Paired observations.", "control": "Controlled reports.", "eqi": "Research only."}}


class Av12ArchiveTests(unittest.TestCase):
    def test_preserves_all_historical_fields_and_full_curve_on_republish(self):
        prior = archive.read_csv_rows(archive.SUMMARY_PATH)[:200]
        self.assertEqual(len(prior), 200)
        prior[0]["independent_observation"] = "0007.12345678900"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "experiments"
            directory.mkdir()
            summary, report, readme = directory / "summary.csv", directory / "report.md", root / "README.md"
            report.write_text("## 23. AV-11\nHistory\n## Engineering Limits\n", encoding="utf-8")
            readme.write_text("### 2.16 AV-11\nHistory\n## 3. 消融实验与传输实测\n", encoding="utf-8")
            source = directory / "av12_fixture.json"
            source.write_text(json.dumps(observation()), encoding="utf-8")
            with patch.multiple(archive, PROJECT_ROOT=root, EXPERIMENTS=directory,
                                SUMMARY_PATH=summary, REPORT_PATH=report):
                archive.write_summary_rows(prior)
                archive.refresh_av12(source)
                rows = archive.read_csv_rows(summary)
                self.assertEqual(len(rows), 203)
                for old, new in zip(prior, rows):
                    self.assertEqual(old, {key: new[key] for key in old})
                self.assertEqual(rows[200]["cpu_ms"], "0.73123456789")
                self.assertEqual(json.loads(rows[202]["eqi_curve"]), [[i * 40000, i / 4] for i in range(242)])
                published = [path.read_bytes() for path in (summary, report, readme)]
                archive.refresh_av12(source)
                self.assertEqual(published, [path.read_bytes() for path in (summary, report, readme)])
                self.assertIn("History", readme.read_text(encoding="utf-8"))

    def test_rejects_fallback_mismatched_exports_and_false_accepts(self):
        for section, key, value in (("native", "adapter", "cpu"), ("native", "max_abs_error", .001),
                                    ("native", "abr_after_invalid", 750), ("native", "abr_after_valid_loss", 1200),
                                    ("native", "rejected", 725), ("ui", "external_requests", 1),
                                    ("ui", "exports_verified", False), ("ui", "gpu_active", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                result = observation()
                result[section][key] = value
                archive.validate_av12(result)
        for key, value in (("frame_index", 9), ("pts_us", 0), ("eqi_score", float("nan")),
                           ("eqi_stability_score", 101), ("eqi_effective_seconds", -1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                result = observation()
                result["curve"][10][key] = value
                archive.validate_av12(result)
        result = observation()
        result["dicom_eqi"] = 0
        with self.assertRaises(ValueError):
            archive.validate_av12(result)
