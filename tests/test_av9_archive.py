"""AV9 archival publication preserves historical values and remains idempotent."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_ablation as archive


class Av9ArchiveTests(unittest.TestCase):
    def test_formal_publication_preserves_188_historical_rows_and_republication(self):
        historical = archive.read_csv_rows(archive.SUMMARY_PATH)[:188]
        self.assertEqual(len(historical), 188)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiments = root / "experiments"
            experiments.mkdir()
            summary, report = experiments / "summary.csv", experiments / "report.md"
            readme = root / "README.md"
            report.write_text("## 20. AV-8\nHistorical report\n## 21. AV-9\nOld\n## 23. AV-11\nLater report\n## Engineering Limits\nLimits\n", encoding="utf-8")
            readme.write_text("### 2.13 AV-8\nHistorical readme\n### 2.14 AV-9\nOld\n### 2.16 AV-11\nLater readme\n## 3. 消融实验与传输实测\nOriginal\n", encoding="utf-8")
            source = experiments / "av9_fixture.json"
            result = {
                "experiment": "av9", "source_clip": "102", "requested_frames": 242,
                "checks": {"fixture_completed": True},
                "browser": {"browser": "Fixture Chromium", "frames": 242, "exact_frame_sei_matches": 242,
                            "submission_to_output_mean_ms": 1.25, "submission_to_output_p95_ms": 2.5,
                            "submission_to_output_max_ms": 5.0,
                            "console_errors": 0, "external_requests": 0,
                            "stats": {"fallbackCount": 0, "decoderErrors": 0}},
                "native": {"avc_codec_string": "avc1.42c01f",
                           "rtsp": {"deliberately_discarded_packets": 9, "byte_exact_recovered_packets": 9,
                                    "exact_recovery_rate": 1.0, "timeout_config_sec": 1,
                                    "idle_response_to_reap_ms": 1005.0},
                           "shm": {"published_frames": 242, "byte_exact_frames": 242,
                                   "snapshot_mean_us": 100.0, "snapshot_p95_us": 110.0,
                                   "read_payload_mib_per_second": 1234.0}},
                "shm_publish": {"publish_mean_us": 80.0, "publish_p95_us": 90.0,
                                "publish_payload_mib_per_second": 2000.0},
                "boundaries": {name: "Fixture measurement boundary" for name in ("source", "browser", "rtsp", "shm")},
            }
            source.write_text(json.dumps(result), encoding="utf-8")
            with patch.multiple(archive, PROJECT_ROOT=root, EXPERIMENTS=experiments,
                                SUMMARY_PATH=summary, REPORT_PATH=report):
                archive.write_summary_rows(historical)
                archive.refresh_av9(source)
                rows = archive.read_csv_rows(summary)
                self.assertEqual(len(rows), 192)
                for before, after in zip(historical, rows):
                    self.assertEqual(before, {key: after[key] for key in before})
                snapshot = (summary.read_bytes(), report.read_bytes(), readme.read_bytes())
                archive.refresh_av9(source)
                self.assertEqual(snapshot, (summary.read_bytes(), report.read_bytes(), readme.read_bytes()))
                self.assertIn("Historical report", report.read_text(encoding="utf-8"))
                self.assertIn("Historical readme", readme.read_text(encoding="utf-8"))
                self.assertIn("## 23. AV-11\nLater report", report.read_text(encoding="utf-8"))
                self.assertIn("### 2.16 AV-11\nLater readme", readme.read_text(encoding="utf-8"))
                result["checks"]["fixture_completed"] = False
                source.write_text(json.dumps(result), encoding="utf-8")
                with self.assertRaises(ValueError):
                    archive.refresh_av9(source)
                self.assertEqual(snapshot[0], summary.read_bytes())


if __name__ == "__main__":
    unittest.main()
