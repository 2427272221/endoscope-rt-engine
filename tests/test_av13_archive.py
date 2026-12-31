"""AV13 publication checks independent of the GPU, DLL and local media."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_ablation as archive


def observation():
    stages = ("decode", "preprocess", "infer", "track", "osd", "encode", "e2e")
    latency = {name: {"p50": i + .123456789, "p95": i + .9, "p99": i + .987654321}
               for i, name in enumerate(stages)}
    return {
        "experiment": "av13", "source_clip": "102", "requested_frames": 242,
        "native": {"adapter": "Test GPU", "gpu_transfer_mode": "D3D11-AsyncPingPong", "frames": 242,
                   "sync_ms": 4., "async_ms": 2., "historical_av12_ms": 4.202, "max_abs_error": 1e-6,
                   "sync_fps": 250., "async_fps": 500., "paired_speedup": 2., "vs_av12_speedup": 2.101},
        "pipeline": {"schema_version": 20, "frames_captured": 242, "frames_inferred": 242,
                     "gpu_transfer_mode": "D3D11-AsyncPingPong", "latency_ms": latency,
                     "effective_fps": 29.7123, "active_case_id": "CASE-B", "total_cases_count": 2},
        "cases": {"owner_case_id": "CASE-A", "active_case_id": "CASE-B", "total_cases_count": 2,
                  "restored": True, "clips_saved_count": 2, "decoded_h264_frames": 175,
                  "decoded_audio_samples": 336000, "keyframe_count": 1, "dicom_bytes": 807212,
                  "dicom_sha256": "ab" * 32, "session_eqi_score": 77.50001, "eqi_score": 77.5},
    }


class Av13ArchiveTests(unittest.TestCase):
    def test_publish_once_preserves_every_pre_av13_field_and_all_21_quantiles(self):
        prior = archive.read_csv_rows(archive.SUMMARY_PATH)[:203]
        self.assertEqual(len(prior), 203)
        prior[0]["independent_measurement"] = "000123.456789012345"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "experiments"
            directory.mkdir()
            summary, report, readme = directory / "summary.csv", directory / "report.md", root / "README.md"
            report.write_text("## 24. AV-12\nHistory\n## Engineering Limits\n", encoding="utf-8")
            readme.write_text("### 2.17 AV-12\nHistory\n## 3. 消融实验与传输实测\n", encoding="utf-8")
            result = observation()
            source = directory / "av13_fixture.json"
            source.write_text(json.dumps(result), encoding="utf-8")
            with patch.multiple(archive, PROJECT_ROOT=root, EXPERIMENTS=directory, SUMMARY_PATH=summary,
                                REPORT_PATH=report), patch.object(sys, "argv", ["run_ablation.py", "--av13-archive", str(source)]):
                archive.write_summary_rows(prior)
                archive.main()
                rows = archive.read_csv_rows(summary)
                self.assertEqual(len(rows), 206)
                for old, new in zip(prior, rows):
                    self.assertEqual(old, {key: new[key] for key in old})
                gpu, cases, pipeline = rows[-3:]
                self.assertEqual(gpu["vs_av12_speedup"], "2.101")
                self.assertEqual(cases["dicom_bytes"], "807212")
                for stage, values in result["pipeline"]["latency_ms"].items():
                    for percentile, value in values.items():
                        self.assertEqual(pipeline[f"{percentile}_{stage}_ms"], str(value))
                published = [path.read_bytes() for path in (summary, report, readme)]
                archive.main()
                self.assertEqual(published, [path.read_bytes() for path in (summary, report, readme)])
                for path in (report, readme):
                    document = path.read_text(encoding="utf-8")
                    self.assertIn("History", document)
                    self.assertIn("| encode | 5.123457 | 5.900000 | 5.987654 |", document)
                second = source.with_name("av13_second.json")
                second.write_bytes(source.read_bytes())
                archive.refresh_av13(second)
                self.assertEqual(len(archive.read_csv_rows(summary)), 209)
                self.assertEqual(report.read_text(encoding="utf-8").count("## 25. AV-13"), 1)
                published = [path.read_bytes() for path in (summary, report, readme)]
                del result["pipeline"]["latency_ms"]["encode"]
                source.write_text(json.dumps(result), encoding="utf-8")
                with self.assertRaises(ValueError):
                    archive.main()
                self.assertEqual(published, [path.read_bytes() for path in (summary, report, readme)])

    def test_rejects_partial_runs_bad_ratios_and_inconsistent_recovery(self):
        for section, key, value in (
                ("native", "frames", 241), ("native", "gpu_transfer_mode", "D3D11-Sync"), ("native", "adapter", "cpu"),
                ("native", "max_abs_error", .001), ("native", "async_ms", float("nan")), ("native", "sync_ms", 0),
                ("native", "historical_av12_ms", 4.), ("native", "paired_speedup", 2.101), ("native", "async_fps", 0),
                ("pipeline", "schema_version", 19), ("pipeline", "frames_inferred", 241),
                ("pipeline", "active_case_id", "CASE-A"), ("pipeline", "gpu_transfer_mode", "CPU-AVX2"),
                ("cases", "owner_case_id", "CASE-B"), ("cases", "total_cases_count", 1), ("cases", "restored", False),
                ("cases", "decoded_h264_frames", 0), ("cases", "decoded_audio_samples", 0), ("cases", "clips_saved_count", 0),
                ("cases", "keyframe_count", 0), ("cases", "dicom_bytes", 0), ("cases", "eqi_score", 50)):
            result = observation()
            result[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(ValueError):
                archive.validate_av13(result)

    def test_rejects_missing_nonpositive_nonfinite_and_unordered_percentiles(self):
        for sample in ({"p50": 1, "p95": 2}, {"p50": 0, "p95": 1, "p99": 2},
                       {"p50": 1, "p95": 2, "p99": float("inf")}, {"p50": 1, "p95": 3, "p99": 2}):
            result = observation()
            result["pipeline"]["latency_ms"]["osd"] = sample
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                archive.validate_av13(result)
