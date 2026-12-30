"""AV11 publication preserves all197 pre-existing rows and measured field strings."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_ablation as archive


def formal_fixture():
    return {"experiment": "av11", "source_clip": "102", "requested_frames": 242,
        "checks": dict.fromkeys(archive.AV11_REQUIRED_CHECKS, True),
        "native": {"frames": 242, "packets": 800, "plain_bytes": 800000,
            "protected_bytes": 808000, "plain_header_check_mean_us": .0123456789,
            "protect_mean_us": 1.23456789, "unprotect_mean_us": 1.3456789,
            "protect_payload_mbps": 800., "unprotect_payload_mbps": 700., "roundtrip_exact": True},
        "variants": {name: {"decoded_frames": 242, "average_cmaf_kbps": rate} for name, rate in
                     (("high", 1000.), ("low", 250.))},
        "review": {"sei_frames": 175, "decoded_frames": 175, "alignment_pct": 100.,
            "endpoint_ms": 1.23456789, "endpoint_bytes": 123456, "console_errors": 0,
            "external_requests": 0, "seek_observations": [{"nontransparent_pixels": 200, "frame_pts": 1.2},
                {"nontransparent_pixels": 300, "frame_pts": 2.4}], "playback": {"time": 2.8}},
        "boundaries": {"srtp": "Packet service, not network throughput.", "hls": "Local collected media, not WAN.",
                       "review": "Real saved-clip denominator, not all source frames."}}


class Av11ArchiveTests(unittest.TestCase):
    @contextmanager
    def publication(self):
        historical = archive.read_csv_rows(archive.SUMMARY_PATH)[:197]
        self.assertEqual(len(historical), 197)
        historical[0]["future_measurement"] = "0001.2345678900"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiments = root / "experiments"
            experiments.mkdir()
            summary, report, readme = experiments / "summary.csv", experiments / "report.md", root / "README.md"
            report.write_text("## 22. AV-10\nHistorical report\n## Engineering Limits\nLimits\n", encoding="utf-8")
            readme.write_text("### 2.15 AV-10\nHistorical readme\n## 3. 消融实验与传输实测\nTail\n", encoding="utf-8")
            with patch.multiple(archive, PROJECT_ROOT=root, EXPERIMENTS=experiments,
                                SUMMARY_PATH=summary, REPORT_PATH=report):
                archive.write_summary_rows(historical)
                yield experiments / "av11_fixture.json", summary, report, readme, archive.read_csv_rows(summary)

    def test_preservation_full_precision_idempotence_and_distinct_archives(self):
        with self.publication() as (source, summary, report, readme, historical):
            source.write_text(json.dumps(formal_fixture()), encoding="utf-8")
            archive.refresh_av11(source)
            rows = archive.read_csv_rows(summary)
            self.assertEqual(len(rows), 200)
            for old, new in zip(historical, rows):
                self.assertEqual(old, {key: new[key] for key in old})
            self.assertEqual(rows[197]["protect_mean_us"], "1.23456789")
            self.assertEqual(rows[0]["future_measurement"], "0001.2345678900")
            first = tuple(path.read_bytes() for path in (summary, report, readme))
            archive.refresh_av11(source)
            self.assertEqual(first, tuple(path.read_bytes() for path in (summary, report, readme)))
            second = source.with_name("av11_second.json")
            second.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            archive.refresh_av11(second)
            self.assertEqual(len(archive.read_csv_rows(summary)), 203)
            self.assertEqual(report.read_text(encoding="utf-8").count("## 23. AV-11"), 1)
            self.assertIn("Historical report", report.read_text(encoding="utf-8"))
            self.assertIn("Historical readme", readme.read_text(encoding="utf-8"))

    def test_incomplete_failed_and_unmeasured_archives_never_publish(self):
        with self.publication() as (source, summary, report, readme, _):
            initial = tuple(path.read_bytes() for path in (summary, report, readme))
            cases = []
            for name, value in (("requested_frames", 16), ("smoke_only_no_archive", True), ("source_clip", "101")):
                fixture = formal_fixture()
                fixture[name] = value
                cases.append(fixture)
            for name in archive.AV11_REQUIRED_CHECKS:
                fixture = formal_fixture()
                fixture["checks"][name] = False
                cases.append(fixture)
            for section, name, value in (("native", "frames", 241), ("native", "packets", 0),
                    ("review", "decoded_frames", 174), ("review", "alignment_pct", 99),
                    ("review", "console_errors", 1), ("review", "seek_observations", [])):
                fixture = formal_fixture()
                fixture[section][name] = value
                cases.append(fixture)
            fixture = deepcopy(formal_fixture())
            fixture["variants"]["low"]["average_cmaf_kbps"] = 1001
            cases.append(fixture)
            for fixture in cases:
                source.write_text(json.dumps(fixture), encoding="utf-8")
                with self.assertRaises(ValueError):
                    archive.refresh_av11(source)
                self.assertEqual(initial, tuple(path.read_bytes() for path in (summary, report, readme)))


if __name__ == "__main__":
    unittest.main()
