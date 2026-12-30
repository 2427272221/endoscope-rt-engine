"""AV10 publication regression: historical values, full cold data and idempotence."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_ablation as archive
from experiments.benchmark_av10 import framehashes


def formal_fixture():
    samples = [{"frame_index": index, "pts_us": index * 40000,
                "submission_to_output_ms": (814.9, 780.125, 740.25, 700.5)[index] if index < 4 else 1.23456789,
                "exact_frame_sei_match": True} for index in range(242)]
    return {
        "experiment": "av10", "source_clip": "102", "requested_frames": 242,
        "checks": dict.fromkeys(archive.AV10_REQUIRED_CHECKS, True),
        "native": {"cold_start_first_frame_ms": 42.123456789},
        "browser": {"browser": "Fixture Chromium", "frames": 242,
                    "exact_frame_sei_matches": 242, "samples": samples,
                    "submission_to_output_mean_ms": 13.744838,
                    "submission_to_output_p95_ms": 1.23456789,
                    "submission_to_output_max_ms": 814.9,
                    "first_frame_ms": 814.9, "first_four_ms": [814.9, 780.125, 740.25, 700.5],
                    "first_four_max_ms": 814.9, "av9_historical_cold_max_ms": 814.9,
                    "max_minus_av9_historical_ms": 0.0, "console_errors": 0, "external_requests": 0,
                    "stats": {"fallbackCount": 0, "decoderErrors": 0},
                    "delivery": "Fixture source-PTS pacing, terminal flush only",
                    "actual_ui": {"first_frame_output_ms": 30.123456789, "first_four_output_max_ms": 31.123456789,
                                  "boundary": "Second decoder in same browser; not fresh-process cold start"},
                    "hls": {"decoded_frames": 242,
                            "segments": [{"name": "seg_0.m4s", "bytes": 100, "sha256": "fixture0"},
                                         {"name": "seg_1.m4s", "bytes": 200, "sha256": "fixture1"}],
                            "continuous_pts": True, "assembled_byte_exact_decode_match": True,
                            "wall_ms": 10000.123456},
                    "clips": {"filename": "event_fixture.mp4", "full_bytes": 123456,
                              "full_elapsed_ms": 1.123456789, "full_sha256": "fixture",
                              "exact_native_file": True,
                              "ranges": [{"case": "first_0_1023", "status": 206, "exact_bytes": True,
                                          "elapsed_ms": 0.123456789}, {"case": "unsatisfiable", "status": 416}],
                              "traversals": [{"status": 404}], "metadata": {"available": True, "track_ids": [7]}},
                    "drawer": {"seek_target_seconds": 2.25, "playback_start_seconds": 2.25,
                               "playback_end_seconds": 2.5, "decoded_frames_before": 1,
                               "decoded_frames_after": 7, "metadata_text": '{"filename":"event_fixture.mp4","track_ids":[7]}',
                               "media_error": 0}},
        "enhancement": {"modes": {"off": {"frames": 242, "step": {"mean_ms": 10.123456789}},
                                   "on": {"frames": 242, "step": {"mean_ms": 11.123456789}}},
                        "on_minus_off_step_mean_ms": 1.0, "off_over_on_step_mean_ratio": .910099876,
                        "paired_pixel_samples": [{"frame_index": 0, "mean_absolute_channel_error": 2.123456,
                                                 "changed_pixel_pct": 12.345678, "psnr_db": 31.234567,
                                                 "red_minus_green_stddev_off": 7.25,
                                                 "red_minus_green_stddev_on": 9.125},
                                                {"frame_index": 241, "mean_absolute_channel_error": 0.0,
                                                 "changed_pixel_pct": 0.0, "psnr_db": None,
                                                 "red_minus_green_stddev_off": 0.0,
                                                 "red_minus_green_stddev_on": 0.0}]},
        "boundaries": {name: "Fixture measured boundary; no GPU / clinical assertion"
                       for name in ("source", "browser", "hls", "clips", "enhancement")},
    }


class FramehashTimestampTests(unittest.TestCase):
    def test_equivalent_http_and_file_timebases_compare_by_media_time(self):
        http = b"#tb 0: 1/50\n0, 0, 0, 2, 12, abc\n0, 2, 2, 2, 12, def\n"
        file = b"#tb 0: 1/25\n0, 0, 0, 1, 12, abc\n0, 1, 1, 1, 12, def\n"
        self.assertEqual(framehashes(http), framehashes(file))
        self.assertEqual(framehashes(http)[1]["pts"], 40000)
        for invalid in (b"0, 0, 0, 1, 12, abc\n", file.replace(b"1/25", b"1/0"),
                        file.replace(b"0, 1, 1, 1", b"0, 2, 2, 1")):
            with self.subTest(data=invalid), self.assertRaises(AssertionError):
                framehashes(invalid)

    def test_source_cadence_does_not_depend_on_guessed_rawvideo_packet_duration(self):
        # Real media PTS is contiguous even when nominal rawvideo packet duration
        # was estimated differently by the live demuxer's encoder path.
        valid = b"#tb 0: 1/1000000\n0, 0, 0, 20000, 12, abc\n0, 40000, 40000, 20000, 12, def\n"
        self.assertEqual([item["pts"] for item in framehashes(valid)], [0, 40000])
        # A missing40ms source frame cannot be excused by an80ms packet duration.
        gap = b"#tb 0: 1/1000000\n0, 0, 0, 80000, 12, abc\n0, 80000, 80000, 80000, 12, def\n"
        with self.assertRaisesRegex(AssertionError, "missing / duplicated frame PTS"):
            framehashes(gap)


class Av10ArchiveTests(unittest.TestCase):
    @contextmanager
    def publication(self):
        historical = archive.read_csv_rows(archive.SUMMARY_PATH)[:192]
        self.assertEqual(len(historical), 192)
        # A future independent archive can introduce columns not in SUMMARY_FIELDS.
        # These strings must survive publishing too, with leading zeros intact.
        historical[0]["future_independent_measurement"] = "0001.23000000"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiments = root / "experiments"
            experiments.mkdir()
            summary, report, readme = experiments / "summary.csv", experiments / "report.md", root / "README.md"
            report.write_text("## 21. AV-9\nHistorical report exact\n## Engineering Limits\nOriginal limits\n", encoding="utf-8")
            readme.write_text("### 2.14 AV-9\nHistorical readme exact\n## 3. 消融实验与传输实测\nOriginal tail\n", encoding="utf-8")
            source = experiments / "av10_fixture.json"
            with patch.multiple(archive, PROJECT_ROOT=root, EXPERIMENTS=experiments,
                                SUMMARY_PATH=summary, REPORT_PATH=report):
                archive.write_summary_rows(historical)
                # Capture what actually exists on disk: absent fields serialize as
                # empty CSV cells, but every original populated string is exact.
                before = archive.read_csv_rows(summary)
                yield source, summary, report, readme, before

    def test_preserves_all_192_rows_and_every_field_string_with_cold_samples(self):
        with self.publication() as (source, summary, report, readme, historical):
            fixture = formal_fixture()
            source.write_text(json.dumps(fixture), encoding="utf-8")
            archive.refresh_av10(source)
            rows = archive.read_csv_rows(summary)
            self.assertEqual(len(rows), 197)
            for before, after in zip(historical, rows):
                self.assertEqual(before, {key: after[key] for key in before})
            self.assertEqual(rows[0]["future_independent_measurement"], "0001.23000000")
            added = rows[192:]
            self.assertEqual({row["experiment"] for row in added}, {"av10"})
            decoder = next(row for row in added if row["scope"] == "browser-native-decoder")
            self.assertEqual(json.loads(decoder["all_frame_samples"]), fixture["browser"]["samples"])
            self.assertEqual(json.loads(decoder["first_four_ms"]), [814.9, 780.125, 740.25, 700.5])
            self.assertEqual(decoder["submission_to_output_p95_ms"], "1.23456789")
            self.assertEqual(decoder["submission_to_output_max_ms"], "814.9")
            clips = next(row for row in added if row["scope"] == "dvr-download-and-traversal")
            self.assertEqual(json.loads(clips["range_observations"]), fixture["browser"]["clips"]["ranges"])
            self.assertIn("Historical report exact", report.read_text(encoding="utf-8"))
            self.assertIn("Historical readme exact", readme.read_text(encoding="utf-8"))
            self.assertIn("not an apples-to-apples", report.read_text(encoding="utf-8"))
            self.assertIn("814.900", report.read_text(encoding="utf-8"))

    def test_same_archive_is_byte_idempotent_and_distinct_archive_keeps_both(self):
        with self.publication() as (source, summary, report, readme, historical):
            source.write_text(json.dumps(formal_fixture()), encoding="utf-8")
            archive.refresh_av10(source)
            first = tuple(path.read_bytes() for path in (summary, report, readme))
            archive.refresh_av10(source.parent / "." / source.name)
            self.assertEqual(first, tuple(path.read_bytes() for path in (summary, report, readme)))
            second_source = source.with_name("av10_second_real_run.json")
            second_fixture = formal_fixture()
            second_fixture["browser"]["first_frame_ms"] = 815.123456
            second_source.write_text(json.dumps(second_fixture), encoding="utf-8")
            archive.refresh_av10(second_source)
            rows = archive.read_csv_rows(summary)
            self.assertEqual(len(rows), 202)
            self.assertEqual(len({row["source"] for row in rows[192:]}), 2)
            for before, after in zip(historical, rows):
                self.assertEqual(before, {key: after[key] for key in before})
            second = tuple(path.read_bytes() for path in (summary, report, readme))
            archive.refresh_av10(second_source)
            self.assertEqual(second, tuple(path.read_bytes() for path in (summary, report, readme)))
            self.assertEqual(report.read_text(encoding="utf-8").count("## 22. AV-10"), 1)

    def test_smoke_failed_missing_check_or_partial_data_never_publishes(self):
        with self.publication() as (source, summary, report, readme, _):
            unchanged = tuple(path.read_bytes() for path in (summary, report, readme))
            cases = []
            for key, value in (("requested_frames", 16), ("smoke_only_no_archive", True),
                               ("experiment", "av9"), ("source_clip", "101")):
                result = formal_fixture()
                result[key] = value
                cases.append(result)
            for value in (False, 1, "true"):
                result = formal_fixture()
                result["checks"]["native_drawer_seek_and_play"] = value
                cases.append(result)
            result = formal_fixture()
            del result["checks"]["independent_http_hls_all_frames_continuous"]
            cases.append(result)
            for key in ("samples", "first_four_ms"):
                result = deepcopy(formal_fixture())
                result["browser"][key].pop()
                cases.append(result)
            result = formal_fixture()
            result["browser"]["hls"]["decoded_frames"] = 241
            cases.append(result)
            result = formal_fixture()
            result["enhancement"]["modes"]["on"]["frames"] = 4
            cases.append(result)
            for index, result in enumerate(cases):
                with self.subTest(case=index):
                    source.write_text(json.dumps(result), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        archive.refresh_av10(source)
                    self.assertEqual(unchanged, tuple(path.read_bytes() for path in (summary, report, readme)))


if __name__ == "__main__":
    unittest.main()
