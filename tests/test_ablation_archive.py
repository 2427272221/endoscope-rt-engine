"""Exercise archive preservation without decoding video or running inference."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_ablation as ab


class ArchivePreservationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        directory = Path(self.temp.name)
        self.summary = directory / "summary.csv"
        self.report = directory / "report.md"
        self.summary.write_bytes(ab.SUMMARY_PATH.read_bytes())
        # A separately collected AV-1 record must survive every rerun entry point,
        # including values whose precision exceeds the scheduling formatter.
        rows = ab.read_csv_rows(self.summary)
        self.legacy = [dict(row) for row in rows]
        rows.append({"experiment": "av1", "variant": "archive sentinel",
                     "avg_media_decode_ms": "0.0123456789012345", "hw_decode_active": "0",
                     "truncated_decoded_frames": "", "limitations": "unknown is not zero"})
        rows.append({"experiment": "av2", "variant": "stream sentinel",
                     "stream_bitrate_kbps": "640.1234567890123", "sei_aligned_frames": "242",
                     "rtp_packets_packetized": "731", "limitations": "packetized is not transmitted"})
        rows.append({"experiment": "av3", "variant": "audio sentinel",
                     "av_sync_abs_p95_ms": "0.0123456789012345", "audio_samples": "464640",
                     "audio_backend_label": "synthetic", "audio_decoded_samples": "",
                     "limitations": "sample clock replay is not hardware drift validation"})
        rows.append({"experiment": "av4", "variant": "SC sentinel",
                     "osd_compose_mean_ms": "0.0123456789012345", "dicom_bytes": "1234",
                     "clock_domain": "FILE_PTS", "limitations": "SC is not a structured report"})
        rows.append({"experiment": "av5", "variant": "native P12 sentinel",
                     "osd_historical_mean_ratio": "7.364917769012345",
                     "rtp_packets_received": "731", "rtp_payload_matched_frames": "242",
                     "pip_predicate_coverage_pct": "98.7603305785124",
                     "ffmpeg_rtp_decoded_frames": "", "vad_noise_markers": "0",
                     "limitations": "historical ratio is not a controlled paired speedup"})
        rows.append({"experiment": "av7", "variant": "native P14 sentinel",
                     "color_convert_mean_ms": "0.0123456789012345", "log_dropped_entries": "0",
                     "rtsp_active_sessions": "1", "limitations": "historical precision survives reruns"})
        with patch.object(ab, "SUMMARY_PATH", self.summary):
            ab.write_summary_rows(rows)
        self.original_report = ab.REPORT_PATH.read_text(encoding="utf8")
        self.report.write_text(self.original_report, encoding="utf8")
        self.archived = [row for row in ab.read_csv_rows(self.summary)
                         if row["experiment"] in {"p7", "av1", "av2", "av3", "av4", "av5", "av6", "av7", "architecture"}]
        self.assertTrue(self.archived, "The fixture must contain the P7 archive")
        sentinel = next(row for row in self.archived if row["variant"] == "native P12 sentinel")
        self.assertEqual(sentinel["osd_historical_mean_ratio"], "7.364917769012345")
        self.assertEqual(sentinel["pip_predicate_coverage_pct"], "98.7603305785124")
        self.assertEqual(sentinel["ffmpeg_rtp_decoded_frames"], "")
        self.assertEqual(sentinel["vad_noise_markers"], "0")
        self.tail = self.original_report.split("## 11. P7", 1)[1].split("## Engineering Limits", 1)[0]
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(ab, "SUMMARY_PATH", self.summary))
        self.stack.enter_context(patch.object(ab, "REPORT_PATH", self.report))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def assert_archive_preserved(self):
        rows = [row for row in ab.read_csv_rows(self.summary)
                if row["experiment"] in {"p7", "av1", "av2", "av3", "av4", "av5", "av6", "av7", "architecture"}]
        self.assertEqual(rows, self.archived)
        report = self.report.read_text(encoding="utf8")
        self.assertEqual(report.count("## 11. P7"), 1)
        self.assertEqual(report.split("## 11. P7", 1)[1].split("## Engineering Limits", 1)[0], self.tail)

    def test_legacy_rows_keep_all_field_values_after_repeated_archive_writes(self):
        # The pre-AV5 archive has 167 rows; compare every original field rather
        # than hard-coding a row count that grows with separately collected runs.
        for _ in range(2):
            ab.write_summary_rows(ab.read_csv_rows(self.summary))
        current = ab.read_csv_rows(self.summary)
        self.assertEqual([{key: row[key] for key in original}
                          for row, original in zip(current, self.legacy)], self.legacy)
        self.assertEqual(len(current), len(self.legacy) + 6)
        self.assert_archive_preserved()

    def test_p2_refresh_keeps_p7_precision_unknowns_and_report(self):
        with patch.object(ab, "p2_report", return_value="## 7. P2 refreshed\n"):
            ab.refresh_p2([])
        self.assert_archive_preserved()

    def test_tracking_refresh_keeps_p7_precision_unknowns_and_report(self):
        with patch.object(ab, "tracking_report", return_value="## 3. Cross-Frame Tracking refreshed\n"):
            ab.refresh_tracking([])
        self.assert_archive_preserved()

    def test_full_refresh_keeps_p7_and_architecture(self):
        existing = self.summary.parent / "available-resource"
        existing.touch()
        replacements = {
            "DEFAULT_MODEL": existing, "CPP_CLI": existing,
            "ONNX_BENCHMARK_PATH": existing, "SERIAL_REFERENCE_PATH": existing,
        }
        for key, value in replacements.items():
            self.stack.enter_context(patch.object(ab, key, value))
        self.stack.enter_context(patch.object(sys, "argv", ["run_ablation.py"]))
        self.stack.enter_context(patch.object(ab, "video_frame_count", side_effect=lambda p: ab.TEST_FRAMES[p.name]))
        run = lambda mode, video, *args: {"frames_captured": ab.TEST_FRAMES[video.name],
                                        "frames_inferred": ab.TEST_FRAMES[video.name],
                                        "avg_e2e_ms": 1, "p99_e2e_ms": 1,
                                        "effective_fps": 1, "peak_mem_increment_mb": 0}
        self.stack.enter_context(patch.object(ab, "run_serial_case", side_effect=lambda v, m: run("serial", v)))
        for name in ("run_pipeline_case", "run_cpp_case"):
            self.stack.enter_context(patch.object(ab, name, side_effect=run))
        self.stack.enter_context(patch.object(ab, "aggregate_schedule", return_value={
            "frames_captured": 614, "frames_inferred": 614, "avg_e2e_ms": 1}))
        for name in ("run_tracking_ablation", "load_engine_benchmark", "build_summary_rows", "run_p2"):
            self.stack.enter_context(patch.object(ab, name, return_value=[]))
        self.stack.enter_context(patch.object(ab, "load_legacy_serial_reference", return_value={}))
        self.stack.enter_context(patch.object(ab, "render_report", return_value=(
            "## 3. Cross-Frame Tracking\n\n## 5. Execution Provider\n\n## Engineering Limits\n")))
        self.stack.enter_context(patch.object(ab, "p2_report", return_value="## 7. P2 refreshed\n"))
        ab.main()
        self.assert_archive_preserved()


if __name__ == "__main__":
    unittest.main()
