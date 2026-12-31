"""Exercise archive preservation without decoding video or running inference."""
import contextlib
import io
import json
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
        self.original_csv = ab.SUMMARY_PATH.read_bytes()
        self.summary.write_bytes(self.original_csv)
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
        rows.append({"experiment": "av8", "variant": "native P15 sentinel",
                     "trigger_call_ms": "0.0123456789012345", "clips_saved_count": "0",
                     "rtsp_tcp_sessions": "2", "limitations": "bounded queue is not disk latency guarantee"})
        with patch.object(ab, "SUMMARY_PATH", self.summary):
            ab.write_summary_rows(rows)
        self.original_report = ab.REPORT_PATH.read_text(encoding="utf8")
        self.report.write_text(self.original_report, encoding="utf8")
        self.archived = self.archived_rows()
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

    def archived_rows(self):
        return [row for row in ab.read_csv_rows(self.summary)
                if row["experiment"].startswith("av") or row["experiment"] in {"p7", "architecture"}]

    def assert_archive_preserved(self):
        self.assertEqual(self.archived_rows(), self.archived)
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
        self.assertEqual(len(current), len(self.legacy) + 7)
        self.assert_archive_preserved()

    def test_av8_publish_is_idempotent_and_keeps_every_historical_field(self):
        client = {"decoded_h264_frames": 239, "sei_frames": 239,
                  "decoded_audio_samples": 450560, "receive_fps_over_send_window": 12.3456789012345,
                  "file_bytes": 123456, "sei_frame_indices": [1, 2], "first_video_packet_keyframe": True}
        run = {"clients": {"tcp": dict(client), "udp": dict(client)},
               "manual_clip": dict(client), "max_tcp_sessions": 1, "max_udp_sessions": 1,
               "rtsp_audio_packets_sent": 1000, "clips_saved_count": 2,
               "trigger_call_ms": .0123456789012345, "pre_seconds": 5.12, "post_seconds": 2,
               "step_mean_ms": 12.3, "step_p95_ms": 15.2, "step_max_ms": 18.3,
               "encode_dropped_frames": 0, "video_and_sei_equal": True,
               "audio_sample_payload_equal": True, "boundary": "Deterministic publication fixture"}
        result = {"experiment": "av8", "source_clip": "102", "requested_frames": 242,
                  "checks": {"fixture_verified": True}, "rtsp_dvr": run}
        root = self.summary.parent
        archive = root / "av8_fixture.json"
        archive.write_text(json.dumps(result), encoding="utf-8")
        (root / "README.md").write_text("# Fixture\n\n## 3. 消融实验与传输实测\n", encoding="utf-8")
        before = ab.read_csv_rows(self.summary)
        with patch.object(ab, "PROJECT_ROOT", root), patch.object(ab, "EXPERIMENTS", root):
            ab.refresh_av8(archive)
            once = ab.read_csv_rows(self.summary)
            ab.refresh_av8(archive)
        twice = ab.read_csv_rows(self.summary)
        self.assertEqual(once, twice)
        self.assertEqual(len(twice), len(before) + 3)
        self.assertEqual([{key: row[key] for key in old} for row, old in zip(twice, before)], before)
        self.assertEqual(twice[-1]["trigger_call_ms"], "0.0123456789012345")
        self.assertEqual(self.report.read_text(encoding="utf-8").count("## 20. AV-8"), 1)
        for change in ({"requested_frames": 8}, {"checks": {"decode": False}}, {"checks": {}}):
            archive.write_text(json.dumps({**result, **change}), encoding="utf-8")
            with self.assertRaises(ValueError), patch.object(ab, "PROJECT_ROOT", root):
                ab.refresh_av8(archive)
        self.assertEqual(ab.read_csv_rows(self.summary), twice)

    def test_p2_refresh_keeps_p7_precision_unknowns_and_report(self):
        with patch.object(ab, "p2_report", return_value="## 7. P2 refreshed\n"):
            ab.refresh_p2([])
        self.assert_archive_preserved()

    def test_tracking_refresh_keeps_p7_precision_unknowns_and_report(self):
        before = self.summary.read_bytes()
        tracking = [row for row in self.legacy if row["experiment"] == "tracking"]
        with patch.object(ab, "tracking_report", return_value="## 3. Cross-Frame Tracking refreshed\n"):
            ab.refresh_tracking(tracking)
        self.assertEqual(self.summary.read_bytes(), before)
        self.assert_archive_preserved()

    def test_p2_keeps_raw_frame_vectors_out_of_the_archive(self):
        video = Path("102.mp4")
        frame = {"stage2_runs": "1", "governor_level": "0", "window_ms": "8", "frame_index": "1",
                 "mask_frame_index": "0", "mask_track_id": "1", "primary_track_id": "1",
                 "active_ep": "CPUExecutionProvider", "io_binding": "1", **dict.fromkeys(ab.MASK_FIELDS, "1")}
        run = {"frames": [frame], "mode": "cpp_ring", "frames_captured": ab.TEST_FRAMES[video.name],
               "frames_inferred": 1, "span_s": 0.01, "e2e_ms": [10.0], "peak_mem_increment_mb": None,
               "avg_e2e_result_ms": 11.0, **dict.fromkeys(ab.CPP_COUNTERS, 0)}
        with patch.object(ab, "run_cpp_case", return_value=run):
            rows = ab.run_p2([video], variants=["Stage 2 async"])
        before = self.summary.read_bytes()
        with patch.object(ab, "p2_report", return_value="## 7. P2 refreshed\n"):
            ab.refresh_p2(rows)
            once = self.summary.read_bytes()
            ab.refresh_p2(rows)
        self.assertTrue(once.startswith(before))
        self.assertEqual(self.summary.read_bytes(), once)
        last = ab.read_csv_rows(self.summary)[-2]
        self.assertEqual(last["mask_samples"], "1")
        self.assertFalse(last.get("frames"))

    def test_missing_archive_path_does_not_launch_full_rerun(self):
        for option in ("--av12-archive", "--av13-archive", "--av14-archive", "--av15-archive", "--av16-archive",
                       "--av17-archive", "--av18-archive"):
            with self.subTest(option=option), patch.object(sys, "argv", ["run_ablation.py", option]), \
                    patch.object(ab, "video_frame_count", side_effect=AssertionError("opened video")):
                with self.assertRaisesRegex(SystemExit, "Usage"):
                    ab.main()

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
        for name in ("run_tracking_ablation", "load_engine_benchmark"):
            self.stack.enter_context(patch.object(ab, name, return_value=[]))
        schedule = next(row for row in self.legacy if row["experiment"] == "schedule")
        changed = {**schedule, "avg_e2e_ms": 12345.6789}
        self.stack.enter_context(patch.object(ab, "build_summary_rows", return_value=[schedule, changed]))
        p2 = next(row for row in self.legacy if row["experiment"] == "p2")
        self.stack.enter_context(patch.object(ab, "run_p2", return_value=[p2]))
        self.stack.enter_context(patch.object(ab, "load_legacy_serial_reference", return_value={}))
        self.stack.enter_context(patch.object(ab, "render_report", return_value=(
            "## 3. Cross-Frame Tracking\n\n## 5. Execution Provider\n\n## Engineering Limits\n")))
        self.stack.enter_context(patch.object(ab, "p2_report", return_value="## 7. P2 refreshed\n"))
        ab.main()
        self.assert_archive_preserved()
        # Exercise the checked-in bytes directly, including quoted multiline AV10 data.
        self.summary.write_bytes(self.original_csv)
        ab.main()
        once = self.summary.read_bytes()
        self.assertTrue(once.startswith(self.original_csv))
        rows = ab.read_csv_rows(self.summary)
        self.assertEqual(len(rows), len(self.legacy) + 1)
        self.assertEqual(rows[-1]["avg_e2e_ms"], "12345.679")
        ab.main()
        self.assertEqual(self.summary.read_bytes(), once)


if __name__ == "__main__":
    unittest.main()
