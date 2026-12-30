"""Short native AV-3 mux/decode checks; never runs the 242-frame benchmark."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from experiments.benchmark_av3 import PROBE, ROOT, analyze, native_probe
from test_av1 import video_fixture


class AV3MediaTests(unittest.TestCase):
    def test_default_dual_track_sei_cues_and_truncated_prefix_decode(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 9)
            raw, baseline, dual = native_probe(directory, source, 9)
            result = analyze(raw, 9)
            self.assertEqual(result["dual"]["pcm_samples"], 9 * 1920)
            self.assertEqual(result["dual"]["timeline_audio_samples"], 9 * 1920)
            self.assertEqual(result["dual"]["audio_backend"], "aac")
            self.assertEqual(result["video_only"]["audio_packets"], 0)
            self.assertEqual(result["video_only"]["sei_matches"], 9)
            self.assertEqual(result["dual"]["sei_matches"], 9)
            self.assertGreater(result["dual"]["cue_energy"], 1)
            self.assertGreater(result["tail_cut"]["video_frames"], 0)
            self.assertGreater(result["tail_cut"]["decoded_audio_samples"], 0)
            self.assertGreater(result["tail_cut"]["removed_bytes"], 0)
            self.assertLess(result["offset"]["max_abs_ms"], 1 / 48)
            self.assertLess(result["cue_response"]["max_abs_ms"], 1)
            self.assertLess(result["aac_cue_response"]["max_abs_ms"], 45)
            self.assertGreater(result["acoustic_alerts_played"], 0)
            self.assertEqual(baseline.stat().st_size, result["video_only"]["bytes"])
            self.assertEqual(dual.stat().st_size, result["dual"]["bytes"])
            self.assertFalse(list(directory.glob("*.tail.mp4")))
            # Only approved observations can cross the archive boundary.
            raw["unapproved"] = "not an observation"
            raw["dual"]["unapproved"] = "not an observation"
            sanitized = analyze(raw, 9)
            self.assertNotIn("unapproved", json.dumps(sanitized))
            for field in ("pcm_samples", "timeline_audio_samples", "sei_matches"):
                corrupt = deepcopy(raw)
                corrupt["dual"][field] = 0
                with self.subTest(field=field), self.assertRaises(AssertionError):
                    analyze(corrupt, 9)
            corrupt = deepcopy(raw)
            corrupt["samples"][0]["offset_ms"] = float("nan")
            with self.assertRaises(ValueError):
                analyze(corrupt, 9)

    def test_one_frame_flush_preserves_partial_aac_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 1)
            raw, _, _ = native_probe(directory, source, 1)
            result = analyze(raw, 1)
        self.assertEqual(result["dual"]["pcm_samples"], 1920)
        self.assertEqual(result["dual"]["padding_samples"], 128)
        self.assertEqual(result["dual"]["video_frames"], 1)
        self.assertEqual(result["dual"]["timeline_audio_samples"], 1920)
        self.assertGreaterEqual(result["dual"]["decoded_audio_samples"], 1920)
        self.assertGreater(result["dual"]["cue_energy"], 1)

    def test_pts_discontinuity_is_silent_not_compressed(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 9)
            raw, _, _ = native_probe(directory, source, 9, gap_frame=4)
            result = analyze(raw, 9)
        self.assertEqual(result["dual"]["pcm_samples"], 11 * 1920)
        self.assertEqual(result["dual"]["timeline_audio_samples"], 11 * 1920)
        self.assertEqual(result["samples"][4]["video_pts_us"] - result["samples"][3]["video_pts_us"], 120000)
        self.assertLess(result["gap_silence_energy"], .01)
        self.assertEqual(result["samples"][4]["offset_ms"], 80)
        self.assertEqual(result["samples"][4]["av_sync_state"], 3)
        self.assertGreater(result["dual"]["cue_energy"], 1)

    def test_independent_pcm_pts_preserves_leading_gap(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 6)
            raw, _, _ = native_probe(directory, source, 6, audio_delay_us=40000)
            result = analyze(raw, 6)
        self.assertEqual(result["dual"]["pcm_samples"], 7 * 1920)
        self.assertEqual(result["dual"]["gap_samples"], 1920)
        self.assertEqual(result["dual"]["overlap_samples"], 0)
        self.assertGreater(result["aac_cue_response"]["mean_ms"], 30)
        self.assertLess(result["aac_cue_response"]["mean_ms"], 50)
        self.assertLess(result["cue_response"]["max_abs_ms"], 1)

    def test_repeated_capture_timestamp_trims_overlap_instead_of_duplicate_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 7)
            raw, _, _ = native_probe(directory, source, 7, overlap_frame=4)
            result = analyze(raw, 7)
        self.assertEqual(result["dual"]["pcm_samples"], 7 * 1920)
        self.assertEqual(result["dual"]["overlap_samples"], 1920)
        self.assertEqual(result["dual"]["gap_samples"], 1920)
        self.assertEqual(result["dual"]["timeline_audio_samples"], 7 * 1920)

    def test_legacy_empty_pcm_produces_real_decodable_silence(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            # Tail recovery requires an earlier complete fragment; silent AAC
            # packets can all fit in the cut region of a sub-second fixture.
            source = video_fixture(directory, 27)
            raw, _, _ = native_probe(directory, source, 27, empty_pcm=True)
            result = analyze(raw, 27, expect_silence=True)
        self.assertEqual(result["dual"]["pcm_samples"], 51840)
        self.assertEqual(result["dual"]["timeline_audio_samples"], 51840)
        self.assertLess(result["dual"]["cue_energy"], 1e-6)
        self.assertEqual(result["cue_response_ms"], [])

    def test_probe_rejects_unbounded_limit_and_input_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = video_fixture(directory, 1)
            original = source.read_bytes()
            base = [str(PROBE), "--video", str(source), "--video-only", str(directory / "baseline.mp4"),
                    "--dual", str(directory / "dual.mp4"), "--json", str(directory / "out.json")]
            commands = [base + ["--limit", "243"],
                        base + ["--limit", "0"],
                        [*base, "--dual", str(source), "--limit", "1"]]
            for command in commands:
                with self.subTest(arguments=command[-2:]):
                    result = subprocess.run(command, cwd=ROOT, capture_output=True, timeout=10)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(source.read_bytes(), original)
            self.assertFalse((directory / "baseline.mp4").exists())
            self.assertFalse((directory / "out.json").exists())


if __name__ == "__main__":
    unittest.main()
