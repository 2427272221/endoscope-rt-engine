import tempfile
import unittest
from pathlib import Path

from experiments.tracking_metrics import aggregate, measure_video, rates, read_labels


BOX = (10, 20, 30, 40)


def frame(identity=None, observed=True, status=0, box=BOX):
    return {
        "primary": identity or 0, "status": status, "sweep": status * 180, "reid_ms": 0.1,
        "switches": 0, "recoveries": 0, "gallery": 0, "noise": 0, "confirmed": 1,
        "tracks": [] if identity is None else [
            {"id": identity, "observed": observed, "box": box}
        ],
    }


class TrackingMetricsTests(unittest.TestCase):
    def test_mask_statistics_count_unique_sources_and_cumulative_runs(self):
        from experiments.run_ablation import p2_stats

        mask = {"mask_frame_index": "8", "primary_track_id": "3", "mask_track_id": "3",
                "mask_bbox_area_pct": "4.0", "mask_raw_area_pct": "3.0", "mask_area_pct": "2.9",
                "mask_eq_diameter_pct": "5.0", "bbox_overestimation_pct": "25.0", "circularity": "0.7",
                "frame_index": "9", "window_ms": "80", "stage2_runs": "2", "governor_level": "0"}
        a = [mask, dict(mask, frame_index="10"),
             dict(mask, frame_index="13", mask_frame_index="", governor_level="2", stage2_runs="3")]
        b = [dict(mask, circularity="0.5", stage2_runs="1")]
        stats = p2_stats({"a": a, "b": b})
        self.assertEqual((stats["stage2_runs"], stats["mask_samples"]), (4, 2))
        self.assertAlmostEqual(stats["avg_circularity"], 0.6)
        self.assertEqual(p2_stats({"a": a})["governor_trace"], "0@9 2@13")
        with self.assertRaises(RuntimeError):
            p2_stats({"invalid": [dict(mask, primary_track_id="4")]})

    def test_missing_labels_do_not_supply_negative_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "val_seq_101_0001.txt").write_text("")
            (root / "val_seq_101_0009.txt").write_text("0 0.5 0.5 0.5 0.5\n")
            labels = read_labels(Path("101.mp4"), 40, 80, 9, root)
        self.assertEqual(labels, {0: None, 8: (10, 20, 30, 60)})
        result = measure_video([frame(1)] * 9, labels, 25, "p1")
        self.assertEqual(result["negative_seconds"], 0.04)
        self.assertEqual(result["ttfd_ms"], 0.0)  # IoU exactly 0.5

    def test_ttfd_uses_source_indices_and_requires_observed_overlap(self):
        rows = [frame(1), frame(1, False), frame(1, box=(0, 0, 4, 8)), frame(2), frame(2)]
        result = measure_video(rows, {1: BOX, 2: BOX, 4: BOX}, 25, "p1")
        self.assertEqual(result["ttfd_ms"], 120.0)
        self.assertEqual(result["matched_frames"], 1)
        self.assertIsNone(rates(result)["fpm"])

    def test_misses_are_not_zero_latency_or_extra_video_hits(self):
        miss = measure_video([frame()], {0: BOX}, 25, "p1")
        hit = measure_video([frame(), frame(1)], {0: BOX, 1: BOX}, 25, "p1")
        self.assertIsNone(aggregate([miss])["ttfd_ms"])
        combined = aggregate([miss, hit])
        self.assertEqual(combined["ttfd_ms"], 40)
        self.assertEqual(combined["ttfd_videos"], 1)
        self.assertAlmostEqual(rates(combined)["matched_coverage_pct"], 100 / 3)

    def test_fragmentation_counts_gaps_not_id_changes(self):
        rows = [frame(1), frame(2), frame(2, False), frame(), frame(2), frame(), frame(3)]
        labels = dict.fromkeys(range(7), BOX)
        result = measure_video(rows, labels, 25, "p1")
        self.assertEqual(result["track_fragmentation"], 2)
        self.assertEqual(result["matched_id_switches"], 2)
        labels[5] = None
        self.assertEqual(measure_video(rows, labels, 25, "p1")["track_fragmentation"], 1)

    def test_fpm_groups_consecutive_false_frames_and_pools_time(self):
        rows = [frame(1), frame(1), frame(1, False), frame(1), frame(), frame(2)]
        stats = measure_video(rows, dict.fromkeys([0, 1, 2, 3, 5]), 10, "2d")
        self.assertEqual(stats["false_events"], 3)
        quiet = measure_video([frame()] * 10, dict.fromkeys(range(10)), 20, "2d")
        self.assertEqual(rates(aggregate([stats, quiet]))["fpm"], 180)

    def test_qc_entries_and_reid_are_not_sums_of_cumulative_counts(self):
        rows = [frame(status=s) for s in [0, 1, 2, 2, 1, 2]]
        rows[-2]["recoveries"] = rows[-1]["recoveries"] = 1
        rows[-1]["reid_ms"] = 0.55
        stats = measure_video(rows, {}, 25, "p1")
        self.assertEqual(stats["rapid_frames"], 3)
        self.assertEqual(stats["rapid_events"], 2)
        self.assertEqual(stats["caution_frames"], 2)
        self.assertEqual(stats["reid_recoveries"], 1)
        self.assertEqual(stats["reid_over_budget_frames"], 1)
