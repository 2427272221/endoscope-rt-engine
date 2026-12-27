import math
import unittest

from engine.tracker_analyzer import PolypTrackerAnalyzer


WIDTH = 560
HEIGHT = 480


def detection(x, y=100, box_w=60, box_h=60, conf=0.9):
    return [float(x), float(y), float(x + box_w), float(y + box_h), float(conf)]


class TrackerReacquisitionTests(unittest.TestCase):
    def test_reacquires_after_two_missed_frames_with_same_id(self):
        tracker = PolypTrackerAnalyzer(fps=25, min_hits=3)
        for frame in range(3):
            snapshot = tracker.update(
                [detection(100 + frame * 10)], frame, WIDTH, HEIGHT
            )
        self.assertEqual(snapshot["primary_track_id"], 1)
        self.assertTrue(snapshot["primary_track_measured"])
        self.assertEqual(snapshot["confirmed_tracks"], 1)

        for frame in (3, 4):
            snapshot = tracker.update([], frame, WIDTH, HEIGHT)
            self.assertEqual(snapshot["active_tracks"], 1)
            self.assertEqual(snapshot["primary_track_id"], 1)
            self.assertFalse(snapshot["primary_track_measured"])
            self.assertEqual(snapshot["tracks"][0]["missed"], frame - 2)

        snapshot = tracker.update([detection(150)], 5, WIDTH, HEIGHT)
        self.assertEqual(snapshot["primary_track_id"], 1)
        self.assertTrue(snapshot["primary_track_measured"])
        self.assertEqual(snapshot["active_tracks"], 1)
        self.assertEqual(snapshot["confirmed_tracks"], 1)
        self.assertEqual(len(tracker.tracks), 1)
        self.assertEqual(snapshot["tracks"][0]["missed"], 0)

    def test_frame_gap_prediction_reacquires_after_source_frames_skipped(self):
        tracker = PolypTrackerAnalyzer(fps=25, min_hits=3)
        for frame, x in ((0, 100), (2, 140), (4, 180)):
            snapshot = tracker.update([detection(x)], frame, WIDTH, HEIGHT)

        snapshot = tracker.update([], 6, WIDTH, HEIGHT)
        self.assertEqual(snapshot["frame_index"], 6)
        self.assertEqual(snapshot["frame_gap"], 2)
        self.assertEqual(snapshot["tracks"][0]["missed"], 2)
        self.assertEqual(snapshot["primary_track_id"], 1)
        self.assertFalse(snapshot["primary_track_measured"])
        self.assertAlmostEqual(snapshot["primary_track_duration_sec"], 0.24, places=6)

        snapshot = tracker.update([detection(250)], 9, WIDTH, HEIGHT)
        self.assertEqual(snapshot["frame_index"], 9)
        self.assertEqual(snapshot["frame_gap"], 3)
        self.assertEqual(snapshot["primary_track_id"], 1)
        self.assertTrue(snapshot["primary_track_measured"])
        self.assertEqual(snapshot["confirmed_tracks"], 1)
        self.assertEqual(snapshot["active_tracks"], 1)
        self.assertEqual(len(tracker.tracks), 1)

    def test_snapshot_exposes_kalman_prediction_box(self):
        tracker = PolypTrackerAnalyzer(fps=25, min_hits=1)
        tracker.update([detection(100)], 0, WIDTH, HEIGHT)
        tracker.update([detection(120)], 1, WIDTH, HEIGHT)

        snapshot = tracker.update([], 2, WIDTH, HEIGHT)
        track = snapshot["tracks"][0]
        self.assertEqual(len(track["box"]), 4)
        self.assertEqual(len(track["predicted_bbox"]), 4)
        self.assertEqual(track["box"], track["predicted_bbox"])


class TrackerLowConfidenceTests(unittest.TestCase):
    def test_low_confidence_detection_reconnects_existing_track(self):
        tracker = PolypTrackerAnalyzer(fps=25, min_hits=3)
        for frame in range(3):
            tracker.update([detection(100)], frame, WIDTH, HEIGHT)

        snapshot = tracker.update([detection(102, conf=0.25)], 3, WIDTH, HEIGHT)
        self.assertEqual(snapshot["primary_track_id"], 1)
        self.assertTrue(snapshot["primary_low_conf"])
        self.assertTrue(snapshot["primary_track_measured"])
        self.assertEqual(snapshot["active_tracks"], 1)
        self.assertEqual(snapshot["confirmed_tracks"], 1)
        self.assertEqual(len(tracker.tracks), 1)

    def test_low_confidence_detections_alone_do_not_create_tracks(self):
        tracker = PolypTrackerAnalyzer(fps=25, min_hits=1)
        for frame in range(5):
            snapshot = tracker.update(
                [detection(300, y=300, box_w=50, box_h=50, conf=0.25)],
                frame,
                WIDTH,
                HEIGHT,
            )
            self.assertEqual(snapshot["active_tracks"], 0)
            self.assertEqual(snapshot["confirmed_tracks"], 0)
            self.assertIsNone(snapshot["primary_track_id"])
        self.assertEqual(len(tracker.tracks), 0)


class TrackerNoiseFilterTests(unittest.TestCase):
    def test_isolated_one_or_two_frame_detections_are_filtered(self):
        for frame_count in (1, 2):
            with self.subTest(frame_count=frame_count):
                tracker = PolypTrackerAnalyzer(fps=25, min_hits=3)
                for frame in range(frame_count):
                    snapshot = tracker.update(
                        [detection(300, y=300)], frame, WIDTH, HEIGHT
                    )
                    self.assertEqual(snapshot["active_tracks"], 0)
                    self.assertEqual(snapshot["confirmed_tracks"], 0)
                    self.assertIsNone(snapshot["primary_track_id"])
                snapshot = tracker.update([], frame_count, WIDTH, HEIGHT)
                self.assertEqual(snapshot["active_tracks"], 0)
                self.assertEqual(snapshot["confirmed_tracks"], 0)
                self.assertIsNone(snapshot["primary_track_id"])

    def test_third_consecutive_hit_confirms_track(self):
        tracker = PolypTrackerAnalyzer(fps=25, min_hits=3)
        for frame in range(3):
            snapshot = tracker.update([detection(300, y=300)], frame, WIDTH, HEIGHT)
        self.assertEqual(snapshot["active_tracks"], 1)
        self.assertEqual(snapshot["confirmed_tracks"], 1)
        self.assertEqual(snapshot["primary_track_id"], 1)
        self.assertEqual(len(tracker.tracks), 1)


class TrackerAreaTests(unittest.TestCase):
    def test_ema_area_is_finite_monotonic_and_converges(self):
        tracker = PolypTrackerAnalyzer(roi_box=(0, 0, 100, 100), fps=25, min_hits=1)
        values = []
        for index in range(32):
            box = (10, 10, 30, 30) if index == 0 else (10, 10, 50, 50)
            snapshot = tracker.update(
                [[box[0], box[1], box[2], box[3], 0.9]], index, 100, 100
            )
            values.append(snapshot["primary_norm_area_pct"])

        self.assertAlmostEqual(values[0], 4.0, places=6)
        self.assertAlmostEqual(values[1], 7.6, places=6)
        self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertTrue(all(b >= a for a, b in zip(values, values[1:])))
        self.assertLessEqual(max(values), 16.0001)
        self.assertAlmostEqual(values[-1], 16.0, places=2)

    def test_roi_box_excludes_black_borders_from_area_percentage(self):
        tracker = PolypTrackerAnalyzer(roi_box=(20, 0, 420, 480), fps=25, min_hits=1)
        snapshot = tracker.update([[20, 0, 120, 100, 0.9]], 0, WIDTH, HEIGHT)
        expected = 100.0 * 100.0 / (400.0 * 480.0) * 100.0
        self.assertAlmostEqual(snapshot["primary_norm_area_pct"], expected, places=5)


if __name__ == "__main__":
    unittest.main()
