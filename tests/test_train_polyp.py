import tempfile
import unittest
from pathlib import Path

from tools.train_polyp import resume_checkpoint


class TrainPolypTests(unittest.TestCase):
    def test_resume_checkpoint_returns_existing_last_weights(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "polyp_yolo11n" / "weights" / "last.pt"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"checkpoint")

            self.assertEqual(
                resume_checkpoint(Path(temp_dir), "polyp_yolo11n"), checkpoint
            )

    def test_resume_checkpoint_fails_when_checkpoint_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(FileNotFoundError):
                resume_checkpoint(Path(temp_dir), "polyp_yolo11n")


if __name__ == "__main__":
    unittest.main()
