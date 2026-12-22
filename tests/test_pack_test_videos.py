import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.pack_test_videos import natural_key, pack_sequence


class Frame:
    shape = (480, 560, 3)


class FakeCapture:
    def __init__(self, frame_paths):
        self.frame_paths = iter(frame_paths)

    def read(self):
        try:
            next(self.frame_paths)
        except StopIteration:
            return False, None
        return True, Frame()


class FakeWriter:
    def __init__(self, path, codec, fps, size):
        self.path = Path(path)
        self.fps = fps
        self.size = size
        self.frames = []

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame)

    def release(self):
        self.path.write_bytes(b"video")


class FakeCV2:
    def __init__(self):
        self.writer = None

    @staticmethod
    def imread(path):
        return Frame()

    @staticmethod
    def VideoWriter_fourcc(*codec):
        return codec

    def VideoWriter(self, path, codec, fps, size):
        self.writer = FakeWriter(path, codec, fps, size)
        return self.writer


class PackTestVideosTests(unittest.TestCase):
    def test_natural_key_sorts_frame_numbers_numerically(self):
        names = ["10.jpg", "2.jpg", "001.jpg"]

        self.assertEqual(sorted(names, key=natural_key), ["001.jpg", "2.jpg", "10.jpg"])

    def test_pack_sequence_writes_sorted_frames_at_25_fps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sequence_dir = root / "Images" / "101"
            sequence_dir.mkdir(parents=True)
            for name in ("10.jpg", "2.jpg", "1.jpg"):
                (sequence_dir / name).touch()
            output_dir = root / "test_videos"
            fake_cv2 = FakeCV2()

            with patch(
                "tools.pack_test_videos.importlib.import_module", return_value=fake_cv2
            ):
                result = pack_sequence(sequence_dir, output_dir)

            self.assertEqual(result.name, "101.mp4")
            self.assertEqual(fake_cv2.writer.fps, 25.0)
            self.assertEqual(len(fake_cv2.writer.frames), 3)
            self.assertTrue(result.is_file())


if __name__ == "__main__":
    unittest.main()
