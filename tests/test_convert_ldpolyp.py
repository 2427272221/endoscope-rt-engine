import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.convert_ldpolyp import iter_records, parse_annotation, write_yaml


class Frame:
    shape = (480, 560, 3)


class ConvertLdPolypTests(unittest.TestCase):
    def test_zero_object_annotation_creates_empty_negative_label(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            annotation = Path(temp_dir) / "0001.txt"
            annotation.write_text("0\n", encoding="utf-8")

            self.assertEqual(parse_annotation(annotation, 560, 480), [])

    def test_pixel_box_is_normalized_to_yolo_coordinates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            annotation = Path(temp_dir) / "0001.txt"
            annotation.write_text("1\n19 306 50 355\n", encoding="utf-8")

            result = parse_annotation(annotation, 560, 480)

            self.assertEqual(len(result), 1)
            values = [float(value) for value in result[0].split()]
            self.assertEqual(values[0], 0)
            self.assertAlmostEqual(values[1], 34.5 / 560, places=6)
            self.assertAlmostEqual(values[2], 330.5 / 480, places=6)
            self.assertAlmostEqual(values[3], 31 / 560, places=6)
            self.assertAlmostEqual(values[4], 49 / 480, places=6)

    def test_stride_is_applied_in_natural_frame_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            split_root = Path(temp_dir)
            sequence = split_root / "Images" / "101"
            annotations = split_root / "Annotations" / "101"
            sequence.mkdir(parents=True)
            annotations.mkdir(parents=True)
            for frame_number in range(1, 5):
                name = f"{frame_number:04d}"
                (sequence / f"{name}.jpg").touch()
                (annotations / f"{name}.txt").write_text("0\n", encoding="utf-8")

            with patch("tools.convert_ldpolyp.cv2.imread", return_value=Frame()):
                records = list(iter_records(split_root, [sequence], stride=2))

            self.assertEqual(
                [record[2].name for record in records], ["0001.jpg", "0003.jpg"]
            )
            self.assertEqual([record[3] for record in records], [[], []])

    def test_dataset_yaml_records_absolute_dataset_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dataset = root / "ldpolyp_yolo"
            yaml_path = root / "ldpolyp.yaml"

            write_yaml(yaml_path, dataset)

            content = yaml_path.read_text(encoding="utf-8")
            self.assertIn(f"path: {dataset.resolve().as_posix()}", content)
            self.assertIn("names:\n  0: polyp", content)


if __name__ == "__main__":
    unittest.main()
