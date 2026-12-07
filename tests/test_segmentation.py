"""Soft-mask background replacement, using synthetic images and masks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value
from PIL import Image

from src.data.dataset import check_image_source, isolate_bird
from src.data.segmentation import (
    blend_to_bird, load_segmentation_paths, parse_fill, segment_dataset,
)


def write_cub_files(directory, mask_values, size=(8, 6), box="1 2 1 4 4\n"):
    """One image `bird.jpg` in species folder `s`, with a flat-valued mask."""
    directory = Path(directory)
    (directory / "images.txt").write_text("1 s/bird.jpg\n")
    (directory / "bounding_boxes.txt").write_text(box)
    mask_dir = directory / "segmentations" / "s"
    mask_dir.mkdir(parents=True)
    Image.fromarray(np.full((size[1], size[0]), mask_values, dtype=np.uint8)).save(
        mask_dir / "bird.png")


def make_dataset(size=(8, 6)):
    image = Image.new("RGB", size, (200, 100, 50))
    return Dataset.from_dict(
        {"image": [image], "label": [0], "file_name": ["bird.jpg"]},
        features=Features({"image": HFImage(), "label": ClassLabel(names=["bird"]),
                           "file_name": Value("string")}),
    )


class BlendTests(unittest.TestCase):
    def test_alpha_one_keeps_pixel_zero_gives_fill_half_gives_midpoint(self):
        image = Image.new("RGB", (3, 1), (200, 100, 50))
        alpha = np.array([[1.0, 0.0, 0.5]], dtype=np.float32)
        out = np.asarray(blend_to_bird(image, alpha, (128, 128, 128)))
        self.assertEqual(out[0, 0].tolist(), [200, 100, 50])
        self.assertEqual(out[0, 1].tolist(), [128, 128, 128])
        self.assertEqual(out[0, 2].tolist(), [164, 114, 89])

    def test_size_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            blend_to_bird(Image.new("RGB", (4, 4)), np.ones((3, 4), dtype=np.float32))

    def test_bad_fill_is_rejected(self):
        for fill in ([1, 2], [0, 0, 300]):
            with self.assertRaises(ValueError):
                parse_fill(fill)


class DatasetTests(unittest.TestCase):
    def test_missing_mask_file_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "images.txt").write_text("1 s/bird.jpg\n")
            with self.assertRaises(FileNotFoundError):
                load_segmentation_paths(directory, Path(directory, "segmentations"))

    def test_masked_crop_keeps_bird_pixels_and_grays_background(self):
        # Mask is 255 only in the left half; the box covers x 2..6, y 1..5.
        with tempfile.TemporaryDirectory() as directory:
            write_cub_files(directory, 0)
            mask = np.zeros((6, 8), dtype=np.uint8)
            mask[:, :4] = 255
            Image.fromarray(mask).save(Path(directory, "segmentations/s/bird.png"))
            result = segment_dataset(
                make_dataset(), directory, Path(directory, "segmentations"))
        self.assertEqual(result["label"], [0])
        self.assertEqual(result["file_name"], ["bird.jpg"])
        out = np.asarray(result[0]["image"].convert("RGB"))
        self.assertEqual(out.shape[:2], (4, 4))          # cropped to the 4x4 box
        self.assertEqual(out[0, 0].tolist(), [200, 100, 50])  # x=2, inside the mask
        self.assertEqual(out[0, 3].tolist(), [128, 128, 128])  # x=5, background

    def test_dataset_missing_from_masks_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            write_cub_files(directory, 255)
            dataset = Dataset.from_dict(
                {"image": [Image.new("RGB", (8, 6))], "label": [0],
                 "file_name": ["unknown.jpg"]},
                features=Features({"image": HFImage(), "label": ClassLabel(names=["b"]),
                                   "file_name": Value("string")}))
            with self.assertRaises(ValueError):
                segment_dataset(dataset, directory, Path(directory, "segmentations"))


class ConfigTests(unittest.TestCase):
    def test_both_flags_true_is_rejected(self):
        with self.assertRaises(ValueError):
            check_image_source({"use_bounding_boxes": True, "use_segmentation": True})
        for config in ({}, {"use_bounding_boxes": True}, {"use_segmentation": True}):
            check_image_source(config)

    def test_isolate_bird_returns_input_when_both_flags_off(self):
        dataset = make_dataset()
        self.assertIs(isolate_bird(dataset, {}), dataset)


if __name__ == "__main__":
    unittest.main()
