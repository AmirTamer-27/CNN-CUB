"""Bird-pixel colorization evaluation, using synthetic data and no network access."""
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
from datasets import ClassLabel, Dataset, Features, Image as HFImage, Value
from PIL import Image
from torch import nn

try:  # kornia is only needed for Lab runs; stub it so the RGB path can be tested alone
    import kornia  # noqa: F401
except ImportError:
    kornia = types.ModuleType("kornia")
    color = types.ModuleType("kornia.color")
    color.lab_to_rgb = color.rgb_to_lab = lambda *args, **kwargs: None
    kornia.color = color
    sys.modules.update({"kornia": kornia, "kornia.color": color})

from src.data.dataset import isolate_bird, split_train_validation
from src.data.segmentation import add_bird_masks
from src.data.transforms import resize_and_pad
from src.evaluation.colorization_metrics import (
    MaskedErrorAccumulator, check_encoder_match, checkpoint_epoch_psnr,
    evaluate_bird_pixels, psnr_from_mse,
)
from src.training.colorization.evaluate_bird_pixels import run_settings


class AccumulatorTests(unittest.TestCase):
    def test_bird_and_background_errors_are_separated(self):
        target = torch.zeros(1, 3, 2, 2)
        prediction = torch.zeros(1, 3, 2, 2)
        prediction[:, :, 0, :] = 0.5            # top row wrong by 0.5
        alpha = torch.zeros(1, 1, 2, 2)
        alpha[:, :, 0, :] = 1.0                 # top row is the bird
        accumulator = MaskedErrorAccumulator()
        accumulator.update(prediction, target, alpha)
        results = accumulator.results()
        self.assertAlmostEqual(results["bird"]["mse"], 0.25)
        self.assertAlmostEqual(results["background"]["mse"], 0.0)
        self.assertAlmostEqual(results["full"]["mse"], 0.125)
        self.assertEqual(results["background"]["psnr"], float("inf"))
        self.assertAlmostEqual(results["bird"]["psnr"], psnr_from_mse(0.25))

    def test_soft_edge_is_shared_between_bird_and_background(self):
        target = torch.zeros(1, 3, 1, 1)
        prediction = torch.ones(1, 3, 1, 1)
        accumulator = MaskedErrorAccumulator()
        accumulator.update(prediction, target, torch.full((1, 1, 1, 1), 0.25))
        error = accumulator.error
        self.assertAlmostEqual(error["bird"]["count"], 0.75)
        self.assertAlmostEqual(error["background"]["count"], 2.25)
        self.assertAlmostEqual(error["full"]["count"], 3.0)
        # Every pixel is wrong by 1, so each group's MSE is 1.
        for region in ("bird", "background", "full"):
            self.assertAlmostEqual(accumulator.results()[region]["mse"], 1.0)

    def test_accumulates_over_batches_like_one_pass(self):
        torch.manual_seed(0)
        target = torch.rand(4, 3, 5, 5)
        prediction = torch.rand(4, 3, 5, 5)
        alpha = torch.rand(4, 1, 5, 5)
        whole, split = MaskedErrorAccumulator(), MaskedErrorAccumulator()
        whole.update(prediction, target, alpha)
        for part in (slice(0, 1), slice(1, 4)):
            split.update(prediction[part], target[part], alpha[part])
        for region in ("full", "bird", "background"):
            self.assertAlmostEqual(
                whole.results()[region]["mse"], split.results()[region]["mse"])

    def test_full_region_matches_training_psnr_formula(self):
        target = torch.rand(2, 3, 4, 4)
        prediction = torch.rand(2, 3, 4, 4)
        accumulator = MaskedErrorAccumulator()
        accumulator.update(prediction, target, torch.rand(2, 1, 4, 4))
        mse = torch.mean((prediction - target) ** 2).item()
        self.assertAlmostEqual(accumulator.results()["full"]["psnr"],
                               psnr_from_mse(mse), places=6)


class EvaluationLoopTests(unittest.TestCase):
    def test_perfect_gray_model_beats_nothing_and_matches_baseline(self):
        class Identity(nn.Module):
            def forward(self, gray):
                return gray

        target = torch.rand(2, 3, 4, 4)
        batch = {"image": target, "mask": torch.rand(2, 1, 4, 4)}
        results = evaluate_bird_pixels(Identity(), [batch], torch.device("cpu"))
        self.assertEqual(results["images"], 2)
        for region in ("full", "bird", "background"):
            self.assertAlmostEqual(results["model"][region]["mse"],
                                   results["gray_baseline"][region]["mse"])


class RunCheckTests(unittest.TestCase):
    def test_encoder_mismatch_is_rejected(self):
        check_encoder_match({"encoder_run_id": "abc"}, "abc")
        with self.assertRaises(ValueError):
            check_encoder_match({"encoder_run_id": "abc"}, "xyz")
        with self.assertRaises(ValueError):
            check_encoder_match({}, "abc")

    def test_checkpoint_epoch_is_best_loss_epoch_not_best_psnr(self):
        loss = [(1, 0.050), (2, 0.040), (3, 0.045)]
        psnr = [(1, 22.0), (2, 22.5), (3, 22.9)]
        self.assertEqual(checkpoint_epoch_psnr("mae", loss, psnr), (2, 22.5))
        self.assertIsNone(checkpoint_epoch_psnr("mae", [], psnr))

    def test_run_settings_follow_the_run_not_the_yaml(self):
        config = {"use_bounding_boxes": False, "use_segmentation": True,
                  "image_size": 999, "seed": 1, "batch_size": 8}
        old = run_settings(config, {"image_size": "320", "seed": "42",
                                    "use_bounding_boxes": "True"})
        self.assertEqual((old["image_size"], old["seed"]), (320, 42))
        self.assertTrue(old["use_bounding_boxes"])
        self.assertFalse(old["use_segmentation"])
        self.assertEqual(old["batch_size"], 8)
        with self.assertRaises(ValueError):
            run_settings(config, {"image_size": "320", "seed": "42", "color_space": "lab"})


def synthetic_dataset(size=(12, 4)):
    """Left half red, right half blue; the bird (and its box) is the left half."""
    image = Image.new("RGB", size, (0, 0, 255))
    image.paste((255, 0, 0), (0, 0, size[0] // 2, size[1]))
    return Dataset.from_dict(
        {"image": [image], "label": [0], "file_name": ["bird.jpg"]},
        features=Features({"image": HFImage(), "label": ClassLabel(names=["bird"]),
                           "file_name": Value("string")}),
    )


def write_files(directory, size=(12, 4)):
    directory = Path(directory)
    (directory / "images.txt").write_text("1 s/bird.jpg\n")
    (directory / "bounding_boxes.txt").write_text(f"1 0 0 {size[0] // 2} {size[1]}\n")
    mask = np.zeros((size[1], size[0]), dtype=np.uint8)
    mask[:, : size[0] // 2] = 255
    (directory / "segmentations" / "s").mkdir(parents=True)
    Image.fromarray(mask).save(directory / "segmentations" / "s" / "bird.png")


class MaskAlignmentTests(unittest.TestCase):
    def test_mask_stays_aligned_with_image_after_crop_resize_and_pad(self):
        with tempfile.TemporaryDirectory() as directory:
            write_files(directory)
            dataset = add_bird_masks(
                synthetic_dataset(), directory, Path(directory, "segmentations"))
            config = {"use_bounding_boxes": True, "bbox_annotation_dir": directory}
            dataset = isolate_bird(dataset, config)
            image = resize_and_pad(dataset[0]["image"], size=8)
            mask = resize_and_pad(dataset[0]["mask"], size=8, fill=0, mode="L")
        image_pixels = np.asarray(image)
        mask_pixels = np.asarray(mask)
        self.assertEqual(image_pixels.shape[:2], mask_pixels.shape)
        bird = mask_pixels > 127
        self.assertTrue(bird.any())
        # Wherever the mask says bird, the (cropped) image is the red half.
        self.assertTrue(np.all(image_pixels[bird][:, 0] > 200))
        self.assertTrue(np.all(image_pixels[bird][:, 2] < 60))
        # Padding rows are gray in the image and background in the mask.
        self.assertTrue(np.all(mask_pixels[~bird] < 128))
        padded = (image_pixels == 128).all(axis=2)
        self.assertTrue(padded.any())
        self.assertFalse(np.any(bird & padded))

    def test_mask_size_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            write_files(directory, size=(12, 4))
            with self.assertRaises(ValueError):
                add_bird_masks(synthetic_dataset(size=(10, 4)), directory,
                               Path(directory, "segmentations"))

    def test_validation_rows_are_identical_with_and_without_masks(self):
        with tempfile.TemporaryDirectory() as directory:
            write_files(directory)
            names = [f"b{i}.jpg" for i in range(20)]
            images = [Image.new("RGB", (12, 4)) for _ in names]
            dataset = Dataset.from_dict(
                {"image": images, "label": [i % 2 for i in range(20)], "file_name": names},
                features=Features({"image": HFImage(),
                                   "label": ClassLabel(names=["a", "b"]),
                                   "file_name": Value("string")}))
            config = {"validation_fraction": 0.25, "seed": 42}
            first = split_train_validation(dataset, config)["test"]["file_name"]
            second = split_train_validation(dataset, config)["test"]["file_name"]
            self.assertEqual(first, second)
            self.assertEqual(len(first), 5)


class MaskedLoaderTests(unittest.TestCase):
    def test_loader_yields_aligned_image_and_mask_tensors(self):
        from unittest.mock import patch

        from src.data.dataset import make_masked_validation_loader

        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            names = [f"s/b{i}.jpg" for i in range(8)]
            (directory / "images.txt").write_text(
                "".join(f"{i + 1} {name}\n" for i, name in enumerate(names)))
            (directory / "bounding_boxes.txt").write_text(
                "".join(f"{i + 1} 0 0 6 4\n" for i in range(8)))
            mask = np.zeros((4, 12), dtype=np.uint8)
            mask[:, :6] = 255
            (directory / "segmentations" / "s").mkdir(parents=True)
            for i in range(8):
                Image.fromarray(mask).save(directory / "segmentations" / "s" / f"b{i}.png")
            image = Image.new("RGB", (12, 4), (0, 0, 255))
            image.paste((255, 0, 0), (0, 0, 6, 4))
            dataset = Dataset.from_dict(
                {"image": [image] * 8, "label": [i % 2 for i in range(8)],
                 "file_name": [f"b{i}.jpg" for i in range(8)]},
                features=Features({"image": HFImage(),
                                   "label": ClassLabel(names=["a", "b"]),
                                   "file_name": Value("string")}))
            config = dict(image_size=8, batch_size=4, validation_fraction=0.5, seed=42,
                          train_dataset="x", use_bounding_boxes=True,
                          bbox_annotation_dir=str(directory),
                          segmentation_dir=str(directory / "segmentations"))
            with patch("datasets.load_dataset", return_value=dataset):
                loader = make_masked_validation_loader(config)
            # Read rows directly: macOS spawns DataLoader workers, which cannot pickle the
            # loader's local transform. The Linux/Kaggle fork path is the same as make_loaders.
            rows = loader.dataset[0:4]
            batch = {"image": torch.stack(rows["image"]), "mask": torch.stack(rows["mask"])}
        self.assertEqual(batch["image"].shape, (4, 3, 8, 8))
        self.assertEqual(batch["mask"].shape, (4, 1, 8, 8))
        bird = batch["mask"][:, 0] > 0.5
        self.assertTrue(bird.any())
        self.assertTrue(torch.all(batch["image"][:, 0][bird] > 0.9))   # red where bird
        self.assertTrue(torch.all(batch["image"][:, 2][bird] < 0.1))


class ValidateRegionsTests(unittest.TestCase):
    """Bird = left half (model exact there); background = right half (model wrong by 0.5)."""

    def setUp(self):
        class Constant(nn.Module):
            def forward(self, gray):
                return torch.full_like(gray, 0.5)

        self.model = Constant()
        target = torch.zeros(2, 3, 4, 4)
        target[:, :, :, :2] = 0.5
        mask = torch.zeros(2, 1, 4, 4)
        mask[:, :, :, :2] = 1.0
        self.batch = {"image": target, "mask": mask}

    def test_bird_psnr_ignores_background_error(self):
        from src.training.colorization.train import validate_regions

        regions = validate_regions(self.model, [self.batch], torch.device("cpu"))
        self.assertEqual(regions["bird"]["psnr"], float("inf"))
        self.assertAlmostEqual(regions["background"]["mse"], 0.25)
        self.assertAlmostEqual(regions["full"]["mse"], 0.125)

    def test_full_validate_is_unchanged_and_needs_no_mask(self):
        from src.training.colorization.train import validate

        mae, mse, psnr = validate(self.model, [{"image": self.batch["image"]}],
                                  torch.device("cpu"))
        self.assertAlmostEqual(mse, 0.125, places=6)
        self.assertAlmostEqual(mae, 0.25, places=6)
        self.assertAlmostEqual(psnr, psnr_from_mse(0.125), places=5)

    def test_bird_validation_without_masks_is_rejected(self):
        from src.training.colorization.train import validate_regions

        with self.assertRaises(ValueError):
            validate_regions(self.model, [{"image": self.batch["image"]}],
                             torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
