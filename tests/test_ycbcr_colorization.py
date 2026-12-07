import unittest

import torch
from torchvision.transforms.functional import rgb_to_grayscale

from src.models.bird_cnn_delayed_pooling import BirdCNNDelayedPooling
from src.models.colorization_unet import BirdYCbCrUNet, ycbcr_to_rgb
from src.training.colorization.train import COLOR_SPACES, predict_rgb


class YCbCrTests(unittest.TestCase):
    def test_only_rgb_and_ycbcr(self):
        self.assertEqual(set(COLOR_SPACES), {"rgb", "ycbcr"})

    def test_luma_is_preserved_exactly(self):
        luma = torch.rand(2, 1, 8, 8)
        rgb = ycbcr_to_rgb(luma, torch.randn(2, 1, 8, 8) * 0.2, torch.randn(2, 1, 8, 8) * 0.2)
        gray = rgb_to_grayscale(rgb, num_output_channels=1)
        self.assertTrue(torch.allclose(gray, luma, atol=1e-5))

    def test_zero_chroma_gives_gray(self):
        luma = torch.rand(1, 1, 4, 4)
        rgb = ycbcr_to_rgb(luma, torch.zeros_like(luma), torch.zeros_like(luma))
        self.assertTrue(torch.allclose(rgb, luma.expand(1, 3, 4, 4), atol=1e-3))

    def test_model_output_shape_luma_and_clamp(self):
        model = BirdYCbCrUNet(encoder=BirdCNNDelayedPooling(num_classes=200))
        target = torch.rand(2, 3, 64, 64)
        model.eval()
        prediction, _ = predict_rgb(model, target)
        self.assertEqual(prediction.shape, target.shape)
        self.assertGreaterEqual(prediction.min().item(), 0.0)
        self.assertLessEqual(prediction.max().item(), 1.0)
        model.train()
        gray = rgb_to_grayscale(target, num_output_channels=3)
        unclamped = model(gray)
        self.assertTrue(torch.allclose(
            rgb_to_grayscale(unclamped, num_output_channels=1), gray[:, :1], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
