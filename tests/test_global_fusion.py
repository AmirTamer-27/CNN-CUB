import sys
import types
import unittest
from unittest.mock import patch

import torch
from torchvision.transforms.functional import rgb_to_grayscale

try:  # kornia is only needed by the legacy Lab code that analyzeValidation still imports
    import kornia  # noqa: F401
except ImportError:
    kornia = types.ModuleType("kornia")
    kornia.color = types.ModuleType("kornia.color")
    kornia.color.lab_to_rgb = kornia.color.rgb_to_lab = lambda *a, **k: None
    sys.modules["kornia"], sys.modules["kornia.color"] = kornia, kornia.color

from src.models.bird_cnn_delayed_pooling import BirdCNNDelayedPooling
from src.models.colorization_global_fusion_unet import (
    BirdGlobalFusionUNet, BirdGlobalFusionYCbCrUNet,
)
from src.models.colorization_unet import BirdYCbCrUNet
from src.training.colorization.train import (
    ARCHITECTURES, MODEL_CLASSES, save_colorization_weights,
)


def make(model_class, **kwargs):
    torch.manual_seed(0)
    return model_class(encoder=BirdCNNDelayedPooling(num_classes=200), **kwargs).eval()


class GlobalFusionTests(unittest.TestCase):
    def test_registry_covers_both_architectures_and_color_spaces(self):
        self.assertEqual(set(ARCHITECTURES), {"unet", "global_fusion"})
        self.assertEqual(set(MODEL_CLASSES), {
            (a, c) for a in ARCHITECTURES for c in ("rgb", "ycbcr")})

    def test_shapes_and_luma_preserved(self):
        model = make(BirdGlobalFusionYCbCrUNet)
        target = torch.rand(2, 3, 64, 64)
        gray = rgb_to_grayscale(target, num_output_channels=3)
        self.assertEqual(model(gray).shape, target.shape)
        model.train()
        out = model(gray)
        self.assertTrue(torch.allclose(
            rgb_to_grayscale(out, num_output_channels=1), gray[:, :1], atol=1e-4))
        rgb_model = make(BirdGlobalFusionUNet)
        self.assertEqual(rgb_model(gray).shape, target.shape)

    def test_far_away_changes_reach_a_pixel_only_with_fusion(self):
        """Edit one bottleneck cell; only the fusion model changes the opposite corner."""
        torch.manual_seed(1)
        sizes = [(16, 128), (32, 64), (64, 32), (128, 16), (256, 8), (512, 4)]
        features = [torch.randn(1, c, s, s) for c, s in sizes]
        edited = [f.clone() for f in features]
        edited[-1][:, :, 0, 0] += 5.0  # change the top-left bottleneck cell only

        def far_corner_change(model):
            with patch.object(model, "encode", return_value=tuple(features)):
                before = model.decode(None)
            with patch.object(model, "encode", return_value=tuple(edited)):
                after = model.decode(None)
            return (before[:, :, -16:, -16:] - after[:, :, -16:, -16:]).abs().max().item()

        with torch.no_grad():
            fusion = far_corner_change(make(BirdGlobalFusionYCbCrUNet))
            plain = far_corner_change(make(BirdYCbCrUNet))
        self.assertLess(plain, 1e-6)  # plain decoder cannot see that far (float noise only)
        # Random weights give small activations, so compare relative to float noise.
        self.assertGreater(fusion, 1e-6)
        self.assertGreater(fusion, 20 * plain)

    def test_checkpoint_keeps_fusion_weights_and_reloads(self):
        import tempfile
        from pathlib import Path
        model = make(BirdGlobalFusionYCbCrUNet, trainable_encoder_blocks=["block5"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pth"
            save_colorization_weights(model, path)
            saved = torch.load(path, weights_only=True)
        self.assertTrue(any(k.startswith("fusion.") for k in saved))
        fresh = make(BirdGlobalFusionYCbCrUNet)
        missing, unexpected = fresh.load_state_dict(saved, strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(all(k.startswith("encoder.") for k in missing))

    def test_old_runs_without_architecture_param_load_as_unet(self):
        from src.training.colorization import analyzeValidation as analysis

        class Run:
            class data:
                params = {"color_space": "rgb"}

        with patch.object(analysis, "MlflowClient") as client, \
                patch.object(analysis.mlflow, "set_tracking_uri"):
            client.return_value.get_run.return_value = Run
            self.assertEqual(analysis.read_architecture("x"), "unet")


if __name__ == "__main__":
    unittest.main()
