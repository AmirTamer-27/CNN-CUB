import unittest

import torch
from torchvision.transforms.functional import rgb_to_grayscale

from src.models.colorization_resnext_unet import (
    ResNeXtColorizationUNet, ResNeXtGlobalFusionUNet,
    ResNeXtGlobalFusionYCbCrUNet, ResNeXtYCbCrUNet, build_resnext_backbone,
)
from src.training.colorization.resnext_encoder import check_source_run
from src.training.colorization.train import (
    RESNEXT_MODEL_CLASSES, predict_rgb, save_colorization_weights,
)

SIZE = 64  # any multiple of 32 works; small to keep the CPU test fast


def gray_batch(batch=2):
    return rgb_to_grayscale(torch.rand(batch, 3, SIZE, SIZE), num_output_channels=3)


class ResNeXtColorizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.backbone_state = build_resnext_backbone().state_dict()

    def make(self, model_class, **kwargs):
        encoder = build_resnext_backbone()
        encoder.load_state_dict(self.backbone_state)
        return model_class(encoder=encoder, **kwargs)

    def test_every_variant_outputs_rgb_at_input_size(self):
        for key, model_class in RESNEXT_MODEL_CLASSES.items():
            with self.subTest(key=key):
                model = self.make(model_class).eval()
                with torch.no_grad():
                    out = model(gray_batch())
                self.assertEqual(out.shape, (2, 3, SIZE, SIZE))
                self.assertGreaterEqual(out.min().item(), 0.0)
                self.assertLessEqual(out.max().item(), 1.0)

    def test_skip_shapes_match_resnext_stages(self):
        model = self.make(ResNeXtColorizationUNet)
        features = model.encode(gray_batch(1))
        expected = [(3, SIZE), (64, SIZE // 2), (256, SIZE // 4), (512, SIZE // 8),
                    (1024, SIZE // 16), (2048, SIZE // 32)]
        self.assertEqual([(f.size(1), f.size(2)) for f in features], expected)

    def test_frozen_encoder_trains_only_decoder(self):
        model = self.make(ResNeXtGlobalFusionYCbCrUNet).train()
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        self.assertFalse(model.encoder.training)  # BatchNorm statistics stay fixed
        prediction = model(gray_batch())
        prediction.mean().backward()
        self.assertIsNotNone(model.decoder4.refine[0].weight.grad)
        self.assertIsNotNone(model.fusion[0].weight.grad)
        self.assertIsNone(model.encoder.layer4[0].conv1.weight.grad)

    def test_unfreezing_layer4_only(self):
        model = self.make(ResNeXtColorizationUNet, trainable_encoder_blocks=["layer4"])
        trainable = {n.split(".")[0] for n, p in model.encoder.named_parameters()
                     if p.requires_grad}
        self.assertEqual(trainable, {"layer4"})
        with self.assertRaises(ValueError):
            self.make(ResNeXtColorizationUNet, trainable_encoder_blocks=["block6"])

    def test_ycbcr_preserves_input_luma(self):
        model = self.make(ResNeXtYCbCrUNet).eval()
        target = torch.rand(2, 3, SIZE, SIZE)
        with torch.no_grad():
            prediction, _ = predict_rgb(model, target)
        luma = rgb_to_grayscale(target, num_output_channels=1)
        recomputed = rgb_to_grayscale(prediction, num_output_channels=1)
        # Clamping to [0, 1] can only move a few saturated pixels.
        close = (recomputed - luma).abs() < 1e-4
        self.assertGreater(close.float().mean().item(), 0.95)

    def test_encoder_input_is_imagenet_normalized(self):
        model = self.make(ResNeXtColorizationUNet).eval()
        gray = gray_batch(1)
        normalized = (gray - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / \
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        enc = model.encoder
        expected = enc.relu(enc.bn1(enc.conv1(normalized)))
        self.assertTrue(torch.allclose(model.encode(gray)[1], expected, atol=1e-5))

    def test_saved_weights_hold_decoder_and_trained_stages_only(self):
        import tempfile, os
        model = self.make(ResNeXtGlobalFusionUNet, trainable_encoder_blocks=["stem"])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "w.pth")
            save_colorization_weights(model, path)
            saved = torch.load(path, weights_only=True)
        encoder_keys = {k.split(".")[1] for k in saved if k.startswith("encoder.")}
        self.assertEqual(encoder_keys, {"conv1", "bn1"})
        self.assertIn("fusion.0.weight", saved)
        self.assertIn("decoder0.refine.0.weight", saved)


class SourceRunCheckTests(unittest.TestCase):
    PARAMS = {"model": "resnext101", "image_size": "320", "use_bounding_boxes": "True",
              "seed": "42", "validation_fraction": "0.2",
              "train_dataset": "Multimodal-Fatima/CUB_train"}
    CONFIG = {"image_size": 320, "use_bounding_boxes": True, "seed": 42,
              "validation_fraction": 0.2, "train_dataset": "Multimodal-Fatima/CUB_train"}

    def test_matching_run_passes(self):
        check_source_run(self.PARAMS, self.CONFIG)

    def test_mismatches_are_rejected(self):
        for key, value in [("model", "bird_cnn_delayed_pooling"), ("seed", "7"),
                           ("use_bounding_boxes", "False"), ("image_size", "224")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_source_run({**self.PARAMS, key: value}, self.CONFIG)


if __name__ == "__main__":
    unittest.main()
