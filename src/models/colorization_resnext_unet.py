"""U-Net colorizers built on the fine-tuned ResNeXt-101 bird classifier.

The encoder is the torchvision ResNeXt-101 (32x8d) from the transfer-learning run, with
its classifier head removed. The decoder is sized to ResNeXt's own stage widths instead
of the Phase 1 CNN's, so every skip connection enters at its full width:

    input  3 x H x W         (gray, used directly as the full-resolution skip)
    stem   64 x H/2          (conv1, bn1, relu)
    layer1 256 x H/4
    layer2 512 x H/8
    layer3 1024 x H/16
    layer4 2048 x H/32       (bottleneck)

ResNeXt was trained on ImageNet-normalized color images, so the model normalizes the
[0, 1] gray input itself. The training loop and the YCbCr head (which reads the raw
gray channel as luma) therefore keep working on [0, 1] images.
"""

import torch
from torch import nn
from torchvision.models import resnext101_32x8d

from src.models.colorization_unet import DecoderBlock, ycbcr_to_rgb

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Trainable-stage name -> the ResNeXt submodules it covers.
ENCODER_STAGES = {
    "stem": ("conv1", "bn1"),
    "layer1": ("layer1",),
    "layer2": ("layer2",),
    "layer3": ("layer3",),
    "layer4": ("layer4",),
}
STAGE_CHANNELS = {"stem": 64, "layer1": 256, "layer2": 512, "layer3": 1024, "layer4": 2048}
FUSION_CHANNELS = 512


def build_resnext_backbone():
    """An untrained ResNeXt-101 32x8d without its classifier (weights are loaded later)."""
    backbone = resnext101_32x8d(weights=None)
    backbone.fc = nn.Identity()
    return backbone


class ResNeXtColorizationUNet(nn.Module):
    """Predict a 3-channel RGB image from a 3-channel grayscale image in [0, 1]."""

    def __init__(self, encoder=None, trainable_encoder_blocks=None,
                 adapt_trainable_batch_norm=False):
        super().__init__()
        self.encoder = encoder if encoder is not None else build_resnext_backbone()
        self.encoder.fc = nn.Identity()  # the classifier head is not used
        self.register_buffer(
            "input_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "input_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        bottleneck = self.build_bottleneck()
        self.decoder4 = DecoderBlock(bottleneck, STAGE_CHANNELS["layer3"], 256)  # H/16
        self.decoder3 = DecoderBlock(256, STAGE_CHANNELS["layer2"], 128)         # H/8
        self.decoder2 = DecoderBlock(128, STAGE_CHANNELS["layer1"], 64)          # H/4
        self.decoder1 = DecoderBlock(64, STAGE_CHANNELS["stem"], 32)             # H/2
        self.decoder0 = DecoderBlock(32, 3, 16)                                  # H, gray skip
        self.output_layer = nn.Conv2d(16, self.output_channels(), kernel_size=1)

        self.trainable_encoder_blocks = []
        self.adapt_trainable_batch_norm = adapt_trainable_batch_norm
        self.set_trainable_encoder_blocks(trainable_encoder_blocks or [])

    # Hooks that subclasses override -------------------------------------------------
    def build_bottleneck(self):
        """Build any bottleneck module; return the channels decoder4 receives."""
        return STAGE_CHANNELS["layer4"]

    def bottleneck(self, layer4_features):
        return layer4_features

    def output_channels(self):
        return 3

    # Freezing ----------------------------------------------------------------------
    def encoder_modules(self, block_names):
        return [getattr(self.encoder, module_name)
                for block_name in block_names
                for module_name in ENCODER_STAGES[block_name]]

    def trainable_encoder_prefixes(self):
        """State-dict prefixes of the fine-tuned encoder weights (used when saving)."""
        return [f"encoder.{module_name}."
                for block_name in self.trainable_encoder_blocks
                for module_name in ENCODER_STAGES[block_name]]

    def set_trainable_encoder_blocks(self, block_names):
        """Freeze the encoder, then unfreeze only the requested ResNeXt stages."""
        invalid = [name for name in block_names if name not in ENCODER_STAGES]
        if invalid:
            raise ValueError(
                f"Invalid encoder blocks: {invalid}. Choose from {list(ENCODER_STAGES)}.")

        for parameter in self.encoder.parameters():
            parameter.requires_grad = False
        for module in self.encoder_modules(block_names):
            for parameter in module.parameters():
                parameter.requires_grad = True

        self.trainable_encoder_blocks = list(block_names)
        self.encoder.eval()

    def train(self, mode=True):
        """The encoder's BatchNorm stays in eval mode unless adaptation is requested."""
        super().train(mode)
        self.encoder.eval()
        if mode and self.adapt_trainable_batch_norm:
            for module in self.encoder_modules(self.trainable_encoder_blocks):
                for layer in module.modules():
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.train()
        return self

    # Forward -----------------------------------------------------------------------
    def _encode(self, grayscale):
        encoder = self.encoder
        x = (grayscale - self.input_mean) / self.input_std
        stem = encoder.relu(encoder.bn1(encoder.conv1(x)))  # [B, 64,   H/2]
        layer1 = encoder.layer1(encoder.maxpool(stem))      # [B, 256,  H/4]
        layer2 = encoder.layer2(layer1)                     # [B, 512,  H/8]
        layer3 = encoder.layer3(layer2)                     # [B, 1024, H/16]
        layer4 = encoder.layer4(layer3)                     # [B, 2048, H/32]
        return stem, layer1, layer2, layer3, layer4

    def encode(self, grayscale):
        """Return the gray input plus the five ResNeXt feature maps, finest first."""
        if self.trainable_encoder_blocks:
            features = self._encode(grayscale)
        else:
            # A fully frozen encoder needs no autograd graph: saves memory and time.
            with torch.no_grad():
                features = self._encode(grayscale)
        return (grayscale, *features)

    def decode(self, grayscale):
        gray, stem, layer1, layer2, layer3, layer4 = self.encode(grayscale)
        d4 = self.decoder4(self.bottleneck(layer4), layer3)
        d3 = self.decoder3(d4, layer2)
        d2 = self.decoder2(d3, layer1)
        d1 = self.decoder1(d2, stem)
        return self.decoder0(d1, gray)

    def forward(self, grayscale):
        # RGB targets are expected to be normalized to [0, 1].
        return torch.sigmoid(self.output_layer(self.decode(grayscale)))


class ResNeXtYCbCrUNet(ResNeXtColorizationUNet):
    """Predict only Cb/Cr; the input gray channel is used unchanged as luma."""

    def output_channels(self):
        return 2

    def forward(self, grayscale):
        luma = grayscale[:, :1]
        chroma = 0.5 * torch.tanh(self.output_layer(self.decode(grayscale)))
        rgb = ycbcr_to_rgb(luma, chroma[:, :1], chroma[:, 1:])
        # Train unclamped so gradients survive; clamp for scoring/display.
        return rgb if self.training else rgb.clamp(0.0, 1.0)


class ResNeXtGlobalFusionMixin:
    """Global fusion at the bottleneck, adapted to ResNeXt's 2048 channels.

    layer4 is first reduced to 512 channels. The whole-image summary is the 2048-number
    global average of layer4 (exactly the vector the classifier head read), copied to
    every position, concatenated with the reduced local features and mixed by a 1x1
    convolution back to 512 channels.
    """

    def build_bottleneck(self):
        width = STAGE_CHANNELS["layer4"]
        self.reduce = nn.Sequential(
            nn.Conv2d(width, FUSION_CHANNELS, kernel_size=1),
            nn.BatchNorm2d(FUSION_CHANNELS),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(FUSION_CHANNELS + width, FUSION_CHANNELS, kernel_size=1),
            nn.BatchNorm2d(FUSION_CHANNELS),
            nn.ReLU(),
        )
        return FUSION_CHANNELS

    def bottleneck(self, layer4_features):
        local = self.reduce(layer4_features)                          # [B, 512, h, w]
        summary = layer4_features.mean(dim=(2, 3), keepdim=True)      # [B, 2048, 1, 1]
        summary = summary.expand(-1, -1, local.size(2), local.size(3))
        return self.fusion(torch.cat([local, summary], dim=1))        # [B, 512, h, w]


class ResNeXtGlobalFusionUNet(ResNeXtGlobalFusionMixin, ResNeXtColorizationUNet):
    """RGB output with global fusion."""


class ResNeXtGlobalFusionYCbCrUNet(ResNeXtGlobalFusionMixin, ResNeXtYCbCrUNet):
    """YCbCr (luma-preserving) output with global fusion."""
