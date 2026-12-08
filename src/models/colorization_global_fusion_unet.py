"""U-Net colorizers that mix a whole-image summary into every bottleneck position.

The plain U-Net decodes each pixel from a small neighbourhood of the 10x10 bottleneck,
so evidence far away (for example the head, which identifies the species) cannot
influence the belly's color. Here the encoder's global average pool (the same 512-number
summary its classifier reads) is copied to every bottleneck position and mixed in
with a 1x1 convolution before decoding. Nothing downstream of the bottleneck changes.
"""

import torch
from torch import nn

from src.models.colorization_unet import BirdColorizationUNet, BirdYCbCrUNet

BOTTLENECK_CHANNELS = 512


class GlobalFusionMixin:
    """Replaces decode(); the host class supplies encode(), the decoders and the output."""

    def build_fusion(self):
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * BOTTLENECK_CHANNELS, BOTTLENECK_CHANNELS, kernel_size=1),
            nn.BatchNorm2d(BOTTLENECK_CHANNELS),
            nn.ReLU(),
        )

    def decode(self, grayscale):
        x1, x2, x3, x4, x5, x6 = self.encode(grayscale)

        summary = x6.mean(dim=(2, 3), keepdim=True)  # [B, 512, 1, 1]
        summary = summary.expand(-1, -1, x6.size(2), x6.size(3))
        x6 = self.fusion(torch.cat([x6, summary], dim=1))  # [B, 512, h, w]

        d5 = self.decoder5(x6, x5)
        d4 = self.decoder4(d5, x4)
        d3 = self.decoder3(d4, x3)
        d2 = self.decoder2(d3, x2)
        return self.decoder1(d2, x1)


class BirdGlobalFusionUNet(GlobalFusionMixin, BirdColorizationUNet):
    """RGB output with global fusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.build_fusion()


class BirdGlobalFusionYCbCrUNet(GlobalFusionMixin, BirdYCbCrUNet):
    """YCbCr (luma-preserving) output with global fusion."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.build_fusion()
