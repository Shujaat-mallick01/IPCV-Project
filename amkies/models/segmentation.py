"""Edge-aware U-Net: encoder-decoder segmentation network with an auxiliary boundary head.

The boundary head predicts a binary edge map from the finest decoder features.  When
`boundary_fusion` is on, the predicted boundary probability is concatenated back into the
segmentation head so that class predictions are conditioned on the detected contours
("edge-aware").  Both outputs are supervised (CE/Dice for classes, BCE for boundaries).
"""
from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import DoubleConv


class Down(nn.Module):
    def __init__(self, cin, cout, norm):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(cin, cout, norm)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, cin, cskip, cout, norm, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                    nn.Conv2d(cin, cin // 2, 1))
        else:
            self.up = nn.ConvTranspose2d(cin, cin // 2, 2, stride=2)
        self.conv = DoubleConv(cin // 2 + cskip, cout, norm)

    def forward(self, x, skip):
        x = self.up(x)
        dh, dw = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        if dh or dw:
            x = F.pad(x, (dw // 2, dw - dw // 2, dh // 2, dh - dh // 2))
        return self.conv(torch.cat([skip, x], dim=1))


class EdgeAwareUNet(nn.Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 19, channels: Sequence[int] = (32, 64, 128, 256),
                 norm: str = "bn", boundary_head: bool = True, boundary_fusion: bool = True, bilinear: bool = False,
                 dropout: float = 0.0):
        super().__init__()
        chs = list(channels)
        self.inc = DoubleConv(in_channels, chs[0], norm)
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1], norm) for i in range(len(chs) - 1)])
        self.ups = nn.ModuleList([Up(chs[i + 1], chs[i], chs[i], norm, bilinear) for i in reversed(range(len(chs) - 1))])
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.use_boundary = boundary_head
        self.boundary_fusion = boundary_fusion and boundary_head
        if boundary_head:
            self.boundary_head = nn.Sequential(nn.Conv2d(chs[0], chs[0] // 2, 3, padding=1), nn.ReLU(inplace=True),
                                               nn.Conv2d(chs[0] // 2, 1, 1))
        head_in = chs[0] + (1 if self.boundary_fusion else 0)
        self.seg_head = nn.Sequential(nn.Conv2d(head_in, chs[0], 3, padding=1), nn.ReLU(inplace=True),
                                      nn.Conv2d(chs[0], num_classes, 1))
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # pad to a multiple of 2**depth so skip connections align
        depth = len(self.downs)
        f = 2 ** depth
        H, W = x.shape[-2:]
        ph, pw = (-H) % f, (-W) % f
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(skips[-1]))
        y = self.dropout(skips[-1])
        for i, up in enumerate(self.ups):
            y = up(y, skips[-2 - i])
        out: Dict[str, torch.Tensor] = {}
        if self.use_boundary:
            b = self.boundary_head(y)
            out["boundary_logits"] = b[:, :, :H, :W]
            if self.boundary_fusion:
                y = torch.cat([y, torch.sigmoid(b)], dim=1)
        out["logits"] = self.seg_head(y)[:, :, :H, :W]
        out["decoder_features"] = y[:, :, :H, :W]
        return out
