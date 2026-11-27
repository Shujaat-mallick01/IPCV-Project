"""Spatial (residual-conv) and frequency (DWT) feature branches, aligned at full resolution."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvNormAct, ResidualBlock
from .wavelet import DWT2D


class SpatialBranch(nn.Module):
    """Stem conv followed by residual blocks; preserves resolution."""

    def __init__(self, in_channels: int, channels: int = 32, num_blocks: int = 3, norm: str = "gn",
                 dilations=(1, 1, 1)):
        super().__init__()
        self.stem = ConvNormAct(in_channels, channels, 3, 1, norm, "relu")
        dil = list(dilations) + [1] * max(0, num_blocks - len(dilations))
        self.blocks = nn.Sequential(*[ResidualBlock(channels, norm, "relu", dil[i]) for i in range(num_blocks)])

    def forward(self, x):
        return self.blocks(self.stem(x))


class WaveletBranch(nn.Module):
    """DWT sub-band encoder.

    Each level: DWT -> (LL, LH, HL, HH) for every input channel -> lightweight conv encoder.
    Level outputs are brought back to full resolution with learned transposed convolutions and
    summed, so the branch is aligned with the spatial branch for fusion.
    """

    def __init__(self, in_channels: int, channels: int = 32, wavelet: str = "haar", levels: int = 1,
                 norm: str = "gn", num_blocks: int = 1):
        super().__init__()
        self.dwt = DWT2D(wavelet)
        self.levels = levels
        self.encoders = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        cin = in_channels
        for lvl in range(levels):
            enc = nn.Sequential(ConvNormAct(4 * cin, channels, 3, 1, norm, "relu"),
                                *[ResidualBlock(channels, norm) for _ in range(num_blocks)])
            self.encoders.append(enc)
            ups = []
            for _ in range(lvl + 1):
                ups += [nn.ConvTranspose2d(channels, channels, 2, stride=2), nn.ReLU(inplace=True)]
            self.upsamplers.append(nn.Sequential(*ups))  # the LL band keeps `in_channels`, so cin is unchanged
        self.last_subbands = None

    def forward(self, x):
        B, C, H, W = x.shape
        # make spatial size divisible by 2**levels
        f = 2 ** self.levels
        ph, pw = (-H) % f, (-W) % f
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        out = 0
        cur = x
        bands = []
        for lvl in range(self.levels):
            c = self.dwt(cur)                      # (B,4C,h,w)
            bands.append(c.detach())
            feat = self.encoders[lvl](c)
            out = out + self.upsamplers[lvl](feat)
            Bc, C4, h, w = c.shape
            cur = c.view(Bc, C4 // 4, 4, h, w)[:, :, 0]  # LL -> next level
        self.last_subbands = bands
        return out[:, :, :H, :W]
