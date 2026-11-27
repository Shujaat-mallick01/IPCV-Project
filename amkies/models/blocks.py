"""Reusable building blocks: conv-norm-act, residual blocks, channel / spatial attention."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_norm(kind: str, channels: int) -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "gn":
        return nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)
    if kind == "in":
        return nn.InstanceNorm2d(channels, affine=True)
    return nn.Identity()


def get_act(kind: str) -> nn.Module:
    return {"relu": nn.ReLU(inplace=True), "gelu": nn.GELU(), "silu": nn.SiLU(inplace=True),
            "lrelu": nn.LeakyReLU(0.2, inplace=True), "none": nn.Identity()}[kind]


class ConvNormAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, stride: int = 1, norm: str = "gn", act: str = "relu",
                 groups: int = 1, bias: Optional[bool] = None):
        if bias is None:
            bias = norm == "none"
        super().__init__(
            nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=bias),
            get_norm(norm, cout),
            get_act(act),
        )


class ResidualBlock(nn.Module):
    """Pre-activation-free residual block: x + f(x), with f = conv-norm-act-conv-norm."""

    def __init__(self, channels: int, norm: str = "gn", act: str = "relu", dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, bias=False),
            get_norm(norm, channels),
            get_act(act),
            nn.Conv2d(channels, channels, 3, 1, dilation, dilation=dilation, bias=False),
            get_norm(norm, channels),
        )
        self.act = get_act(act)

    def forward(self, x):
        return self.act(x + self.body(x))


class DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int, norm: str = "bn", act: str = "relu"):
        super().__init__(ConvNormAct(cin, cout, 3, 1, norm, act), ConvNormAct(cout, cout, 3, 1, norm, act))


class ChannelAttention(nn.Module):
    """Squeeze-and-excitation style channel gate using avg + max pooling (CBAM)."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, channels, 1))

    def forward(self, x):
        a = self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(a)


class SpatialAttention(nn.Module):
    """CBAM spatial gate: 7x7 conv over [mean_c, max_c]."""

    def __init__(self, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2)

    def forward(self, x):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return torch.sigmoid(self.conv(s))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 8, spatial_k: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(spatial_k)

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)
