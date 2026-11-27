"""Fusion of the spatial and wavelet-frequency feature branches."""
import torch
import torch.nn as nn

from .blocks import ChannelAttention, SpatialAttention, ConvNormAct


class AttentionFusion(nn.Module):
    """Fuse two aligned feature maps.

    mode = "attention": concat -> channel attention (re-weights which branch/channel matters)
                        -> spatial attention (where it matters) -> 1x1 projection.
    mode = "concat":    plain concat + 1x1 projection (ablation: no attention).
    mode = "sum":       element-wise sum (ablation: no learned fusion).
    """

    def __init__(self, channels: int, mode: str = "attention", use_channel: bool = True,
                 use_spatial: bool = True, norm: str = "gn"):
        super().__init__()
        self.mode = mode
        self.use_channel = use_channel and mode == "attention"
        self.use_spatial = use_spatial and mode == "attention"
        if mode in ("attention", "concat"):
            self.proj = ConvNormAct(2 * channels, channels, 1, 1, norm, "relu")
        if self.use_channel:
            self.ca = ChannelAttention(2 * channels)
        if self.use_spatial:
            self.sa = SpatialAttention(7)
        self.last_gates = {}

    def forward(self, spatial: torch.Tensor, frequency: torch.Tensor) -> torch.Tensor:
        if self.mode == "sum":
            return spatial + frequency
        x = torch.cat([spatial, frequency], dim=1)
        if self.use_channel:
            ca = self.ca(x)
            x = x * ca
            self.last_gates["channel"] = ca.detach()
        if self.use_spatial:
            sa = self.sa(x)
            x = x * sa
            self.last_gates["spatial"] = sa.detach()
        return self.proj(x)
