"""Enhancement objectives: pixel reconstruction (L1 / Charbonnier), structural (1 - SSIM), edge consistency."""
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..analysis.local_features import rgb_to_luma
from ..metrics.image_quality import ssim


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        return torch.sqrt((pred - target) ** 2 + self.eps ** 2).mean()


class SSIMLoss(nn.Module):
    def forward(self, pred, target):
        return 1.0 - ssim(pred.clamp(0, 1), target)


class EdgeLoss(nn.Module):
    """L1 distance between Sobel gradients of the luminance of prediction and target."""

    def __init__(self):
        super().__init__()
        gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
        self.register_buffer("gx", gx.view(1, 1, 3, 3))
        self.register_buffer("gy", gx.t().contiguous().view(1, 1, 3, 3))

    def grads(self, x):
        y = F.pad(rgb_to_luma(x), (1, 1, 1, 1), mode="reflect")
        return F.conv2d(y, self.gx), F.conv2d(y, self.gy)

    def forward(self, pred, target):
        px, py = self.grads(pred)
        tx, ty = self.grads(target)
        return (px - tx).abs().mean() + (py - ty).abs().mean()


class EnhancementLoss(nn.Module):
    def __init__(self, pixel: float = 1.0, ssim: float = 0.5, edge: float = 0.3, pixel_type: str = "charbonnier"):
        super().__init__()
        self.w = {"pixel": pixel, "ssim": ssim, "edge": edge}
        self.pixel = CharbonnierLoss() if pixel_type == "charbonnier" else nn.L1Loss()
        self.ssim = SSIMLoss()
        self.edge = EdgeLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        comps = {}
        if self.w["pixel"]:
            comps["enh_pixel"] = self.pixel(pred, target)
        if self.w["ssim"]:
            comps["enh_ssim"] = self.ssim(pred, target)
        if self.w["edge"]:
            comps["enh_edge"] = self.edge(pred, target)
        total = sum(self.w[k.split("_")[1]] * v for k, v in comps.items())
        return total, comps
