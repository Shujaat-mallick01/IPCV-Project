"""Segmentation objectives: cross-entropy, soft Dice, boundary-head BCE and boundary-weighted CE."""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.boundary import mask_to_boundary, onehot


class SoftDiceLoss(nn.Module):
    def __init__(self, ignore_index: int = 255, smooth: float = 1.0):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        C = logits.shape[1]
        probs = F.softmax(logits, 1)
        oh = onehot(target, C, self.ignore_index)
        valid = (target != self.ignore_index).unsqueeze(1).float()
        probs = probs * valid
        inter = (probs * oh).sum((0, 2, 3))
        denom = probs.sum((0, 2, 3)) + oh.sum((0, 2, 3))
        present = oh.sum((0, 2, 3)) > 0
        dice = (2 * inter + self.smooth) / (denom + self.smooth)
        return (1 - dice[present]).mean() if present.any() else logits.sum() * 0


class BoundaryBCELoss(nn.Module):
    """BCE between the boundary head and boundaries derived from the ground-truth mask."""

    def __init__(self, pos_weight: float = 5.0, thickness: int = 2, ignore_index: int = 255):
        super().__init__()
        self.pos_weight = pos_weight
        self.thickness = thickness
        self.ignore_index = ignore_index

    def forward(self, boundary_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gt = mask_to_boundary(target, self.ignore_index, self.thickness)
        valid = (target != self.ignore_index).unsqueeze(1).float()
        pw = torch.tensor(self.pos_weight, device=boundary_logits.device)
        loss = F.binary_cross_entropy_with_logits(boundary_logits, gt, pos_weight=pw, reduction="none")
        return (loss * valid).sum() / valid.sum().clamp_min(1)


class BoundaryWeightedCE(nn.Module):
    """Cross-entropy whose per-pixel weight grows near ground-truth boundaries (distance-transform style)."""

    def __init__(self, weight: float = 2.0, thickness: int = 5, ignore_index: int = 255):
        super().__init__()
        self.weight, self.thickness, self.ignore_index = weight, thickness, ignore_index

    def forward(self, logits, target):
        band = mask_to_boundary(target, self.ignore_index, self.thickness).squeeze(1)
        w = 1.0 + self.weight * band
        ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction="none")
        valid = (target != self.ignore_index).float()
        return (ce * w * valid).sum() / (w * valid).sum().clamp_min(1)


class SegmentationLoss(nn.Module):
    def __init__(self, ce: float = 1.0, dice: float = 0.5, boundary: float = 0.5, boundary_pos_weight: float = 5.0,
                 boundary_thickness: int = 2, boundary_weighted_ce: float = 0.0, ignore_index: int = 255,
                 class_weights: Optional[torch.Tensor] = None):
        super().__init__()
        self.w = {"ce": ce, "dice": dice, "boundary": boundary, "bwce": boundary_weighted_ce}
        self.ignore_index = ignore_index
        self.register_buffer("class_weights", class_weights if class_weights is not None else torch.empty(0))
        self.dice = SoftDiceLoss(ignore_index)
        self.boundary = BoundaryBCELoss(boundary_pos_weight, boundary_thickness, ignore_index)
        self.bwce = BoundaryWeightedCE(ignore_index=ignore_index)

    def forward(self, out: Dict[str, torch.Tensor], target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits = out["logits"]
        comps = {}
        if self.w["ce"]:
            cw = self.class_weights if self.class_weights.numel() else None
            comps["seg_ce"] = F.cross_entropy(logits, target, weight=cw, ignore_index=self.ignore_index)
        if self.w["dice"]:
            comps["seg_dice"] = self.dice(logits, target)
        if self.w["boundary"] and "boundary_logits" in out:
            comps["seg_boundary"] = self.boundary(out["boundary_logits"], target)
        if self.w["bwce"]:
            comps["seg_bwce"] = self.bwce(logits, target)
        total = sum(self.w[k.split("_", 1)[1]] * v for k, v in comps.items())
        return total, comps
