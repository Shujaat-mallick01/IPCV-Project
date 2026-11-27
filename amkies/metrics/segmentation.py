"""Segmentation metrics accumulated through a confusion matrix: mIoU, per-class IoU, Dice/F1, accuracies."""
from typing import Dict, List, Optional

import numpy as np
import torch


class ConfusionMatrix:
    def __init__(self, num_classes: int, ignore_index: int = 255, class_names: Optional[List[str]] = None):
        self.n = num_classes
        self.ignore_index = ignore_index
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def reset(self):
        self.mat.zero_()

    @torch.no_grad()
    def update(self, pred: torch.Tensor, target: torch.Tensor) -> None:
        """pred, target: (B,H,W) integer tensors (pred may also be (B,C,H,W) logits)."""
        if pred.dim() == 4:
            pred = pred.argmax(1)
        pred, target = pred.flatten().cpu(), target.flatten().cpu()
        valid = target != self.ignore_index
        idx = target[valid] * self.n + pred[valid]
        self.mat += torch.bincount(idx, minlength=self.n ** 2).view(self.n, self.n)

    def compute(self) -> Dict[str, object]:
        m = self.mat.double()
        tp = m.diag()
        fp = m.sum(0) - tp
        fn = m.sum(1) - tp
        denom_iou = tp + fp + fn
        iou = tp / denom_iou.clamp_min(1)
        dice = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
        present = m.sum(1) > 0  # classes that occur in the ground truth
        pixel_acc = (tp.sum() / m.sum().clamp_min(1)).item()
        class_acc = tp / m.sum(1).clamp_min(1)
        return {
            "miou": iou[present].mean().item() if present.any() else float("nan"),
            "mdice": dice[present].mean().item() if present.any() else float("nan"),
            "pixel_acc": pixel_acc,
            "mean_acc": class_acc[present].mean().item() if present.any() else float("nan"),
            "per_class_iou": {n: (iou[i].item() if present[i] else float("nan")) for i, n in enumerate(self.class_names)},
            "per_class_dice": {n: (dice[i].item() if present[i] else float("nan")) for i, n in enumerate(self.class_names)},
            "support": {n: int(m[i].sum().item()) for i, n in enumerate(self.class_names)},
        }


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 255) -> float:
    cm = ConfusionMatrix(num_classes, ignore_index)
    cm.update(pred, target)
    return cm.compute()["mdice"]


def miou(pred: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 255) -> float:
    cm = ConfusionMatrix(num_classes, ignore_index)
    cm.update(pred, target)
    return cm.compute()["miou"]
