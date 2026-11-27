"""Joint objective = enhancement + segmentation + kernel regularisation, with stage-dependent terms."""
from typing import Any, Dict, Iterable, Tuple

import torch
import torch.nn as nn

from .enhancement import EnhancementLoss
from .segmentation import SegmentationLoss


class RegularizationLoss(nn.Module):
    """Weighted sum of the kernel-mixture regularisers exposed by the model (entropy, TV, residual norm).

    A *positive* entropy weight penalises diffuse mixtures (encourages confident kernel choices);
    a negative weight encourages diversity.  TV encourages spatially smooth kernel fields.
    """

    def __init__(self, weight_entropy: float = 0.0, weight_tv: float = 0.01, residual_norm: float = 1e-4):
        super().__init__()
        self.w = {"weight_entropy": weight_entropy, "weight_tv": weight_tv, "residual_norm": residual_norm}

    def forward(self, regs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        comps = {f"reg_{k}": v for k, v in regs.items() if self.w.get(k, 0.0)}
        total = sum(self.w[k[4:]] * v for k, v in comps.items()) if comps else torch.tensor(0.0)
        return total, comps


class JointLoss(nn.Module):
    def __init__(self, cfg: Dict[str, Any], ignore_index: int = 255):
        super().__init__()
        self.enh = EnhancementLoss(**cfg.get("enhancement", {}))
        self.seg = SegmentationLoss(ignore_index=ignore_index, **cfg.get("segmentation", {}))
        self.reg = RegularizationLoss(**cfg.get("regularization", {}))
        j = cfg.get("joint", {})
        self.w_enh, self.w_seg = j.get("enhancement", 1.0), j.get("segmentation", 1.0)

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], model: nn.Module,
                active: Iterable[str] = ("enhancement", "segmentation", "regularization")) -> Tuple[torch.Tensor, Dict[str, float]]:
        active = set(active)
        total = 0.0
        comps: Dict[str, torch.Tensor] = {}
        if "enhancement" in active and "enhanced" in out:
            l, c = self.enh(out["enhanced"], batch["clean"])
            total = total + self.w_enh * l
            comps.update(c)
            comps["loss_enhancement"] = l
        if "segmentation" in active and "logits" in out:
            l, c = self.seg(out, batch["mask"])
            total = total + self.w_seg * l
            comps.update(c)
            comps["loss_segmentation"] = l
        if "regularization" in active:
            regs = model.regularizers(out) if hasattr(model, "regularizers") else {}
            if regs:
                l, c = self.reg(regs)
                total = total + l
                comps.update(c)
                comps["loss_regularization"] = l
        if not torch.is_tensor(total):
            total = torch.zeros((), device=batch["clean"].device, requires_grad=True)
        return total, {k: float(v.detach()) for k, v in comps.items()}
