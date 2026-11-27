"""Top-level AMKIES model: enhancement network + edge-aware segmentation network.

`seg_input` selects what the segmentation network consumes:
  * "enhanced"           - the enhanced RGB image (default)
  * "enhanced+features"  - enhanced image concatenated with the fused enhancement features
  * "degraded"           - the raw (degraded) input; bypasses enhancement (baseline / ablation)
"""
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .enhancement import EnhancementNet
from .segmentation import EdgeAwareUNet


class AMKIES(nn.Module):
    def __init__(self, enhancement: Optional[Dict[str, Any]] = None, segmentation: Optional[Dict[str, Any]] = None,
                 use_enhancement: bool = True, use_segmentation: bool = True, seg_input: str = "enhanced",
                 num_classes: int = 19, detach_enhanced_for_seg: bool = False):
        super().__init__()
        enhancement = dict(enhancement or {})
        segmentation = dict(segmentation or {})
        self.use_enhancement = use_enhancement
        self.use_segmentation = use_segmentation
        self.seg_input = seg_input if use_enhancement else "degraded"
        self.detach_enhanced_for_seg = detach_enhanced_for_seg
        self.enhancement = EnhancementNet(**enhancement) if use_enhancement else None
        if use_segmentation:
            in_ch = 3
            if self.seg_input == "enhanced+features":
                in_ch += self.enhancement.channels
            segmentation.setdefault("num_classes", num_classes)
            self.segmentation = EdgeAwareUNet(in_channels=in_ch, **segmentation)
        else:
            self.segmentation = None

    def forward(self, x: torch.Tensor, run_segmentation: bool = True) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {"input": x}
        if self.enhancement is not None:
            out.update(self.enhancement(x))
        if self.segmentation is not None and run_segmentation:
            if self.seg_input == "degraded" or self.enhancement is None:
                seg_in = x
            else:
                enh = out["enhanced"]
                if self.detach_enhanced_for_seg:
                    enh = enh.detach()
                seg_in = enh.clamp(0, 1)
                if self.seg_input == "enhanced+features":
                    feats = out["features"].detach() if self.detach_enhanced_for_seg else out["features"]
                    seg_in = torch.cat([seg_in, feats], 1)
            out.update(self.segmentation(seg_in))
        return out

    def regularizers(self, out):
        if self.enhancement is None or "weights" not in out:
            return {}
        return self.enhancement.regularizers(out)

    def parameter_groups(self):
        groups = {}
        if self.enhancement is not None:
            groups["enhancement"] = list(self.enhancement.parameters())
        if self.segmentation is not None:
            groups["segmentation"] = list(self.segmentation.parameters())
        return groups


def build_model(cfg: Dict[str, Any]) -> AMKIES:
    """Build from the `model` section of a config dict."""
    m = dict(cfg)
    return AMKIES(
        enhancement=m.get("enhancement", {}),
        segmentation=m.get("segmentation", {}),
        use_enhancement=m.get("use_enhancement", True),
        use_segmentation=m.get("use_segmentation", True),
        seg_input=m.get("seg_input", "enhanced"),
        num_classes=m.get("num_classes", 19),
        detach_enhanced_for_seg=m.get("detach_enhanced_for_seg", False),
    )
