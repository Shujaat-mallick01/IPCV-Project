"""Adaptive multi-kernel enhancement network.

Pipeline (see proposal Section 5.1, layers 2-5):

    x --> LocalImageAnalysis --> [x, analysis] --> GatingNetwork --> weights w(p), gate a(p)
    x --> AdaptiveKernelConv(w, a) --> x_adapt
    [x, x_adapt, analysis] --> SpatialBranch  --\
                                                 >-- AttentionFusion --> head --> residual r
    x_adapt --> WaveletBranch (DWT encoder)   --/
    enhanced = x + r
"""
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..analysis.local_features import LocalImageAnalysis, FEATURE_NAMES
from .blocks import ConvNormAct
from .branches import SpatialBranch, WaveletBranch
from .fusion import AttentionFusion
from .kernel_generation import AdaptiveKernelConv, GatingNetwork, GlobalMixture, KernelBank


class EnhancementNet(nn.Module):
    def __init__(self, in_channels: int = 3, channels: int = 32, num_res_blocks: int = 3,
                 kernel_names=None, kernel_size: int = 5, gating_hidden: int = 32, gating_stride: int = 4,
                 temperature: float = 1.0, adaptive_kernels: bool = True, residual_kernel: bool = True,
                 adaptive_on_features: bool = False, wavelet: Optional[str] = "haar", wavelet_levels: int = 1,
                 fusion: str = "attention", analysis_window: int = 7, norm: str = "gn",
                 gating_uses_image: bool = True):
        super().__init__()
        self.analysis = LocalImageAnalysis(window=analysis_window)
        n_feat = len(FEATURE_NAMES)
        self.bank = KernelBank(kernel_names, kernel_size)
        K = len(self.bank)
        gate_in = n_feat + (in_channels if gating_uses_image else 0)
        self.gating_uses_image = gating_uses_image
        self.adaptive_kernels = adaptive_kernels
        if adaptive_kernels:
            self.gating = GatingNetwork(gate_in, K, gating_hidden, gating_stride, temperature, residual_kernel, norm)
        else:
            self.gating = GlobalMixture(K, residual_kernel)
        self.adaptive_conv = AdaptiveKernelConv(in_channels, self.bank, learnable_residual=residual_kernel)
        self.adaptive_on_features = adaptive_on_features
        if adaptive_on_features:
            self.feature_adaptive_conv = AdaptiveKernelConv(channels, self.bank, learnable_residual=residual_kernel)

        self.spatial = SpatialBranch(2 * in_channels + n_feat, channels, num_res_blocks, norm)
        self.use_wavelet = wavelet is not None and wavelet != "none" and fusion != "none"
        if self.use_wavelet:
            self.frequency = WaveletBranch(in_channels, channels, wavelet, wavelet_levels, norm)
            self.fusion = AttentionFusion(channels, fusion, norm=norm)
        self.head = nn.Sequential(ConvNormAct(channels, channels, 3, 1, norm, "relu"), nn.Conv2d(channels, in_channels, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)   # start as the identity mapping
        nn.init.zeros_(self.head[-1].bias)
        self.channels = channels

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        analysis = self.analysis(x)                                         # (B,5,H,W)
        gate_in = torch.cat([x, analysis], 1) if self.gating_uses_image else analysis
        g = self.gating(gate_in, x.shape[-2:])
        weights, res_gate = g["weights"], g["res_gate"]
        x_adapt = self.adaptive_conv(x, weights, res_gate)                  # adaptively filtered image

        spatial = self.spatial(torch.cat([x, x_adapt, analysis], 1))
        if self.adaptive_on_features:
            spatial = self.feature_adaptive_conv(spatial, weights, res_gate)
        if self.use_wavelet:
            freq = self.frequency(x_adapt)
            fused = self.fusion(spatial, freq)
        else:
            fused = spatial
        residual = self.head(fused)
        enhanced = x + residual
        return {
            "enhanced": enhanced, "residual": residual, "x_adapt": x_adapt, "analysis": analysis,
            "weights": weights, "res_gate": res_gate, "gate_logits": g["logits"], "features": fused,
        }

    def regularizers(self, out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.adaptive_conv.regularizers(out["weights"])
