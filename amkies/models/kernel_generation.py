"""Adaptive kernel generation: content-aware, spatially varying mixtures of classical kernels.

Given per-pixel analysis features, a small *gating network* predicts softmax-normalised
weights w(p) over a bank of K candidate kernels (and a sigmoid gate alpha(p) for an
optional learnable residual kernel).  The effective kernel at location p is

    K_eff(p) = sum_k w_k(p) K_k + alpha(p) K_res .

Materialising one kernel per pixel is expensive, so `AdaptiveKernelConv` instead
computes the K bank responses once (a depthwise convolution with K*C output channels)
and blends them per pixel - mathematically identical, O(K) convolutions.  Weights are
predicted at a reduced resolution (stride s) and bilinearly upsampled, as proposed.
"""
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..classical.kernel_bank import build_kernel_bank, kernel_names
from .blocks import ConvNormAct


class KernelBank(nn.Module):
    """Fixed (non-learnable) bank of K candidate k x k kernels stored as a buffer."""

    def __init__(self, names: Iterable[str] = None, size: int = 5):
        super().__init__()
        self.names: List[str] = kernel_names(names)
        self.size = size
        self.register_buffer("kernels", build_kernel_bank(self.names, size))  # (K,k,k)

    def __len__(self):
        return len(self.names)


class GatingNetwork(nn.Module):
    """Predicts mixture logits (K) and a residual gate (1) from analysis features, at stride s."""

    def __init__(self, in_channels: int, num_kernels: int, hidden: int = 32, stride: int = 4,
                 temperature: float = 1.0, residual_gate: bool = True, norm: str = "gn"):
        super().__init__()
        self.stride = stride
        self.temperature = temperature
        self.residual_gate = residual_gate
        self.num_kernels = num_kernels
        self.net = nn.Sequential(
            ConvNormAct(in_channels, hidden, 3, 1, norm, "relu"),
            ConvNormAct(hidden, hidden, 3, 1, norm, "relu"),
            nn.Conv2d(hidden, num_kernels + (1 if residual_gate else 0), 1),
        )
        # start close to the identity kernel (index 0 by convention) for stable early training
        with torch.no_grad():
            self.net[-1].bias.zero_()
            self.net[-1].bias[0] = 2.0
            if residual_gate:
                self.net[-1].bias[-1] = -3.0

    def forward(self, feats: torch.Tensor, out_hw=None) -> Dict[str, torch.Tensor]:
        H, W = feats.shape[-2:] if out_hw is None else out_hw
        x = F.avg_pool2d(feats, self.stride, ceil_mode=True) if self.stride > 1 else feats
        out = self.net(x)
        if out.shape[-2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)
        logits = out[:, : self.num_kernels]
        weights = F.softmax(logits / self.temperature, dim=1)
        res_gate = torch.sigmoid(out[:, -1:]) if self.residual_gate else None
        return {"weights": weights, "logits": logits, "res_gate": res_gate}


class AdaptiveKernelConv(nn.Module):
    """Apply a per-pixel mixture of bank kernels (depthwise over channels) plus a residual kernel."""

    def __init__(self, channels: int, bank: KernelBank, learnable_residual: bool = True,
                 residual_per_channel: bool = False, residual_init_std: float = 0.0):
        super().__init__()
        self.channels = channels
        self.bank = bank
        self.learnable_residual = learnable_residual
        k = bank.size
        if learnable_residual:
            n = channels if residual_per_channel else 1
            res = torch.randn(n, 1, k, k) * residual_init_std if residual_init_std > 0 else torch.zeros(n, 1, k, k)
            self.residual_kernel = nn.Parameter(res)
        self.residual_per_channel = residual_per_channel

    def _pad(self, x: torch.Tensor) -> torch.Tensor:
        p = self.bank.size // 2
        return F.pad(x, (p, p, p, p), mode="reflect")

    def bank_responses(self, x: torch.Tensor) -> torch.Tensor:
        """(B,C,H,W) -> (B,C,K,H,W) responses of every bank kernel on every channel."""
        B, C, H, W = x.shape
        K, k = len(self.bank), self.bank.size
        w = self.bank.kernels.unsqueeze(1).repeat(C, 1, 1, 1)  # (C*K,1,k,k)
        r = F.conv2d(self._pad(x), w, groups=C)
        return r.view(B, C, K, H, W)

    def residual_response(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        if not self.learnable_residual:
            return None
        C = x.shape[1]
        w = self.residual_kernel if self.residual_per_channel else self.residual_kernel.repeat(C, 1, 1, 1)
        return F.conv2d(self._pad(x), w, groups=C)

    def forward(self, x: torch.Tensor, weights: torch.Tensor, res_gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x (B,C,H,W); weights (B,K,H,W) summing to 1 over K; res_gate (B,1,H,W) in [0,1]."""
        resp = self.bank_responses(x)                       # (B,C,K,H,W)
        out = (resp * weights.unsqueeze(1)).sum(dim=2)      # (B,C,H,W)
        if self.learnable_residual and res_gate is not None:
            out = out + res_gate * self.residual_response(x)
        return out

    @torch.no_grad()
    def effective_kernels(self, weights: torch.Tensor, res_gate: Optional[torch.Tensor] = None,
                          channel: int = 0) -> torch.Tensor:
        """Materialise K_eff for every pixel: (B,H,W,k,k).  For visualisation / verification only."""
        B, K, H, W = weights.shape
        bank = self.bank.kernels.view(1, K, 1, 1, self.bank.size, self.bank.size)
        eff = (weights.view(B, K, H, W, 1, 1) * bank).sum(1)
        if self.learnable_residual and res_gate is not None:
            rk = self.residual_kernel[channel if self.residual_per_channel else 0, 0]
            eff = eff + res_gate.view(B, H, W, 1, 1) * rk
        return eff

    def regularizers(self, weights: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Kernel-weight entropy, spatial smoothness (TV) and residual-kernel norm."""
        ent = -(weights * (weights + 1e-8).log()).sum(1).mean()
        tv = (weights[..., 1:, :] - weights[..., :-1, :]).abs().mean() + \
             (weights[..., :, 1:] - weights[..., :, :-1]).abs().mean()
        out = {"weight_entropy": ent, "weight_tv": tv}
        if self.learnable_residual:
            out["residual_norm"] = (self.residual_kernel ** 2).sum()
        return out


class GlobalMixture(nn.Module):
    """Ablation stand-in for the gating network: one content-agnostic weight vector for all pixels."""

    def __init__(self, num_kernels: int, residual_gate: bool = True):
        super().__init__()
        logits = torch.zeros(num_kernels)
        logits[0] = 2.0
        self.logits = nn.Parameter(logits)
        self.residual_gate = residual_gate
        if residual_gate:
            self.gate_logit = nn.Parameter(torch.tensor(-3.0))

    def forward(self, feats: torch.Tensor, out_hw=None) -> Dict[str, torch.Tensor]:
        B = feats.shape[0]
        H, W = feats.shape[-2:] if out_hw is None else out_hw
        weights = F.softmax(self.logits, 0).view(1, -1, 1, 1).expand(B, -1, H, W)
        gate = torch.sigmoid(self.gate_logit).view(1, 1, 1, 1).expand(B, 1, H, W) if self.residual_gate else None
        logits = self.logits.view(1, -1, 1, 1).expand(B, -1, H, W)
        if not torch.is_grad_enabled():
            # a view of a leaf parameter keeps requires_grad=True without a grad_fn under no_grad,
            # which trips torch's module tracker (FlopCounterMode); the logits are informational only
            logits = logits.detach()
        return {"weights": weights, "logits": logits, "res_gate": gate}
