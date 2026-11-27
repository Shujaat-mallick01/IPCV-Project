"""2-D Discrete Wavelet Transform as fixed strided convolutions (PyTorch, differentiable).

Filters come from PyWavelets so any orthogonal wavelet (haar, db2, db4, sym4, ...) can be
used. Circular ("periodization") boundary handling makes the analysis operator orthogonal,
so the synthesis (inverse) is its transpose and reconstruction is exact.

Sub-band order: [LL, LH, HL, HH] for every input channel (channel-major: all 4 sub-bands of
channel 0, then channel 1, ...).
"""
from typing import Tuple

import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

SUBBANDS = ["LL", "LH", "HL", "HH"]


def _wavelet_filters(name: str) -> Tuple[torch.Tensor, torch.Tensor]:
    w = pywt.Wavelet(name)
    if not w.orthogonal:
        raise ValueError(f"{name} is not orthogonal; exact transpose inversion needs an orthogonal wavelet")
    # pywt gives the *reconstruction* filters in convolution order; decomposition filters are reversed.
    lo = torch.tensor(np.asarray(w.dec_lo, dtype=np.float32))
    hi = torch.tensor(np.asarray(w.dec_hi, dtype=np.float32))
    # torch conv2d is a correlation -> flip to realise a true convolution
    return lo.flip(0), hi.flip(0)


class DWT2D(nn.Module):
    """One-level 2-D DWT.  (B,C,H,W) -> (B,4C,H/2,W/2).  H and W must be even."""

    def __init__(self, wavelet: str = "haar"):
        super().__init__()
        lo, hi = _wavelet_filters(wavelet)
        self.wavelet = wavelet
        self.length = lo.numel()
        # 2-D separable filters: rows = first index (y), cols = second (x)
        ll = torch.outer(lo, lo)
        lh = torch.outer(hi, lo)   # high-pass along y (rows), low along x  -> horizontal detail
        hl = torch.outer(lo, hi)   # low along y, high along x              -> vertical detail
        hh = torch.outer(hi, hi)
        self.register_buffer("filters", torch.stack([ll, lh, hl, hh]).unsqueeze(1))  # (4,1,L,L)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        assert H % 2 == 0 and W % 2 == 0, "DWT2D needs even spatial size"
        L = self.length
        pad = L - 2
        if pad > 0:
            x = F.pad(x, (pad, 0, pad, 0), mode="circular")
        w = self.filters.repeat(C, 1, 1, 1)  # (4C,1,L,L) grouped per channel
        return F.conv2d(x, w, stride=2, groups=C)

    def inverse(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Exact inverse for orthogonal wavelets with circular boundary handling (transpose of forward)."""
        B, C4, h, w_ = coeffs.shape
        C = C4 // 4
        L = self.length
        w = self.filters.repeat(C, 1, 1, 1)
        y = F.conv_transpose2d(coeffs, w, stride=2, groups=C)  # (B,C,2h+L-2, 2w+L-2)
        pad = L - 2
        if pad > 0:
            # transpose of "prepend `pad` circular samples": drop them and add onto the tail
            top, y = y[:, :, :pad, :], y[:, :, pad:, :]
            y = torch.cat([y[:, :, :-pad, :], y[:, :, -pad:, :] + top], dim=2)
            left, y = y[:, :, :, :pad], y[:, :, :, pad:]
            y = torch.cat([y[:, :, :, :-pad], y[:, :, :, -pad:] + left], dim=3)
        return y

    @staticmethod
    def split(coeffs: torch.Tensor):
        """(B,4C,h,w) -> dict of (B,C,h,w) sub-bands."""
        B, C4, h, w = coeffs.shape
        c = coeffs.view(B, C4 // 4, 4, h, w)
        return {name: c[:, :, i] for i, name in enumerate(SUBBANDS)}


class WaveletPyramid(nn.Module):
    """Multi-level DWT on the LL band; returns list of coefficient tensors (fine -> coarse)."""

    def __init__(self, wavelet: str = "haar", levels: int = 2):
        super().__init__()
        self.dwt = DWT2D(wavelet)
        self.levels = levels

    def forward(self, x):
        out = []
        cur = x
        for _ in range(self.levels):
            c = self.dwt(cur)
            out.append(c)
            B, C4, h, w = c.shape
            cur = c.view(B, C4 // 4, 4, h, w)[:, :, 0]
        return out
