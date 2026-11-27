"""Full-reference image-quality metrics: PSNR, SSIM (torch, differentiable) and optional LPIPS."""
import warnings
from typing import Optional

import torch
import torch.nn.functional as F


def psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0, reduce: bool = True) -> torch.Tensor:
    """Per-image PSNR in dB for (B,C,H,W) tensors; identical images are capped at 100 dB."""
    mse = ((pred.clamp(0, data_range) - target) ** 2).flatten(1).mean(1)
    out = 10 * torch.log10((data_range ** 2) / mse.clamp_min(1e-10))
    out = out.clamp_max(100.0)
    return out.mean() if reduce else out


def _gaussian_window(size: int, sigma: float, channels: int, device, dtype) -> torch.Tensor:
    ax = torch.arange(size, device=device, dtype=dtype) - (size - 1) / 2
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = torch.outer(g, g)
    return w.expand(channels, 1, size, size).contiguous()


def ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0, window_size: int = 11,
         sigma: float = 1.5, reduce: bool = True) -> torch.Tensor:
    """Structural similarity (Wang et al. 2004) with a Gaussian window; valid-region convolution."""
    C = pred.shape[1]
    w = _gaussian_window(window_size, sigma, C, pred.device, pred.dtype)
    if min(pred.shape[-2:]) < window_size:  # tiny inputs: shrink the window
        window_size = min(pred.shape[-2:]) // 2 * 2 - 1
        w = _gaussian_window(window_size, sigma, C, pred.device, pred.dtype)
    mu_x = F.conv2d(pred, w, groups=C)
    mu_y = F.conv2d(target, w, groups=C)
    sxx = F.conv2d(pred * pred, w, groups=C) - mu_x ** 2
    syy = F.conv2d(target * target, w, groups=C) - mu_y ** 2
    sxy = F.conv2d(pred * target, w, groups=C) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    s = s.flatten(1).mean(1)
    return s.mean() if reduce else s


class LPIPSMetric:
    """Lazy LPIPS wrapper (AlexNet backbone).  Silently disables itself if weights cannot be loaded."""

    def __init__(self, net: str = "alex", device: str = "cpu"):
        self.available = False
        self.model = None
        try:
            import lpips  # noqa
            self.model = lpips.LPIPS(net=net, verbose=False).to(device).eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
            self.available = True
        except Exception as e:  # pragma: no cover - depends on network / weights
            warnings.warn(f"LPIPS unavailable ({e}); LPIPS will be reported as NaN")
        self.device = device

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor, reduce: bool = True) -> Optional[torch.Tensor]:
        if not self.available:
            return None
        d = self.model(pred.to(self.device) * 2 - 1, target.to(self.device) * 2 - 1).flatten()
        return d.mean() if reduce else d
