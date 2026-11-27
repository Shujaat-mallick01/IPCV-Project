"""Local image-analysis module.

Computes per-pixel descriptors that drive the kernel-generation (gating) network:

  * contrast      - local standard deviation of luminance (window w)
  * gradient      - Scharr (or Sobel) gradient magnitude of luminance
  * texture       - local mean absolute Laplacian response (high-frequency energy)
  * illumination  - large-scale Gaussian estimate of the illumination field (Retinex-style)
  * noise         - localised Immerkaer fast noise estimate (Laplacian-mask residual)

All descriptors are computed with fixed (non-learnable) torch convolutions so they are
differentiable, cheap and interpretable. Each map is scaled to a nominal [0, 1] range.
Hand-crafted texture cues (LBP histograms, GLCM contrast) are available for offline
analysis in `analysis_maps_numpy`.
"""
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURE_NAMES: List[str] = ["contrast", "gradient", "texture", "illumination", "noise"]


def rgb_to_luma(x: torch.Tensor) -> torch.Tensor:
    """(B,3,H,W) RGB in [0,1] -> (B,1,H,W) luma (BT.601)."""
    if x.shape[1] == 1:
        return x
    w = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * w).sum(1, keepdim=True)


def _gaussian_kernel1d(sigma: float, radius: int, device, dtype) -> torch.Tensor:
    ax = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur with reflect padding, (B,C,H,W)."""
    radius = max(1, int(3 * sigma + 0.5))
    k = _gaussian_kernel1d(sigma, radius, x.device, x.dtype)
    C = x.shape[1]
    kx = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    ky = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    # reflect padding cannot exceed the spatial size; fall back to replicate for tiny inputs
    mode = "reflect" if radius < min(x.shape[-2:]) else "replicate"
    x = F.pad(x, (radius, radius, 0, 0), mode=mode)
    x = F.conv2d(x, kx, groups=C)
    x = F.pad(x, (0, 0, radius, radius), mode=mode)
    return F.conv2d(x, ky, groups=C)


def box_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    pad = window // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(x, window, stride=1)


class LocalImageAnalysis(nn.Module):
    """Produce a (B, 5, H, W) tensor of normalised local descriptors from an RGB image."""

    def __init__(self, window: int = 7, illumination_sigma: float = 12.0, use_scharr: bool = True,
                 contrast_scale: float = 4.0, gradient_scale: float = 4.0, texture_scale: float = 6.0,
                 noise_scale: float = 12.0):
        super().__init__()
        self.window = window
        self.illumination_sigma = illumination_sigma
        self.scales = dict(contrast=contrast_scale, gradient=gradient_scale, texture=texture_scale,
                           noise=noise_scale)
        if use_scharr:
            gx = torch.tensor([[-3., 0., 3.], [-10., 0., 10.], [-3., 0., 3.]]) / 32.0
        else:
            gx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]) / 8.0
        self.register_buffer("grad_x", gx.view(1, 1, 3, 3))
        self.register_buffer("grad_y", gx.t().contiguous().view(1, 1, 3, 3))
        self.register_buffer("laplacian", torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3))
        # Immerkaer (1996) noise-estimation mask
        self.register_buffer("noise_mask", torch.tensor([[1., -2., 1.], [-2., 4., -2.], [1., -2., 1.]]).view(1, 1, 3, 3))

    @property
    def out_channels(self) -> int:
        return len(FEATURE_NAMES)

    def _conv3(self, y: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(y, (1, 1, 1, 1), mode="reflect"), k)

    def forward(self, x: torch.Tensor, return_dict: bool = False):
        y = rgb_to_luma(x)
        w = self.window
        mean = box_mean(y, w)
        var = (box_mean(y * y, w) - mean ** 2).clamp_min(0.0)
        contrast = torch.sqrt(var + 1e-8)

        gx = self._conv3(y, self.grad_x)
        gy = self._conv3(y, self.grad_y)
        gradient = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        lap = self._conv3(y, self.laplacian).abs()
        texture = box_mean(lap, w)

        illumination = gaussian_blur(y, self.illumination_sigma)

        # Immerkaer: sigma = sqrt(pi/2) / 6 * mean|I * N|, localised with a box window
        resid = self._conv3(y, self.noise_mask).abs()
        noise = box_mean(resid, w) * (np.sqrt(np.pi / 2.0) / 6.0)

        feats = {
            "contrast": (contrast * self.scales["contrast"]).clamp(0, 1),
            "gradient": (gradient * self.scales["gradient"]).clamp(0, 1),
            "texture": (texture * self.scales["texture"]).clamp(0, 1),
            "illumination": illumination.clamp(0, 1),
            "noise": (noise * self.scales["noise"]).clamp(0, 1),
        }
        if return_dict:
            return feats
        return torch.cat([feats[n] for n in FEATURE_NAMES], dim=1)


def analysis_maps_numpy(img: np.ndarray, lbp_points: int = 8, lbp_radius: int = 1,
                        glcm_window: int = 16) -> Dict[str, np.ndarray]:
    """Offline hand-crafted descriptors (for figures / demo): torch maps + LBP + block-wise GLCM contrast.

    img: (H, W, 3) float32 RGB in [0, 1].
    """
    from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).float()
    with torch.no_grad():
        feats = LocalImageAnalysis()(t, return_dict=True)
    out = {k: v[0, 0].numpy() for k, v in feats.items()}

    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2])
    g8 = np.clip(gray * 255, 0, 255).astype(np.uint8)
    lbp = local_binary_pattern(g8, lbp_points, lbp_radius, method="uniform")
    out["lbp"] = lbp / lbp.max() if lbp.max() > 0 else lbp

    H, W = g8.shape
    glcm_map = np.zeros((H, W), dtype=np.float32)
    q = (g8 // 16).astype(np.uint8)  # 16 grey levels keeps GLCM cheap
    for i in range(0, H, glcm_window):
        for j in range(0, W, glcm_window):
            patch = q[i:i + glcm_window, j:j + glcm_window]
            if patch.size < 4:
                continue
            m = graycomatrix(patch, distances=[1], angles=[0, np.pi / 2], levels=16, symmetric=True, normed=True)
            glcm_map[i:i + glcm_window, j:j + glcm_window] = graycoprops(m, "contrast").mean()
    if glcm_map.max() > 0:
        glcm_map /= glcm_map.max()
    out["glcm_contrast"] = glcm_map
    return out
