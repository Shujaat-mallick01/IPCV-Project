"""Classical enhancement baselines: gamma, histogram equalisation, CLAHE, Retinex family, unsharp masking.

All functions take and return float32 RGB images in [0, 1] with shape (H, W, 3).
"""
from typing import Callable, Dict

import cv2
import numpy as np

from .filters import _to_f32, _to_u8, gaussian_filter, bilateral_filter, median_filter


def _lum(img: np.ndarray) -> np.ndarray:
    return 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]


def gamma_correction(img: np.ndarray, gamma: float = 0.5) -> np.ndarray:
    """I^gamma; gamma < 1 brightens dark images."""
    return np.clip(img, 0, 1) ** gamma


def auto_gamma(img: np.ndarray, target_mean: float = 0.45) -> np.ndarray:
    """Pick gamma so that the mean luminance approaches target_mean."""
    lum = float(np.clip(_lum(img).mean(), 1e-3, 1 - 1e-3))
    gamma = np.log(target_mean) / np.log(lum)
    return gamma_correction(img, float(np.clip(gamma, 0.2, 2.5)))


def histogram_equalization(img: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(_to_u8(img), cv2.COLOR_RGB2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return _to_f32(cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB))


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    lab = cv2.cvtColor(_to_u8(img), cv2.COLOR_RGB2LAB)
    c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[..., 0] = c.apply(lab[..., 0])
    return _to_f32(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


def _normalize(x: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    lo, hi = np.percentile(x, low), np.percentile(x, high)
    return np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)


def single_scale_retinex(img: np.ndarray, sigma: float = 80.0) -> np.ndarray:
    """SSR: log(I) - log(G_sigma * I), per channel, percentile-normalised."""
    x = img.astype(np.float32) + 1e-3
    blur = cv2.GaussianBlur(x, (0, 0), sigma)
    r = np.log(x) - np.log(blur + 1e-3)
    return _normalize(r).astype(np.float32)


def multi_scale_retinex(img: np.ndarray, sigmas=(15.0, 80.0, 250.0)) -> np.ndarray:
    x = img.astype(np.float32) + 1e-3
    r = np.zeros_like(x)
    for s in sigmas:
        r += np.log(x) - np.log(cv2.GaussianBlur(x, (0, 0), s) + 1e-3)
    r /= len(sigmas)
    return _normalize(r).astype(np.float32)


def msrcr(img: np.ndarray, sigmas=(15.0, 80.0, 250.0), alpha: float = 125.0, beta: float = 46.0) -> np.ndarray:
    """Multi-Scale Retinex with Colour Restoration (Jobson et al., 1997)."""
    x = img.astype(np.float32) * 255.0 + 1.0
    r = np.zeros_like(x)
    for s in sigmas:
        r += np.log(x) - np.log(cv2.GaussianBlur(x, (0, 0), s) + 1.0)
    r /= len(sigmas)
    crf = beta * (np.log(alpha * x) - np.log(x.sum(axis=2, keepdims=True)))
    return _normalize(crf * r).astype(np.float32)


def unsharp_mask(img: np.ndarray, sigma: float = 1.0, amount: float = 1.0) -> np.ndarray:
    blur = gaussian_filter(img, sigma)
    return np.clip(img + amount * (img - blur), 0, 1)


def clahe_bilateral(img: np.ndarray) -> np.ndarray:
    """Common classical pipeline for low-light + noise: CLAHE followed by bilateral denoising."""
    return np.clip(bilateral_filter(clahe(img), d=7, sigma_color=0.08, sigma_space=5), 0, 1)


def gamma_median(img: np.ndarray) -> np.ndarray:
    return np.clip(median_filter(auto_gamma(img), 3), 0, 1)


CLASSICAL_METHODS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "none": lambda x: x,
    "gamma": lambda x: gamma_correction(x, 0.5),
    "auto_gamma": auto_gamma,
    "hist_eq": histogram_equalization,
    "clahe": clahe,
    "ssr": single_scale_retinex,
    "msr": multi_scale_retinex,
    "msrcr": msrcr,
    "gaussian": lambda x: gaussian_filter(x, 1.0),
    "median": lambda x: median_filter(x, 3),
    "bilateral": lambda x: bilateral_filter(x),
    "unsharp": unsharp_mask,
    "clahe_bilateral": clahe_bilateral,
    "gamma_median": gamma_median,
}


def run_classical(name: str, img: np.ndarray) -> np.ndarray:
    if name not in CLASSICAL_METHODS:
        raise KeyError(f"Unknown classical method {name!r}. Available: {sorted(CLASSICAL_METHODS)}")
    return np.clip(CLASSICAL_METHODS[name](img.astype(np.float32)), 0, 1).astype(np.float32)
