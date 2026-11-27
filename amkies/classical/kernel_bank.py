"""Bank of candidate convolution kernels used by the adaptive kernel-generation module.

Every kernel is expressed on a common (k x k) support so that a spatially varying
*mixture* of kernels is itself a valid k x k kernel:

    K_eff(p) = sum_i w_i(p) * K_i  (+ alpha(p) * K_residual)

The bank mixes the three families named in the proposal:
  * smoothing   - identity, box, Gaussian (several sigmas)
  * sharpening  - unsharp masks, Laplacian sharpening
  * directional - Sobel/Scharr x & y, diagonal derivative kernels, Laplacian-of-Gaussian
"""
from typing import Dict, Iterable, List

import numpy as np
import torch

DEFAULT_BANK: List[str] = [
    "identity",
    "gaussian_s0.8",
    "gaussian_s1.5",
    "gaussian_s2.5",
    "box3",
    "sharpen_1.0",
    "sharpen_2.0",
    "laplacian_sharpen",
    "sobel_x",
    "sobel_y",
    "diag_45",
    "diag_135",
]

KERNEL_FAMILY: Dict[str, str] = {
    "identity": "smoothing", "gaussian": "smoothing", "box": "smoothing",
    "sharpen": "sharpening", "laplacian_sharpen": "sharpening",
    "laplacian": "directional", "log": "directional", "sobel": "directional", "scharr": "directional",
    "diag": "directional", "emboss": "directional",
}


def make_gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    ax = np.arange(size) - (size - 1) / 2.0
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    k = np.outer(g, g)
    return k / k.sum()


def _embed(k: np.ndarray, size: int) -> np.ndarray:
    """Zero-pad a small kernel into the centre of a size x size support."""
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros((size, size), dtype=np.float64)
    o = (size - k.shape[0]) // 2
    out[o:o + k.shape[0], o:o + k.shape[1]] = k
    return out


def _identity(size):
    out = np.zeros((size, size))
    out[size // 2, size // 2] = 1.0
    return out


def _box(size, n):
    return _embed(np.ones((n, n)) / (n * n), size)


def _sharpen(size, amount):
    """Unsharp mask: I + amount * (I - G_sigma=1 * I)."""
    g = make_gaussian_kernel(size, 1.0)
    return (1 + amount) * _identity(size) - amount * g


def _laplacian(size):
    return _embed(np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64), size)


def _laplacian_sharpen(size):
    return _identity(size) - _laplacian(size)


def _log(size, sigma=1.0):
    ax = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(ax, ax)
    r2 = xx ** 2 + yy ** 2
    k = -(1 - r2 / (2 * sigma ** 2)) * np.exp(-r2 / (2 * sigma ** 2))
    k -= k.mean()
    return k / np.abs(k).sum()


def _sobel_x(size):
    return _embed(np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / 8.0, size)


def _sobel_y(size):
    return _sobel_x(size).T


def _scharr_x(size):
    return _embed(np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]], dtype=np.float64) / 32.0, size)


def _scharr_y(size):
    return _scharr_x(size).T


def _diag45(size):
    return _embed(np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], dtype=np.float64) / 8.0, size)


def _diag135(size):
    return _embed(np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=np.float64) / 8.0, size)


def _emboss(size):
    return _embed(np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float64), size)


def parse_kernel(name: str, size: int) -> np.ndarray:
    if name == "identity":
        return _identity(size)
    if name.startswith("gaussian_s"):
        return make_gaussian_kernel(size, float(name[len("gaussian_s"):]))
    if name.startswith("box"):
        return _box(size, int(name[3:]))
    if name.startswith("sharpen_"):
        return _sharpen(size, float(name[len("sharpen_"):]))
    if name == "laplacian_sharpen":
        return _laplacian_sharpen(size)
    if name == "laplacian":
        return _laplacian(size)
    if name.startswith("log_s"):
        return _log(size, float(name[len("log_s"):]))
    table = {
        "sobel_x": _sobel_x, "sobel_y": _sobel_y, "scharr_x": _scharr_x, "scharr_y": _scharr_y,
        "diag_45": _diag45, "diag_135": _diag135, "emboss": _emboss,
    }
    if name in table:
        return table[name](size)
    raise KeyError(f"Unknown kernel name: {name!r}")


def kernel_family(name: str) -> str:
    for prefix, fam in KERNEL_FAMILY.items():
        if name == prefix or name.startswith(prefix + "_") or name.startswith(prefix):
            return fam
    return "other"


KERNEL_LIBRARY: Dict[str, str] = {
    "identity": "Pass-through (no filtering)",
    "gaussian_s<sigma>": "Gaussian smoothing with the given sigma",
    "box<n>": "n x n box (mean) filter",
    "sharpen_<amount>": "Unsharp mask with the given amount",
    "laplacian_sharpen": "I - Laplacian(I) sharpening",
    "laplacian": "Discrete Laplacian (zero-sum)",
    "log_s<sigma>": "Laplacian of Gaussian (zero-sum)",
    "sobel_x / sobel_y": "Horizontal / vertical Sobel derivative",
    "scharr_x / scharr_y": "Horizontal / vertical Scharr derivative",
    "diag_45 / diag_135": "Diagonal derivative kernels",
    "emboss": "Emboss kernel",
}


def kernel_names(names: Iterable[str] = None) -> List[str]:
    return list(names) if names is not None else list(DEFAULT_BANK)


def build_kernel_bank(names: Iterable[str] = None, size: int = 5, as_tensor: bool = True):
    """Return the bank as a (K, size, size) float32 tensor (or numpy array)."""
    names = kernel_names(names)
    bank = np.stack([parse_kernel(n, size) for n in names]).astype(np.float32)
    if as_tensor:
        return torch.from_numpy(bank)
    return bank
