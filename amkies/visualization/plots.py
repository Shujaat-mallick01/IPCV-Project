"""Figures: qualitative grids, kernel-mixture maps, analysis maps, effective kernels, training curves."""
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402


def to_numpy_image(t: torch.Tensor) -> np.ndarray:
    """(3,H,W) or (1,H,W) tensor -> (H,W,3)/(H,W) float32 in [0,1]."""
    a = t.detach().cpu().float().clamp(0, 1).numpy()
    return a.transpose(1, 2, 0) if a.shape[0] == 3 else a[0]


def colorize_mask(mask: np.ndarray, palette: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    mask = np.asarray(mask)
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask != ignore_index
    out[valid] = palette[np.clip(mask[valid], 0, len(palette) - 1)]
    return out


def overlay(image: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    img = (np.clip(image, 0, 1) * 255).astype(np.float32)
    return ((1 - alpha) * img + alpha * mask_rgb.astype(np.float32)).astype(np.uint8)


def kernel_colors(k: int) -> np.ndarray:
    cmap = plt.get_cmap("tab20" if k > 10 else "tab10")
    return (np.array([cmap(i)[:3] for i in range(k)]) * 255).astype(np.uint8)


def plot_qualitative(visuals: List[Dict], palette: np.ndarray, path: str, ignore_index: int = 255, max_rows: int = 6) -> None:
    rows = visuals[:max_rows]
    cols = ["degraded", "enhanced", "clean", "mask", "pred", "boundary"]
    cols = [c for c in cols if c in rows[0]]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(2.6 * len(cols), 2.6 * len(rows)), squeeze=False)
    for r, v in enumerate(rows):
        for c, key in enumerate(cols):
            ax = axes[r, c]
            if key in ("mask", "pred"):
                ax.imshow(colorize_mask(v[key].numpy(), palette, ignore_index))
            elif key == "boundary":
                ax.imshow(to_numpy_image(v[key]), cmap="magma", vmin=0, vmax=1)
            else:
                ax.imshow(to_numpy_image(v[key]))
            if r == 0:
                ax.set_title({"mask": "ground truth", "pred": "prediction", "boundary": "boundary prob."}.get(key, key))
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_kernel_mixture(weights: torch.Tensor, names: Sequence[str], image: Optional[torch.Tensor], path: str,
                        res_gate: Optional[torch.Tensor] = None) -> None:
    """weights (K,H,W): dominant-kernel map + per-kernel weight heat-maps (+ residual gate)."""
    w = weights.detach().cpu().numpy()
    K = w.shape[0]
    arg = w.argmax(0)
    cols = kernel_colors(K)
    n_extra = 2 + (1 if res_gate is not None else 0)
    ncols = min(6, K + n_extra)
    nrows = int(np.ceil((K + n_extra) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.4 * ncols, 2.4 * nrows), squeeze=False)
    axes = axes.ravel()
    i = 0
    if image is not None:
        axes[i].imshow(to_numpy_image(image)); axes[i].set_title("input"); i += 1
    else:
        axes[i].axis("off"); i += 1
    axes[i].imshow(cols[arg]); axes[i].set_title("dominant kernel"); i += 1
    if res_gate is not None:
        axes[i].imshow(res_gate.detach().cpu().numpy()[0], cmap="viridis", vmin=0, vmax=1); axes[i].set_title("residual gate"); i += 1
    for k in range(K):
        axes[i].imshow(w[k], cmap="viridis", vmin=0, vmax=max(1e-6, w.max()))
        axes[i].set_title(names[k], fontsize=8, color=tuple(cols[k] / 255.0))
        i += 1
    for ax in axes:
        ax.axis("off")
    fig.suptitle("Predicted kernel-mixture weights", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_analysis_maps(analysis: torch.Tensor, names: Sequence[str], image: Optional[torch.Tensor], path: str) -> None:
    a = analysis.detach().cpu().numpy()
    n = a.shape[0] + (1 if image is not None else 0)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 2.7))
    i = 0
    if image is not None:
        axes[0].imshow(to_numpy_image(image)); axes[0].set_title("input"); i = 1
    for k in range(a.shape[0]):
        axes[i + k].imshow(a[k], cmap="inferno", vmin=0, vmax=1); axes[i + k].set_title(names[k])
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_effective_kernels(eff: torch.Tensor, positions: List[tuple], image: torch.Tensor, path: str) -> None:
    """eff (H,W,k,k) materialised kernels; show the kernel at a few (y,x) positions."""
    n = len(positions)
    fig, axes = plt.subplots(1, n + 1, figsize=(2.6 * (n + 1), 2.8))
    img = to_numpy_image(image)
    axes[0].imshow(img)
    for j, (y, x) in enumerate(positions):
        axes[0].plot(x, y, "o", ms=6, mec="white", mfc=plt.get_cmap("tab10")(j))
        k = eff[y, x].detach().cpu().numpy()
        vmax = max(1e-6, np.abs(k).max())
        im = axes[j + 1].imshow(k, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[j + 1].set_title(f"K_eff @ ({y},{x})  sum={k.sum():.2f}", fontsize=8, color=plt.get_cmap("tab10")(j))
        for (yy, xx), val in np.ndenumerate(k):
            axes[j + 1].text(xx, yy, f"{val:.2f}", ha="center", va="center", fontsize=5)
        axes[j + 1].set_xticks([]); axes[j + 1].set_yticks([])
    axes[0].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_training_curves(history_csv: str, path: str) -> None:
    import pandas as pd
    df = pd.read_csv(history_csv)
    keys = [k for k in ["train_loss", "val_psnr", "val_ssim", "val_miou", "val_bf1"] if k in df.columns]
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3))
    if len(keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, keys):
        for stage, g in df.groupby("stage", sort=False):
            ax.plot(g.index + 1, g[k], marker="o", ms=3, label=stage)
        ax.set_title(k); ax.set_xlabel("epoch (cumulative)"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_method_comparison(images: Dict[str, np.ndarray], path: str, ncols: int = 4) -> None:
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.8 * ncols, 2.8 * nrows), squeeze=False)
    for ax, (name, img) in zip(axes.ravel(), images.items()):
        ax.imshow(np.clip(img, 0, 1) if img.dtype != np.uint8 else img); ax.set_title(name, fontsize=9)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
