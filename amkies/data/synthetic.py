"""Procedurally generated urban-like scenes with exact segmentation masks.

Classes (6): sky, ground, building, object, pole, road. Each region gets its own colour and texture
(gradients, window grids, noise, stripes) so that segmentation needs real appearance cues and the
enhancement network sees edges, flat areas and fine texture.
"""
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np

SYNTH_CLASS_NAMES = ["sky", "ground", "building", "object", "pole", "road"]
SYNTH_PALETTE = np.array([[70, 130, 180], [152, 251, 152], [70, 70, 70], [220, 20, 60], [153, 153, 153],
                          [128, 64, 128]], dtype=np.uint8)

SKY, GROUND, BUILDING, OBJECT, POLE, ROAD = range(6)


def _smooth_noise(rng, h, w, scale, amp):
    small = rng.standard_normal((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * amp


def _jitter(rng, base, amount=0.08):
    return np.clip(np.asarray(base, dtype=np.float32) + rng.uniform(-amount, amount, 3), 0.02, 0.98)


def generate_scene(size: Sequence[int] = (128, 128), seed: int = 0, num_classes: int = 6) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(image float32 HxWx3 in [0,1], mask uint8 HxW)``."""
    h, w = int(size[0]), int(size[1])
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    mask = np.zeros((h, w), np.uint8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # sky: vertical gradient + soft clouds
    horizon = int(h * rng.uniform(0.35, 0.55))
    top, bottom = _jitter(rng, [0.35, 0.55, 0.85]), _jitter(rng, [0.7, 0.8, 0.95])
    t = (yy / max(1, h))[..., None]
    img[:] = top * (1 - t) + bottom * t
    img += _smooth_noise(rng, h, w, 16, 0.04)[..., None]
    mask[:] = SKY

    # ground below the horizon
    g = _jitter(rng, [0.35, 0.5, 0.25])
    img[horizon:] = g + _smooth_noise(rng, h - horizon, w, 4, 0.05)[..., None]
    mask[horizon:] = GROUND

    # road: trapezoid converging to a vanishing point on the horizon
    vx = w * rng.uniform(0.35, 0.65)
    half_bottom = w * rng.uniform(0.3, 0.5)
    half_top = w * rng.uniform(0.02, 0.06)
    tt = np.clip((yy - horizon) / max(1, h - horizon), 0, 1)
    half = half_top + (half_bottom - half_top) * tt
    road = (yy >= horizon) & (np.abs(xx - vx) <= half)
    rc = _jitter(rng, [0.35, 0.35, 0.38], 0.05)
    img[road] = rc + rng.standard_normal((int(road.sum()), 1)).astype(np.float32) * 0.025
    lane = road & (np.abs(xx - vx) <= np.maximum(1.0, half * 0.03)) & (((yy - horizon) // max(2, h // 24)) % 2 == 0)
    img[lane] = [0.9, 0.9, 0.85]
    mask[road] = ROAD

    # buildings standing on the horizon
    x = int(rng.integers(0, max(1, w // 8)))
    while x < w:
        lo = max(4, w // 10)
        bw = int(rng.integers(lo, max(lo + 1, w // 4)))
        lo = max(3, int(h * 0.15))
        bh = int(rng.integers(lo, max(lo + 1, int(horizon * 0.95))))
        y0, x1 = max(0, horizon - bh), min(w, x + bw)
        if rng.random() < 0.8 and x1 > x:
            col = _jitter(rng, [0.55, 0.45, 0.4], 0.2)
            img[y0:horizon, x:x1] = col + _smooth_noise(rng, horizon - y0, x1 - x, 3, 0.03)[..., None]
            # window grid
            step = max(3, w // 32)
            win = _jitter(rng, [0.85, 0.8, 0.5], 0.1) if rng.random() < 0.5 else col * 0.5
            for wy in range(y0 + step, horizon - step, step * 2):
                for wx in range(x + step // 2, x1 - step, step * 2):
                    img[wy:wy + step, wx:wx + step] = win
            mask[y0:horizon, x:x1] = BUILDING
        x = x1 + int(rng.integers(0, max(2, w // 12)))

    # objects (vehicles / people): ellipses and boxes on the ground plane
    for _ in range(int(rng.integers(2, 6))):
        cy = int(rng.uniform(horizon + 0.1 * (h - horizon), h * 0.95))
        depth = (cy - horizon) / max(1, h - horizon)
        rw, rh = max(2, int(w * 0.08 * (0.4 + depth))), max(2, int(h * 0.06 * (0.4 + depth)))
        cx = int(rng.uniform(0, w))
        col = _jitter(rng, rng.uniform(0.1, 0.9, 3), 0.0)
        if rng.random() < 0.5:
            sel = ((xx - cx) / rw) ** 2 + ((yy - cy) / rh) ** 2 <= 1
        else:
            sel = (np.abs(xx - cx) <= rw) & (np.abs(yy - cy) <= rh)
        img[sel] = col + 0.15 * (1 - (yy[sel] - (cy - rh)) / max(1, 2 * rh))[:, None] * 0.5
        mask[sel] = OBJECT

    # thin poles
    for _ in range(int(rng.integers(1, 4))):
        px = int(rng.uniform(0, w))
        base = int(rng.uniform(horizon, h))
        top_y = int(max(0, base - rng.uniform(0.3, 0.6) * h))
        pw = max(1, int(w * rng.uniform(0.008, 0.02)))
        img[top_y:base, px:px + pw] = _jitter(rng, [0.25, 0.25, 0.25], 0.1)
        mask[top_y:base, px:px + pw] = POLE

    # mild global shading for realism
    img *= (1.0 + _smooth_noise(rng, h, w, 32, 0.05))[..., None]
    img = np.clip(img, 0, 1).astype(np.float32)
    if num_classes < 6:
        mask = np.minimum(mask, num_classes - 1).astype(np.uint8)
    return img, mask


def write_synthetic_dataset(root, num_train: int = 200, num_val: int = 40, size: Sequence[int] = (128, 128),
                            num_classes: int = 6, seed: int = 0) -> Path:
    """Persist scenes as ``root/{train,val}/{images,masks}/NNNNN.png`` (folder layout, picked up automatically)."""
    root = Path(root)
    for split, n, off in (("train", num_train, 0), ("val", num_val, VAL_SEED_OFFSET)):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "masks").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img, m = generate_scene(size, seed=seed + off + i, num_classes=num_classes)
            cv2.imwrite(str(root / split / "images" / f"{i:05d}.png"), cv2.cvtColor((img * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(root / split / "masks" / f"{i:05d}.png"), m)
    return root


VAL_SEED_OFFSET = 1_000_000  # keeps on-the-fly validation scenes disjoint from training scenes
