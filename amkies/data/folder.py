"""Generic ``root/<split>/{images,masks}/`` layout (masks are single-channel PNGs with class indices)
plus image / mask readers shared by all loaders."""
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def read_image_rgb(path) -> np.ndarray:
    """Read an image as float32 RGB in [0, 1] (8- or 16-bit input)."""
    arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(f"cannot read image {path}")
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    scale = 65535.0 if arr.dtype == np.uint16 else 255.0
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / scale


def read_mask(path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"cannot read mask {path}")
    if m.ndim == 3:
        m = m[..., 0]
    return m


def discover_pairs(root, split: str) -> List[Tuple[Path, Path]]:
    base = Path(root) / split
    img_dir, mask_dir = base / "images", base / "masks"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"expected {img_dir} (folder layout: <root>/<split>/images and masks)")
    masks = {p.stem: p for p in mask_dir.glob("*")} if mask_dir.is_dir() else {}
    pairs = [(p, masks[p.stem]) for p in sorted(img_dir.iterdir())
             if p.suffix.lower() in IMAGE_EXTS and p.stem in masks]
    if not pairs:
        raise FileNotFoundError(f"no image/mask pairs found in {base}")
    return pairs


def has_folder_layout(root, split: str = "train") -> bool:
    d = Path(root) / split / "images"
    return d.is_dir() and any(d.iterdir())
