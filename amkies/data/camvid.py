"""CamVid (SegNet-Tutorial layout): ``train/ trainannot/ val/ valannot/ test/ testannot/``, 11 classes, 11 = void."""
from pathlib import Path
from typing import List, Tuple

import numpy as np

NUM_CLASSES = 11
CAMVID_CLASS_NAMES = ["sky", "building", "pole", "road", "pavement", "tree", "sign", "fence", "car",
                      "pedestrian", "bicyclist"]
CAMVID_PALETTE = np.array([[128, 128, 128], [128, 0, 0], [192, 192, 128], [128, 64, 128], [60, 40, 222],
                           [128, 128, 0], [192, 128, 128], [64, 64, 128], [64, 0, 128], [64, 64, 0],
                           [0, 128, 192]], dtype=np.uint8)


def camvid_label_map(label: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    out = np.asarray(label).astype(np.uint8).copy()
    out[out >= NUM_CLASSES] = ignore_index
    return out


def discover_pairs(root, split: str) -> List[Tuple[Path, Path]]:
    root = Path(root)
    img_dir, ann_dir = root / split, root / f"{split}annot"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"CamVid split {split!r} not found under {root}; run scripts/download_camvid.py")
    pairs = [(p, ann_dir / p.name) for p in sorted(img_dir.glob("*.png")) if (ann_dir / p.name).exists()]
    if not pairs:
        raise FileNotFoundError(f"no CamVid image/annotation pairs in {img_dir}")
    return pairs
