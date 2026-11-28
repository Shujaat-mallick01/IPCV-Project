"""Cityscapes: file discovery and the official labelId -> trainId mapping (19 classes, void = 255)."""
from pathlib import Path
from typing import List, Tuple

import numpy as np

NUM_TRAIN_CLASSES = 19
TRAIN_CLASS_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
                     "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
                     "motorcycle", "bicycle"]
CITYSCAPES_PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156], [190, 153, 153], [153, 153, 153],
    [250, 170, 30], [220, 220, 0], [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100], [0, 80, 100], [0, 0, 230], [119, 11, 32]], dtype=np.uint8)

# labelId -> trainId (cityscapesScripts/helpers/labels.py); everything else is void (255)
_LABEL_TO_TRAIN = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12,
                   26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
ID_TO_TRAINID = np.full(256, 255, dtype=np.uint8)
for _k, _v in _LABEL_TO_TRAIN.items():
    ID_TO_TRAINID[_k] = _v


def label_ids_to_train_ids(label: np.ndarray) -> np.ndarray:
    return ID_TO_TRAINID[np.asarray(label).astype(np.uint8)]


def discover_pairs(root, split: str) -> List[Tuple[Path, Path]]:
    """``root/leftImg8bit/<split>/<city>/*_leftImg8bit.png`` paired with ``root/gtFine/.../*_gtFine_labelIds.png``."""
    root = Path(root)
    img_dir = root / "leftImg8bit" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Cityscapes images not found at {img_dir} (see docs/DATASETS.md)")
    pairs = []
    for ip in sorted(img_dir.glob("*/*_leftImg8bit.png")):
        city = ip.parent.name
        lp = root / "gtFine" / split / city / ip.name.replace("_leftImg8bit.png", "_gtFine_labelIds.png")
        if lp.exists():
            pairs.append((ip, lp))
    if not pairs:
        raise FileNotFoundError(f"no Cityscapes image/label pairs under {root} for split {split!r}")
    return pairs
