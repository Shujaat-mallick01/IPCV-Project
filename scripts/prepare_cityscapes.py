"""Verify a Cityscapes download and build a down-scaled cache for fast training.

    python scripts/prepare_cityscapes.py --root data/cityscapes --height 256 --width 512

Expects the official archives leftImg8bit_trainvaltest.zip and gtFine_trainvaltest.zip to be extracted
under --root (see docs/DATASETS.md).  Writes <root>/cache_<H>x<W>/{leftImg8bit,gtFine}/{train,val}/<city>/...
with INTER_AREA for images and NEAREST for label maps, and prints the train-id class distribution.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from amkies.data.cityscapes import NUM_TRAIN_CLASSES, TRAIN_CLASS_NAMES, discover_pairs, label_ids_to_train_ids  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/cityscapes")
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--splits", nargs="*", default=["train", "val"])
    p.add_argument("--limit", type=int, default=None, help="only convert the first N images per split (debug)")
    a = p.parse_args()
    cache = f"cache_{a.height}x{a.width}"
    hist = np.zeros(256, dtype=np.int64)
    for split in a.splits:
        pairs = discover_pairs(a.root, split)
        if a.limit:
            pairs = pairs[: a.limit]
        print(f"{split}: {len(pairs)} image/label pairs")
        for i, (ip, lp) in enumerate(pairs):
            img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            lbl = cv2.imread(str(lp), cv2.IMREAD_UNCHANGED)
            img = cv2.resize(img, (a.width, a.height), interpolation=cv2.INTER_AREA)
            lbl = cv2.resize(lbl, (a.width, a.height), interpolation=cv2.INTER_NEAREST)
            rel_i = ip.relative_to(Path(a.root) / "leftImg8bit")
            rel_l = lp.relative_to(Path(a.root) / "gtFine")
            oi, ol = Path(a.root) / cache / "leftImg8bit" / rel_i, Path(a.root) / cache / "gtFine" / rel_l
            oi.parent.mkdir(parents=True, exist_ok=True)
            ol.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(oi), img)
            cv2.imwrite(str(ol), lbl)
            hist += np.bincount(label_ids_to_train_ids(lbl).ravel(), minlength=256)
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(pairs)}")
    total = hist[:NUM_TRAIN_CLASSES].sum()
    print("\ntrain-id pixel distribution:")
    for c in range(NUM_TRAIN_CLASSES):
        print(f"  {c:2d} {TRAIN_CLASS_NAMES[c]:14s} {100 * hist[c] / max(1, total):6.2f}%")
    print(f"  ignored (255): {100 * hist[255] / max(1, hist.sum()):.2f}% of all pixels")
    print(f"\ncache written to {Path(a.root) / cache}. Use data.cache: {cache} in the config.")


if __name__ == "__main__":
    main()
