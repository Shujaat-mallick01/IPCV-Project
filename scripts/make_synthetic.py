"""Materialise the procedural synthetic dataset to disk (folder layout: split/images, split/masks).

    python scripts/make_synthetic.py --root data/synthetic --train 600 --val 100 --size 128 128
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amkies.data import write_synthetic_dataset  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="data/synthetic")
    p.add_argument("--train", type=int, default=600)
    p.add_argument("--val", type=int, default=100)
    p.add_argument("--size", type=int, nargs=2, default=[128, 128])
    p.add_argument("--classes", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    write_synthetic_dataset(a.root, a.train, a.val, tuple(a.size), a.classes, a.seed)
    print(f"wrote {a.train} train / {a.val} val images to {a.root}")


if __name__ == "__main__":
    main()
