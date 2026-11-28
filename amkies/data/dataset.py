"""Paired (degraded, clean, mask) dataset, dataset factory and dataloaders.

Clean images and masks come from a segmentation dataset (or the procedural generator); the degraded input is
synthesised on the fly so the labels stay valid. Training degradations are re-drawn on every access; validation
degradations are seeded by ``(seed, index)`` and therefore identical across epochs, runs and input modes.
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..classical import run_classical
from . import camvid, cityscapes, folder
from .degradations import degrade
from .synthetic import SYNTH_CLASS_NAMES, SYNTH_PALETTE, VAL_SEED_OFFSET, generate_scene

_SYNTH_CACHE_LIMIT = 64 * 2 ** 20  # cache generated clean scenes when they need less than ~64M floats


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()


def _resize_pair(img: np.ndarray, mask: np.ndarray, size: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    h, w = int(size[0]), int(size[1])
    if img.shape[:2] == (h, w):
        return img, mask
    interp = cv2.INTER_AREA if img.shape[0] > h else cv2.INTER_LINEAR
    img = cv2.resize(img, (w, h), interpolation=interp)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return img, mask


def _random_crop(img: np.ndarray, mask: np.ndarray, size: Sequence[int], rng: np.random.Generator):
    ch, cw = int(size[0]), int(size[1])
    h, w = img.shape[:2]
    if h < ch or w < cw:  # upscale (keeping aspect ratio) so that the crop fits
        s = max(ch / h, cw / w)
        img, mask = _resize_pair(img, mask, (int(np.ceil(h * s)), int(np.ceil(w * s))))
        h, w = img.shape[:2]
    y = int(rng.integers(0, h - ch + 1))
    x = int(rng.integers(0, w - cw + 1))
    return img[y:y + ch, x:x + cw], mask[y:y + ch, x:x + cw]


class PairedSegmentationDataset(Dataset):
    """Items: ``{"degraded", "clean"}`` (3xHxW float in [0,1]), ``"mask"`` (HxW int64), ``"name"``, ``"index"``.

    Either ``pairs`` (list of (image_path, mask_path)) or ``synthetic`` (``{"num", "size", "num_classes",
    "seed_offset"}``) must be given.
    """

    def __init__(self, pairs: Optional[List[Tuple[Path, Path]]] = None, synthetic: Optional[Dict[str, Any]] = None,
                 split: str = "train", image_size: Sequence[int] = (128, 128), eval_size: Optional[Sequence[int]] = None,
                 degradation: Optional[Dict[str, Any]] = None, seed: int = 0, augment: bool = True,
                 preprocess: Optional[str] = None, label_map: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 limit: Optional[int] = None):
        if (pairs is None) == (synthetic is None):
            raise ValueError("give exactly one of `pairs` or `synthetic`")
        self.pairs = list(pairs)[:limit] if pairs is not None else None
        self.synthetic = dict(synthetic) if synthetic is not None else None
        if self.synthetic is not None and limit is not None:
            self.synthetic["num"] = min(int(self.synthetic["num"]), int(limit))
        self.split = split
        self.train = split == "train"
        self.image_size = tuple(int(v) for v in image_size)
        self.eval_size = tuple(int(v) for v in eval_size) if eval_size else None
        self.degradation = degradation or {"profile": "mixed"}
        self.seed = int(seed)
        self.augment = augment and self.train
        self.preprocess = preprocess if preprocess not in (None, "none", "") else None
        self.label_map = label_map
        self._cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        if self.synthetic is not None:
            h, w = self.synthetic.get("size", (128, 128))
            self._cache_ok = int(self.synthetic["num"]) * int(h) * int(w) * 3 <= _SYNTH_CACHE_LIMIT
        else:
            self._cache_ok = False

    def __len__(self) -> int:
        return len(self.pairs) if self.pairs is not None else int(self.synthetic["num"])

    # ------------------------------------------------------------------ loading
    def name(self, idx: int) -> str:
        if self.pairs is not None:
            return Path(self.pairs[idx][0]).stem
        return f"synthetic_{self.split}_{idx:05d}"

    def load_clean(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        if idx in self._cache:
            img, mask = self._cache[idx]
            return img.copy(), mask.copy()
        if self.pairs is not None:
            ip, mp = self.pairs[idx]
            img, mask = folder.read_image_rgb(ip), folder.read_mask(mp)
            if self.label_map is not None:
                mask = self.label_map(mask)
        else:
            s = self.synthetic
            img, mask = generate_scene(s.get("size", (128, 128)), seed=int(s.get("seed_offset", 0)) + idx,
                                       num_classes=int(s.get("num_classes", 6)))
            if self._cache_ok:
                self._cache[idx] = (img.copy(), mask.copy())
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        return img, mask.astype(np.uint8)

    # ------------------------------------------------------------------ item
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img, mask = self.load_clean(idx)
        if self.train:
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
            img, mask = _random_crop(img, mask, self.image_size, rng)
            if self.augment and rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
        else:
            rng = np.random.default_rng([self.seed, idx])  # deterministic validation degradation
            if self.eval_size is not None:
                img, mask = _resize_pair(img, mask, self.eval_size)
        img = np.ascontiguousarray(img, dtype=np.float32)
        degraded, _ = degrade(img, self.degradation, rng=rng)
        if self.preprocess is not None:
            degraded = run_classical(self.preprocess, degraded)
        return {"degraded": _to_tensor(degraded), "clean": _to_tensor(img),
                "mask": torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64)),
                "name": self.name(idx), "index": idx}


# ----------------------------------------------------------------------------- factory
def _palette(n: int) -> np.ndarray:
    rng = np.random.default_rng(12345)
    return rng.integers(30, 230, size=(n, 3)).astype(np.uint8)


def dataset_meta(data_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Class names, colour palette and label conventions of the configured dataset."""
    name = data_cfg.get("dataset", "synthetic")
    n = int(data_cfg.get("num_classes", 6))
    if name == "cityscapes":
        names, pal = cityscapes.TRAIN_CLASS_NAMES, cityscapes.CITYSCAPES_PALETTE
    elif name == "camvid":
        names, pal = camvid.CAMVID_CLASS_NAMES, camvid.CAMVID_PALETTE
    elif name == "synthetic":
        names, pal = SYNTH_CLASS_NAMES, SYNTH_PALETTE
    else:
        names, pal = [f"class_{i}" for i in range(n)], _palette(n)
    names = list(names)[:n] + [f"class_{i}" for i in range(len(names), n)]
    if len(pal) < n:
        pal = np.concatenate([pal, _palette(n)[len(pal):]], 0)
    return {"dataset": name, "num_classes": n, "class_names": names, "palette": np.asarray(pal[:n], np.uint8),
            "ignore_index": int(data_cfg.get("ignore_index", 255))}


def build_dataset(data_cfg: Dict[str, Any], split: str, seed: int = 0) -> PairedSegmentationDataset:
    name = data_cfg.get("dataset", "synthetic")
    root = Path(data_cfg.get("root", "data/synthetic"))
    train = split == "train"
    ignore = int(data_cfg.get("ignore_index", 255))
    common = dict(split=split, image_size=data_cfg.get("image_size", [128, 128]),
                  eval_size=data_cfg.get("eval_size"), degradation=data_cfg.get("degradation"), seed=seed,
                  augment=bool(data_cfg.get("augment", True)), preprocess=data_cfg.get("preprocess"),
                  limit=data_cfg.get("train_limit") if train else data_cfg.get("val_limit"))
    if name == "synthetic":
        if folder.has_folder_layout(root, split):
            return PairedSegmentationDataset(pairs=folder.discover_pairs(root, split), **common)
        s = data_cfg.get("synthetic", {}) or {}
        spec = {"num": int(s.get("num_train", 200) if train else s.get("num_val", 40)),
                "size": tuple(s.get("size", data_cfg.get("image_size", [128, 128]))),
                "num_classes": int(s.get("num_classes", data_cfg.get("num_classes", 6))),
                "seed_offset": int(s.get("seed", 0)) + (0 if train else VAL_SEED_OFFSET)}
        return PairedSegmentationDataset(synthetic=spec, **common)
    if name == "cityscapes":
        croot = root / data_cfg["cache"] if data_cfg.get("cache") else root
        if not (croot / "leftImg8bit").is_dir() and (root / "leftImg8bit").is_dir():
            croot = root  # cache missing: fall back to the full-resolution originals
        return PairedSegmentationDataset(pairs=cityscapes.discover_pairs(croot, split),
                                         label_map=cityscapes.label_ids_to_train_ids, **common)
    if name == "camvid":
        return PairedSegmentationDataset(pairs=camvid.discover_pairs(root, split),
                                         label_map=lambda m: camvid.camvid_label_map(m, ignore), **common)
    if name == "folder":
        return PairedSegmentationDataset(pairs=folder.discover_pairs(root, split), **common)
    raise ValueError(f"unknown dataset {name!r} (synthetic | cityscapes | camvid | folder)")


def build_dataloaders(data_cfg: Dict[str, Any], seed: int = 0):
    """Return ``(train_loader, val_loader, meta)``; validation is never shuffled (per-sample indices are stable)."""
    train_ds = build_dataset(data_cfg, "train", seed)
    val_ds = build_dataset(data_cfg, "val", seed)
    bs, nw = int(data_cfg.get("batch_size", 4)), int(data_cfg.get("num_workers", 0))
    g = torch.Generator()
    g.manual_seed(int(seed))
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=len(train_ds) > bs, generator=g, **kw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, drop_last=False, **kw)
    meta = dataset_meta(data_cfg)
    meta.update(train_size=len(train_ds), val_size=len(val_ds))
    return train_loader, val_loader, meta
