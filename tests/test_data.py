import numpy as np
import torch

from amkies.data import (PRESETS, PairedSegmentationDataset, build_dataloaders, degrade, generate_scene,
                         write_synthetic_dataset)
from amkies.data.cityscapes import ID_TO_TRAINID, NUM_TRAIN_CLASSES, label_ids_to_train_ids


def test_degradation_range_and_determinism():
    img, _ = generate_scene((64, 64), seed=1)
    for name, params in PRESETS.items():
        d, _ = degrade(img, params=params, seed=3)
        assert d.shape == img.shape and d.dtype == np.float32 and d.min() >= 0 and d.max() <= 1, name
    a, pa = degrade(img, {"profile": "mixed"}, seed=5)
    b, pb = degrade(img, {"profile": "mixed"}, seed=5)
    assert np.array_equal(a, b) and pa == pb
    assert (degrade(img, {"profile": "lowlight"}, seed=0)[0].mean() < img.mean())


def test_synthetic_scene_mask_consistency():
    img, mask = generate_scene((96, 128), seed=4, num_classes=6)
    assert img.shape == (96, 128, 3) and mask.shape == (96, 128)
    assert mask.max() < 6 and len(np.unique(mask)) >= 3


def test_dataset_items_and_val_determinism():
    spec = {"num": 6, "size": (48, 48), "num_classes": 6, "seed_offset": 0}
    ds = PairedSegmentationDataset(synthetic=spec, split="val", image_size=(48, 48), eval_size=(48, 48),
                                   degradation={"profile": "mixed"}, seed=1)
    s1, s2 = ds[2], ds[2]
    assert s1["degraded"].shape == (3, 48, 48) and s1["mask"].dtype == torch.int64
    assert torch.equal(s1["degraded"], s2["degraded"])        # deterministic validation degradation
    assert torch.equal(s1["mask"], s2["mask"]) and not torch.equal(s1["degraded"], s1["clean"])
    tr = PairedSegmentationDataset(synthetic=spec, split="train", image_size=(32, 32), degradation={"profile": "mixed"}, seed=1)
    t = tr[0]
    assert t["degraded"].shape == (3, 32, 32) and t["mask"].shape == (32, 32)


def test_folder_roundtrip(tmp_path):
    write_synthetic_dataset(tmp_path, num_train=3, num_val=2, size=(32, 32))
    cfg = {"dataset": "synthetic", "root": str(tmp_path), "num_classes": 6, "image_size": [32, 32], "eval_size": [32, 32],
           "batch_size": 2, "num_workers": 0, "degradation": {"profile": "noise"}}
    tl, vl, meta = build_dataloaders(cfg)
    assert meta["train_size"] == 3 and meta["val_size"] == 2 and len(meta["class_names"]) == 6
    b = next(iter(vl))
    assert b["clean"].shape == (2, 3, 32, 32) and set(torch.unique(b["mask"]).tolist()) <= set(range(6))


def test_cityscapes_label_mapping():
    assert ID_TO_TRAINID[7] == 0 and ID_TO_TRAINID[26] == 13 and ID_TO_TRAINID[0] == 255 and ID_TO_TRAINID[3] == 255
    lbl = np.array([[7, 8, 11], [0, 33, 29]], dtype=np.uint8)
    out = label_ids_to_train_ids(lbl)
    assert out.tolist() == [[0, 1, 2], [255, 18, 255]] and NUM_TRAIN_CLASSES == 19


def test_preprocess_applies_classical_method():
    spec = {"num": 2, "size": (32, 32), "num_classes": 6, "seed_offset": 0}
    plain = PairedSegmentationDataset(synthetic=spec, split="val", image_size=(32, 32), eval_size=(32, 32),
                                      degradation={"profile": "lowlight"}, seed=1)
    pre = PairedSegmentationDataset(synthetic=spec, split="val", image_size=(32, 32), eval_size=(32, 32),
                                    degradation={"profile": "lowlight"}, seed=1, preprocess="clahe")
    a, b = plain[0], pre[0]
    assert torch.equal(a["clean"], b["clean"]) and torch.equal(a["mask"], b["mask"])
    assert not torch.equal(a["degraded"], b["degraded"]) and b["degraded"].mean() > a["degraded"].mean()
