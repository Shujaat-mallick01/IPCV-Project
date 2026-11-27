"""Configuration handling: a defaults dict deep-merged with a YAML file and CLI overrides."""
import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

from .utils.io import load_yaml, save_yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "experiment": {"name": "amkies_default", "output_dir": "outputs", "seed": 42, "device": "auto"},
    "data": {
        "dataset": "synthetic",          # synthetic | cityscapes | camvid | folder
        "root": "data/synthetic",
        "num_classes": 6,
        "ignore_index": 255,
        "image_size": [128, 128],        # training crop (H, W)
        "eval_size": [128, 128],         # validation resize (H, W); null keeps native size
        "batch_size": 4,
        "num_workers": 0,
        "train_limit": None,             # cap number of training samples (debugging)
        "val_limit": None,
        "augment": True,
        "preprocess": None,              # classical method applied to the degraded input (baseline: clahe -> U-Net)
        "degradation": {
            "profile": "mixed",          # lowlight | noise | lowcontrast | mixed | none
            "lowlight": {"gamma": [1.6, 3.0], "scale": [0.25, 0.6]},
            "noise": {"sigma_read": [0.01, 0.06], "sigma_shot": [0.0, 0.08]},
            "lowcontrast": {"alpha": [0.35, 0.75], "offset": [-0.05, 0.15]},
            "mixed_probs": {"lowlight": 0.8, "noise": 0.8, "lowcontrast": 0.5},
        },
        "synthetic": {"num_train": 200, "num_val": 40, "size": [128, 128], "num_classes": 6},
    },
    "model": {
        "use_enhancement": True,
        "use_segmentation": True,
        "seg_input": "enhanced",
        "detach_enhanced_for_seg": False,
        "num_classes": 6,
        "enhancement": {
            "channels": 32, "num_res_blocks": 3, "kernel_size": 5, "kernel_names": None,
            "gating_hidden": 32, "gating_stride": 4, "temperature": 1.0,
            "adaptive_kernels": True, "residual_kernel": True, "adaptive_on_features": False,
            "wavelet": "haar", "wavelet_levels": 1, "fusion": "attention", "analysis_window": 7, "norm": "gn",
        },
        "segmentation": {"channels": [32, 64, 128, 256], "norm": "bn", "boundary_head": True,
                         "boundary_fusion": True, "bilinear": False, "dropout": 0.0},
    },
    "loss": {
        "enhancement": {"pixel": 1.0, "ssim": 0.5, "edge": 0.3, "pixel_type": "charbonnier"},
        "segmentation": {"ce": 1.0, "dice": 0.5, "boundary": 0.5, "boundary_pos_weight": 5.0,
                         "boundary_thickness": 2, "boundary_weighted_ce": 0.0},
        "regularization": {"weight_entropy": 0.0, "weight_tv": 0.01, "residual_norm": 1e-4},
        "joint": {"enhancement": 1.0, "segmentation": 1.0},
    },
    "training": {
        "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4, "scheduler": "cosine", "warmup_epochs": 0,
        "grad_clip": 1.0, "amp": "auto", "log_interval": 10, "eval_interval": 1, "save_best": True,
        "stages": [
            {"name": "enhancement", "epochs": 2, "train": ["enhancement"], "losses": ["enhancement", "regularization"],
             "select_metric": "psnr"},
            {"name": "segmentation", "epochs": 2, "train": ["segmentation"], "losses": ["segmentation"],
             "select_metric": "miou"},
            {"name": "joint", "epochs": 2, "train": ["enhancement", "segmentation"],
             "losses": ["enhancement", "segmentation", "regularization"], "select_metric": "miou"},
        ],
    },
    "evaluation": {"lpips": False, "boundary_tolerance": 2, "hausdorff": True, "save_visuals": 8, "per_sample": True,
                   "failure_cases": 4, "degradation_profiles": [], "efficiency": True,
                   "classical_baselines": ["none", "gamma", "clahe", "msr", "bilateral", "clahe_bilateral"]},
}


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_value(v: str) -> Any:
    import yaml
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def _descend(node: Any, key: str) -> Any:
    if isinstance(node, list):
        return node[int(key)]
    return node.setdefault(key, {})


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[List[str]]) -> Dict[str, Any]:
    """Apply `a.b.c=value` style overrides (values parsed as YAML); list items are addressed by index,
    e.g. `training.stages.0.epochs=5`."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.path=value, got {item!r}")
        key, val = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = _descend(node, p)
        last = parts[-1]
        if isinstance(node, list):
            node[int(last)] = _parse_value(val)
        else:
            node[last] = _parse_value(val)
    return cfg


def load_config(path: Optional[str] = None, overrides: Optional[List[str]] = None) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        user = load_yaml(path) or {}
        base = user.pop("_base_", None)
        if base is not None:
            base_path = (Path(path).parent / base) if not Path(base).is_absolute() else Path(base)
            cfg = load_config(str(base_path))
        cfg = deep_merge(cfg, user)
    cfg = apply_overrides(cfg, overrides)
    # keep class counts consistent
    cfg["model"]["num_classes"] = cfg["data"]["num_classes"]
    return cfg


def dump_config(cfg: Dict[str, Any], path: str) -> None:
    save_yaml(cfg, path)
