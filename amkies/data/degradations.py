"""Synthetic image degradations: low light, Poisson-Gaussian sensor noise and low contrast / haze.

All functions take and return float32 RGB images in [0, 1] with shape (H, W, 3). Parameters may be given as
scalars (fixed) or as ``[low, high]`` ranges (sampled uniformly), so the same dict format serves the training
config (``data.degradation``), the named demo ``PRESETS`` and the Streamlit "custom" sliders.

``degrade`` returns the degraded image together with the concrete parameters that were applied, so every
sample can be reproduced and reported.
"""
import copy
from typing import Any, Dict, Optional, Tuple

import numpy as np

DEFAULT_DEGRADATION: Dict[str, Any] = {
    "profile": "mixed",
    "lowlight": {"gamma": [1.6, 3.0], "scale": [0.25, 0.6], "colour_shift": 0.03},
    "noise": {"sigma_read": [0.01, 0.06], "sigma_shot": [0.0, 0.08]},
    "lowcontrast": {"alpha": [0.35, 0.75], "offset": [-0.05, 0.15]},
    "mixed_probs": {"lowlight": 0.8, "noise": 0.8, "lowcontrast": 0.5},
}

# order in which the operations are applied (scene -> optics/atmosphere -> exposure -> sensor)
OPS = ("lowcontrast", "lowlight", "noise")

PROFILES = ("lowlight", "noise", "lowcontrast", "mixed", "none", "custom")

# Named, fixed-parameter degradations for demos, figures and qualitative tests.
PRESETS: Dict[str, Dict[str, Any]] = {
    "mild": {"profile": "custom", "lowlight": {"gamma": 1.4, "scale": 0.75, "colour_shift": 0.0},
             "noise": {"sigma_read": 0.01, "sigma_shot": 0.02}},
    "lowlight": {"profile": "custom", "lowlight": {"gamma": 2.2, "scale": 0.45, "colour_shift": 0.02}},
    "severe_lowlight": {"profile": "custom", "lowlight": {"gamma": 3.0, "scale": 0.25, "colour_shift": 0.04},
                        "noise": {"sigma_read": 0.03, "sigma_shot": 0.05}},
    "noise": {"profile": "custom", "noise": {"sigma_read": 0.05, "sigma_shot": 0.08}},
    "lowcontrast": {"profile": "custom", "lowcontrast": {"alpha": 0.45, "offset": 0.1}},
    "night": {"profile": "custom", "lowlight": {"gamma": 2.6, "scale": 0.35, "colour_shift": 0.03},
              "noise": {"sigma_read": 0.04, "sigma_shot": 0.07}},
    "mixed": {"profile": "custom", "lowcontrast": {"alpha": 0.65, "offset": 0.05},
              "lowlight": {"gamma": 2.2, "scale": 0.45, "colour_shift": 0.03},
              "noise": {"sigma_read": 0.03, "sigma_shot": 0.05}},
}


# ----------------------------------------------------------------------------- primitives
def low_light(img: np.ndarray, gamma: float, scale: float, colour_shift: np.ndarray = None) -> np.ndarray:
    """Under-exposure: ``scale * I^gamma`` with an optional per-channel gain (colour cast of cheap sensors)."""
    out = scale * np.clip(img, 0, 1) ** gamma
    if colour_shift is not None:
        out = out * (1.0 + np.asarray(colour_shift, dtype=np.float32).reshape(1, 1, 3))
    return out


def poisson_gaussian_noise(img: np.ndarray, sigma_read: float, sigma_shot: float, rng: np.random.Generator) -> np.ndarray:
    """Heteroscedastic sensor noise: variance = sigma_shot^2 * I + sigma_read^2 (Foi et al., 2008)."""
    std = np.sqrt(np.clip(img, 0, 1) * sigma_shot ** 2 + sigma_read ** 2)
    return img + rng.standard_normal(img.shape).astype(np.float32) * std


def low_contrast(img: np.ndarray, alpha: float, offset: float) -> np.ndarray:
    """Contrast compression towards the image mean plus an additive veil (haze / flare) of ``offset``."""
    m = float(img.mean())
    return alpha * img + (1.0 - alpha) * m + offset


# ----------------------------------------------------------------------------- sampling
def _sample(v: Any, rng: np.random.Generator) -> float:
    if isinstance(v, (list, tuple)):
        lo, hi = float(v[0]), float(v[1])
        return float(rng.uniform(lo, hi)) if hi > lo else lo
    return float(v)


def _merge(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(DEFAULT_DEGRADATION)
    for k, v in (params or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _active_ops(params: Dict[str, Any], given: Dict[str, Any], rng: np.random.Generator):
    profile = params.get("profile", "mixed")
    if profile == "none":
        return []
    if profile in OPS:
        return [profile]
    if profile == "custom":
        return [op for op in OPS if op in given]
    if profile == "mixed":
        probs = params.get("mixed_probs", {})
        ops = [op for op in OPS if rng.random() < float(probs.get(op, 0.0))]
        if not ops:  # always degrade something
            ops = [OPS[int(rng.integers(len(OPS)))]]
        return ops
    raise ValueError(f"Unknown degradation profile {profile!r}; choose from {PROFILES}")


def degrade(img: np.ndarray, params: Optional[Dict[str, Any]] = None, seed: Optional[int] = None,
            rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Degrade a clean float RGB image. Returns ``(degraded, applied)`` where ``applied`` lists the
    concrete parameter values used (same seed -> identical output and parameters)."""
    if rng is None:
        rng = np.random.default_rng(seed)
    given = params or {}
    p = _merge(given)
    x = np.clip(np.asarray(img, dtype=np.float32), 0, 1)
    applied: Dict[str, Any] = {"profile": p.get("profile", "mixed")}
    for op in _active_ops(p, given, rng):
        cfg = p[op]
        if op == "lowlight":
            g, s = _sample(cfg["gamma"], rng), _sample(cfg["scale"], rng)
            cs = float(cfg.get("colour_shift", 0.0) or 0.0)
            shift = rng.uniform(-cs, cs, size=3).astype(np.float32) if cs > 0 else None
            x = low_light(x, g, s, shift)
            applied[op] = {"gamma": g, "scale": s, "colour_shift": None if shift is None else shift.tolist()}
        elif op == "noise":
            sr, ss = _sample(cfg["sigma_read"], rng), _sample(cfg["sigma_shot"], rng)
            x = poisson_gaussian_noise(x, sr, ss, rng)
            applied[op] = {"sigma_read": sr, "sigma_shot": ss}
        elif op == "lowcontrast":
            a, o = _sample(cfg["alpha"], rng), _sample(cfg["offset"], rng)
            x = low_contrast(x, a, o)
            applied[op] = {"alpha": a, "offset": o}
        x = np.clip(x, 0, 1)
    return x.astype(np.float32), applied
