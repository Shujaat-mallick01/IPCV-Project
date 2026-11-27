"""Boundary-quality metrics: Boundary F1 (BF score) and (percentile) Hausdorff distance.

Both operate on label masks; boundaries are derived with `mask_to_boundary_np`.  Distances are
computed with Euclidean distance transforms (scipy), so they are exact and fast.
"""
from typing import Dict, Optional

import numpy as np
from scipy import ndimage

from ..utils.boundary import mask_to_boundary_np


def _dist_to(boundary: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the nearest boundary pixel (inf if no boundary)."""
    if boundary.sum() == 0:
        return np.full(boundary.shape, np.inf, dtype=np.float32)
    return ndimage.distance_transform_edt(boundary == 0).astype(np.float32)


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance: int = 2, ignore_index: int = 255) -> Dict[str, float]:
    """Class-agnostic BF score: precision/recall of boundary pixels within `tolerance` pixels."""
    valid = gt != ignore_index
    pb = mask_to_boundary_np(np.where(valid, pred, ignore_index), ignore_index) > 0
    gb = mask_to_boundary_np(gt, ignore_index) > 0
    if gb.sum() == 0 and pb.sum() == 0:
        return {"bf1": float("nan"), "b_precision": float("nan"), "b_recall": float("nan")}
    d_gt, d_pred = _dist_to(gb), _dist_to(pb)
    precision = float((d_gt[pb] <= tolerance).mean()) if pb.sum() else 0.0
    recall = float((d_pred[gb] <= tolerance).mean()) if gb.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"bf1": f1, "b_precision": precision, "b_recall": recall}


def boundary_f1_per_class(pred: np.ndarray, gt: np.ndarray, num_classes: int, tolerance: int = 2,
                          ignore_index: int = 255) -> Dict[str, object]:
    """Mean BF score over classes present in the ground truth (binary boundary per class)."""
    scores = {}
    for c in range(num_classes):
        g = gt == c
        if g.sum() == 0:
            continue
        p = (pred == c) & (gt != ignore_index)
        gb = mask_to_boundary_np(g.astype(np.uint8), 254) > 0
        pb = mask_to_boundary_np(p.astype(np.uint8), 254) > 0
        if gb.sum() == 0:
            continue
        d_gt, d_pred = _dist_to(gb), _dist_to(pb)
        prec = float((d_gt[pb] <= tolerance).mean()) if pb.sum() else 0.0
        rec = float((d_pred[gb] <= tolerance).mean())
        scores[c] = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"mean_bf1_per_class": float(np.mean(list(scores.values()))) if scores else float("nan"), "per_class": scores}


def hausdorff_distance(pred: np.ndarray, gt: np.ndarray, percentile: Optional[float] = 95.0,
                       ignore_index: int = 255) -> float:
    """Symmetric (percentile) Hausdorff distance between class-agnostic boundary sets, in pixels."""
    valid = gt != ignore_index
    pb = mask_to_boundary_np(np.where(valid, pred, ignore_index), ignore_index) > 0
    gb = mask_to_boundary_np(gt, ignore_index) > 0
    if pb.sum() == 0 or gb.sum() == 0:
        return float("nan")
    d_gt, d_pred = _dist_to(gb), _dist_to(pb)
    a, b = d_gt[pb], d_pred[gb]
    if percentile is None:
        return float(max(a.max(), b.max()))
    return float(max(np.percentile(a, percentile), np.percentile(b, percentile)))
