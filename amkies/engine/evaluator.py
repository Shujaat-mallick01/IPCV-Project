"""Evaluation over a dataloader for several *input modes*:

  model                : degraded -> enhancement -> segmentation (the proposed pipeline)
  degraded             : segmentation network applied directly to the degraded input (no enhancement)
  clean                : oracle - segmentation on the clean reference image
  classical:<method>   : degraded -> classical baseline (CLAHE, Retinex, ...) -> segmentation network

Returns image-quality (PSNR/SSIM/LPIPS), segmentation (mIoU/Dice/per-class), boundary (BF1/HD95)
and optionally per-sample records + a few visual samples.
"""
import math
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from ..classical import run_classical
from ..metrics import ConfusionMatrix, LPIPSMetric, boundary_f1, boundary_f1_per_class, hausdorff_distance, psnr, ssim


def _nanmean(xs: List[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")


def _apply_classical(x: torch.Tensor, method: str) -> torch.Tensor:
    imgs = x.detach().cpu().permute(0, 2, 3, 1).numpy()
    out = np.stack([run_classical(method, im) for im in imgs])
    return torch.from_numpy(out).permute(0, 3, 1, 2).to(x.device)


def _visual_record(batch, i, x, clean, enhanced, mask, out, pred, has_seg) -> Dict[str, Any]:
    v = {"name": batch["name"][i], "degraded": x[i].cpu(), "clean": clean[i].cpu(), "mask": mask[i].cpu(),
         "enhanced": enhanced[i].cpu()}
    if has_seg:
        v["pred"] = pred[i].cpu()
        if "boundary_logits" in out:
            v["boundary"] = torch.sigmoid(out["boundary_logits"][i]).cpu()
    for k in ("weights", "res_gate", "analysis", "x_adapt"):
        if out.get(k) is not None:   # e.g. res_gate is None without a residual kernel
            v[k] = out[k][i].cpu()
    return v


@torch.no_grad()
def run_model_on_input(model, x: torch.Tensor, clean: torch.Tensor, input_mode: str, seg) -> Dict[str, torch.Tensor]:
    """Produce {enhanced, logits, ...} for one batch under the given input mode."""
    out: Dict[str, torch.Tensor] = {}
    if input_mode == "model":
        out = model(x)
        enhanced = out.get("enhanced", x).clamp(0, 1)
    elif input_mode == "degraded":
        enhanced = x
    elif input_mode == "clean":
        enhanced = clean
    elif input_mode.startswith("classical:"):
        enhanced = _apply_classical(x, input_mode.split(":", 1)[1])
    else:
        raise ValueError(input_mode)
    if seg is not None and "logits" not in out:
        out.update(seg(enhanced))
    out["enhanced_input"] = enhanced
    return out


@torch.no_grad()
def evaluate_loader(model, loader, meta: Dict[str, Any], device, input_mode: str = "model", quick: bool = False,
                    boundary_tolerance: int = 2, hausdorff: bool = True, lpips_metric: Optional[LPIPSMetric] = None,
                    max_batches: Optional[int] = None, collect_visuals: int = 0, per_sample: bool = False) -> Dict[str, Any]:
    model.eval()
    num_classes, ignore = meta["num_classes"], meta.get("ignore_index", 255)
    seg = getattr(model, "segmentation", None)
    has_seg = seg is not None
    if input_mode != "model" and has_seg and getattr(model, "seg_input", "enhanced") == "enhanced+features":
        has_seg = False  # alternative inputs cannot feed the feature-conditioned head
        seg = None
    cm = ConfusionMatrix(num_classes, ignore, meta.get("class_names")) if has_seg else None
    psnrs, ssims, lpipss, bf1s, bf1cs, hds = [], [], [], [], [], []
    records, visuals = [], []
    index = 0
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x = batch["degraded"].to(device)
        clean = batch["clean"].to(device)
        mask = batch["mask"].to(device)
        out = run_model_on_input(model, x, clean, input_mode, seg if has_seg else None)
        enhanced = out["enhanced_input"]
        # image quality (for every mode; measures how close the seg input is to the clean reference)
        p = psnr(enhanced, clean, reduce=False)
        s = ssim(enhanced, clean, reduce=False)
        psnrs += p.tolist()
        ssims += s.tolist()
        if lpips_metric is not None and lpips_metric.available:
            lpipss += lpips_metric(enhanced, clean, reduce=False).tolist()
        pred = out["logits"].argmax(1) if has_seg else None
        if has_seg:
            cm.update(pred, mask)
        for i in range(x.shape[0]):
            rec = {"index": index + i, "name": batch["name"][i], "psnr": p[i].item(), "ssim": s[i].item()}
            if has_seg and (not quick or bi < 2):  # boundary metrics on everything in full mode, a subset in quick mode
                pm, gm = pred[i].cpu().numpy(), mask[i].cpu().numpy()
                bf = boundary_f1(pm, gm, boundary_tolerance, ignore)
                bf1s.append(bf["bf1"])
                rec["bf1"] = bf["bf1"]
                if not quick:
                    bf1cs.append(boundary_f1_per_class(pm, gm, num_classes, boundary_tolerance, ignore)["mean_bf1_per_class"])
                    if hausdorff:
                        hds.append(hausdorff_distance(pm, gm, 95.0, ignore))
                        rec["hd95"] = hds[-1]
                if per_sample:
                    cmi = ConfusionMatrix(num_classes, ignore)
                    cmi.update(pred[i:i + 1], mask[i:i + 1])
                    rec["miou"] = cmi.compute()["miou"]
            if per_sample:
                records.append(rec)
        if collect_visuals and len(visuals) < collect_visuals:
            for i in range(min(x.shape[0], collect_visuals - len(visuals))):
                visuals.append(_visual_record(batch, i, x, clean, enhanced, mask, out, pred, has_seg))
        index += x.shape[0]
    res: Dict[str, Any] = {"input_mode": input_mode, "psnr": _nanmean(psnrs), "ssim": _nanmean(ssims), "n": index}
    if lpipss:
        res["lpips"] = _nanmean(lpipss)
    if has_seg:
        r = cm.compute()
        res.update(miou=r["miou"], mdice=r["mdice"], pixel_acc=r["pixel_acc"], mean_acc=r["mean_acc"],
                   bf1=_nanmean(bf1s), per_class_iou=r["per_class_iou"])
        if not quick:
            res["bf1_per_class"] = _nanmean(bf1cs)
            if hausdorff:
                res["hd95"] = _nanmean(hds)
    if per_sample:
        res["per_sample"] = records
    if collect_visuals:
        res["visuals"] = visuals
    return res


@torch.no_grad()
def visuals_for_indices(model, dataset, indices: List[int], device, input_mode: str = "model") -> List[Dict[str, Any]]:
    """Re-run the model on specific dataset items (e.g. the worst cases) and return visual records."""
    model.eval()
    seg = getattr(model, "segmentation", None)
    if input_mode != "model" and seg is not None and getattr(model, "seg_input", "enhanced") == "enhanced+features":
        seg = None
    items = [dataset[i] for i in indices]
    if not items:
        return []
    batch = {"degraded": torch.stack([it["degraded"] for it in items]), "clean": torch.stack([it["clean"] for it in items]),
             "mask": torch.stack([it["mask"] for it in items]), "name": [it["name"] for it in items]}
    x, clean, mask = batch["degraded"].to(device), batch["clean"].to(device), batch["mask"].to(device)
    out = run_model_on_input(model, x, clean, input_mode, seg)
    pred = out["logits"].argmax(1) if "logits" in out else None
    return [_visual_record(batch, i, x, clean, out["enhanced_input"], mask, out, pred, pred is not None) for i in range(len(items))]
