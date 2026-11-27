"""Full evaluation + report generation (tables, figures, failure cases, per-degradation breakdown)."""
import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..analysis import FEATURE_NAMES
from ..data import build_dataset
from ..metrics import LPIPSMetric, efficiency_report
from ..utils import ensure_dir, save_json
from ..visualization import plot_analysis_maps, plot_effective_kernels, plot_kernel_mixture, plot_qualitative
from .evaluator import evaluate_loader, visuals_for_indices

TABLE_COLS = ["input_mode", "n", "psnr", "ssim", "lpips", "miou", "mdice", "pixel_acc", "bf1", "bf1_per_class", "hd95"]


def results_table(results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = [{k: r.get(k) for k in TABLE_COLS} for r in results]
    return pd.DataFrame(rows)


def _pick_positions(visual: Dict[str, torch.Tensor]) -> List[tuple]:
    """Choose interpretable pixels: strongest edge, flattest, darkest and noisiest."""
    a = visual["analysis"]  # (5,H,W)
    H, W = a.shape[-2:]
    m = 4  # keep away from the border

    def argmax2d(t):
        t = t.clone(); t[:m] = -1; t[-m:] = -1; t[:, :m] = -1; t[:, -m:] = -1
        idx = int(t.argmax()); return divmod(idx, W)

    def argmin2d(t):
        t = t.clone(); t[:m] = 9; t[-m:] = 9; t[:, :m] = 9; t[:, -m:] = 9
        idx = int(t.argmin()); return divmod(idx, W)

    names = FEATURE_NAMES
    return [argmax2d(a[names.index("gradient")]), argmin2d(a[names.index("gradient")] + a[names.index("texture")]),
            argmin2d(a[names.index("illumination")]), argmax2d(a[names.index("noise")])]


def _kernel_figures(model, v0: Dict[str, torch.Tensor], figs: Path, device) -> None:
    names = model.enhancement.bank.names
    plot_kernel_mixture(v0["weights"], names, v0["degraded"], str(figs / "kernel_mixture.png"), v0.get("res_gate"))
    plot_analysis_maps(v0["analysis"], FEATURE_NAMES, v0["degraded"], str(figs / "analysis_maps.png"))
    gate = v0["res_gate"].unsqueeze(0).to(device) if v0.get("res_gate") is not None else None
    eff = model.enhancement.adaptive_conv.effective_kernels(v0["weights"].unsqueeze(0).to(device), gate)[0]
    plot_effective_kernels(eff.cpu(), _pick_positions(v0), v0["degraded"], str(figs / "effective_kernels.png"))


def _worst_indices(records: List[Dict[str, Any]], k: int) -> List[int]:
    key = "miou" if records and "miou" in records[0] else "psnr"
    ranked = sorted(records, key=lambda r: (r.get(key, float("inf")), r.get("psnr", 0.0)))
    return [r["index"] for r in ranked[:k]]


@torch.no_grad()
def run_full_evaluation(cfg: Dict[str, Any], model, val_loader, meta: Dict[str, Any], out_dir: str, device,
                        modes: Optional[List[str]] = None) -> Dict[str, Any]:
    out = ensure_dir(out_dir)
    figs = ensure_dir(out / "figures")
    ev = cfg["evaluation"]
    lp = LPIPSMetric(device=str(device)) if ev.get("lpips", False) else None
    has_enh = getattr(model, "enhancement", None) is not None
    has_seg = getattr(model, "segmentation", None) is not None
    if modes is None:
        modes = ["model"]
        if has_seg:
            modes += ["degraded", "clean"] + [f"classical:{m}" for m in ev.get("classical_baselines", []) if m != "none"]
        elif has_enh:
            modes += ["degraded"] + [f"classical:{m}" for m in ev.get("classical_baselines", []) if m != "none"]
    kw = dict(boundary_tolerance=ev.get("boundary_tolerance", 2), hausdorff=ev.get("hausdorff", True), lpips_metric=lp)
    results = []
    for mode in modes:
        r = evaluate_loader(model, val_loader, meta, device, input_mode=mode, quick=False,
                            collect_visuals=ev.get("save_visuals", 8) if mode == "model" else 0,
                            per_sample=mode == "model" and ev.get("per_sample", True), **kw)
        visuals = r.pop("visuals", None)
        records = r.pop("per_sample", None)
        results.append(r)
        if visuals:
            plot_qualitative(visuals, meta["palette"], str(figs / "qualitative.png"), meta.get("ignore_index", 255))
            if "weights" in visuals[0] and has_enh:
                _kernel_figures(model, visuals[0], figs, device)
        if records:
            pd.DataFrame(records).to_csv(out / "per_sample.csv", index=False)
            worst = _worst_indices(records, ev.get("failure_cases", 4))
            fv = visuals_for_indices(model, val_loader.dataset, worst, device, "model")
            if fv:
                plot_qualitative(fv, meta["palette"], str(figs / "failure_cases.png"), meta.get("ignore_index", 255))
                save_json([rec for rec in records if rec["index"] in set(worst)], out / "failure_cases.json")

    # held-out single-degradation profiles (proposal Sec. 9: "test on held-out degradations")
    seed = cfg["experiment"].get("seed", 42)
    for prof in ev.get("degradation_profiles", []) or []:
        dcfg = copy.deepcopy(cfg["data"])
        dcfg["degradation"]["profile"] = prof
        ds = build_dataset(dcfg, "val", seed)
        loader = DataLoader(ds, batch_size=val_loader.batch_size, shuffle=False, num_workers=0)
        for mode in (["model", "degraded"] if has_seg else ["model"]):
            r = evaluate_loader(model, loader, meta, device, input_mode=mode, quick=False, **kw)
            r["input_mode"] = f"{mode}@{prof}"
            results.append(r)

    df = results_table(results)
    df.to_csv(out / "results.csv", index=False)
    (out / "results.md").write_text(df.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    report: Dict[str, Any] = {"results": results}
    if ev.get("efficiency", True):
        H, W = cfg["data"].get("eval_size") or cfg["data"]["image_size"]
        report["efficiency"] = efficiency_report(model, (1, 3, int(H), int(W)), str(device), runs=5)
        if has_enh:
            report["efficiency_enhancement_only"] = efficiency_report(model.enhancement, (1, 3, int(H), int(W)), str(device), runs=5)
    save_json(report, out / "results.json")
    return report
