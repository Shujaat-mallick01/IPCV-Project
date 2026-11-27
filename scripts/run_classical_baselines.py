"""Benchmark classical enhancement baselines (no learning) on the validation split.

For every method: PSNR / SSIM of the enhanced image against the clean reference, plus runtime.
    python scripts/run_classical_baselines.py --config configs/synthetic_full.yaml --out outputs/classical
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from amkies.classical import CLASSICAL_METHODS, run_classical  # noqa: E402
from amkies.config import load_config  # noqa: E402
from amkies.data import build_dataset  # noqa: E402
from amkies.metrics import psnr, ssim  # noqa: E402
from amkies.utils import ensure_dir, save_json  # noqa: E402
from amkies.visualization import plot_method_comparison  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--override", "-o", nargs="*", default=[])
    p.add_argument("--methods", nargs="*", default=None, help=f"subset of {sorted(CLASSICAL_METHODS)}")
    p.add_argument("--limit", type=int, default=None, help="max number of validation images")
    p.add_argument("--out", default="outputs/classical_baselines")
    args = p.parse_args()

    cfg = load_config(args.config, args.override)
    ds = build_dataset(cfg["data"], "val", seed=cfg["experiment"]["seed"])
    n = min(len(ds), args.limit) if args.limit else len(ds)
    methods = args.methods or list(CLASSICAL_METHODS)
    out = ensure_dir(args.out)
    rows, per_image = [], {m: {"psnr": [], "ssim": [], "time": []} for m in methods}
    sample_imgs = None
    for i in range(n):
        s = ds[i]
        deg = s["degraded"].permute(1, 2, 0).numpy()
        clean = s["clean"].unsqueeze(0)
        if i == 0:
            sample_imgs = {"degraded": deg, "clean": s["clean"].permute(1, 2, 0).numpy()}
        for m in methods:
            t0 = time.perf_counter()
            enh = run_classical(m, deg)
            dt = time.perf_counter() - t0
            t = torch.from_numpy(enh).permute(2, 0, 1).unsqueeze(0)
            per_image[m]["psnr"].append(psnr(t, clean).item())
            per_image[m]["ssim"].append(ssim(t, clean).item())
            per_image[m]["time"].append(dt)
            if i == 0:
                sample_imgs[m] = enh
    for m in methods:
        rows.append({"method": m, "psnr": np.mean(per_image[m]["psnr"]), "ssim": np.mean(per_image[m]["ssim"]),
                     "psnr_std": np.std(per_image[m]["psnr"]), "ssim_std": np.std(per_image[m]["ssim"]),
                     "ms_per_image": 1e3 * np.mean(per_image[m]["time"])})
    df = pd.DataFrame(rows).sort_values("psnr", ascending=False)
    df.to_csv(out / "classical_baselines.csv", index=False)
    (out / "classical_baselines.md").write_text(df.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    save_json({"n_images": n, "dataset": cfg["data"]["dataset"], "degradation": cfg["data"]["degradation"], "rows": rows},
              out / "classical_baselines.json")
    plot_method_comparison(sample_imgs, str(out / "classical_comparison.png"))
    print(df.to_markdown(index=False, floatfmt=".4f"))
    print(f"\n{n} images. Saved to {out}")


if __name__ == "__main__":
    main()
