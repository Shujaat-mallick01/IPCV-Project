"""Run the ablation suite (proposal Section 7.3) and collect one comparison table.

    python scripts/run_ablations.py --base configs/synthetic_full.yaml --out outputs/ablations
    python scripts/run_ablations.py --base configs/cityscapes.yaml --only full no_wavelet fixed_kernels -o training.stages.0.epochs=5

Each ablation is a YAML in configs/ablations/ that is deep-merged on top of --base.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from amkies.config import apply_overrides, deep_merge, load_config  # noqa: E402
from amkies.engine import run_experiment  # noqa: E402
from amkies.utils import ensure_dir, load_yaml, save_json  # noqa: E402

ABL_DIR = Path(__file__).resolve().parents[1] / "configs" / "ablations"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="configs/synthetic_full.yaml")
    p.add_argument("--override", "-o", nargs="*", default=[], help="applied to every ablation (e.g. shorter epochs)")
    p.add_argument("--only", nargs="*", default=None, help="ablation names to run (file stems); default: all")
    p.add_argument("--out", default="outputs/ablations")
    p.add_argument("--epoch-scale", type=float, default=1.0, help="multiply every stage's epochs (e.g. 0.5 for a quick suite)")
    args = p.parse_args()

    base = load_config(args.base)
    files = sorted(ABL_DIR.glob("*.yaml"))
    if args.only:
        files = [f for f in files if f.stem in set(args.only)]
    out = ensure_dir(args.out)
    rows = []
    for f in files:
        cfg = apply_overrides(deep_merge(base, load_yaml(f) or {}), args.override)
        cfg["model"]["num_classes"] = cfg["data"]["num_classes"]
        cfg["experiment"]["name"] = f"ablation_{f.stem}"
        if args.epoch_scale != 1.0:
            for st in cfg["training"]["stages"]:
                st["epochs"] = max(1, int(round(st["epochs"] * args.epoch_scale)))
        print(f"\n######## ablation: {f.stem} ########")
        summary = run_experiment(cfg, str(out / f.stem))
        res = {r["input_mode"]: r for r in summary["evaluation"]["results"]}
        m = res.get("model", {})
        eff = summary["evaluation"].get("efficiency", {})
        rows.append({"ablation": f.stem, "psnr": m.get("psnr"), "ssim": m.get("ssim"), "miou": m.get("miou"),
                     "mdice": m.get("mdice"), "bf1": m.get("bf1"), "hd95": m.get("hd95"),
                     "params_M": eff.get("params_M"), "gflops": eff.get("gflops"), "latency_ms": eff.get("latency_ms")})
        df = pd.DataFrame(rows)
        df.to_csv(out / "ablations.csv", index=False)
        (out / "ablations.md").write_text(df.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    save_json(rows, out / "ablations.json")
    print("\n" + pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"))


if __name__ == "__main__":
    main()
