"""Parameters / FLOPs / latency of the architecture variants, without training.

    python scripts/benchmark_efficiency.py --size 256 512 [--device cpu]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from amkies.config import deep_merge, load_config  # noqa: E402
from amkies.metrics import efficiency_report  # noqa: E402
from amkies.models import build_model  # noqa: E402
from amkies.utils import ensure_dir, load_yaml  # noqa: E402

ABL_DIR = Path(__file__).resolve().parents[1] / "configs" / "ablations"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="configs/default.yaml")
    p.add_argument("--size", type=int, nargs=2, default=[256, 256])
    p.add_argument("--device", default="cpu")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--out", default="outputs/efficiency")
    args = p.parse_args()
    base = load_config(args.base)
    variants = {"full": base}
    for f in sorted(ABL_DIR.glob("*.yaml")):
        variants[f.stem] = deep_merge(base, load_yaml(f) or {})
    rows = []
    for name, cfg in variants.items():
        cfg["model"]["num_classes"] = cfg["data"]["num_classes"]
        model = build_model(cfg["model"])
        rep = efficiency_report(model, (1, 3, args.size[0], args.size[1]), args.device, args.runs)
        rows.append({"variant": name, **{k: rep[k] for k in ("params_M", "gflops", "latency_ms", "fps", "peak_memory_MB")}})
        print(rows[-1])
    df = pd.DataFrame(rows)
    out = ensure_dir(args.out)
    df.to_csv(out / f"efficiency_{args.size[0]}x{args.size[1]}.csv", index=False)
    (out / f"efficiency_{args.size[0]}x{args.size[1]}.md").write_text(df.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    print("\n" + df.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
