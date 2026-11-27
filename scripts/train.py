"""Train (staged) and evaluate an AMKIES model.

Examples
    python scripts/train.py --config configs/smoke_synthetic.yaml
    python scripts/train.py --config configs/cityscapes.yaml --name cs_full --override training.stages.0.epochs=30
    python scripts/train.py --config configs/synthetic_full.yaml --resume outputs/run/checkpoints/best.pt --eval-only
    python scripts/train.py --resume-run outputs/synthetic_full          # continue an interrupted run
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amkies.config import load_config  # noqa: E402
from amkies.engine import run_experiment  # noqa: E402
from amkies.utils import timestamp  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML config (defaults are used when omitted)")
    p.add_argument("--override", "-o", nargs="*", default=[], help="key.path=value overrides (YAML-parsed)")
    p.add_argument("--name", default=None, help="experiment name (default: config experiment.name)")
    p.add_argument("--out", default=None, help="explicit output directory")
    p.add_argument("--no-timestamp", action="store_true", help="do not append a timestamp to the output dir")
    p.add_argument("--resume", default=None, help="checkpoint to initialise from")
    p.add_argument("--eval-only", action="store_true", help="skip training; evaluate the (resumed) model")
    p.add_argument("--resume-run", default=None, help="continue an interrupted run from <dir>/checkpoints/last.pt (output goes to <dir>)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.resume_run:
        run_dir = Path(args.resume_run)
        cfg = load_config(args.config or str(run_dir / "config.yaml"), args.override)
        out = run_dir
    else:
        cfg = load_config(args.config, args.override)
        name = args.name or cfg["experiment"]["name"]
        cfg["experiment"]["name"] = name
        if args.out:
            out = Path(args.out)
        else:
            out = Path(cfg["experiment"].get("output_dir", "outputs")) / (name if args.no_timestamp else f"{name}_{timestamp()}")
    summary = run_experiment(cfg, str(out), resume=args.resume, evaluate_only=args.eval_only, resume_run=bool(args.resume_run))
    print(f"\nDone. Outputs in: {out}")
    if "training" in summary:
        print("training summary:", summary["training"])


if __name__ == "__main__":
    main()
