"""Evaluate a checkpoint on the validation split with every input mode (model / degraded / clean / classical).

    python scripts/evaluate.py --checkpoint outputs/run/checkpoints/best.pt [--config cfg.yaml] [--lpips] [--out dir]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from amkies.config import apply_overrides, load_config  # noqa: E402
from amkies.data import build_dataloaders  # noqa: E402
from amkies.engine import load_checkpoint, resolve_device, run_full_evaluation  # noqa: E402
from amkies.models import build_model  # noqa: E402
from amkies.utils import seed_everything  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=None, help="override the config stored in the checkpoint")
    p.add_argument("--override", "-o", nargs="*", default=[])
    p.add_argument("--out", default=None)
    p.add_argument("--lpips", action="store_true", help="also compute LPIPS (downloads AlexNet weights once)")
    p.add_argument("--modes", nargs="*", default=None, help="subset of modes, e.g. model degraded classical:clahe")
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = load_config(args.config, args.override) if args.config else apply_overrides(ck["config"], args.override)
    if args.lpips:
        cfg["evaluation"]["lpips"] = True
    seed_everything(cfg["experiment"].get("seed", 42))
    device = resolve_device(cfg["experiment"].get("device", "auto"))
    _, val_loader, meta = build_dataloaders(cfg["data"], seed=cfg["experiment"].get("seed", 42))
    model = build_model(cfg["model"])
    load_checkpoint(args.checkpoint, model)
    model.to(device)
    out = args.out or str(Path(args.checkpoint).resolve().parents[1] / "evaluation")
    run_full_evaluation(cfg, model, val_loader, meta, out, device, modes=args.modes)
    print((Path(out) / "results.md").read_text(encoding="utf-8"))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
