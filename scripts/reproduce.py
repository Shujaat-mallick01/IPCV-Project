"""Reproduce the whole experimental pipeline with one command.

    python scripts/reproduce.py --config configs/synthetic_full.yaml            # full synthetic study
    python scripts/reproduce.py --config configs/camvid.yaml --skip-ablations   # CamVid main run only
    python scripts/reproduce.py --quick                                         # smoke-sized everything (~5 min CPU)

Steps: tests -> classical baselines -> main training run -> full evaluation (LPIPS) -> ablations -> efficiency.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd, log):
    print(f"\n$ {' '.join(cmd)}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"step failed ({r.returncode}): {' '.join(cmd)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/synthetic_full.yaml")
    p.add_argument("--out", default="outputs/reproduce")
    p.add_argument("--quick", action="store_true", help="use the smoke config and 0.25 epoch scale for ablations")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--skip-ablations", action="store_true")
    p.add_argument("--epoch-scale", type=float, default=0.5, help="epoch multiplier for the ablation suite")
    p.add_argument("--override", "-o", nargs="*", default=[], help="passed to every training command")
    a = p.parse_args()
    cfg = "configs/smoke_synthetic.yaml" if a.quick else a.config
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "reproduce.log"
    ov = (["-o"] + a.override) if a.override else []
    if not a.skip_tests:
        run([PY, "-m", "pytest", "tests", "-q"], log)
    run([PY, "scripts/run_classical_baselines.py", "--config", cfg, "--out", str(out / "classical_baselines")] + ov, log)
    run([PY, "scripts/train.py", "--config", cfg, "--out", str(out / "main")] + ov, log)
    run([PY, "scripts/evaluate.py", "--checkpoint", str(out / "main" / "checkpoints" / "best.pt"), "--lpips",
         "--out", str(out / "main" / "evaluation")], log)
    run([PY, "scripts/visualize_kernels.py", "--checkpoint", str(out / "main" / "checkpoints" / "best.pt"), "--num", "3"], log)
    if not a.skip_ablations:
        scale = 0.25 if a.quick else a.epoch_scale
        run([PY, "scripts/run_ablations.py", "--base", cfg, "--out", str(out / "ablations"), "--epoch-scale", str(scale)] + ov, log)
    run([PY, "scripts/benchmark_efficiency.py", "--base", cfg, "--out", str(out / "efficiency")], log)
    print(f"\nAll steps finished. Results under {out}")


if __name__ == "__main__":
    main()
