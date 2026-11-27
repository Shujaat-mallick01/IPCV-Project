"""Visualise analysis maps, kernel-mixture weights and effective kernels for validation samples or an image.

    python scripts/visualize_kernels.py --checkpoint outputs/run/checkpoints/best.pt --num 3
    python scripts/visualize_kernels.py --checkpoint ... --image path/to/photo.jpg --degrade severe_lowlight
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from amkies.analysis import FEATURE_NAMES  # noqa: E402
from amkies.data import PRESETS, build_dataset, degrade, read_image_rgb  # noqa: E402
from amkies.engine import load_checkpoint, resolve_device  # noqa: E402
from amkies.engine.reporting import _pick_positions  # noqa: E402
from amkies.models import build_model  # noqa: E402
from amkies.utils import ensure_dir  # noqa: E402
from amkies.visualization import plot_analysis_maps, plot_effective_kernels, plot_kernel_mixture  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", default=None, help="optional RGB image instead of validation samples")
    p.add_argument("--degrade", default=None, help=f"preset applied to --image: {sorted(PRESETS)}")
    p.add_argument("--max-side", type=int, default=512)
    p.add_argument("--num", type=int, default=3)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    device = resolve_device(cfg["experiment"].get("device", "auto"))
    model = build_model(cfg["model"])
    load_checkpoint(args.checkpoint, model)
    model.to(device).eval()
    if model.enhancement is None:
        raise SystemExit("checkpoint has no enhancement module")
    out = ensure_dir(args.out or Path(args.checkpoint).resolve().parents[1] / "kernel_visuals")

    samples = []
    if args.image:
        img = read_image_rgb(Path(args.image))
        s = args.max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, (int(img.shape[1] * s) // 2 * 2, int(img.shape[0] * s) // 2 * 2), interpolation=cv2.INTER_AREA)
        if args.degrade:
            img, _ = degrade(img, params=PRESETS[args.degrade], seed=0)
        samples.append((Path(args.image).stem, torch.from_numpy(img).permute(2, 0, 1)))
    else:
        ds = build_dataset(cfg["data"], "val", seed=cfg["experiment"]["seed"])
        for i in range(min(args.num, len(ds))):
            s = ds[i]
            samples.append((s["name"], s["degraded"]))
    names = model.enhancement.bank.names
    with torch.no_grad():
        for name, x in samples:
            o = model.enhancement(x.unsqueeze(0).to(device))
            w, g, a = o["weights"][0].cpu(), (o["res_gate"][0].cpu() if o["res_gate"] is not None else None), o["analysis"][0].cpu()
            plot_kernel_mixture(w, names, x, str(out / f"{name}_kernel_mixture.png"), g)
            plot_analysis_maps(a, FEATURE_NAMES, x, str(out / f"{name}_analysis.png"))
            eff = model.enhancement.adaptive_conv.effective_kernels(o["weights"], o["res_gate"])[0].cpu()
            plot_effective_kernels(eff, _pick_positions({"analysis": a}), x, str(out / f"{name}_effective_kernels.png"))
            enh = o["enhanced"][0].clamp(0, 1).cpu().permute(1, 2, 0).numpy()
            cv2.imwrite(str(out / f"{name}_enhanced.png"), cv2.cvtColor((enh * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            dom = w.argmax(0)
            counts = torch.bincount(dom.flatten(), minlength=len(names)).float() / dom.numel()
            print(f"{name}: dominant-kernel share -> " + ", ".join(f"{n}={c:.2f}" for n, c in zip(names, counts.tolist()) if c > 0.01))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
