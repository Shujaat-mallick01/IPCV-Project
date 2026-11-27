"""AMKIES interactive demo (Streamlit).

    streamlit run app/streamlit_app.py

Shows: degraded input -> local analysis maps -> predicted kernel mixture (and the effective kernel at
any pixel) -> enhanced image -> edge-aware segmentation, next to classical baselines and metrics.
"""
import glob
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

from amkies.analysis import FEATURE_NAMES  # noqa: E402
from amkies.classical import CLASSICAL_METHODS, run_classical  # noqa: E402
from amkies.config import load_config  # noqa: E402
from amkies.data import PRESETS, build_dataset, dataset_meta, degrade, generate_scene  # noqa: E402
from amkies.engine import load_checkpoint  # noqa: E402
from amkies.metrics import ConfusionMatrix, boundary_f1, count_parameters, psnr, ssim  # noqa: E402
from amkies.models import build_model  # noqa: E402
from amkies.visualization import colorize_mask, kernel_colors, overlay  # noqa: E402

st.set_page_config(page_title="AMKIES demo", layout="wide")
st.title("Adaptive Multi-Kernel Image Enhancement and Segmentation")
st.caption("Analyse  •  Enhance  •  Segment  —  content-aware kernel mixtures, spatial-wavelet fusion, edge-aware U-Net")


# ----------------------------------------------------------------------------- helpers
def find_checkpoints():
    cks = sorted(glob.glob(str(ROOT / "outputs" / "**" / "checkpoints" / "best.pt"), recursive=True), key=lambda p: -Path(p).stat().st_mtime)
    return cks


@st.cache_resource(show_spinner="loading model ...")
def load_model(ckpt_path: str):
    if ckpt_path and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        model = build_model(cfg["model"])
        load_checkpoint(ckpt_path, model)
        trained = True
    else:
        cfg = load_config(str(ROOT / "configs" / "default.yaml"))
        model = build_model(cfg["model"])
        trained = False
    model.eval()
    return model, cfg, trained


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).float()


def to_image(t: torch.Tensor) -> np.ndarray:
    return t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def fit_even(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    nh, nw = max(16, int(h * s) // 16 * 16), max(16, int(w * s) // 16 * 16)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def heat(a: np.ndarray, cmap="inferno", vmin=0.0, vmax=1.0) -> np.ndarray:
    return (plt.get_cmap(cmap)((np.clip(a, vmin, vmax) - vmin) / max(1e-6, vmax - vmin))[..., :3] * 255).astype(np.uint8)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Model")
    cks = find_checkpoints()
    ck_choice = st.selectbox("checkpoint", ["(untrained model)"] + cks, index=1 if cks else 0,
                             format_func=lambda p: p if p.startswith("(") else str(Path(p).relative_to(ROOT)))
    model, cfg, trained = load_model("" if ck_choice.startswith("(") else ck_choice)
    if not trained:
        st.warning("No trained checkpoint found - showing an untrained model (analysis maps are still meaningful).")
    data_cfg = cfg["data"]
    meta = dataset_meta(data_cfg)
    palette, num_classes = meta["palette"], int(data_cfg["num_classes"])

    st.header("Input")
    source = st.radio("source", ["validation sample", "synthetic scene", "upload image"])
    max_side = st.slider("max image side (CPU speed)", 64, 1024, 256, 32)
    clean, gt = None, None
    if source == "validation sample":
        try:
            ds = build_dataset(data_cfg, "val", seed=cfg["experiment"]["seed"])
            idx = st.slider("sample index", 0, len(ds) - 1, 0)
            s = ds[idx]
            clean = s["clean"].permute(1, 2, 0).numpy()
            gt = s["mask"].numpy()
        except FileNotFoundError as e:
            st.error(f"{e}\nFalling back to a synthetic scene.")
            source = "synthetic scene"
    if source == "synthetic scene":
        seed = st.number_input("seed", 0, 10_000, 7)
        size = st.select_slider("size", [64, 128, 192, 256], 128)
        clean, gt = generate_scene((size, size), seed=int(seed), num_classes=min(num_classes, 6))
        if num_classes != 6:
            gt = None  # the synthetic classes do not match this model's label set
    if source == "upload image":
        up = st.file_uploader("RGB image", type=["png", "jpg", "jpeg", "bmp"])
        already = st.checkbox("uploaded image is already degraded (no reference available)", value=False)
        if up is not None:
            arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img = fit_even(img, max_side)
            if already:
                degraded_in, clean = img, None
            else:
                clean = img
    if clean is not None:
        clean = fit_even(clean, max_side)
        if gt is not None:
            gt = cv2.resize(gt.astype(np.uint8), (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_NEAREST)

    st.header("Degradation")
    preset = st.selectbox("preset", ["custom"] + list(PRESETS), index=list(PRESETS).index("mixed") + 1)
    if preset == "custom":
        c1, c2 = st.columns(2)
        gamma = c1.slider("gamma (dark)", 1.0, 4.0, 2.2, 0.1)
        scale = c2.slider("scale", 0.1, 1.0, 0.45, 0.05)
        s_read = c1.slider("read noise σ", 0.0, 0.15, 0.03, 0.005)
        s_shot = c2.slider("shot noise σ", 0.0, 0.2, 0.05, 0.005)
        alpha = c1.slider("contrast α", 0.2, 1.0, 0.7, 0.05)
        offset = c2.slider("haze offset", -0.1, 0.3, 0.05, 0.01)
        params = {"profile": "custom", "lowcontrast": {"alpha": alpha, "offset": offset},
                  "lowlight": {"gamma": gamma, "scale": scale, "colour_shift": 0.03},
                  "noise": {"sigma_read": s_read, "sigma_shot": s_shot}}
    else:
        params = PRESETS[preset]
    deg_seed = st.number_input("noise seed", 0, 10_000, 0)

if clean is None and source != "upload image":
    st.stop()
if source == "upload image" and clean is None and "degraded_in" not in dir():
    st.info("Upload an image to begin.")
    st.stop()

degraded = degrade(clean, params=params, seed=int(deg_seed))[0] if clean is not None else degraded_in

# ----------------------------------------------------------------------------- inference
x = to_tensor(degraded)
t0 = time.perf_counter()
with torch.no_grad():
    out = model(x)
dt = (time.perf_counter() - t0) * 1e3
enhanced = to_image(out["enhanced"]) if "enhanced" in out else degraded
pred = out["logits"][0].argmax(0).numpy() if "logits" in out else None
bprob = torch.sigmoid(out["boundary_logits"])[0, 0].numpy() if "boundary_logits" in out else None

tabs = st.tabs(["Overview", "Local analysis", "Kernel mixture", "Classical baselines", "Model"])

with tabs[0]:
    cols = st.columns(3 if clean is not None else 2)
    cols[0].image(degraded, caption="degraded input", clamp=True, width="stretch")
    cols[1].image(enhanced, caption=f"enhanced ({dt:.0f} ms)", clamp=True, width="stretch")
    if clean is not None:
        cols[2].image(clean, caption="clean reference", clamp=True, width="stretch")
        tc, td, te = to_tensor(clean), to_tensor(degraded), to_tensor(enhanced)
        m = pd.DataFrame({"": ["degraded", "enhanced"], "PSNR (dB)": [psnr(td, tc).item(), psnr(te, tc).item()],
                          "SSIM": [ssim(td, tc).item(), ssim(te, tc).item()]}).set_index("")
        st.dataframe(m.style.format("{:.3f}"), width="content")
    if pred is not None:
        c = st.columns(3)
        c[0].image(overlay(enhanced, colorize_mask(pred, palette)), caption="predicted segmentation", width="stretch")
        if bprob is not None:
            c[1].image(heat(bprob, "magma"), caption="boundary probability", width="stretch")
        if gt is not None:
            c[2].image(overlay(clean, colorize_mask(gt, palette)), caption="ground truth", width="stretch")
            cm = ConfusionMatrix(num_classes, 255, meta["class_names"])
            cm.update(torch.from_numpy(pred)[None], torch.from_numpy(gt.astype(np.int64))[None])
            r = cm.compute()
            bf = boundary_f1(pred, gt, 2)
            st.markdown(f"**mIoU** {r['miou']:.3f} • **mDice** {r['mdice']:.3f} • **pixel acc** {r['pixel_acc']:.3f} • "
                        f"**Boundary F1** {bf['bf1']:.3f}")
            st.dataframe(pd.DataFrame({"class": list(r["per_class_iou"]), "IoU": list(r["per_class_iou"].values())}).set_index("class").T.style.format("{:.3f}"))
        leg = " ".join(f"<span style='background:rgb{tuple(int(v) for v in palette[i])};padding:2px 6px;border-radius:4px;color:white'>{n}</span>"
                       for i, n in enumerate(meta["class_names"]))
        st.markdown(leg, unsafe_allow_html=True)

with tabs[1]:
    st.markdown("Hand-crafted, differentiable descriptors fed to the kernel-generation network "
                "(local std contrast, Scharr gradient, Laplacian texture energy, large-scale illumination, Immerkær noise).")
    if "analysis" in out:
        a = out["analysis"][0].numpy()
        c = st.columns(len(FEATURE_NAMES))
        for i, n in enumerate(FEATURE_NAMES):
            c[i].image(heat(a[i]), caption=n, width="stretch")

with tabs[2]:
    if "weights" in out:
        names = model.enhancement.bank.names
        w = out["weights"][0].numpy()
        K, H, W = w.shape
        cols_k = kernel_colors(K)
        dom = w.argmax(0)
        c1, c2 = st.columns([1, 1])
        c1.image(cols_k[dom], caption="dominant kernel per pixel", width="stretch")
        if out.get("res_gate") is not None:
            c2.image(heat(out["res_gate"][0, 0].numpy(), "viridis"), caption="residual-kernel gate α(p)", width="stretch")
        share = np.bincount(dom.ravel(), minlength=K) / dom.size
        st.markdown(" ".join(f"<span style='background:rgb{tuple(int(v) for v in cols_k[i])};padding:2px 6px;border-radius:4px;color:white'>{names[i]} {100*share[i]:.0f}%</span>"
                             for i in range(K) if share[i] >= 0.005), unsafe_allow_html=True)
        st.subheader("Effective kernel at a pixel")
        cy = st.slider("row (y)", 0, H - 1, H // 2)
        cx = st.slider("column (x)", 0, W - 1, W // 2)
        eff = model.enhancement.adaptive_conv.effective_kernels(out["weights"], out["res_gate"])[0, cy, cx].numpy()
        c1, c2, c3 = st.columns([1, 1, 2])
        marked = (degraded * 255).astype(np.uint8).copy()
        cv2.circle(marked, (cx, cy), max(3, H // 40), (255, 0, 0), 2)
        c1.image(marked, caption=f"pixel ({cy},{cx})", width="stretch")
        vmax = max(1e-6, float(np.abs(eff).max()))
        c2.image(cv2.resize(heat(eff, "RdBu_r", -vmax, vmax), (200, 200), interpolation=cv2.INTER_NEAREST),
                 caption=f"K_eff (sum={eff.sum():.2f})")
        c3.bar_chart(pd.DataFrame({"weight": w[:, cy, cx]}, index=names))
        with st.expander("per-kernel weight maps"):
            cc = st.columns(min(6, K))
            for k in range(K):
                cc[k % len(cc)].image(heat(w[k], "viridis", 0, max(1e-6, w.max())), caption=names[k], width="stretch")
    else:
        st.info("This model has no enhancement module.")

with tabs[3]:
    methods = st.multiselect("methods", [m for m in CLASSICAL_METHODS if m != "none"], ["gamma", "clahe", "msr", "bilateral", "clahe_bilateral"])
    rows, imgs = [], {}
    for m in methods:
        t1 = time.perf_counter()
        e = run_classical(m, degraded)
        ms = (time.perf_counter() - t1) * 1e3
        imgs[m] = e
        row = {"method": m, "ms": ms}
        if clean is not None:
            row["PSNR"] = psnr(to_tensor(e), to_tensor(clean)).item()
            row["SSIM"] = ssim(to_tensor(e), to_tensor(clean)).item()
        if pred is not None and gt is not None and getattr(model, "seg_input", "enhanced") != "enhanced+features":
            with torch.no_grad():
                lg = model.segmentation(to_tensor(e))["logits"]
            cm = ConfusionMatrix(num_classes, 255)
            cm.update(lg.argmax(1), torch.from_numpy(gt.astype(np.int64))[None])
            row["mIoU (seg on this input)"] = cm.compute()["miou"]
        rows.append(row)
    if clean is not None:
        r = {"method": "AMKIES (ours)", "ms": dt, "PSNR": psnr(to_tensor(enhanced), to_tensor(clean)).item(), "SSIM": ssim(to_tensor(enhanced), to_tensor(clean)).item()}
        if pred is not None and gt is not None:
            cm = ConfusionMatrix(num_classes, 255)
            cm.update(torch.from_numpy(pred)[None], torch.from_numpy(gt.astype(np.int64))[None])
            r["mIoU (seg on this input)"] = cm.compute()["miou"]
        rows.append(r)
    if rows:
        st.dataframe(pd.DataFrame(rows).set_index("method").style.format("{:.3f}"), width="stretch")
    if imgs:
        cc = st.columns(min(4, len(imgs)))
        for i, (m, e) in enumerate(imgs.items()):
            cc[i % len(cc)].image(e, caption=m, clamp=True, width="stretch")

with tabs[4]:
    st.markdown(f"**checkpoint:** `{ck_choice}`  \n**dataset:** {data_cfg['dataset']} ({num_classes} classes)  \n"
                f"**parameters:** {count_parameters(model) / 1e6:.3f} M  \n**latency on this input:** {dt:.0f} ms  (CPU)")
    st.json(cfg["model"], expanded=False)
    if "evaluation" in cfg and ck_choice and not ck_choice.startswith("("):
        res = Path(ck_choice).resolve().parents[1] / "evaluation" / "results.md"
        if res.exists():
            st.markdown("**Validation results of this checkpoint**")
            st.markdown(res.read_text(encoding="utf-8"))
