import copy

import torch

from amkies.data import build_dataloaders
from amkies.engine import Trainer, evaluate_loader, load_checkpoint, run_experiment
from amkies.losses import JointLoss
from amkies.models import build_model
from amkies.utils import seed_everything


def test_single_batch_overfit_reduces_loss(tiny_cfg):
    seed_everything(0)
    tl, vl, meta = build_dataloaders(tiny_cfg["data"])
    batch = next(iter(tl))
    model = build_model(tiny_cfg["model"])
    crit = JointLoss(tiny_cfg["loss"])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    losses = []
    for _ in range(12):
        out = model(batch["degraded"])
        loss, _ = crit(out, batch, model)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.9


def test_trainer_stages_and_checkpoints(tiny_cfg, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["training"]["stages"] = [
        {"name": "enhancement", "epochs": 1, "train": ["enhancement"], "losses": ["enhancement", "regularization"], "select_metric": "psnr"},
        {"name": "joint", "epochs": 1, "train": ["enhancement", "segmentation"], "losses": ["enhancement", "segmentation", "regularization"], "select_metric": "miou"},
    ]
    tl, vl, meta = build_dataloaders(cfg["data"])
    model = build_model(cfg["model"])
    tr = Trainer(cfg, model, tl, vl, meta, str(tmp_path), device=torch.device("cpu"))
    summary = tr.train()
    assert set(summary) == {"enhancement", "joint"}
    assert (tmp_path / "checkpoints" / "best.pt").exists() and (tmp_path / "history.csv").exists()
    fresh = build_model(cfg["model"])
    ck = load_checkpoint(str(tmp_path / "checkpoints" / "best.pt"), fresh)
    assert ck["stage"] == "joint"
    res = evaluate_loader(fresh, vl, meta, torch.device("cpu"), quick=False)
    assert {"psnr", "ssim", "miou", "bf1", "hd95"} <= set(res)
    deg = evaluate_loader(fresh, vl, meta, torch.device("cpu"), input_mode="degraded", quick=True)
    assert "miou" in deg


def test_run_experiment_end_to_end(tiny_cfg, tmp_path):
    cfg = copy.deepcopy(tiny_cfg)
    for s in cfg["training"]["stages"]:
        s["epochs"] = 1
    cfg["evaluation"].update(classical_baselines=["clahe"], save_visuals=2, efficiency=False, failure_cases=2,
                             degradation_profiles=["lowlight"])
    summary = run_experiment(cfg, str(tmp_path / "exp"))
    modes = {r["input_mode"] for r in summary["evaluation"]["results"]}
    assert {"model", "degraded", "clean", "classical:clahe", "model@lowlight", "degraded@lowlight"} <= modes
    for f in ["config.yaml", "history.csv", "evaluation/results.md", "evaluation/results.json", "evaluation/per_sample.csv",
              "evaluation/failure_cases.json", "evaluation/figures/failure_cases.png",
              "evaluation/figures/qualitative.png", "evaluation/figures/kernel_mixture.png",
              "evaluation/figures/effective_kernels.png", "figures/training_curves.png"]:
        assert (tmp_path / "exp" / f).exists(), f


def test_resume_continues_schedule(tiny_cfg, tmp_path):
    """Interrupt after stage A (1 epoch) + 1 epoch of stage B, then resume: only B's remaining epoch runs."""
    import pandas as pd
    cfg = copy.deepcopy(tiny_cfg)
    stage_a = {"name": "enhancement", "epochs": 1, "train": ["enhancement"], "losses": ["enhancement"], "select_metric": "psnr"}
    stage_b = {"name": "segmentation", "epochs": 2, "train": ["segmentation"], "losses": ["segmentation"], "select_metric": "miou"}
    tl, vl, meta = build_dataloaders(cfg["data"])
    # first run: stage B is cut short to a single epoch (simulating the interruption)
    cfg["training"]["stages"] = [stage_a, {**stage_b, "epochs": 1}]
    Trainer(cfg, build_model(cfg["model"]), tl, vl, meta, str(tmp_path), device=torch.device("cpu")).train()
    ck = torch.load(tmp_path / "checkpoints" / "last.pt", weights_only=False)
    assert ck["stage"] == "segmentation" and ck["epoch"] == 1 and "optimizer" in ck
    # resume with the full schedule
    cfg["training"]["stages"] = [stage_a, stage_b]
    tr = Trainer(cfg, build_model(cfg["model"]), tl, vl, meta, str(tmp_path), device=torch.device("cpu"))
    summary = tr.train(resume=str(tmp_path / "checkpoints" / "last.pt"))
    assert set(summary) == {"enhancement", "segmentation"}          # earlier stages are carried over
    assert len(tr.history) == 1 and tr.history[0]["epoch"] == 2    # only the remaining epoch ran
    hist = pd.read_csv(tmp_path / "history.csv")
    assert hist["stage"].tolist() == ["enhancement", "segmentation", "segmentation"] and hist["epoch"].tolist() == [1, 1, 2]
