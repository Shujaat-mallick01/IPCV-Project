"""One experiment = train (staged) + full evaluation + figures, from a config dict."""
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ..config import dump_config
from ..data import build_dataloaders
from ..models import build_model
from ..utils import ensure_dir, get_logger, seed_everything
from ..visualization import plot_training_curves
from .reporting import run_full_evaluation
from .trainer import Trainer, load_checkpoint, resolve_device


def run_experiment(cfg: Dict[str, Any], out_dir: str, resume: Optional[str] = None, evaluate_only: bool = False,
                   resume_run: bool = False) -> Dict[str, Any]:
    out = ensure_dir(out_dir)
    seed_everything(cfg["experiment"].get("seed", 42))
    device = resolve_device(cfg["experiment"].get("device", "auto"))
    logger = get_logger("amkies", str(out / "train.log"))
    dump_config(cfg, str(out / "config.yaml"))
    train_loader, val_loader, meta = build_dataloaders(cfg["data"], seed=cfg["experiment"].get("seed", 42))
    logger.info(f"dataset={cfg['data']['dataset']} train={meta['train_size']} val={meta['val_size']} "
                f"classes={meta['num_classes']} device={device}")
    model = build_model(cfg["model"])
    if resume:
        load_checkpoint(resume, model, strict=False)
        logger.info(f"loaded weights from {resume}")
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"model params: {n_params / 1e6:.3f}M")
    summary: Dict[str, Any] = {"params_M": n_params / 1e6}
    if not evaluate_only:
        trainer = Trainer(cfg, model, train_loader, val_loader, meta, str(out), device)
        last = out / "checkpoints" / "last.pt"
        summary["training"] = trainer.train(resume=str(last) if (resume_run and last.exists()) else None)
        if (out / "history.csv").exists():
            ensure_dir(out / "figures")
            try:
                plot_training_curves(str(out / "history.csv"), str(out / "figures" / "training_curves.png"))
            except Exception as e:  # pragma: no cover
                logger.warning(f"could not plot curves: {e}")
    model.to(device)
    report = run_full_evaluation(cfg, model, val_loader, meta, str(out / "evaluation"), device)
    summary["evaluation"] = report
    logger.info("evaluation results:\n" + (out / "evaluation" / "results.md").read_text(encoding="utf-8"))
    return summary
