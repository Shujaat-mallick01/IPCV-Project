"""Staged trainer: enhancement-only -> segmentation-only -> joint (proposal Section 6, "Joint optimization").

`last.pt` stores model + optimizer + scheduler + stage/epoch, so an interrupted run can be continued with
`Trainer.train(resume=".../checkpoints/last.pt")` (CLI: `scripts/train.py --resume-run <run_dir>`).
"""
import contextlib
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from ..losses import JointLoss
from ..utils import CSVLogger, ensure_dir, get_logger, save_json
from .evaluator import evaluate_loader


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_checkpoint(path: Path, model: nn.Module, cfg: Dict[str, Any], extra: Optional[Dict[str, Any]] = None) -> None:
    ensure_dir(Path(path).parent)
    torch.save({"model": model.state_dict(), "config": cfg, **(extra or {})}, path)


def load_checkpoint(path: str, model: nn.Module, strict: bool = True, map_location="cpu") -> Dict[str, Any]:
    ck = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ck["model"], strict=strict)
    return ck


class Trainer:
    def __init__(self, cfg: Dict[str, Any], model: nn.Module, train_loader, val_loader, meta: Dict[str, Any],
                 out_dir: str, device: Optional[torch.device] = None):
        self.cfg = cfg
        self.model = model
        self.train_loader, self.val_loader, self.meta = train_loader, val_loader, meta
        self.out_dir = ensure_dir(out_dir)
        self.device = device or resolve_device(cfg["experiment"].get("device", "auto"))
        self.model.to(self.device)
        self.criterion = JointLoss(cfg["loss"], ignore_index=meta.get("ignore_index", 255)).to(self.device)
        self.logger = get_logger("amkies", str(self.out_dir / "train.log"))
        self.csv = CSVLogger(str(self.out_dir / "history.csv"))
        amp = cfg["training"].get("amp", "auto")
        self.use_amp = (self.device.type == "cuda") if amp == "auto" else bool(amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.use_amp else None
        self.global_step = 0
        self.history: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    def _modules(self) -> Dict[str, nn.Module]:
        mods = {}
        if getattr(self.model, "enhancement", None) is not None:
            mods["enhancement"] = self.model.enhancement
        if getattr(self.model, "segmentation", None) is not None:
            mods["segmentation"] = self.model.segmentation
        return mods

    def _set_trainable(self, train: List[str]) -> List[nn.Parameter]:
        params = []
        for name, mod in self._modules().items():
            flag = name in train
            for p in mod.parameters():
                p.requires_grad_(flag)
            if flag:
                params += list(mod.parameters())
        return params

    def _set_mode(self, train: List[str]) -> None:
        self.model.train()
        for name, mod in self._modules().items():
            if name not in train:
                mod.eval()  # freeze BN statistics of frozen modules

    def _build_optimizer(self, params, epochs: int):
        t = self.cfg["training"]
        if t.get("optimizer", "adamw") == "sgd":
            opt = torch.optim.SGD(params, lr=t["lr"], momentum=0.9, weight_decay=t.get("weight_decay", 0.0), nesterov=True)
        else:
            opt = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))
        total = max(1, epochs * len(self.train_loader))
        warm = int(t.get("warmup_epochs", 0) * len(self.train_loader))
        if t.get("scheduler", "cosine") == "cosine":
            def lr_lambda(step):
                if step < warm:
                    return (step + 1) / max(1, warm)
                p = (step - warm) / max(1, total - warm)
                return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        else:
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        return opt, sched

    def _to_device(self, batch):
        return {k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}

    def _autocast(self):
        return torch.autocast("cuda") if self.use_amp else contextlib.nullcontext()

    # ------------------------------------------------------------------ training
    def train(self, resume: Optional[str] = None) -> Dict[str, Any]:
        """Run every stage; with `resume` (path to last.pt) continue from the stored stage / epoch."""
        stages = self.cfg["training"]["stages"]
        summary: Dict[str, Any] = {}
        start_stage, start_epoch, state = 0, 1, None
        if resume:
            ck = torch.load(resume, map_location="cpu", weights_only=False)
            self.model.load_state_dict(ck["model"])
            self.model.to(self.device)
            names = [s["name"] for s in stages]
            if ck.get("stage") in names:
                start_stage = names.index(ck["stage"])
                start_epoch = int(ck.get("epoch", 0)) + 1
                state = ck
            self.global_step = int(ck.get("global_step", 0))
            summary.update(ck.get("summary", {}))
            self.logger.info(f"resuming from {resume}: stage={ck.get('stage')} epoch={ck.get('epoch')} -> "
                             f"continuing at stage index {start_stage}, epoch {start_epoch}")
        for si, stage in enumerate(stages):
            if si < start_stage or stage.get("epochs", 0) <= 0:
                continue
            needed = [m for m in stage["train"] if m in self._modules()]
            if not needed:
                self.logger.info(f"skipping stage {stage['name']}: modules {stage['train']} not in model")
                continue
            ep0 = start_epoch if si == start_stage else 1
            st = state if si == start_stage else None
            if ep0 > int(stage["epochs"]):  # the interrupted stage had already completed every epoch
                best_path = self.out_dir / "checkpoints" / f"best_{stage['name']}.pt"
                if best_path.exists():
                    load_checkpoint(str(best_path), self.model)
                    self.model.to(self.device)
                self.logger.info(f"stage {stage['name']} already complete; skipping")
                continue
            summary[stage["name"]] = self._run_stage(si, {**stage, "train": needed}, ep0, st, summary)
        save_json(summary, self.out_dir / "training_summary.json")
        return summary

    def _run_stage(self, si: int, stage: Dict[str, Any], start_epoch: int = 1,
                   state: Optional[Dict[str, Any]] = None, summary: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        name, epochs = stage["name"], int(stage["epochs"])
        active = stage.get("losses", ["enhancement", "segmentation", "regularization"])
        run_seg = "segmentation" in active and getattr(self.model, "segmentation", None) is not None
        params = self._set_trainable(stage["train"])
        opt, sched = self._build_optimizer(params, epochs)
        metric_key = stage.get("select_metric", "miou" if run_seg else "psnr")
        best, best_epoch = -float("inf"), -1
        if state is not None:
            best, best_epoch = state.get("best", best), state.get("best_epoch", best_epoch)
            if "optimizer" in state and "scheduler" in state:
                try:
                    opt.load_state_dict(state["optimizer"])
                    sched.load_state_dict(state["scheduler"])
                except Exception as e:  # pragma: no cover - checkpoint from a different schedule
                    self.logger.warning(f"could not restore optimizer state ({e}); using a fresh optimizer")
                    state = None
            if state is None or "optimizer" not in state:  # old checkpoint: fast-forward the LR schedule
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for _ in range((start_epoch - 1) * len(self.train_loader)):
                        sched.step()
        self.logger.info(f"=== stage {si + 1}: {name} | epochs={start_epoch}..{epochs} | train={stage['train']} | losses={active} "
                         f"| trainable params={sum(p.numel() for p in params) / 1e6:.3f}M | device={self.device}")
        for epoch in range(start_epoch, epochs + 1):
            if hasattr(self.train_loader.dataset, "set_epoch"):
                self.train_loader.dataset.set_epoch(self.global_step + epoch)
            t0 = time.time()
            train_stats = self._train_epoch(stage, active, run_seg, opt, sched, epoch)
            val = evaluate_loader(self.model, self.val_loader, self.meta, self.device, quick=True,
                                  boundary_tolerance=self.cfg["evaluation"].get("boundary_tolerance", 2),
                                  max_batches=self.cfg["evaluation"].get("quick_eval_batches"))
            row = {"stage": name, "epoch": epoch, "lr": opt.param_groups[0]["lr"], "time_s": round(time.time() - t0, 1),
                   **{f"train_{k}": round(v, 5) for k, v in train_stats.items()},
                   **{f"val_{k}": (round(v, 5) if isinstance(v, float) else v) for k, v in val.items()
                      if not isinstance(v, (dict, list))}}
            self.csv.log(row)
            self.history.append(row)
            score = val.get(metric_key, float("nan"))
            self.logger.info(f"[{name}] epoch {epoch}/{epochs} loss={train_stats['loss']:.4f} " +
                             " ".join(f"{k}={v:.4f}" for k, v in val.items() if isinstance(v, float) and not math.isnan(v)) +
                             f" ({row['time_s']}s)")
            if self.cfg["training"].get("save_best", True) and isinstance(score, float) and score > best:
                best, best_epoch = score, epoch
                save_checkpoint(self.out_dir / "checkpoints" / f"best_{name}.pt", self.model, self.cfg,
                                {"stage": name, "epoch": epoch, "val": val})
            save_checkpoint(self.out_dir / "checkpoints" / "last.pt", self.model, self.cfg,
                            {"stage": name, "epoch": epoch, "val": val, "optimizer": opt.state_dict(),
                             "scheduler": sched.state_dict(), "best": best, "best_epoch": best_epoch,
                             "global_step": self.global_step, "stage_index": si, "summary": summary or {}})
        if best_epoch > 0:  # continue the next stage from this stage's best weights
            load_checkpoint(str(self.out_dir / "checkpoints" / f"best_{name}.pt"), self.model)
            self.model.to(self.device)
        save_checkpoint(self.out_dir / "checkpoints" / "best.pt", self.model, self.cfg, {"stage": name, "epoch": best_epoch})
        return {"best_epoch": best_epoch, f"best_{metric_key}": best}

    def _train_epoch(self, stage, active, run_seg, opt, sched, epoch) -> Dict[str, float]:
        self._set_mode(stage["train"])
        clip = self.cfg["training"].get("grad_clip", 0.0)
        log_int = self.cfg["training"].get("log_interval", 10)
        sums: Dict[str, float] = {}
        n = 0
        for it, batch in enumerate(self.train_loader, 1):
            batch = self._to_device(batch)
            with self._autocast():
                out = self.model(batch["degraded"], run_segmentation=run_seg)
                loss, comps = self.criterion(out, batch, self.model, active)
            opt.zero_grad(set_to_none=True)
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                if clip:
                    self.scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], clip)
                self.scaler.step(opt)
                self.scaler.update()
            else:
                loss.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], clip)
                opt.step()
            sched.step()
            self.global_step += 1
            comps["loss"] = float(loss.detach())
            for k, v in comps.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
            if log_int and it % log_int == 0:
                self.logger.info(f"  [{stage['name']}] ep {epoch} it {it}/{len(self.train_loader)} loss {comps['loss']:.4f}")
        return {k: v / max(1, n) for k, v in sums.items()}
