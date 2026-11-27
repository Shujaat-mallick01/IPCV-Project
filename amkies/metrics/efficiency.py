"""Efficiency metrics: parameter count, FLOPs (torch flop counter), latency / FPS and peak GPU memory."""
import time
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


@torch.no_grad()
def count_flops(model: nn.Module, input_shape: Sequence[int] = (1, 3, 256, 256), device: str = "cpu") -> Optional[float]:
    """Total FLOPs for one forward pass (1 MAC = 2 FLOPs), or None if the counter is unavailable."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:  # pragma: no cover
        return None
    model = model.to(device).eval()
    x = torch.zeros(*input_shape, device=device)
    try:
        with FlopCounterMode(display=False) as fc:
            model(x)
        return float(fc.get_total_flops())
    except Exception as e:  # pragma: no cover - exotic modules the tracker cannot hook
        import warnings
        warnings.warn(f"FLOP counting failed ({e}); reporting None")
        return None


@torch.no_grad()
def measure_latency(model: nn.Module, input_shape: Sequence[int] = (1, 3, 256, 256), device: str = "cpu",
                    runs: int = 10, warmup: int = 3) -> Dict[str, float]:
    model = model.to(device).eval()
    x = torch.rand(*input_shape, device=device)
    for _ in range(warmup):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    t = torch.tensor(times)
    return {"latency_ms": t.mean().item() * 1e3, "latency_std_ms": t.std().item() * 1e3 if runs > 1 else 0.0,
            "fps": 1.0 / t.mean().item()}


@torch.no_grad()
def peak_memory_mb(model: nn.Module, input_shape: Sequence[int] = (1, 3, 256, 256), device: str = "cpu") -> Optional[float]:
    if not device.startswith("cuda"):
        return None
    torch.cuda.reset_peak_memory_stats()
    model = model.to(device).eval()
    model(torch.rand(*input_shape, device=device))
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20


def efficiency_report(model: nn.Module, input_shape=(1, 3, 256, 256), device: str = "cpu", runs: int = 10) -> Dict[str, object]:
    flops = count_flops(model, input_shape, device)
    rep = {
        "params_M": count_parameters(model) / 1e6,
        "gflops": flops / 1e9 if flops is not None else None,
        "gmacs": flops / 2e9 if flops is not None else None,
        "input_shape": list(input_shape),
        "device": device,
    }
    rep.update(measure_latency(model, input_shape, device, runs))
    rep["peak_memory_MB"] = peak_memory_mb(model, input_shape, device)
    return rep
