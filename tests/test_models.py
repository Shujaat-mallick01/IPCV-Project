from pathlib import Path

import pytest
import torch

from amkies.config import deep_merge
from amkies.models import AMKIES, EnhancementNet, EdgeAwareUNet, build_model
from amkies.utils import load_yaml

ROOT = Path(__file__).resolve().parents[1]
ABLATIONS = sorted((ROOT / "configs" / "ablations").glob("*.yaml"))


def test_enhancement_starts_as_identity(rgb_batch):
    net = EnhancementNet(channels=8, num_res_blocks=1, gating_hidden=8).eval()
    with torch.no_grad():
        out = net(rgb_batch)
    assert torch.allclose(out["enhanced"], rgb_batch, atol=1e-6)      # zero-initialised head
    assert out["weights"].shape[1] == len(net.bank)


def test_unet_outputs_and_padding():
    net = EdgeAwareUNet(3, 5, channels=(8, 16, 32))
    out = net(torch.rand(1, 3, 37, 53))                                # odd sizes are padded internally
    assert out["logits"].shape == (1, 5, 37, 53) and out["boundary_logits"].shape == (1, 1, 37, 53)


def test_unet_without_boundary_head():
    out = EdgeAwareUNet(3, 4, channels=(8, 16), boundary_head=False)(torch.rand(1, 3, 16, 16))
    assert "boundary_logits" not in out and out["logits"].shape == (1, 4, 16, 16)


@pytest.mark.parametrize("abl", ABLATIONS, ids=[p.stem for p in ABLATIONS])
def test_every_ablation_variant_runs(tiny_cfg, abl, rgb_batch):
    cfg = deep_merge(tiny_cfg, load_yaml(abl) or {})
    cfg["model"]["num_classes"] = cfg["data"]["num_classes"]
    model = build_model(cfg["model"]).eval()
    with torch.no_grad():
        out = model(rgb_batch)
    if cfg["model"].get("use_segmentation", True):
        assert out["logits"].shape == (2, 6, 32, 40)
    if cfg["model"].get("use_enhancement", True):
        assert out["enhanced"].shape == rgb_batch.shape
    assert all(torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v))


def test_seg_input_modes(rgb_batch):
    for mode in ["enhanced", "enhanced+features", "degraded"]:
        m = AMKIES(enhancement={"channels": 8, "num_res_blocks": 1, "gating_hidden": 8},
                   segmentation={"channels": [8, 16]}, seg_input=mode, num_classes=3).eval()
        with torch.no_grad():
            assert m(rgb_batch)["logits"].shape == (2, 3, 32, 40)


def test_odd_input_size_through_full_model():
    m = AMKIES(enhancement={"channels": 8, "num_res_blocks": 1, "gating_hidden": 8}, segmentation={"channels": [8, 16]}, num_classes=3).eval()
    with torch.no_grad():
        out = m(torch.rand(1, 3, 45, 61))
    assert out["enhanced"].shape == (1, 3, 45, 61) and out["logits"].shape == (1, 3, 45, 61)
