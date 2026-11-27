import torch
import torch.nn.functional as F

from amkies.analysis import LocalImageAnalysis
from amkies.models import AdaptiveKernelConv, GatingNetwork, GlobalMixture, KernelBank


def test_gating_weights_are_a_distribution(rgb_batch):
    feats = torch.cat([rgb_batch, LocalImageAnalysis()(rgb_batch)], 1)
    g = GatingNetwork(8, 12, hidden=8, stride=4)(feats, rgb_batch.shape[-2:])
    w = g["weights"]
    assert w.shape == (2, 12, 32, 40)
    assert torch.allclose(w.sum(1), torch.ones(2, 32, 40), atol=1e-5)
    assert (w >= 0).all() and g["res_gate"].min() >= 0 and g["res_gate"].max() <= 1


def test_gating_starts_near_identity(rgb_batch):
    feats = torch.cat([rgb_batch, LocalImageAnalysis()(rgb_batch)], 1)
    w = GatingNetwork(8, 12, hidden=8)(feats)["weights"]
    assert (w.argmax(1) == 0).float().mean() > 0.9   # kernel 0 = identity


def test_efficient_path_equals_materialised_kernels(rgb_batch):
    bank = KernelBank(size=5)
    conv = AdaptiveKernelConv(3, bank, learnable_residual=True)
    with torch.no_grad():
        conv.residual_kernel.normal_(0, 0.1)
    w = torch.softmax(torch.randn(2, len(bank), 32, 40), 1)
    g = torch.rand(2, 1, 32, 40)
    out = conv(rgb_batch, w, g)
    eff = conv.effective_kernels(w, g)                                  # (B,H,W,5,5)
    xp = F.pad(rgb_batch[:, :1], (2, 2, 2, 2), mode="reflect")
    patches = F.unfold(xp, 5).view(2, 25, 32, 40)
    manual = (patches * eff.view(2, 32, 40, 25).permute(0, 3, 1, 2)).sum(1)
    assert torch.allclose(manual, out[:, 0], atol=1e-5)


def test_identity_weights_reproduce_input(rgb_batch):
    bank = KernelBank(size=5)
    conv = AdaptiveKernelConv(3, bank, learnable_residual=False)
    w = torch.zeros(2, len(bank), 32, 40)
    w[:, 0] = 1.0
    assert torch.allclose(conv(rgb_batch, w), rgb_batch, atol=1e-6)


def test_global_mixture_and_regularizers(rgb_batch):
    gm = GlobalMixture(12)
    g = gm(rgb_batch, rgb_batch.shape[-2:])
    assert g["weights"].shape == (2, 12, 32, 40)
    assert torch.allclose(g["weights"][0, :, 0, 0], g["weights"][1, :, 5, 7])  # content-agnostic
    conv = AdaptiveKernelConv(3, KernelBank(size=5))
    regs = conv.regularizers(g["weights"])
    assert set(regs) == {"weight_entropy", "weight_tv", "residual_norm"}
    assert all(torch.isfinite(v) for v in regs.values()) and regs["weight_tv"].item() < 1e-6
