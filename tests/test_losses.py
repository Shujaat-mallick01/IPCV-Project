import torch

from amkies.losses import (BoundaryBCELoss, EdgeLoss, EnhancementLoss, JointLoss, SegmentationLoss, SoftDiceLoss,
                           SSIMLoss)
from amkies.utils import mask_to_boundary, onehot


def _mask():
    m = torch.zeros(2, 16, 16, dtype=torch.long)
    m[:, 8:, :] = 1
    m[:, :, 12:] = 2
    m[0, 0, 0] = 255
    return m


def test_enhancement_loss_zero_for_perfect(rgb_batch):
    total, comps = EnhancementLoss()(rgb_batch, rgb_batch)
    assert total.item() < 2e-3 and all(v.item() >= 0 for v in comps.values())
    assert SSIMLoss()(rgb_batch, rgb_batch).item() < 1e-5 and EdgeLoss()(rgb_batch, rgb_batch).item() == 0


def test_dice_perfect_and_boundary_shapes():
    m = _mask()
    logits = onehot(m, 3) * 20 - 10                                   # confident, correct
    assert SoftDiceLoss()(logits, m).item() < 1e-3
    b = mask_to_boundary(m, 255, thickness=1)
    assert b.shape == (2, 1, 16, 16) and b.sum() > 0 and b[:, :, 1:7, 1:11].sum() == 0  # interior has no edges
    good = (b * 2 - 1) * 8
    bad = -good
    assert BoundaryBCELoss()(good, m) < BoundaryBCELoss()(bad, m)


def test_segmentation_loss_components():
    m = _mask()
    out = {"logits": torch.randn(2, 3, 16, 16), "boundary_logits": torch.randn(2, 1, 16, 16)}
    total, comps = SegmentationLoss(boundary_weighted_ce=0.5)(out, m)
    assert set(comps) == {"seg_ce", "seg_dice", "seg_boundary", "seg_bwce"} and torch.isfinite(total)


def test_joint_loss_active_subsets(tiny_cfg, rgb_batch):
    from amkies.models import build_model
    model = build_model(tiny_cfg["model"])
    batch = {"degraded": rgb_batch, "clean": rgb_batch.clone(), "mask": torch.randint(0, 6, (2, 32, 40))}
    out = model(rgb_batch)
    crit = JointLoss(tiny_cfg["loss"])
    t_all, c_all = crit(out, batch, model)
    t_enh, c_enh = crit(out, batch, model, active=["enhancement"])
    t_seg, c_seg = crit(out, batch, model, active=["segmentation"])
    assert "loss_segmentation" not in c_enh and "loss_enhancement" not in c_seg
    assert abs(t_all.item() - (t_enh.item() + t_seg.item() + c_all.get("loss_regularization", 0.0))) < 1e-4
    t_all.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
