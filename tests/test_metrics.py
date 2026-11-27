import math

import numpy as np
import torch

from amkies.metrics import (ConfusionMatrix, boundary_f1, boundary_f1_per_class, count_flops, count_parameters,
                            hausdorff_distance, psnr, ssim)


def test_psnr_ssim_sanity(rgb_batch):
    assert psnr(rgb_batch, rgb_batch).item() == 100.0
    assert abs(ssim(rgb_batch, rgb_batch).item() - 1.0) < 1e-5
    noisy = (rgb_batch + 0.1 * torch.randn_like(rgb_batch)).clamp(0, 1)
    assert 10 < psnr(noisy, rgb_batch).item() < 30 and ssim(noisy, rgb_batch).item() < 0.99
    assert psnr(noisy, rgb_batch, reduce=False).shape == (2,)


def test_confusion_matrix():
    gt = torch.tensor([[[0, 0, 1, 1], [2, 2, 255, 255]]])
    cm = ConfusionMatrix(3, 255, ["a", "b", "c"])
    cm.update(gt.clone(), gt)
    r = cm.compute()
    assert r["miou"] == 1.0 and r["mdice"] == 1.0 and r["pixel_acc"] == 1.0
    cm.reset()
    pred = gt.clone(); pred[0, 0, 0] = 1
    cm.update(pred, gt)
    r = cm.compute()
    assert r["per_class_iou"]["a"] == 0.5 and r["per_class_iou"]["c"] == 1.0 and r["support"]["c"] == 2


def test_boundary_metrics():
    gt = np.zeros((32, 32), np.uint8); gt[:, 16:] = 1
    perfect = boundary_f1(gt, gt, 2)
    assert perfect["bf1"] == 1.0 and hausdorff_distance(gt, gt) == 0.0
    shifted = np.zeros((32, 32), np.uint8); shifted[:, 20:] = 1    # 4 px off
    s = boundary_f1(shifted, gt, tolerance=2)
    assert s["bf1"] == 0.0 and boundary_f1(shifted, gt, tolerance=5)["bf1"] == 1.0
    assert abs(hausdorff_distance(shifted, gt) - 4.0) < 1e-6
    assert boundary_f1_per_class(gt, gt, 2)["mean_bf1_per_class"] == 1.0
    assert math.isnan(hausdorff_distance(np.zeros((8, 8), np.uint8), np.zeros((8, 8), np.uint8)))


def test_efficiency_counters():
    net = torch.nn.Conv2d(3, 4, 3, padding=1, bias=False)
    assert count_parameters(net) == 3 * 4 * 9
    flops = count_flops(net, (1, 3, 8, 8))
    assert flops == 2 * 3 * 4 * 9 * 64            # 2 FLOPs per MAC
