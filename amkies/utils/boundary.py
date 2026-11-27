"""Boundary-map utilities shared by losses, metrics and visualisation."""
import numpy as np
import torch
import torch.nn.functional as F


def onehot(mask: torch.Tensor, num_classes: int, ignore_index: int = 255) -> torch.Tensor:
    """(B,H,W) integer mask -> (B,C,H,W) float one-hot; ignored pixels become all-zero."""
    valid = (mask != ignore_index)
    m = mask.clone()
    m[~valid] = 0
    oh = F.one_hot(m.long(), num_classes).permute(0, 3, 1, 2).float()
    return oh * valid.unsqueeze(1).float()


def mask_to_boundary(mask: torch.Tensor, ignore_index: int = 255, thickness: int = 1) -> torch.Tensor:
    """Derive a binary boundary map (B,1,H,W) from an integer label mask (B,H,W).

    A pixel is a boundary pixel if any of its 4-neighbours carries a different valid label.
    `thickness` > 1 dilates the boundary with a max-pool.
    """
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)
    m = mask.long()
    valid = (m != ignore_index)
    m = torch.where(valid, m, torch.full_like(m, -1))
    pad = F.pad(m.float().unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
    c = pad[:, 1:-1, 1:-1]
    diff = (
        (c != pad[:, :-2, 1:-1]) | (c != pad[:, 2:, 1:-1]) |
        (c != pad[:, 1:-1, :-2]) | (c != pad[:, 1:-1, 2:])
    )
    boundary = (diff & valid).float().unsqueeze(1)
    if thickness > 1:
        boundary = F.max_pool2d(boundary, kernel_size=thickness, stride=1, padding=thickness // 2)
        boundary = boundary[..., : mask.shape[-2], : mask.shape[-1]]
    return boundary


def mask_to_boundary_np(mask: np.ndarray, ignore_index: int = 255, thickness: int = 1) -> np.ndarray:
    t = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0)
    return mask_to_boundary(t, ignore_index, thickness)[0, 0].numpy().astype(np.uint8)
