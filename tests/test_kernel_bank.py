import numpy as np
import pytest
import torch

from amkies.classical import DEFAULT_BANK, build_kernel_bank, make_gaussian_kernel
from amkies.classical.kernel_bank import kernel_family, parse_kernel


def test_bank_shape_and_sums():
    bank = build_kernel_bank(DEFAULT_BANK, 5)
    assert bank.shape == (len(DEFAULT_BANK), 5, 5)
    sums = bank.sum((1, 2))
    for name, s in zip(DEFAULT_BANK, sums.tolist()):
        if kernel_family(name) == "directional":
            assert abs(s) < 1e-6, name          # derivative kernels are zero-sum
        else:
            assert abs(s - 1.0) < 1e-6, name    # smoothing / sharpening preserve the mean


def test_gaussian_and_identity():
    g = make_gaussian_kernel(5, 1.0)
    assert np.isclose(g.sum(), 1.0) and g[2, 2] == g.max()
    ident = parse_kernel("identity", 5)
    assert ident[2, 2] == 1.0 and ident.sum() == 1.0


def test_unknown_kernel_raises():
    with pytest.raises(KeyError):
        parse_kernel("nonsense", 5)


def test_custom_bank_and_size():
    bank = build_kernel_bank(["identity", "gaussian_s1.0", "log_s1.0", "scharr_x", "emboss"], 7, as_tensor=False)
    assert bank.shape == (5, 7, 7) and bank.dtype == np.float32
