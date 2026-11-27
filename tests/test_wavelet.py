import numpy as np
import pytest
import pywt
import torch

from amkies.models import DWT2D, WaveletPyramid


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4", "sym4"])
def test_perfect_reconstruction(wavelet):
    x = torch.rand(2, 3, 32, 48)
    d = DWT2D(wavelet)
    c = d(x)
    assert c.shape == (2, 12, 16, 24)
    assert torch.allclose(d.inverse(c), x, atol=1e-5)


def test_haar_matches_pywt():
    x = torch.rand(1, 1, 16, 16)
    c = DWT2D("haar")(x)
    cA, (cH, cV, cD) = pywt.dwt2(x[0, 0].numpy(), "haar", mode="periodization")
    bands = DWT2D.split(c)
    assert np.allclose(bands["LL"][0, 0].numpy(), cA, atol=1e-5)
    # pywt's (cH, cV) ordering vs. our (LH, HL) agree up to naming; detail energy must match
    ours = bands["LH"][0, 0].numpy() ** 2 + bands["HL"][0, 0].numpy() ** 2
    theirs = cH ** 2 + cV ** 2
    assert np.isclose(ours.sum(), theirs.sum(), rtol=1e-4)
    assert np.allclose(np.abs(bands["HH"][0, 0].numpy()), np.abs(cD), atol=1e-5)


def test_pyramid_levels():
    pyr = WaveletPyramid("haar", levels=2)
    out = pyr(torch.rand(1, 3, 32, 32))
    assert [o.shape for o in out] == [(1, 12, 16, 16), (1, 12, 8, 8)]


def test_non_orthogonal_rejected():
    with pytest.raises(ValueError):
        DWT2D("bior2.2")
