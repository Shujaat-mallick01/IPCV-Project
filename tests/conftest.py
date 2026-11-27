import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402
import torch  # noqa: E402

from amkies.config import load_config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def tiny_cfg():
    """Very small configuration used by model / training tests."""
    cfg = load_config(str(ROOT / "configs" / "smoke_synthetic.yaml"))
    cfg["data"]["synthetic"] = {"num_train": 8, "num_val": 4, "size": [32, 32], "num_classes": 6}
    cfg["data"]["image_size"] = [32, 32]
    cfg["data"]["eval_size"] = [32, 32]
    cfg["data"]["batch_size"] = 4
    cfg["model"]["enhancement"].update(channels=8, num_res_blocks=1, gating_hidden=8)
    cfg["model"]["segmentation"]["channels"] = [8, 16, 32]
    return cfg


@pytest.fixture
def rgb_batch():
    torch.manual_seed(0)
    return torch.rand(2, 3, 32, 40)
