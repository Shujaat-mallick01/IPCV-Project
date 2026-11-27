from pathlib import Path

from amkies.config import DEFAULT_CONFIG, apply_overrides, deep_merge, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_and_base_inheritance():
    cfg = load_config(str(ROOT / "configs" / "smoke_synthetic.yaml"))
    assert cfg["data"]["image_size"] == [64, 64]                       # from smoke
    assert cfg["loss"]["enhancement"]["pixel"] == 1.0                   # inherited from default.yaml
    assert cfg["model"]["num_classes"] == cfg["data"]["num_classes"]


def test_overrides_including_list_indices():
    cfg = apply_overrides(DEFAULT_CONFIG, ["training.lr=0.01", "data.image_size=[96,96]", "training.stages.1.epochs=7",
                                           "model.enhancement.wavelet=db2", "new.section.flag=true"])
    assert cfg["training"]["lr"] == 0.01 and cfg["data"]["image_size"] == [96, 96]
    assert cfg["training"]["stages"][1]["epochs"] == 7 and cfg["training"]["stages"][0]["epochs"] == 2
    assert cfg["model"]["enhancement"]["wavelet"] == "db2" and cfg["new"]["section"]["flag"] is True
    assert DEFAULT_CONFIG["training"]["lr"] == 1e-3                     # untouched


def test_deep_merge_does_not_mutate():
    base = {"a": {"b": 1, "c": 2}, "l": [1, 2]}
    out = deep_merge(base, {"a": {"c": 3}, "l": [9]})
    assert out == {"a": {"b": 1, "c": 3}, "l": [9]} and base["a"]["c"] == 2


def test_all_configs_load():
    for f in (ROOT / "configs").glob("*.yaml"):
        cfg = load_config(str(f))
        assert cfg["training"]["stages"], f
