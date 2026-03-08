from pathlib import Path

from driver_behavior.config import load_config


def test_load_config_defaults():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "paths.yaml", root / "configs" / "train.yaml")
    assert len(cfg.train.classes) == 5
    assert cfg.train.image_size == (240, 240)
    assert cfg.train.seed == cfg.train.random_state
    assert cfg.train.epochs >= 1
