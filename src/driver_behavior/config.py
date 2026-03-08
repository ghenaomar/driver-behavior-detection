from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PathsConfig:
    dataset_dir: str
    model_output_path: str
    inference_model_path: str
    reports_dir: str


@dataclass(frozen=True)
class TrainConfig:
    classes: list[str]
    image_size: tuple[int, int]
    batch_size: int
    test_size: float
    val_size_from_train: float
    random_state: int
    seed: int
    epochs: int
    learning_rate: float
    early_stopping_patience: int
    invalid_images: dict[str, list[str]]


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig
    train: TrainConfig


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(
    paths_config_path: str | Path = "configs/paths.yaml",
    train_config_path: str | Path = "configs/train.yaml",
) -> AppConfig:
    paths_raw = _load_yaml(paths_config_path)
    train_raw = _load_yaml(train_config_path)

    paths = PathsConfig(
        dataset_dir=paths_raw["dataset_dir"],
        model_output_path=paths_raw["model_output_path"],
        inference_model_path=paths_raw["inference_model_path"],
        reports_dir=paths_raw["reports_dir"],
    )

    train = TrainConfig(
        classes=list(train_raw["classes"]),
        image_size=tuple(train_raw["image_size"]),
        batch_size=int(train_raw["batch_size"]),
        test_size=float(train_raw["test_size"]),
        val_size_from_train=float(train_raw["val_size_from_train"]),
        random_state=int(train_raw["random_state"]),
        seed=int(train_raw.get("seed", train_raw["random_state"])),
        epochs=int(train_raw["epochs"]),
        learning_rate=float(train_raw["learning_rate"]),
        early_stopping_patience=int(train_raw["early_stopping_patience"]),
        invalid_images=dict(train_raw.get("invalid_images", {})),
    )

    return AppConfig(paths=paths, train=train)
