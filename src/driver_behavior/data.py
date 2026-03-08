from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import TrainConfig


def build_dataframe(dataset_dir: str, config: TrainConfig) -> pd.DataFrame:
    dataset_root = Path(dataset_dir)
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    records: list[tuple[str, str]] = []
    invalid_set = _invalid_abs_paths(dataset_root, config.invalid_images)

    for class_name in config.classes:
        class_dir = dataset_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Class directory not found: {class_dir}")

        for image_path in class_dir.iterdir():
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            if image_path in invalid_set:
                continue
            records.append((str(image_path), class_name))

    df = pd.DataFrame(records, columns=["image_path", "label"])
    if df.empty:
        raise ValueError("No images were loaded after filtering.")
    return df


def split_dataframe(df: pd.DataFrame, config: TrainConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=config.test_size,
        stratify=df["label"],
        random_state=config.random_state,
    )
    train_df, valid_df = train_test_split(
        train_df,
        test_size=config.val_size_from_train,
        stratify=train_df["label"],
        random_state=config.random_state,
    )
    return train_df, valid_df, test_df


def _invalid_abs_paths(dataset_root: Path, invalid_images: dict[str, list[str]]) -> set[Path]:
    invalid: set[Path] = set()
    for class_name, filenames in invalid_images.items():
        class_dir = dataset_root / class_name
        for filename in filenames:
            invalid.add(class_dir / filename)
    return invalid

