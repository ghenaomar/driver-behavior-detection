from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import load_config
from .data import build_dataframe, split_dataframe
from .evaluate import (
    evaluate_on_generators,
    plot_training_history,
    save_confusion_and_report,
    save_metrics,
)
from .model import build_cnn_model
from .pipeline import make_early_stopping, make_generators


def run_training(paths_cfg: str, train_cfg: str) -> None:
    config = load_config(paths_cfg, train_cfg)
    _set_reproducible_seed(config.train.seed)

    df = build_dataframe(config.paths.dataset_dir, config.train)
    train_df, valid_df, test_df = split_dataframe(df, config.train)
    train_gen, valid_gen, test_gen = make_generators(train_df, valid_df, test_df, config.train)

    model = build_cnn_model(config.train)
    history = model.fit(
        train_gen,
        epochs=config.train.epochs,
        validation_data=valid_gen,
        callbacks=[make_early_stopping(config.train)],
    )

    model_output = Path(config.paths.model_output_path)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)

    metrics = evaluate_on_generators(model, train_gen, test_gen)
    metrics["model_path"] = str(model_output)
    metrics["train_rows"] = int(len(train_df))
    metrics["valid_rows"] = int(len(valid_df))
    metrics["test_rows"] = int(len(test_df))
    metrics_path = save_metrics(metrics, config.paths.reports_dir)
    saved_configs = _save_config_snapshot(paths_cfg, train_cfg, config.paths.reports_dir)
    history_path = plot_training_history(history, config.paths.reports_dir)
    cm_path, report_path = save_confusion_and_report(model, test_gen, config.paths.reports_dir)

    print("Training complete")
    print(f"Model saved: {model_output}")
    print(f"Metrics saved: {metrics_path}")
    print(f"Config snapshots: {saved_configs[0]}, {saved_configs[1]}")
    print(f"History figure: {history_path}")
    print(f"Confusion matrix: {cm_path}")
    print(f"Classification report: {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train driver behavior CNN model.")
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    return parser.parse_args()


def _set_reproducible_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _save_config_snapshot(paths_cfg: str, train_cfg: str, reports_dir: str) -> tuple[Path, Path]:
    metrics_dir = Path(reports_dir) / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    paths_snapshot = metrics_dir / "paths_config_used.yaml"
    train_snapshot = metrics_dir / "train_config_used.yaml"
    shutil.copy2(paths_cfg, paths_snapshot)
    shutil.copy2(train_cfg, train_snapshot)
    return paths_snapshot, train_snapshot


if __name__ == "__main__":
    args = parse_args()
    run_training(args.paths_config, args.train_config)
