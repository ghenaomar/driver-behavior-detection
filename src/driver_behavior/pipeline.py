from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from .config import TrainConfig


def make_generators(train_df, valid_df, test_df, config: TrainConfig):
    gen = ImageDataGenerator(rescale=1.0 / 255.0)
    target_size = tuple(config.image_size)

    train_gen = gen.flow_from_dataframe(
        train_df,
        x_col="image_path",
        y_col="label",
        target_size=target_size,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=config.batch_size,
        shuffle=True,
    )

    valid_gen = gen.flow_from_dataframe(
        valid_df,
        x_col="image_path",
        y_col="label",
        target_size=target_size,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=config.batch_size,
        shuffle=False,
    )

    test_gen = gen.flow_from_dataframe(
        test_df,
        x_col="image_path",
        y_col="label",
        target_size=target_size,
        color_mode="rgb",
        class_mode="categorical",
        batch_size=config.batch_size,
        shuffle=False,
    )

    return train_gen, valid_gen, test_gen


def make_early_stopping(config: TrainConfig) -> tf.keras.callbacks.Callback:
    return tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.early_stopping_patience,
        restore_best_weights=True,
    )

