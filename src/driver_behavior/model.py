from __future__ import annotations

import tensorflow as tf
from tensorflow.keras.layers import BatchNormalization, Conv2D, Dense, Dropout, Flatten, MaxPooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adamax

from .config import TrainConfig


def build_cnn_model(config: TrainConfig) -> tf.keras.Model:
    image_h, image_w = config.image_size
    model = Sequential(
        [
            Conv2D(64, (3, 3), activation="relu", input_shape=(image_h, image_w, 3)),
            Conv2D(64, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Conv2D(128, (3, 3), activation="relu"),
            Conv2D(128, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Conv2D(256, (3, 3), activation="relu"),
            Conv2D(256, (3, 3), activation="relu"),
            Conv2D(256, (3, 3), activation="relu"),
            BatchNormalization(),
            MaxPooling2D(2, 2),
            Conv2D(512, (3, 3), activation="relu"),
            Conv2D(512, (3, 3), activation="relu"),
            Conv2D(512, (3, 3), activation="relu"),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(4096, activation="relu"),
            Dropout(0.5),
            Dense(4096, activation="relu"),
            Dropout(0.5),
            Dense(len(config.classes), activation="softmax"),
        ]
    )
    model.compile(
        optimizer=Adamax(learning_rate=config.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

