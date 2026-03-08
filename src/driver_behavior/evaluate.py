from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_on_generators(model: tf.keras.Model, train_gen, test_gen) -> dict:
    train_score = model.evaluate(train_gen, verbose=1)
    test_score = model.evaluate(test_gen, verbose=1)
    return {
        "train_loss": float(train_score[0]),
        "train_accuracy": float(train_score[1]),
        "test_loss": float(test_score[0]),
        "test_accuracy": float(test_score[1]),
    }


def save_metrics(metrics: dict, reports_dir: str) -> Path:
    out_dir = Path(reports_dir) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "metrics.json"
    out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return out_file


def save_confusion_and_report(model: tf.keras.Model, test_gen, reports_dir: str) -> tuple[Path, Path]:
    out_dir = Path(reports_dir)
    fig_dir = out_dir / "figures"
    metric_dir = out_dir / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(test_gen, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_gen.classes
    labels = list(test_gen.class_indices.keys())

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=labels, digits=4)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.tight_layout()
    cm_path = fig_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=180)
    plt.close(fig)

    report_path = metric_dir / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    return cm_path, report_path


def plot_training_history(history: tf.keras.callbacks.History, reports_dir: str) -> Path:
    tr_acc = history.history["accuracy"]
    tr_loss = history.history["loss"]
    val_acc = history.history["val_accuracy"]
    val_loss = history.history["val_loss"]

    index_loss = int(np.argmin(val_loss))
    index_acc = int(np.argmax(val_acc))

    epochs = [i + 1 for i in range(len(tr_acc))]
    fig = plt.figure(figsize=(12, 5))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(epochs, tr_loss, "r", label="Training loss")
    ax1.plot(epochs, val_loss, "g", label="Validation loss")
    ax1.scatter(index_loss + 1, val_loss[index_loss], s=120, c="blue", label=f"best epoch={index_loss+1}")
    ax1.set_title("Training and Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(epochs, tr_acc, "r", label="Training Accuracy")
    ax2.plot(epochs, val_acc, "g", label="Validation Accuracy")
    ax2.scatter(index_acc + 1, val_acc[index_acc], s=120, c="blue", label=f"best epoch={index_acc+1}")
    ax2.set_title("Training and Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()

    fig.tight_layout()
    out_dir = Path(reports_dir) / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "training_history.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def predict_image(model_path: str, image_path: str, image_size: tuple[int, int], classes: list[str]) -> str:
    model = tf.keras.models.load_model(model_path)
    image = Image.open(image_path).convert("RGB").resize(image_size)
    image_array = np.array(image) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    prediction = model.predict(image_array, verbose=0)
    return classes[int(np.argmax(prediction))]

