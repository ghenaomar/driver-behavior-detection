from __future__ import annotations

import argparse

from .config import load_config
from .evaluate import predict_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict driver behavior from a single image.")
    parser.add_argument("--image-path", required=True, help="Path to image.")
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional override for model path. Defaults to paths.yaml->inference_model_path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.paths_config, args.train_config)
    model_path = args.model_path or config.paths.inference_model_path
    predicted_class = predict_image(
        model_path=model_path,
        image_path=args.image_path,
        image_size=config.train.image_size,
        classes=config.train.classes,
    )
    print(f"Predicted class: {predicted_class}")


if __name__ == "__main__":
    main()

