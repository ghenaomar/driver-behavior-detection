from __future__ import annotations

import argparse

from .config import load_config
from .explain import generate_gradcam


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM explanation for one image.")
    parser.add_argument("--image-path", required=True, help="Input image path.")
    parser.add_argument(
        "--output-path",
        default="reports/figures/gradcam.png",
        help="Output figure path.",
    )
    parser.add_argument("--paths-config", default="configs/paths.yaml")
    parser.add_argument("--train-config", default="configs/train.yaml")
    parser.add_argument("--model-path", default=None, help="Optional model path override.")
    parser.add_argument("--target-layer", default=None, help="Optional Conv2D layer name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.paths_config, args.train_config)
    model_path = args.model_path or config.paths.inference_model_path
    out = generate_gradcam(
        model_path=model_path,
        image_path=args.image_path,
        output_path=args.output_path,
        image_size=config.train.image_size,
        target_layer_name=args.target_layer,
    )
    print(f"Grad-CAM saved: {out}")


if __name__ == "__main__":
    main()

