# Source Layout

The `driver_behavior` package provides the executable pipeline:

- `config.py`: configuration loading from YAML files
- `data.py`: dataset indexing, filtering, and split logic
- `model.py`: CNN model definition and compilation
- `pipeline.py`: TensorFlow generators and callbacks
- `evaluate.py`: evaluation utilities and report generation
- `train.py`: training entrypoint
- `predict.py`: single-image inference entrypoint
- `explain.py`: Grad-CAM generation for visual explanations
- `explain_cli.py`: command-line wrapper for Grad-CAM export
