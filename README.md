# Driver Behavior Detection

End-to-end CNN pipeline for driver behavior image classification.

## Classes

- `other_activities`
- `safe_driving`
- `talking_phone`
- `texting_phone`
- `turning`

## Repository Layout

```text
driver-behavior-detection-/
|- configs/                    # YAML configs (paths + training settings)
|- notebooks/
|  `- 02_eda_visualization.ipynb
|- reports/                    # generated metrics and figures
|- scripts/
|  |- train.ps1
|  |- predict.ps1
|  `- explain.ps1
|- src/driver_behavior/        # core pipeline code
|- tests/
|- requirements.txt
`- README.md
```

## Dataset Layout

Place the dataset at:

```text
data/Revitsone-5classes/
|- other_activities/
|- safe_driving/
|- talking_phone/
|- texting_phone/
`- turning/
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Training

```bash
powershell -ExecutionPolicy Bypass -File scripts/train.ps1
```

## Run Prediction

```bash
powershell -ExecutionPolicy Bypass -File scripts/predict.ps1 -ImagePath "path/to/image.jpg"
```

## Generate Grad-CAM (Optional)

```bash
powershell -ExecutionPolicy Bypass -File scripts/explain.ps1 -ImagePath "path/to/image.jpg"
```

## Main Outputs

- Model artifact: `models/driverbehaviordetection.h5`
- Metrics: `reports/metrics/metrics.json`
- Visual outputs: `reports/figures/`

## Notes

- Dataset files are not included in this repository.
- This project is intended for academic and educational use.
