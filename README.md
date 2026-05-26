# DRAI AI

Computer vision pipeline for detecting **person**, **helmet**, and **fire** using a YOLOv8-based training and inference workflow.

## Overview

This repository contains a compact AI/ML project that prepares a unified detection dataset from multiple local sources, trains a lightweight YOLOv8n detector, and runs real-time webcam inference. It also includes a small request script for testing a downstream HTTP endpoint with an image payload.

The project is best described as an **AI/ML computer-vision automation pipeline** rather than a full-stack web application. The core workflow is:

1. Collect local source datasets from ZIP archives.
2. Normalize them into a unified YOLO dataset.
3. Train a YOLOv8n model on the merged classes.
4. Run webcam inference using the exported `.pt` weights.
5. Optionally post an image to an external service for validation or integration testing.

## Features

- Unified dataset preparation for `person`, `helmet`, and `fire` classes.
- YOLOv8n training pipeline tuned for lightweight deployment.
- Real-time webcam inference with OpenCV.
- Simple HTTP upload test script for backend integration checks.
- Single-command scripts for dataset prep, training, and inference.

## Architecture Overview

```text
Local ZIP datasets
    -> 1_prepare_datasets.py
    -> data/unified_dataset/
    -> 2_train_model.py
    -> runs/detect/draiv3_final/weights/best.pt
    -> inference_webcam_pt.py
    -> real-time detections

Optional integration path:
sample.jpg -> send_test.py -> /upload endpoint
```

### Runtime Flow

- `1_prepare_datasets.py` extracts local dataset archives, converts labels into a unified YOLO format, and writes a final dataset YAML file.
- `2_train_model.py` trains `yolov8n.pt` on the unified dataset and stores experiment outputs in `runs/detect/draiv3_final/`.
- `inference_webcam_pt.py` loads the trained `best.pt` checkpoint and performs live webcam detection.
- `send_test.py` sends a sample image to an HTTP endpoint for integration testing.

## Tech Stack

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- Pillow
- PyYAML
- pandas
- tqdm
- requests

## Folder Structure

```text
.
├── 1_prepare_datasets.py
├── 2_train_model.py
├── inference_webcam_pt.py
├── send_test.py
├── requirements_desktop.txt
├── sample.jpg
├── data/
│   └── unified_dataset/
│       └── final_dataset.yaml
├── runs/
│   └── detect/
│       └── draiv3_final/
└── zips/
```

> The `data/`, `runs/`, `zips/`, and `annotations/` directories are generated or local-only assets and are excluded from version control.

## Installation

### Prerequisites

- Python 3.10 or newer
- Git
- A webcam for live inference
- Local dataset archives placed in `zips/`

### Set Up the Environment

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements_desktop.txt
```

If you have a CUDA-capable GPU, install the PyTorch build that matches your environment before running training.

### Required Local Assets

Place the following archives inside `zips/` before running dataset preparation:

- `coco128.zip`
- `kaggle_helmet.zip`
- `kaggle_fire.zip`

If you are using a pretrained YOLO backbone locally, keep `yolov8n.pt` available or allow Ultralytics to fetch it automatically.

## Usage

### 1. Prepare the Unified Dataset

```bash
python 1_prepare_datasets.py
```

This command creates `data/unified_dataset/` and writes `final_dataset.yaml`.

### 2. Train the Model

```bash
python 2_train_model.py
```

Training outputs are written to `runs/detect/draiv3_final/`, with the best checkpoint stored at:

```text
runs/detect/draiv3_final/weights/best.pt
```

### 3. Run Webcam Inference

```bash
python inference_webcam_pt.py
```

Press `q` in the OpenCV window to exit.

### 4. Test the HTTP Upload Script

```bash
python send_test.py
```

This script posts `sample.jpg` to the configured `/upload` endpoint along with metadata fields for label and coordinates.

You can override the default endpoint by setting `DRAI_UPLOAD_URL` before running the script.

## Development Workflow

1. Update or replace the local dataset archives in `zips/`.
2. Regenerate the unified dataset.
3. Retrain the model and validate results in `runs/detect/`.
4. Test webcam inference and any backend integration.
5. Commit only source files, documentation, and configuration.

## Build and Deployment

There is no traditional web build step. The primary deployment artifact is the trained YOLO checkpoint in `runs/detect/draiv3_final/weights/best.pt`.

For edge deployment, the intended target is a lightweight device such as a Raspberry Pi Zero 2 W or another low-power system capable of running OpenCV and the exported model format you choose to use.

Recommended deployment checks:

- Verify inference speed on the target device.
- Validate camera access and OpenCV backend compatibility.
- Export or convert the model if your target runtime requires a format other than `.pt`.

## API Usage

`send_test.py` is a minimal client for testing an external upload API.

Expected request shape:

- Method: `POST`
- Endpoint: `/upload`
- Payload type: multipart form-data
- File field: `file`
- Form fields: `label`, `lat`, `lon`

Update the endpoint in `send_test.py` before using it against a real service.

## Screenshots

Add project screenshots here to show:

- Dataset preparation output
- Training metrics and curves
- Webcam inference results
- Backend integration response

## Contribution Guide

1. Fork the repository.
2. Create a feature branch.
3. Keep changes focused and reproducible.
4. Avoid committing generated datasets, model weights, or local environment files.
5. Open a pull request with a clear summary and validation steps.

## Troubleshooting

- **`FileNotFoundError` during dataset prep**: Confirm the three ZIP files are present in `zips/` and named exactly as expected.
- **Webcam will not open**: Close other apps using the camera and verify the correct device index in `inference_webcam_pt.py`.
- **Training uses CPU instead of GPU**: Check that PyTorch sees CUDA on your machine and that the correct wheel is installed.
- **`best.pt` not found**: Run training first, then confirm the output path under `runs/detect/draiv3_final/weights/`.

## Future Improvements

- Parameterize dataset paths and model paths through CLI arguments or a config file.
- Add automated evaluation reports after training.
- Replace the hard-coded upload URL with environment-driven configuration.
- Add model export scripts for edge deployment targets.
- Add tests or smoke checks for dataset preparation and inference.

## License

No license file is currently included in this repository. Add one before distributing the project publicly.

## Author

- Ashutosh Mishra
