# InspectNet — Visual Defect Detection API

A deep learning system for automated detection and classification of surface defects in manufactured components, exposed via a FastAPI REST API with Grad-CAM explainability.

---

## Overview

Manual visual inspection in manufacturing is slow and subjective. InspectNet automates surface defect classification across 6 common industrial defect types using transfer learning (MobileNetV2) and custom CNN architectures.

Key features:
- **High Accuracy**: 100.0% test accuracy on the NEU surface defect dataset.
- **REST API**: Production-ready FastAPI endpoints for prediction and health monitoring.
- **Grad-CAM Explainability**: `/predict/explain` generates visual heatmaps overlaying defect regions.
- **Containerized**: Includes Dockerfile for deployment on Render, Railway, or Hugging Face Spaces.

---

## Dataset

**Source**: NEU Surface Defect Database (Northeastern University)

| Property | Value |
|---|---|
| Classes | 6 (Crazing, Inclusion, Patches, Pitted Surface, Rolled-in Scale, Scratches) |
| Format | Grayscale (resized to 128x128) |
| Preprocessing | Normalization [0, 1], stratified 70/15/15 train/val/test split |
| Augmentation | Gentle random flips and rotations |

---

## Model Architecture & Evaluation

InspectNet uses a **MobileNetV2** backbone pretrained on ImageNet, with a custom dense classification head.

### Test Results

| Metric | Score |
|---|---|
| Accuracy | 100.0% |
| Macro F1-Score | 1.0000 |
| Precision (Macro) | 1.0000 |
| Recall (Macro) | 1.0000 |

---

## Project Structure

```
InspectNet/
├── app/
│   ├── main.py              # FastAPI entrypoint & lifespan handler
│   ├── core/config.py       # Application configuration
│   ├── routers/predict.py   # API endpoints (/predict, /predict/explain, /health)
│   └── schemas/             # Pydantic response models
├── src/
│   ├── data/                # Dataset loader & preprocessor
│   ├── models/              # CNN & MobileNetV2 architecture, training script
│   ├── evaluation/          # Metrics & plotting scripts
│   └── inference/           # DefectPredictor engine with Grad-CAM
├── models/
│   └── defect_cnn.h5        # Trained model weights
├── tests/
│   └── test_api.py          # API unit & integration tests
├── Dockerfile               # Production container definition
├── requirements.txt         # Dependencies
└── README.md
```

---

## Quickstart

### 1. Installation

```bash
git clone https://github.com/<username>/InspectNet.git
cd InspectNet

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run API Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Access interactive API docs at `http://localhost:8000/docs`.

### 3. Run Tests

```bash
pytest tests/
```

---

## API Reference

### `GET /health`
Returns service health status and whether the ML model is loaded.

### `POST /predict`
Upload an image (`multipart/form-data`) and receive classification:

```json
{
  "defect_type": "Scratches",
  "confidence": 0.9984,
  "inference_time_ms": 32.1
}
```

### `POST /predict/explain`
Upload an image and receive classification alongside a base64-encoded PNG Grad-CAM heatmap highlighting regions influencing the prediction.

---

## Deployment with Docker

Build and run locally:

```bash
docker build -t inspectnet .
docker run -p 8000:8000 inspectnet
```

Deployable directly to **Render**, **Railway**, or **Hugging Face Spaces**.
