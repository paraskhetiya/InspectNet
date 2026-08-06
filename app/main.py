"""FastAPI application entrypoint for InspectNet."""

import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from app.core.config import settings
from app.routers import predict as predict_router
from src.inference.predictor import DefectPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, clean up on shutdown."""
    model_path = settings.MODEL_PATH
    if os.path.exists(model_path):
        predict_router.predictor = DefectPredictor(model_path)
    else:
        print(f"WARNING: Model not found at '{model_path}'. "
              "Run 'python src/models/train.py' first.")
    yield
    predict_router.predictor = None


app = FastAPI(
    title="InspectNet API",
    description="CNN-based surface defect detection and classification.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(predict_router.router, tags=["Prediction"])


@app.get("/", include_in_schema=False)
async def root():
    return {
        "message": "InspectNet API is running. Visit /docs for documentation.",
        "docs_url": "/docs",
    }
