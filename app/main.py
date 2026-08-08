"""FastAPI entrypoint for InspectNet.

Model is loaded once at startup via the lifespan handler, not per-request.
If the model file is missing, the server starts anyway but /predict
will return 503 until you train a model.
"""

import os
import sys
import logging
from contextlib import asynccontextmanager

# same reasoning as src/models/train.py — don't let a redirected/piped
# run (e.g. `uvicorn ... > server.log`) die on a stray em-dash in a log line
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from fastapi import FastAPI

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from app.core.config import settings
from app.routers import predict as predict_router
from src.inference.predictor import DefectPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("inspectnet")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup, clean up on shutdown."""
    model_path = settings.MODEL_PATH
    log.info(f"initializing model from {model_path}")
    try:
        predict_router.predictor = DefectPredictor(model_path)
        predict_router.model_error = None
        log.info("model initialized successfully")
    except Exception as err:
        predict_router.model_error = str(err)
        log.error(f"failed to initialize model from {model_path}: {err}", exc_info=True)
    yield
    predict_router.predictor = None
    log.info("shutdown complete")


app = FastAPI(
    title="InspectNet API",
    description="Surface defect classification with Grad-CAM explainability.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(predict_router.router, tags=["Prediction"])


@app.get("/", include_in_schema=False)
async def root():
    return {
        "service": "InspectNet",
        "docs": "/docs",
    }
