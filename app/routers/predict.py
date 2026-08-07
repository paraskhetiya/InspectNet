"""API routes for defect prediction."""

import logging

from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas.response_models import (
    HealthResponse, PredictionResponse, ExplainResponse,
)

router = APIRouter()
predictor = None

log = logging.getLogger(__name__)

SUPPORTED_TYPES = {"image/jpeg", "image/png", "image/bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


def _validate_upload(file: UploadFile) -> None:
    """Check content type. We can't check size reliably before reading,
    so that happens in the endpoint after file.read()."""
    if file.content_type not in SUPPORTED_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported format: {file.content_type}. use JPEG, PNG, or BMP.",
        )


@router.get("/health", response_model=HealthResponse)
async def health():
    """Service health check."""
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
    )


@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Upload an image, get a defect classification."""
    _validate_upload(file)

    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="file too large (max 10MB)")

    try:
        result = predictor.predict(data)
    except Exception as exc:
        log.error(f"prediction failed: {exc}", exc_info=True)
        raise HTTPException(status_code=422, detail=f"couldn't process image: {exc}")

    log.info(f"predicted {result['defect_type']} ({result['confidence']:.3f})")
    return PredictionResponse(**result)


@router.post("/predict/explain", response_model=ExplainResponse)
async def predict_explain(file: UploadFile = File(...)):
    """Upload an image, get classification + Grad-CAM heatmap."""
    _validate_upload(file)

    if predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    data = await file.read()
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="file too large (max 10MB)")

    try:
        result = predictor.predict_with_gradcam(data)
    except Exception as exc:
        log.error(f"explain failed: {exc}", exc_info=True)
        raise HTTPException(status_code=422, detail=f"couldn't process image: {exc}")

    log.info(f"explained {result['defect_type']} ({result['confidence']:.3f})")
    return ExplainResponse(**result)
