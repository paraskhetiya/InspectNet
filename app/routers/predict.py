"""API routes for defect prediction."""

from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas.response_models import HealthResponse, PredictionResponse, ExplainResponse

router = APIRouter()
predictor = None

SUPPORTED_FORMATS = {"image/jpeg", "image/png", "image/bmp"}


def _validate_image(file: UploadFile) -> None:
    if file.content_type not in SUPPORTED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {file.content_type}. Use JPEG, PNG, or BMP.",
        )


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health check."""
    return HealthResponse(status="ok", model_loaded=predictor is not None)


@router.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """Upload an image and get a defect classification."""
    _validate_image(file)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        result = predictor.predict(await file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return PredictionResponse(**result)


@router.post("/predict/explain", response_model=ExplainResponse)
async def predict_with_explanation(file: UploadFile = File(...)):
    """Upload an image and get classification with Grad-CAM heatmap."""
    _validate_image(file)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        result = predictor.predict_with_gradcam(await file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ExplainResponse(**result)
