"""Pydantic response schemas for the API."""

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="Service status", json_schema_extra={"example": "ok"})
    model_loaded: bool = Field(description="Whether the model is loaded", json_schema_extra={"example": True})
    model_error: str | None = Field(default=None, description="Model loading error details if any")


class PredictionResponse(BaseModel):
    defect_type: str = Field(description="Predicted defect class", json_schema_extra={"example": "Scratches"})
    confidence: float = Field(ge=0.0, le=1.0, description="Softmax probability", json_schema_extra={"example": 0.94})
    inference_time_ms: float = Field(description="Inference time in ms", json_schema_extra={"example": 42.0})


class ExplainResponse(PredictionResponse):
    heatmap_base64: str = Field(description="Base64-encoded Grad-CAM heatmap PNG")
