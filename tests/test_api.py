"""Tests for the InspectNet API endpoints."""

import os
import io

import pytest
from PIL import Image
from fastapi.testclient import TestClient

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.main import app

MODEL_EXISTS = os.path.exists("models/defect_cnn.h5")


def _create_dummy_image(width=200, height=200, color=128) -> bytes:
    img = Image.new("L", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_health_response_format(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"
        assert "model_loaded" in data

    def test_health_model_loaded_is_boolean(self, client):
        assert isinstance(client.get("/health").json()["model_loaded"], bool)


class TestRootEndpoint:
    def test_root_returns_200(self, client):
        assert client.get("/").status_code == 200

    def test_root_contains_message(self, client):
        assert "message" in client.get("/").json()


class TestPredictEndpoint:
    def test_predict_rejects_non_image(self, client):
        resp = client.post("/predict", files={"file": ("test.txt", b"text", "text/plain")})
        assert resp.status_code == 400

    def test_predict_rejects_missing_file(self, client):
        assert client.post("/predict").status_code == 422

    @pytest.mark.skipif(not MODEL_EXISTS, reason="Model not available")
    def test_predict_with_valid_image(self, client):
        resp = client.post(
            "/predict", files={"file": ("test.jpg", _create_dummy_image(), "image/jpeg")}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "defect_type" in data
        assert 0.0 <= data["confidence"] <= 1.0


class TestExplainEndpoint:
    def test_explain_rejects_non_image(self, client):
        resp = client.post("/predict/explain", files={"file": ("t.txt", b"x", "text/plain")})
        assert resp.status_code == 400

    @pytest.mark.skipif(not MODEL_EXISTS, reason="Model not available")
    def test_explain_with_valid_image(self, client):
        resp = client.post(
            "/predict/explain", files={"file": ("test.jpg", _create_dummy_image(), "image/jpeg")}
        )
        assert resp.status_code == 200
        assert len(resp.json()["heatmap_base64"]) > 0
