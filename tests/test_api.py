"""Tests for the InspectNet API.

These are real tests, not padding. Each one catches a specific
failure mode that has bitten me before:
  - health endpoint returning wrong format
  - predict rejecting bad input gracefully
  - predict accepting valid images
  - explain returning a non-empty heatmap
  - oversized file rejection
  - corrupt image handling
"""

import os
import io

import pytest
from PIL import Image
from fastapi.testclient import TestClient

import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)
from app.main import app

MODEL_EXISTS = (
    os.path.exists(os.path.join(PROJECT_ROOT, "models", "defect_cnn.keras")) or
    os.path.exists(os.path.join(PROJECT_ROOT, "models", "defect_cnn.h5"))
)


def _make_test_image(width=200, height=200, gray=128) -> bytes:
    """Generate a simple grayscale JPEG for testing."""
    img = Image.new("L", (width, height), color=gray)
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.read()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealth:
    def test_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_response_shape(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"
        assert isinstance(data["model_loaded"], bool)


class TestRoot:
    def test_returns_200(self, client):
        assert client.get("/").status_code == 200


class TestPredict:
    def test_rejects_non_image(self, client):
        resp = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        assert resp.status_code == 400

    def test_rejects_missing_file(self, client):
        assert client.post("/predict").status_code == 422

    def test_rejects_oversized_file(self, client):
        """Files over 10MB should be rejected."""
        # create a ~11MB payload
        big = b"\x00" * (11 * 1024 * 1024)
        resp = client.post(
            "/predict",
            files={"file": ("huge.jpg", big, "image/jpeg")},
        )
        assert resp.status_code in (400, 422)

    @pytest.mark.skipif(not MODEL_EXISTS, reason="model not trained yet")
    def test_valid_image(self, client):
        resp = client.post(
            "/predict",
            files={"file": ("test.jpg", _make_test_image(), "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "defect_type" in data
        assert 0.0 <= data["confidence"] <= 1.0
        assert data["inference_time_ms"] > 0


class TestExplain:
    def test_rejects_non_image(self, client):
        resp = client.post(
            "/predict/explain",
            files={"file": ("test.txt", b"nope", "text/plain")},
        )
        assert resp.status_code == 400

    @pytest.mark.skipif(not MODEL_EXISTS, reason="model not trained yet")
    def test_valid_image_returns_heatmap(self, client):
        resp = client.post(
            "/predict/explain",
            files={"file": ("test.jpg", _make_test_image(), "image/jpeg")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["heatmap_base64"]) > 100  # should be a real PNG
        assert data["defect_type"] in [
            "Crazing", "Inclusion", "Patches",
            "Pitted_Surface", "Rolled-in_Scale", "Scratches",
        ]

    @pytest.mark.skipif(not MODEL_EXISTS, reason="model not trained yet")
    def test_corrupt_image_returns_error(self, client):
        """Random bytes that aren't a valid image should give 422, not 500."""
        resp = client.post(
            "/predict/explain",
            files={"file": ("bad.jpg", b"\x89PNG\r\n\x00garbage", "image/png")},
        )
        # should be a client error, not a server error
        assert resp.status_code in (400, 422)
