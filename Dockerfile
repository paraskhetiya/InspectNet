# InspectNet Dockerfile
# Single-stage build — keeps things simple, image is ~1.5GB because
# of tensorflow but that's unavoidable without switching to tflite

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# opencv needs these system libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# install deps first (layer caching — deps change less often than code)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# copy application
COPY app/ app/
COPY src/ src/
COPY models/ models/

COPY .env.example .env

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
