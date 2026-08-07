"""
config.py — Application configuration loaded from environment variables.
"""

import os
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


class Settings:
    """Application settings, read from environment variables with defaults."""

    @property
    def MODEL_PATH(self) -> str:
        env_path = os.getenv("MODEL_PATH")
        if env_path:
            return env_path
        keras_path = os.path.join(PROJECT_ROOT, "models", "defect_cnn.keras")
        if os.path.exists(keras_path):
            return keras_path
        return os.path.join(PROJECT_ROOT, "models", "defect_cnn.h5")
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))


settings = Settings()
