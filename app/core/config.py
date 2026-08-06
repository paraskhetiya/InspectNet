"""
config.py — Application configuration loaded from environment variables.
"""

import os
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()


class Settings:
    """Application settings, read from environment variables with defaults."""

    MODEL_PATH: str = os.getenv("MODEL_PATH", "models/defect_cnn.h5")
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))


settings = Settings()
