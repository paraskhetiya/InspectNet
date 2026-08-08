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
        if env_path and os.path.exists(env_path):
            return env_path

        candidates = [
            os.path.abspath(os.path.join(PROJECT_ROOT, "models", "defect_cnn.keras")),
            os.path.abspath(os.path.join(os.getcwd(), "models", "defect_cnn.keras")),
            os.path.abspath("models/defect_cnn.keras"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p

        for base in [PROJECT_ROOT, os.getcwd()]:
            mdir = os.path.abspath(os.path.join(base, "models"))
            if os.path.exists(mdir):
                for f in sorted(os.listdir(mdir)):
                    if f.endswith(".keras"):
                        return os.path.join(mdir, f)

        return os.path.abspath(os.path.join(PROJECT_ROOT, "models", "defect_cnn.keras"))
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))


settings = Settings()
