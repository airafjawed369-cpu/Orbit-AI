"""Environment configuration and execution safety limits for ORBIT AI."""

from dataclasses import dataclass
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # Allows skeleton import before pip install
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DATA_DIR = BASE_DIR / "sample_data"
OUTPUTS_DIR = BASE_DIR / "outputs"

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Server-side application settings loaded from environment variables."""

    google_api_key: str
    model_name: str
    max_steps: int
    max_retries: int
    firebase_credentials_path: str
    firebase_collection: str
    firebase_project_id: str = ""


def get_settings() -> Settings:
    """Return validated runtime settings without exposing secrets to UI code."""
    api_key = (
        os.getenv("GOOGLE_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
    )
    if api_key and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = api_key

    firebase_creds = (
        os.getenv("FIREBASE_CREDENTIALS_PATH", "").strip()
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    )

    return Settings(
        google_api_key=api_key,
        model_name=os.getenv("ORBIT_MODEL", "gemini-3.5-flash-lite").strip(),
        max_steps=max(1, int(os.getenv("ORBIT_MAX_STEPS", "15"))),
        max_retries=min(2, max(0, int(os.getenv("ORBIT_MAX_RETRIES", "2")))),
        firebase_credentials_path=firebase_creds,
        firebase_collection=os.getenv("FIREBASE_COLLECTION", "orbit_missions").strip(),
        firebase_project_id=os.getenv("FIREBASE_PROJECT_ID", "").strip(),
    )
