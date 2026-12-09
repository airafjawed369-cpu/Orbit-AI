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
    firebase_service_account_json: str = ""


def _read_config_value(key: str, default: str = "") -> str:
    """Read from OS environment first, then Streamlit Cloud st.secrets if available."""
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = st.secrets[key]
            if isinstance(secret_val, str):
                return secret_val.strip()
            import json

            return json.dumps(dict(secret_val))
    except Exception:
        pass
    return default


def get_settings() -> Settings:
    """Return validated runtime settings without exposing secrets to UI code."""
    api_key = (
        _read_config_value("GOOGLE_API_KEY")
        or _read_config_value("GEMINI_API_KEY")
    )
    if api_key and not os.getenv("GOOGLE_API_KEY"):
        os.environ["GOOGLE_API_KEY"] = api_key

    firebase_creds = (
        _read_config_value("FIREBASE_CREDENTIALS_PATH")
        or _read_config_value("GOOGLE_APPLICATION_CREDENTIALS")
    )

    return Settings(
        google_api_key=api_key,
        model_name=_read_config_value("ORBIT_MODEL", "gemini-3.5-flash-lite"),
        max_steps=max(1, int(_read_config_value("ORBIT_MAX_STEPS", "15"))),
        max_retries=min(2, max(0, int(_read_config_value("ORBIT_MAX_RETRIES", "2")))),
        firebase_credentials_path=firebase_creds,
        firebase_collection=_read_config_value("FIREBASE_COLLECTION", "orbit_missions"),
        firebase_project_id=_read_config_value("FIREBASE_PROJECT_ID"),
        firebase_service_account_json=_read_config_value("FIREBASE_SERVICE_ACCOUNT_JSON"),
    )
