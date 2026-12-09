"""Firebase Cloud Firestore persistence with resilient local JSON fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Protocol

from core.models import MissionRecord
from utils.config import SAMPLE_DATA_DIR, Settings, get_settings

logger = logging.getLogger(__name__)


class MissionStore(Protocol):
    """Persistence contract for saving and loading mission history."""

    backend_name: str
    last_error: str | None

    def save_mission(self, mission: MissionRecord) -> None: ...

    def load_mission(self, mission_id: str) -> MissionRecord | None: ...

    def list_missions(self, limit: int = 20) -> list[MissionRecord]: ...


def build_mission_document(mission: MissionRecord) -> dict[str, Any]:
    """Serialize a MissionRecord with explicit indexed Firestore fields."""
    payload = mission.model_dump(mode="json")
    payload["task_statuses"] = {
        tid: rec.status.value for tid, rec in mission.tasks.items()
    }
    payload["evaluation_results"] = {
        tid: rec.evaluation.model_dump(mode="json")
        for tid, rec in mission.tasks.items()
        if rec.evaluation is not None
    }
    if not payload.get("retry_history"):
        payload["retry_history"] = [
            entry
            for entry in mission.logs
            if entry.get("event_type")
            in ("task_retry", "evaluation_retry", "task_failed", "replan_created")
        ]
    return payload


class LocalJsonMissionStore:
    """Zero-config JSON file persistence for offline and hackathon demos."""

    backend_name = "Local JSON"

    def __init__(self, file_path: Path | None = None) -> None:
        self.file_path = file_path or (SAMPLE_DATA_DIR / "local_missions.json")
        self.last_error: str | None = None

    def _read_all(self) -> dict[str, dict]:
        if not self.file_path.exists():
            return {}
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_all(self, data: dict[str, dict]) -> None:
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.file_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def save_mission(self, mission: MissionRecord) -> None:
        data = self._read_all()
        data[mission.mission_id] = build_mission_document(mission)
        self._write_all(data)

    def load_mission(self, mission_id: str) -> MissionRecord | None:
        data = self._read_all()
        raw = data.get(mission_id)
        if not raw:
            return None
        return MissionRecord.model_validate(raw)

    def list_missions(self, limit: int = 20) -> list[MissionRecord]:
        data = self._read_all()
        records: list[MissionRecord] = []
        for raw in data.values():
            try:
                records.append(MissionRecord.model_validate(raw))
            except Exception:
                continue
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records[:limit]


class FirestoreMissionStore:
    """Firebase Cloud Firestore store with automatic Local JSON runtime fallback."""

    backend_name = "Firebase Firestore"

    def __init__(
        self,
        credentials_path: str = "",
        collection_name: str = "orbit_missions",
        project_id: str = "",
        credentials_dict: dict[str, Any] | None = None,
        fallback_store: LocalJsonMissionStore | None = None,
        client_override: Any = None,
    ) -> None:
        self._collection = collection_name or "orbit_missions"
        self._fallback = fallback_store or LocalJsonMissionStore()
        self.last_error: str | None = None

        if client_override is not None:
            self._client = client_override
            return

        import firebase_admin
        from firebase_admin import credentials, firestore

        if not firebase_admin._apps:
            cert_source: Any = credentials_dict if credentials_dict is not None else credentials_path
            cred = credentials.Certificate(cert_source)
            options = {"projectId": project_id} if project_id else None
            firebase_admin.initialize_app(cred, options=options)
        self._client = firestore.client()

    def _record_fallback(self, action: str, exc: Exception) -> None:
        # Never log credential paths or private key material
        self.last_error = f"Firestore {action} failed ({type(exc).__name__}); using Local JSON fallback."
        logger.warning(self.last_error)

    def save_mission(self, mission: MissionRecord) -> None:
        doc_payload = build_mission_document(mission)
        # Always persist locally as well so work is never lost if Firebase drops
        self._fallback.save_mission(mission)
        try:
            self._client.collection(self._collection).document(mission.mission_id).set(
                doc_payload
            )
            self.last_error = None
        except Exception as exc:
            self._record_fallback("save", exc)

    def load_mission(self, mission_id: str) -> MissionRecord | None:
        try:
            doc = self._client.collection(self._collection).document(mission_id).get()
            self.last_error = None
            if doc.exists:
                return MissionRecord.model_validate(doc.to_dict())
        except Exception as exc:
            self._record_fallback("load", exc)
        return self._fallback.load_mission(mission_id)

    def list_missions(self, limit: int = 20) -> list[MissionRecord]:
        try:
            docs = (
                self._client.collection(self._collection)
                .order_by("created_at", direction="DESCENDING")
                .limit(limit)
                .stream()
            )
            results: list[MissionRecord] = []
            for doc in docs:
                try:
                    results.append(MissionRecord.model_validate(doc.to_dict()))
                except Exception:
                    continue
            self.last_error = None
            if results:
                return results
        except Exception as exc:
            self._record_fallback("list", exc)
        return self._fallback.list_missions(limit=limit)


def get_mission_store(
    settings: Settings | None = None,
    local_path: Path | None = None,
) -> MissionStore:
    """Return FirestoreMissionStore if configured and healthy, else LocalJsonMissionStore."""
    cfg = settings or get_settings()
    fallback = LocalJsonMissionStore(file_path=local_path)

    if cfg.firebase_service_account_json:
        try:
            cred_dict = json.loads(cfg.firebase_service_account_json)
            return FirestoreMissionStore(
                credentials_dict=cred_dict,
                collection_name=cfg.firebase_collection,
                project_id=cfg.firebase_project_id,
                fallback_store=fallback,
            )
        except Exception as exc:
            fallback.last_error = (
                f"Firestore unavailable ({type(exc).__name__}); running with Local JSON."
            )
            return fallback

    cred_path = cfg.firebase_credentials_path
    if cred_path:
        resolved = Path(cred_path)
        if resolved.is_file():
            try:
                return FirestoreMissionStore(
                    credentials_path=str(resolved),
                    collection_name=cfg.firebase_collection,
                    project_id=cfg.firebase_project_id,
                    fallback_store=fallback,
                )
            except Exception as exc:
                fallback.last_error = (
                    f"Firestore unavailable ({type(exc).__name__}); running with Local JSON."
                )
        else:
            fallback.last_error = (
                "FIREBASE_CREDENTIALS_PATH file not found; running with Local JSON."
            )

    return fallback
