"""Unit tests for Firebase Cloud Firestore persistence and Local JSON fallback."""

from pathlib import Path
from types import SimpleNamespace

from core.models import (
    AssignedAgent,
    EvaluationResult,
    FinalReportMetadata,
    MissionPlan,
    MissionRecord,
    TaskExecutionRecord,
    TaskSpec,
    TaskStatus,
)
from database.firebase import (
    FirestoreMissionStore,
    LocalJsonMissionStore,
    build_mission_document,
    get_mission_store,
)
from utils.config import Settings


def _sample_mission() -> MissionRecord:
    t1 = TaskSpec(
        task_id="task_1",
        title="Research Market",
        description="Search benchmarks.",
        assigned_agent=AssignedAgent.RESEARCHER,
        dependencies=[],
        expected_output="Cited summary",
        completion_criteria="Citations included",
    )
    eval_res = EvaluationResult(
        passed=True,
        verdict="PASS",
        score=91,
        issues=[],
        feedback="Verified.",
    )
    return MissionRecord(
        mission_id="fs_demo_001",
        raw_mission="Launch AI study app",
        status="completed",
        plan=MissionPlan(mission_objective="Launch MVP", tasks=[t1]),
        tasks={
            "task_1": TaskExecutionRecord(
                spec=t1,
                status=TaskStatus.COMPLETED,
                attempts=2,
                output="Findings from sample_data/benchmarks.json.",
                evaluation=eval_res,
                duration_seconds=1.25,
            )
        },
        logs=[
            {"timestamp": "12:00:00", "event_type": "task_retry", "task_id": "task_1", "message": "Retried"},
            {"timestamp": "12:00:02", "event_type": "task_completed", "task_id": "task_1", "message": "Done"},
        ],
        retry_history=[
            {"timestamp": "12:00:00", "event_type": "task_retry", "task_id": "task_1", "message": "Retried"}
        ],
        total_duration_seconds=1.5,
        final_report_path="outputs/orbit_report_fs_demo_001.pdf",
        final_report_metadata=FinalReportMetadata(
            report_path="outputs/orbit_report_fs_demo_001.pdf",
            filename="orbit_report_fs_demo_001.pdf",
            bytes_written=4096,
            verified_tasks_count=1,
            total_tasks_count=1,
        ),
    )


def test_build_mission_document_includes_all_required_firestore_fields() -> None:
    doc = build_mission_document(_sample_mission())
    required_keys = {
        "mission_id",
        "raw_mission",
        "created_at",
        "tasks",
        "task_statuses",
        "logs",
        "evaluation_results",
        "retry_history",
        "final_report_metadata",
    }
    assert required_keys <= set(doc.keys())
    assert doc["task_statuses"]["task_1"] == "completed"
    assert doc["evaluation_results"]["task_1"]["verdict"] == "PASS"
    assert len(doc["retry_history"]) == 1
    assert doc["final_report_metadata"]["filename"] == "orbit_report_fs_demo_001.pdf"


def test_firestore_store_round_trip_and_runtime_fallback(tmp_path: Path) -> None:
    stored: dict[str, dict] = {}

    class _FakeDocSnap:
        def __init__(self, data: dict | None) -> None:
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return self._data

    class _FakeQuery:
        def __init__(self, col_dict: dict) -> None:
            self._col = col_dict

        def order_by(self, *args, **kwargs):
            return self

        def limit(self, n: int):
            return self

        def stream(self):
            return [_FakeDocSnap(v) for v in self._col.values()]

    class _FakeDocRef:
        def __init__(self, doc_id: str) -> None:
            self.doc_id = doc_id

        def set(self, payload: dict) -> None:
            stored[self.doc_id] = payload

        def get(self):
            return _FakeDocSnap(stored.get(self.doc_id))

    class _FakeCollection(_FakeQuery):
        def document(self, doc_id: str):
            return _FakeDocRef(doc_id)

    class _FakeFirestoreClient:
        def collection(self, name: str):
            return _FakeCollection(stored)

    fallback = LocalJsonMissionStore(file_path=tmp_path / "fallback.json")
    store = FirestoreMissionStore(
        credentials_path="unused.json",
        collection_name="orbit_missions",
        fallback_store=fallback,
        client_override=_FakeFirestoreClient(),
    )

    mission = _sample_mission()
    store.save_mission(mission)
    assert store.last_error is None
    assert "fs_demo_001" in stored

    loaded = store.load_mission("fs_demo_001")
    assert loaded is not None
    assert loaded.mission_id == "fs_demo_001"
    assert len(store.list_missions()) == 1

    # Simulate sudden Firestore network failure mid-session
    class _BrokenFirestoreClient:
        def collection(self, name: str):
            raise ConnectionError("Firestore unreachable")

    store._client = _BrokenFirestoreClient()
    mission.status = "completed_offline_update"
    store.save_mission(mission)
    assert store.last_error is not None
    assert "fallback" in store.last_error.lower()

    # Load and list must still work via Local JSON fallback
    loaded_fallback = store.load_mission("fs_demo_001")
    assert loaded_fallback is not None
    assert loaded_fallback.status == "completed_offline_update"
    assert len(store.list_missions()) == 1


def test_get_mission_store_falls_back_when_firebase_unavailable(tmp_path: Path) -> None:
    bad_cred = tmp_path / "invalid_creds.json"
    bad_cred.write_text("{not valid json", encoding="utf-8")

    settings = Settings(
        google_api_key="key",
        model_name="gemini-3.5-flash-lite",
        max_steps=15,
        max_retries=2,
        firebase_credentials_path=str(bad_cred),
        firebase_collection="orbit_missions",
    )
    store = get_mission_store(settings=settings, local_path=tmp_path / "local.json")
    assert isinstance(store, LocalJsonMissionStore)
    assert store.last_error is not None
