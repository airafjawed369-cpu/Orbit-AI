"""Smoke tests for the 5-page Streamlit UI helpers and Plotly visualizations."""

import json
from pathlib import Path
from types import SimpleNamespace

from app import PAGES, SAMPLE_PROMPTS, _derive_agent_activity
from core.models import TaskStatus
from core.orchestrator import MissionOrchestrator
from database.firebase import LocalJsonMissionStore
from utils.config import Settings
from utils.dag_chart import build_execution_timeline_figure, build_mission_dag_figure


class _FakeEvent:
    def __init__(self, text: str) -> None:
        self.content = SimpleNamespace(parts=[SimpleNamespace(text=text)])

    def is_final_response(self) -> bool:
        return True


def test_five_pages_and_real_backend_visuals(tmp_path: Path, monkeypatch) -> None:
    import utils.report_generator as rep_mod

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    assert PAGES == [
        "COMMAND CENTER",
        "MISSION PLANNER",
        "LIVE OPERATIONS",
        "VERIFICATION",
        "MISSION REPORT",
    ]
    assert len(SAMPLE_PROMPTS) >= 3

    mission_text = SAMPLE_PROMPTS["Campus AI Study Launch"]

    class _FixtureRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, **kwargs):
            if self.agent_name == "planner_agent":
                yield _FakeEvent(
                    json.dumps(
                        {
                            "mission_objective": "Launch study app",
                            "constraints": ["$2,000 budget"],
                            "assumptions": [],
                            "tasks": [
                                {
                                    "task_id": "task_1",
                                    "title": "Research Benchmarks",
                                    "description": "Search datasets.",
                                    "assigned_agent": "researcher",
                                    "dependencies": [],
                                    "expected_output": "Cited findings",
                                    "completion_criteria": "Includes citations",
                                    "requires_approval": False,
                                },
                                {
                                    "task_id": "task_2",
                                    "title": "Compute Budget",
                                    "description": "Allocate $2,000.",
                                    "assigned_agent": "executor",
                                    "dependencies": ["task_1"],
                                    "expected_output": "Budget breakdown",
                                    "completion_criteria": "Sums to $2,000",
                                    "requires_approval": True,
                                },
                            ],
                        }
                    )
                )
            elif self.agent_name == "research_agent":
                yield _FakeEvent("Findings from sample_data/benchmarks.json#campus_study_ai.")
            elif self.agent_name == "executor_agent":
                yield _FakeEvent("Allocated $2,000 across Infra and Marketing.")
            elif self.agent_name == "evaluator_agent":
                yield _FakeEvent(
                    json.dumps({"passed": True, "score": 91, "issues": [], "feedback": "Verified."})
                )

    settings = Settings(
        google_api_key="test-key",
        model_name="gemini-3.5-flash-lite",
        max_steps=15,
        max_retries=2,
        firebase_credentials_path="",
        firebase_collection="orbit_missions",
    )
    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    orch = MissionOrchestrator(settings=settings, store=store, runner_factory=_FixtureRunner)

    mission = orch.create_mission(mission_text)
    mission = orch.run_until_pause(mission)
    assert mission.tasks["task_2"].status == TaskStatus.AWAITING_APPROVAL

    mission = orch.approve_or_reject_task(mission, "task_2", approved=True)
    mission = orch.run_until_pause(mission)
    assert mission.status == "completed"

    dag_fig = build_mission_dag_figure(mission)
    assert len(dag_fig.data) == 2

    timeline_fig = build_execution_timeline_figure(mission)
    assert len(timeline_fig.data) == 1
    assert len(timeline_fig.data[0].x) == 2

    activity = _derive_agent_activity(mission)
    assert len(activity) == 4
    assert all(row["Last Event"] != "—" for row in activity)
