"""Senior QA End-to-End Tests: Streamlit AppTest (all 5 pages) + Live Gemini ADK E2E."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from google.genai import types
import pytest
from streamlit.testing.v1 import AppTest

from core.models import AssignedAgent, TaskStatus
from core.orchestrator import MissionOrchestrator
from database.firebase import LocalJsonMissionStore, build_mission_document
from tools.calculation_tools import calculate_budget
from tools.research_tools import search_knowledge_base
from utils.config import get_settings


def test_streamlit_app_e2e_all_five_pages(tmp_path: Path, monkeypatch) -> None:
    """Exercise the real Streamlit app.py across all 5 pages and all 10 QA checkpoints."""
    import database.firebase as fb_mod
    import utils.report_generator as rep_mod

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(fb_mod, "SAMPLE_DATA_DIR", tmp_path)

    eval_attempts = {"task_1": 0}

    class _QARunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, *, new_message, **kwargs):
            prompt = new_message.parts[0].text if new_message and new_message.parts else ""

            if self.agent_name == "planner_agent":
                yield SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=json.dumps(
                                    {
                                        "mission_objective": "QA Launch Mission with $1,500 budget",
                                        "constraints": ["Total budget <= $1,500"],
                                        "assumptions": ["4-week sprint"],
                                        "tasks": [
                                            {
                                                "task_id": "task_1",
                                                "title": "Research Student Demand",
                                                "description": "Search sample_data benchmarks.",
                                                "assigned_agent": "researcher",
                                                "dependencies": [],
                                                "expected_output": "Cited demand metrics",
                                                "completion_criteria": "Includes dataset citation",
                                                "requires_approval": False,
                                            },
                                            {
                                                "task_id": "task_2",
                                                "title": "Allocate Launch Budget",
                                                "description": "Compute $1,500 budget allocation.",
                                                "assigned_agent": "executor",
                                                "dependencies": ["task_1"],
                                                "expected_output": "Exact USD breakdown",
                                                "completion_criteria": "Total <= $1,500",
                                                "requires_approval": True,
                                            },
                                        ],
                                    }
                                )
                            )
                        ],
                    ),
                    is_final_response=lambda: True,
                )
                return

            if self.agent_name == "research_agent":
                res = search_knowledge_base("campus study student")
                yield SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="rc1", name="search_knowledge_base", args={"query": "campus study student"}
                                )
                            )
                        ],
                    ),
                    is_final_response=lambda: False,
                )
                yield SimpleNamespace(
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id="rc1", name="search_knowledge_base", response=res
                                )
                            )
                        ],
                    ),
                    is_final_response=lambda: False,
                )
                yield SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text="Exam prep pain point is 68% (sample_data/benchmarks.json#campus_study_ai)."
                            )
                        ],
                    ),
                    is_final_response=lambda: True,
                )
                return

            if self.agent_name == "executor_agent":
                budget = calculate_budget(1500.0, ["Infra", "Marketing"], [40.0, 60.0])
                yield SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="ec1",
                                    name="calculate_budget",
                                    args={"total_budget": 1500.0, "categories": ["Infra", "Marketing"], "percentages": [40.0, 60.0]},
                                )
                            )
                        ],
                    ),
                    is_final_response=lambda: False,
                )
                yield SimpleNamespace(
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part(
                                function_response=types.FunctionResponse(
                                    id="ec1", name="calculate_budget", response=budget
                                )
                            )
                        ],
                    ),
                    is_final_response=lambda: False,
                )
                yield SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text="Allocated $1,500 USD: Infra $600.00 (40%), Marketing $900.00 (60%)."
                            )
                        ],
                    ),
                    is_final_response=lambda: True,
                )
                return

            if self.agent_name == "evaluator_agent":
                if "task_1" in prompt:
                    eval_attempts["task_1"] += 1
                    if eval_attempts["task_1"] == 1:
                        yield SimpleNamespace(
                            content=types.Content(
                                role="model",
                                parts=[
                                    types.Part.from_text(
                                        text=json.dumps(
                                            {
                                                "passed": False,
                                                "score": 55,
                                                "issues": ["Needs explicit citation format"],
                                                "suggested_corrections": ["Include exact #campus_study_ai reference"],
                                                "feedback": "Include exact source citation.",
                                            }
                                        )
                                    )
                                ],
                            ),
                            is_final_response=lambda: True,
                        )
                        return
                yield SimpleNamespace(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=json.dumps(
                                    {
                                        "passed": True,
                                        "score": 94,
                                        "issues": [],
                                        "feedback": "Verified against criteria and constraints.",
                                    }
                                )
                            )
                        ],
                    ),
                    is_final_response=lambda: True,
                )

    import core.orchestrator as orch_mod
    import database.firebase as fb_mod

    store = LocalJsonMissionStore(file_path=tmp_path / "qa_missions.json")
    real_orchestrator_cls = orch_mod.MissionOrchestrator

    class _QAMissionOrchestrator(real_orchestrator_cls):
        def __init__(self, *, settings=None, store=store, runner_factory=None, auto_replan=False, max_replans=1):
            super().__init__(
                settings=settings,
                store=store,
                runner_factory=_QARunner,
                auto_replan=auto_replan,
                max_replans=max_replans,
            )

    monkeypatch.setattr(orch_mod, "MissionOrchestrator", _QAMissionOrchestrator)
    monkeypatch.setattr(fb_mod, "get_mission_store", lambda s=None: store)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    # 1. COMMAND CENTER: submit mission
    at.text_area[0].set_value("Plan a campus AI study launch with $1,500 budget.")
    at.button[3].click()  # Start Mission form submit button (after 3 template buttons)
    at.run()
    assert not at.exception

    active_mission = at.session_state["active_mission"]
    assert active_mission.tasks["task_1"].status == TaskStatus.COMPLETED
    assert active_mission.tasks["task_1"].attempts == 2  # Retried once
    assert len(active_mission.tasks["task_1"].tool_executions) == 1
    assert active_mission.tasks["task_2"].status == TaskStatus.AWAITING_APPROVAL
    assert active_mission.status == "awaiting_approval"

    # 2. MISSION PLANNER page
    at.sidebar.radio[0].set_value("MISSION PLANNER").run()
    assert not at.exception
    assert any("QA Launch Mission" in m.value for m in at.markdown)

    # 3. LIVE OPERATIONS page (verify real backend logs & research tool call rendered)
    at.sidebar.radio[0].set_value("LIVE OPERATIONS").run()
    assert not at.exception
    assert len(at.json) >= 1  # Recorded tool_executions rendered!
    assert len(at.dataframe) >= 2  # Agent activity + execution log!

    # 4. VERIFICATION page: approve task_2 and run to completion
    at.sidebar.radio[0].set_value("VERIFICATION").run()
    assert not at.exception
    approve_btns = [b for b in at.button if "Approve & Resume" in b.label]
    assert len(approve_btns) == 1
    approve_btns[0].click().run()
    assert not at.exception

    finished = at.session_state["active_mission"]
    assert finished.status == "completed"
    assert finished.tasks["task_2"].status == TaskStatus.COMPLETED
    assert len(finished.tasks["task_2"].tool_executions) == 1
    assert finished.final_report_metadata is not None
    assert Path(finished.final_report_path).exists()

    # Check persistence document contains all required fields
    doc = build_mission_document(finished)
    assert doc["task_statuses"] == {"task_1": "completed", "task_2": "completed"}
    assert len(doc["retry_history"]) >= 1
    assert doc["final_report_metadata"]["verified_tasks_count"] == 2

    # 5. MISSION REPORT page
    at.sidebar.radio[0].set_value("MISSION REPORT").run()
    assert not at.exception
    assert any("ORBIT AI Mission Report" in m.value for m in at.markdown)


@pytest.mark.skipif(
    not get_settings().google_api_key,
    reason="GOOGLE_API_KEY not configured for live Gemini E2E QA test.",
)
def test_live_gemini_full_mission_e2e(tmp_path: Path, monkeypatch) -> None:
    """Run a complete live mission end-to-end against Gemini ADK + real Python tools + PDF report."""
    import tools.document_tools as doc_mod
    import utils.report_generator as rep_mod

    monkeypatch.setattr(doc_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path / "outputs")

    store = LocalJsonMissionStore(file_path=tmp_path / "live_e2e_missions.json")
    orch = MissionOrchestrator(store=store)

    mission = orch.execute_mission(
        "Research campus study tool benchmarks from sample_data and calculate a $1,000 USD "
        "budget breakdown across Cloud (30%), Marketing (50%), and Reserve (20%). "
        "Do not mark any task as requiring external human approval.",
        context="Budget <= $1,000 USD. Use deterministic Python tools only. Keep to 2 or 3 tasks.",
    )

    # If Planner flagged a task for approval anyway, approve it cleanly as a user would
    for tid, rec in list(mission.tasks.items()):
        if rec.status == TaskStatus.AWAITING_APPROVAL:
            mission = orch.approve_or_reject_task(mission, tid, approved=True)
            mission = orch.run_until_pause(mission)

    assert len(mission.plan.tasks) >= 2
    assert any(t.assigned_agent == AssignedAgent.RESEARCHER for t in mission.plan.tasks)
    assert any(t.assigned_agent == AssignedAgent.EXECUTOR for t in mission.plan.tasks)
    assert mission.total_duration_seconds > 0
    assert len(mission.logs) >= 4
    assert mission.final_report_path is not None
    assert Path(mission.final_report_path).exists()
    assert mission.final_report_metadata is not None

    loaded = store.load_mission(mission.mission_id)
    assert loaded is not None
    assert loaded.mission_id == mission.mission_id
