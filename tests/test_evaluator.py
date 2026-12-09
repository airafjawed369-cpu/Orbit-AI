"""Unit and integration tests for the hybrid deterministic + Gemini ADK Evaluator."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents import LlmAgent

from agents.evaluator import build_evaluator_agent, evaluate_task_output
from core.models import AssignedAgent, EvaluationResult, TaskSpec, TaskStatus, ToolExecutionLog
from core.orchestrator import MissionOrchestrator
from database.firebase import LocalJsonMissionStore
from utils.config import Settings, get_settings


def _settings(max_retries: int = 2) -> Settings:
    return Settings(
        google_api_key="dummy-key",
        model_name="gemini-3.5-flash-lite",
        max_steps=15,
        max_retries=max_retries,
        firebase_credentials_path="",
        firebase_collection="orbit_missions",
    )


class _FakeEvent:
    def __init__(self, text: str) -> None:
        self.content = SimpleNamespace(parts=[SimpleNamespace(text=text)])

    def is_final_response(self) -> bool:
        return True


def _make_eval_runner(payload: dict):
    class _Runner:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, **kwargs):
            yield _FakeEvent(json.dumps(payload))

    return _Runner


def test_build_evaluator_agent_config() -> None:
    agent = build_evaluator_agent(model_name="gemini-3.5-flash-lite")
    assert isinstance(agent, LlmAgent)
    assert agent.name == "evaluator_agent"
    assert agent.output_schema is EvaluationResult
    assert agent.output_key == "evaluation_result"


def test_deterministic_checks_override_optimistic_llm_on_budget_constraint_and_math() -> None:
    task = TaskSpec(
        task_id="task_budget",
        title="Allocate Budget",
        description="Allocate budget under $2,000.",
        assigned_agent=AssignedAgent.EXECUTOR,
        dependencies=[],
        expected_output="Budget breakdown",
        completion_criteria="Total <= $2,000 and arithmetic accurate",
    )

    bad_tool_log = ToolExecutionLog(
        tool_name="calculate_budget",
        status="ok",
        result={
            "status": "ok",
            "total_budget": 3000.0,
            "allocated_total": 3000.0,
            "unallocated_reserve": 0.0,
            "breakdown": [
                {"category": "Infra", "percentage": 50.0, "amount": 1200.0},  # Wrong math (should be 1500)
                {"category": "Marketing", "percentage": 50.0, "amount": 1500.0},
            ],
        },
    )

    # Even if mocked LLM says PASS, deterministic checks force FAIL
    optimistic_runner = _make_eval_runner(
        {"passed": True, "score": 95, "issues": [], "feedback": "Looks good."}
    )
    res = evaluate_task_output(
        task,
        "Allocated $3,000 across Infra ($1,200) and Marketing ($1,500).",
        constraints=["Budget <= $2,000"],
        tool_executions=[bad_tool_log],
        settings=_settings(),
        runner_factory=optimistic_runner,
    )

    assert res.passed is False
    assert res.verdict == "FAIL"
    assert res.score <= 45
    assert any("mismatch" in issue.lower() for issue in res.issues)
    assert any("exceeds user constraint" in v.lower() for v in res.constraint_violations)
    assert len(res.suggested_corrections) >= 2


def test_deterministic_check_catches_missing_artifact() -> None:
    task = TaskSpec(
        task_id="task_doc",
        title="Generate Brief",
        description="Write brief.",
        assigned_agent=AssignedAgent.EXECUTOR,
        dependencies=[],
        expected_output="Markdown brief file",
        completion_criteria="File exists",
    )
    optimistic_runner = _make_eval_runner(
        {"passed": True, "score": 90, "issues": [], "feedback": "OK"}
    )
    res = evaluate_task_output(
        task,
        "Saved document to outputs/does_not_exist_12345.md.",
        artifacts=["outputs/does_not_exist_12345.md"],
        settings=_settings(),
        runner_factory=optimistic_runner,
    )
    assert res.passed is False
    assert res.verdict == "FAIL"
    assert any("does not exist" in issue for issue in res.issues)


def test_orchestrator_enforces_maximum_two_retries_per_task(tmp_path: Path, monkeypatch) -> None:
    import utils.report_generator as rep_mod

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    plan_json = json.dumps(
        {
            "mission_objective": "Test max 2 retries",
            "constraints": [],
            "assumptions": [],
            "tasks": [
                {
                    "task_id": "task_1",
                    "title": "Failing Research",
                    "description": "Always fails evaluation.",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "expected_output": "Cited data",
                    "completion_criteria": "Valid citations",
                    "requires_approval": False,
                }
            ],
        }
    )

    class _AlwaysFailEvalRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, **kwargs):
            if self.agent_name == "planner_agent":
                yield _FakeEvent(plan_json)
            elif self.agent_name == "research_agent":
                yield _FakeEvent("Uncited placeholder output without metrics.")
            elif self.agent_name == "evaluator_agent":
                yield _FakeEvent(
                    json.dumps(
                        {
                            "passed": False,
                            "score": 40,
                            "issues": ["Missing dataset citations"],
                            "suggested_corrections": ["Cite sample_data/benchmarks.json"],
                            "feedback": "Cite dataset sources.",
                        }
                    )
                )

    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    # Even if settings.max_retries is configured higher (e.g. 5), orchestrator clamps to 2 retries (3 total attempts)
    orch = MissionOrchestrator(
        settings=_settings(max_retries=5),
        store=store,
        runner_factory=_AlwaysFailEvalRunner,
    )
    mission = orch.create_mission("Test max retries")
    mission = orch.run_until_pause(mission)

    assert mission.tasks["task_1"].attempts == 3  # 1 initial + 2 retries max
    assert mission.tasks["task_1"].status == TaskStatus.FAILED


@pytest.mark.skipif(
    not get_settings().google_api_key,
    reason="GOOGLE_API_KEY not configured for live Gemini ADK integration test.",
)
def test_evaluator_live_gemini_adk() -> None:
    task = TaskSpec(
        task_id="live_eval_task",
        title="Calculate Launch Budget",
        description="Allocate $1,000 across Infrastructure (30%), Marketing (50%), and Reserve (20%).",
        assigned_agent=AssignedAgent.EXECUTOR,
        dependencies=[],
        expected_output="Exact dollar breakdown for all 3 categories totaling $1,000.",
        completion_criteria="Must list Infrastructure $300, Marketing $500, Reserve $200.",
    )

    pass_res = evaluate_task_output(
        task,
        "Budget breakdown for $1,000 USD: Infrastructure $300.00 (30%), Marketing $500.00 (50%), Reserve $200.00 (20%). Total: $1,000.00.",
        constraints=["Total budget <= $1,000"],
    )
    assert pass_res.verdict == "PASS"
    assert pass_res.passed is True

    fail_res = evaluate_task_output(
        task,
        "We will spend some money on marketing and servers later.",
        constraints=["Total budget <= $1,000"],
    )
    assert fail_res.verdict == "FAIL"
    assert fail_res.passed is False
    assert len(fail_res.issues) > 0
