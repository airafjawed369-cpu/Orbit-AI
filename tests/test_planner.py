"""Unit and integration tests for the Google ADK Planner Agent."""

import json
from types import SimpleNamespace

import pytest
from google.adk.agents import LlmAgent

from agents.planner import build_planner_agent, plan_mission, plan_mission_json
from core.execution_engine import AgentExecutionError, MissingApiKeyError
from core.models import AssignedAgent, MissionPlan
from utils.config import Settings, get_settings


def _test_settings(api_key: str = "dummy-test-key") -> Settings:
    return Settings(
        google_api_key=api_key,
        model_name="gemini-3.5-flash-lite",
        max_steps=15,
        max_retries=2,
        firebase_credentials_path="",
        firebase_collection="orbit_missions",
    )


class _FakeEvent:
    def __init__(self, text: str, final: bool = True) -> None:
        self.content = SimpleNamespace(parts=[SimpleNamespace(text=text)])
        self._final = final

    def is_final_response(self) -> bool:
        return self._final


def _make_fake_runner(response_text: str):
    class _FakeRunner:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

        def run(self, **kwargs):
            yield _FakeEvent(response_text, final=True)

    return _FakeRunner


def test_build_planner_agent_config() -> None:
    agent = build_planner_agent(model_name="gemini-3.5-flash-lite")
    assert isinstance(agent, LlmAgent)
    assert agent.name == "planner_agent"
    assert agent.output_schema is MissionPlan
    assert agent.output_key == "mission_plan"


def test_plan_mission_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        plan_mission("   ", settings=_test_settings())


def test_plan_mission_requires_api_key() -> None:
    with pytest.raises(MissingApiKeyError, match="GOOGLE_API_KEY"):
        plan_mission(
            "Launch a campus AI study assistant",
            settings=_test_settings(api_key=""),
        )


def test_plan_mission_returns_structured_dag() -> None:
    sample_payload = {
        "mission_objective": "Plan a 4-week MVP launch for a campus AI study tool",
        "constraints": ["Budget under $2,000", "4-week timeline"],
        "assumptions": ["Team of 2 developers"],
        "tasks": [
            {
                "task_id": "task_1",
                "title": "Research Student Pain Points",
                "description": "Query benchmark dataset on student study workflows and competitors.",
                "assigned_agent": "researcher",
                "dependencies": [],
                "expected_output": "Evidence-backed summary of top 3 student needs.",
                "completion_criteria": "Contains at least 3 cited findings from sample data.",
                "requires_approval": False,
            },
            {
                "task_id": "task_2",
                "title": "Compute Launch Budget",
                "description": "Use Python calculation tools to allocate the $2,000 budget across hosting and outreach.",
                "assigned_agent": "executor",
                "dependencies": ["task_1"],
                "expected_output": "Itemized budget breakdown summing to <= $2,000.",
                "completion_criteria": "All arithmetic verified and total <= $2,000.",
                "requires_approval": False,
            },
            {
                "task_id": "task_3",
                "title": "Approve Outreach Campaign",
                "description": "Prepare launch announcement plan awaiting human sign-off.",
                "assigned_agent": "executor",
                "dependencies": ["task_2"],
                "expected_output": "Ready-to-send campus launch brief.",
                "completion_criteria": "Includes target channels and schedule.",
                "requires_approval": True,
            },
        ],
    }

    fake_runner = _make_fake_runner(json.dumps(sample_payload))
    plan = plan_mission(
        "Plan a 4-week MVP launch for a campus AI study tool with $2,000 budget.",
        settings=_test_settings(),
        runner_factory=fake_runner,
    )

    assert isinstance(plan, MissionPlan)
    assert len(plan.tasks) == 3
    assert plan.tasks[0].assigned_agent == AssignedAgent.RESEARCHER
    assert plan.tasks[1].dependencies == ["task_1"]
    assert plan.tasks[2].requires_approval is True

    json_str = plan_mission_json(
        "Plan a 4-week MVP launch for a campus AI study tool with $2,000 budget.",
        settings=_test_settings(),
        runner_factory=fake_runner,
    )
    decoded = json.loads(json_str)
    assert set(decoded["tasks"][0].keys()) >= {
        "task_id",
        "description",
        "assigned_agent",
        "dependencies",
        "expected_output",
        "completion_criteria",
    }


def test_plan_mission_rejects_cyclic_output_from_model() -> None:
    cyclic_payload = {
        "mission_objective": "Broken cyclic plan",
        "constraints": [],
        "assumptions": [],
        "tasks": [
            {
                "task_id": "task_1",
                "title": "Task One",
                "description": "Step 1",
                "assigned_agent": "researcher",
                "dependencies": ["task_2"],
                "expected_output": "Out 1",
                "completion_criteria": "Done 1",
                "requires_approval": False,
            },
            {
                "task_id": "task_2",
                "title": "Task Two",
                "description": "Step 2",
                "assigned_agent": "executor",
                "dependencies": ["task_1"],
                "expected_output": "Out 2",
                "completion_criteria": "Done 2",
                "requires_approval": False,
            },
        ],
    }

    fake_runner = _make_fake_runner(json.dumps(cyclic_payload))
    with pytest.raises(AgentExecutionError, match="Dependency cycle"):
        plan_mission(
            "Broken plan",
            settings=_test_settings(),
            runner_factory=fake_runner,
        )


def test_compute_backoff_seconds_parses_429_retry_delay() -> None:
    from core.execution_engine import _compute_backoff_seconds

    exc_msg = "429 RESOURCE_EXHAUSTED ... Please retry in 54.161633852s. 'retryDelay': '54s'"
    delay = _compute_backoff_seconds(RuntimeError(exc_msg), attempt=0)
    assert 55.0 <= delay <= 56.0


@pytest.mark.skipif(
    not get_settings().google_api_key,
    reason="GOOGLE_API_KEY not configured for live Gemini ADK integration test.",
)
def test_plan_mission_live_gemini_adk() -> None:
    plan = plan_mission(
        "Plan a 3-day AI hackathon MVP for an automated study scheduler with a $100 cloud budget."
    )
    assert isinstance(plan, MissionPlan)
    assert 2 <= len(plan.tasks) <= 10
    for task in plan.tasks:
        assert task.task_id
        assert task.description
        assert task.expected_output
        assert task.completion_criteria
