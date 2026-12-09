"""Unit and integration tests for the Google ADK Executor Agent and its 5 tools."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents import LlmAgent
from google.genai import types

from agents.executor import build_executor_agent, execute_task
from core.models import AssignedAgent, ExecutorResult, TaskSpec
from tools.calculation_tools import analyze_research, calculate_budget, generate_timeline
from tools.document_tools import create_task_checklist, generate_document
from utils.config import Settings, get_settings


def _settings(api_key: str = "dummy-key") -> Settings:
    return Settings(
        google_api_key=api_key,
        model_name="gemini-3.5-flash-lite",
        max_steps=15,
        max_retries=2,
        firebase_credentials_path="",
        firebase_collection="orbit_missions",
    )


def test_build_executor_agent_has_exact_five_tools() -> None:
    agent = build_executor_agent(model_name="gemini-3.5-flash-lite")
    assert isinstance(agent, LlmAgent)
    assert agent.name == "executor_agent"
    tool_names = [fn.__name__ for fn in agent.tools]
    assert tool_names == [
        "calculate_budget",
        "generate_timeline",
        "create_task_checklist",
        "generate_document",
        "analyze_research",
    ]


def test_five_executor_tools_validation_and_determinism(tmp_path: Path, monkeypatch) -> None:
    import tools.document_tools as doc_mod

    monkeypatch.setattr(doc_mod, "OUTPUTS_DIR", tmp_path)

    # 1. calculate_budget validation + exact math
    assert calculate_budget(-100, ["A"], [100])["status"] == "error"
    assert calculate_budget(1000, ["A", "B"], [60, 50])["status"] == "error"
    ok_budget = calculate_budget(1500, ["Cloud", "Marketing"], [40, 60], currency="usd")
    assert ok_budget["status"] == "ok"
    assert ok_budget["currency"] == "USD"
    assert ok_budget["allocated_total"] == 1500.0

    # 2. generate_timeline validation + exact dates
    assert generate_timeline("12-10-2026", ["A"], [3])["status"] == "error"
    assert generate_timeline("2026-12-10", ["A"], [0])["status"] == "error"
    ok_tl = generate_timeline("2026-12-10", ["Phase 1", "Phase 2"], [2, 3])
    assert ok_tl["status"] == "ok"
    assert ok_tl["project_end"] == "2026-12-14"
    assert ok_tl["total_duration_days"] == 5

    # 3. create_task_checklist validation + structured items
    assert create_task_checklist("chk", "Title", ["Task A"], priorities=["urgent"])["status"] == "error"
    ok_chk = create_task_checklist("chk", "Launch Checklist", ["Task A", "Task B"], priorities=["high", "low"])
    assert ok_chk["status"] == "ok"
    assert ok_chk["total_items"] == 2
    assert Path(ok_chk["artifact_path"]).exists()

    # 4. generate_document validation + artifact
    assert generate_document("doc", "Title", ["Sec 1"], doc_format="exe")["status"] == "error"
    ok_doc = generate_document("doc", "Exec Brief", ["## Summary", "Deterministic output."], doc_format="md")
    assert ok_doc["status"] == "ok"
    assert Path(ok_doc["artifact_path"]).exists()

    # 5. analyze_research validation + citation coverage
    assert analyze_research([])["status"] == "error"
    assert analyze_research(["Finding 1"], ["M1"], [1.0, 2.0])["status"] == "error"
    ok_res = analyze_research(
        ["Exam pain point is 68% (sample_data/benchmarks.json#campus_study_ai)", "Unverified note"],
        metric_labels=["Exam Prep %"],
        metric_values=[68.0],
    )
    assert ok_res["status"] == "ok"
    assert ok_res["cited_findings_count"] == 1
    assert ok_res["citation_coverage_pct"] == 50.0


def test_execute_task_records_tool_calls_and_errors(tmp_path: Path) -> None:
    doc_path = str(tmp_path / "brief.md")

    class _FakeToolRunner:
        def __init__(self, **kwargs) -> None:
            pass

        def run(self, **kwargs):
            yield SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(
                            function_call=types.FunctionCall(
                                id="c1",
                                name="calculate_budget",
                                args={"total_budget": 1000.0, "categories": ["Infra", "Ops"], "percentages": [60.0, 40.0]},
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
                                id="c1",
                                name="calculate_budget",
                                response={"status": "ok", "allocated_total": 1000.0},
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
                        types.Part(
                            function_call=types.FunctionCall(
                                id="c2",
                                name="generate_document",
                                args={"filename": "brief", "title": "Brief", "sections": ["Done"]},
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
                                id="c2",
                                name="generate_document",
                                response={"status": "ok", "artifact_path": doc_path},
                            )
                        )
                    ],
                ),
                is_final_response=lambda: False,
            )
            yield SimpleNamespace(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=f"Allocated $1,000 and saved {doc_path}.")],
                ),
                is_final_response=lambda: True,
            )

    task = TaskSpec(
        task_id="task_exec",
        title="Budget and Brief",
        description="Calculate $1,000 budget and save brief.",
        assigned_agent=AssignedAgent.EXECUTOR,
        dependencies=[],
        expected_output="Budget breakdown and brief",
        completion_criteria="Tool calls recorded",
    )

    res = execute_task(task, settings=_settings(), runner_factory=_FakeToolRunner)
    assert isinstance(res, ExecutorResult)
    assert res.status == "ok"
    assert len(res.tool_executions) == 2
    assert res.tool_executions[0].tool_name == "calculate_budget"
    assert res.tool_executions[1].tool_name == "generate_document"
    assert doc_path.replace("\\", "/") in res.artifacts


@pytest.mark.skipif(
    not get_settings().google_api_key,
    reason="GOOGLE_API_KEY not configured for live Gemini ADK integration test.",
)
def test_executor_live_gemini_adk() -> None:
    task = TaskSpec(
        task_id="live_budget_task",
        title="Calculate Launch Budget",
        description=(
            "Use calculate_budget to allocate a total budget of $1,000 USD across "
            "Infrastructure (30%), Marketing (50%), and Reserve (20%)."
        ),
        assigned_agent=AssignedAgent.EXECUTOR,
        dependencies=[],
        expected_output="Exact dollar breakdown for all 3 categories.",
        completion_criteria="Must call calculate_budget and report exact numbers.",
    )
    res = execute_task(task)
    assert res.status == "ok"
    assert any(log.tool_name == "calculate_budget" for log in res.tool_executions)
    assert "300" in res.summary and "500" in res.summary and "200" in res.summary
