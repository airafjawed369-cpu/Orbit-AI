"""Integration tests for TaskManager, Orchestrator, Retries, Approvals, and Storage."""

import json
from pathlib import Path
from types import SimpleNamespace

from core.models import TaskStatus
from core.orchestrator import MissionOrchestrator
from core.task_manager import topological_layers
from database.firebase import LocalJsonMissionStore
from utils.config import Settings


def _settings(max_steps: int = 15, max_retries: int = 2) -> Settings:
    return Settings(
        google_api_key="dummy-key",
        model_name="gemini-3.5-flash-lite",
        max_steps=max_steps,
        max_retries=max_retries,
        firebase_credentials_path="",
        firebase_collection="orbit_missions",
    )


class _FakeEvent:
    def __init__(self, text: str) -> None:
        self.content = SimpleNamespace(parts=[SimpleNamespace(text=text)])

    def is_final_response(self) -> bool:
        return True


def _plan_payload(include_approval: bool = True) -> str:
    return json.dumps(
        {
            "mission_objective": "Launch study app MVP",
            "constraints": ["$1,000 budget"],
            "assumptions": ["4-week sprint"],
            "tasks": [
                {
                    "task_id": "task_1",
                    "title": "Research Market",
                    "description": "Search synthetic benchmarks.",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "expected_output": "Cited findings",
                    "completion_criteria": "Includes dataset citations",
                    "requires_approval": False,
                },
                {
                    "task_id": "task_2",
                    "title": "Calculate Budget",
                    "description": "Allocate $1,000 across infra and marketing.",
                    "assigned_agent": "executor",
                    "dependencies": ["task_1"],
                    "expected_output": "Budget breakdown",
                    "completion_criteria": "Sums to $1,000",
                    "requires_approval": include_approval,
                },
            ],
        }
    )


def test_orchestrator_end_to_end_with_retry_and_approval(tmp_path: Path, monkeypatch) -> None:
    import utils.report_generator as rep_mod

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "outputs" / "budget.md").write_text("# Budget\nInfra $300, Marketing $700\n", encoding="utf-8")

    eval_calls = {"count": 0}

    class _ScriptedRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, **kwargs):
            if self.agent_name == "planner_agent":
                yield _FakeEvent(_plan_payload(include_approval=True))
            elif self.agent_name == "research_agent":
                yield _FakeEvent("Findings from sample_data/benchmarks.json#campus_study_ai.")
            elif self.agent_name == "executor_agent":
                yield _FakeEvent("Budget allocated: Infra $300, Marketing $700. Artifact: outputs/budget.md")
            elif self.agent_name == "evaluator_agent":
                eval_calls["count"] += 1
                if eval_calls["count"] == 1:
                    # First attempt fails to verify retry behavior
                    yield _FakeEvent(
                        json.dumps(
                            {
                                "passed": False,
                                "score": 45,
                                "issues": ["Missing exact student percentage metric"],
                                "feedback": "Include exam prep percentage from dataset.",
                            }
                        )
                    )
                else:
                    yield _FakeEvent(
                        json.dumps(
                            {
                                "passed": True,
                                "score": 92,
                                "issues": [],
                                "feedback": "Verified and grounded.",
                            }
                        )
                    )

    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    orch = MissionOrchestrator(settings=_settings(), store=store, runner_factory=_ScriptedRunner)

    mission = orch.create_mission("Launch study app MVP with $1,000 budget")
    assert len(mission.plan.tasks) == 2
    assert topological_layers(mission.plan) == [["task_1"], ["task_2"]]

    # Run until human approval pause on task_2
    mission = orch.run_until_pause(mission)
    assert mission.tasks["task_1"].status == TaskStatus.COMPLETED
    assert mission.tasks["task_1"].attempts == 2  # Retried once after eval fail
    assert mission.tasks["task_2"].status == TaskStatus.AWAITING_APPROVAL
    assert mission.status == "awaiting_approval"

    # Approve task_2 and finish
    mission = orch.approve_or_reject_task(mission, "task_2", approved=True)
    mission = orch.run_until_pause(mission)

    assert mission.status == "completed"
    assert mission.tasks["task_2"].status == TaskStatus.COMPLETED
    assert mission.tasks["task_2"].artifacts == ["outputs/budget.md"]
    assert mission.final_report_path is not None
    assert Path(mission.final_report_path).exists()

    # Verify persistence round-trip
    loaded = store.load_mission(mission.mission_id)
    assert loaded is not None
    assert loaded.status == "completed"
    assert len(store.list_missions()) == 1


def test_orchestrator_rejection_cascades_and_halts(tmp_path: Path, monkeypatch) -> None:
    import utils.report_generator as rep_mod

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    class _ScriptedRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, **kwargs):
            if self.agent_name == "planner_agent":
                yield _FakeEvent(_plan_payload(include_approval=True))
            elif self.agent_name == "research_agent":
                yield _FakeEvent("Cited findings.")
            elif self.agent_name == "evaluator_agent":
                yield _FakeEvent(
                    json.dumps({"passed": True, "score": 88, "issues": [], "feedback": "OK"})
                )

    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    orch = MissionOrchestrator(settings=_settings(), store=store, runner_factory=_ScriptedRunner)
    mission = orch.create_mission("Test rejection")
    mission = orch.run_until_pause(mission)

    assert mission.tasks["task_2"].status == TaskStatus.AWAITING_APPROVAL
    mission = orch.approve_or_reject_task(
        mission, "task_2", approved=False, reason="Budget not signed off"
    )
    assert mission.tasks["task_2"].status == TaskStatus.REJECTED
    assert mission.status == "completed_with_issues"


def test_orchestrator_tracks_duration_logs_and_never_marks_unverified_completed(
    tmp_path: Path, monkeypatch
) -> None:
    import utils.report_generator as rep_mod
    from core.task_manager import compute_overall_mission_status

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    class _EvaluatorCrashRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, **kwargs):
            if self.agent_name == "planner_agent":
                yield _FakeEvent(_plan_payload(include_approval=False))
            elif self.agent_name == "research_agent":
                yield _FakeEvent("Findings from sample_data/benchmarks.json#campus_study_ai.")
            elif self.agent_name == "evaluator_agent":
                raise RuntimeError("Simulated evaluator outage")

    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    orch = MissionOrchestrator(settings=_settings(), store=store, runner_factory=_EvaluatorCrashRunner)
    mission = orch.execute_mission("Verify unverified task invariant")

    assert mission.tasks["task_1"].status == TaskStatus.FAILED
    assert mission.tasks["task_1"].duration_seconds is not None
    assert mission.tasks["task_1"].duration_seconds >= 0.0
    assert mission.total_duration_seconds >= 0.0
    assert mission.tasks["task_2"].status == TaskStatus.FAILED
    assert mission.status == "completed_with_issues"

    event_types = {entry.get("event_type") for entry in mission.logs}
    assert {"plan_created", "task_dispatched", "evaluation_started", "evaluation_failed", "report_generated"} <= event_types

    # Even if status were manually set to COMPLETED without evaluation, invariant blocks "completed"
    mission.tasks["task_1"].status = TaskStatus.COMPLETED
    mission.tasks["task_1"].evaluation = None
    assert compute_overall_mission_status(mission) != "completed"


def test_orchestrator_bounded_auto_replan_recovers_once(tmp_path: Path, monkeypatch) -> None:
    import utils.report_generator as rep_mod
    from core.orchestrator import run_orbit_mission

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    planner_calls = {"count": 0}
    initial_plan = json.dumps(
        {
            "mission_objective": "Initial plan",
            "constraints": [],
            "assumptions": [],
            "tasks": [
                {
                    "task_id": "task_fail",
                    "title": "Flaky Research",
                    "description": "Initial research step",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "expected_output": "Report",
                    "completion_criteria": "Cited",
                    "requires_approval": False,
                }
            ],
        }
    )
    fallback_plan = json.dumps(
        {
            "mission_objective": "Recovered plan",
            "constraints": [],
            "assumptions": [],
            "tasks": [
                {
                    "task_id": "task_recover",
                    "title": "Fallback Research",
                    "description": "Use simplified dataset search",
                    "assigned_agent": "researcher",
                    "dependencies": [],
                    "expected_output": "Cited findings",
                    "completion_criteria": "Includes citation",
                    "requires_approval": False,
                }
            ],
        }
    )

    class _ReplanRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, *, new_message, **kwargs):
            prompt = new_message.parts[0].text
            if self.agent_name == "planner_agent":
                planner_calls["count"] += 1
                yield _FakeEvent(initial_plan if planner_calls["count"] == 1 else fallback_plan)
            elif self.agent_name == "research_agent":
                if "task_fail" in prompt:
                    yield _FakeEvent("Bad output")
                else:
                    yield _FakeEvent("Cited findings from sample_data/benchmarks.json#campus_study_ai.")
            elif self.agent_name == "evaluator_agent":
                if "task_fail" in prompt:
                    yield _FakeEvent(
                        json.dumps({"passed": False, "score": 30, "issues": ["Failed"], "feedback": "Retry"})
                    )
                else:
                    yield _FakeEvent(
                        json.dumps({"passed": True, "score": 90, "issues": [], "feedback": "Verified"})
                    )

    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    mission = run_orbit_mission(
        "Test bounded auto replan",
        settings=_settings(max_retries=1),
        store=store,
        runner_factory=_ReplanRunner,
        auto_replan=True,
    )

    assert mission.replan_count == 1
    assert mission.status == "completed"
    assert mission.tasks["task_recover"].status == TaskStatus.COMPLETED
    assert mission.final_report_path is not None and Path(mission.final_report_path).exists()


def test_orchestrator_step_limit_prevents_infinite_loops(tmp_path: Path, monkeypatch) -> None:
    import utils.report_generator as rep_mod

    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    class _LoopCapRunner:
        def __init__(self, *, agent, **kwargs) -> None:
            self.agent_name = agent.name

        def run(self, **kwargs):
            if self.agent_name == "planner_agent":
                yield _FakeEvent(_plan_payload(include_approval=False))
            elif self.agent_name == "research_agent":
                yield _FakeEvent("Cited findings from sample_data/benchmarks.json.")
            elif self.agent_name == "evaluator_agent":
                yield _FakeEvent(json.dumps({"passed": True, "score": 90, "issues": [], "feedback": "OK"}))

    store = LocalJsonMissionStore(file_path=tmp_path / "missions.json")
    orch = MissionOrchestrator(settings=_settings(max_steps=1), store=store, runner_factory=_LoopCapRunner)
    mission = orch.execute_mission("Test step limit")

    assert mission.status == "stopped_step_limit"
    assert mission.tasks["task_1"].status == TaskStatus.COMPLETED
    assert mission.tasks["task_2"].status == TaskStatus.READY

