"""Unit tests for ORBIT AI Pydantic schemas and DAG validation."""

import pytest
from pydantic import ValidationError

from core.models import AssignedAgent, MissionPlan, TaskSpec


def _task(task_id: str, deps: list[str] | None = None, agent: AssignedAgent = AssignedAgent.RESEARCHER) -> TaskSpec:
    return TaskSpec(
        task_id=task_id,
        title=f"Title for {task_id}",
        description=f"Execute {task_id}",
        assigned_agent=agent,
        dependencies=deps or [],
        expected_output=f"Output for {task_id}",
        completion_criteria=f"Criteria for {task_id}",
    )


def test_valid_mission_plan_dag() -> None:
    plan = MissionPlan(
        mission_objective="Launch SaaS MVP",
        constraints=["Budget <= $5000"],
        assumptions=["B2B focus"],
        tasks=[
            _task("t1", [], AssignedAgent.RESEARCHER),
            _task("t2", ["t1"], AssignedAgent.EXECUTOR),
            _task("t3", ["t1"], AssignedAgent.RESEARCHER),
            _task("t4", ["t2", "t3"], AssignedAgent.EXECUTOR),
        ],
    )
    assert len(plan.tasks) == 4
    payload = plan.model_dump()
    assert payload["tasks"][0]["assigned_agent"] == "researcher"


def test_rejects_duplicate_task_ids() -> None:
    with pytest.raises(ValidationError, match="Duplicate task_id"):
        MissionPlan(
            mission_objective="Test duplicate IDs",
            tasks=[_task("t1"), _task("t1")],
        )


def test_rejects_unknown_dependency() -> None:
    with pytest.raises(ValidationError, match="unknown task_id"):
        MissionPlan(
            mission_objective="Test unknown dep",
            tasks=[_task("t1", ["t99"])],
        )


def test_rejects_self_dependency() -> None:
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        MissionPlan(
            mission_objective="Test self loop",
            tasks=[_task("t1", ["t1"])],
        )


def test_rejects_dependency_cycle() -> None:
    with pytest.raises(ValidationError, match="Dependency cycle"):
        MissionPlan(
            mission_objective="Test cycle",
            tasks=[
                _task("t1", ["t2"]),
                _task("t2", ["t1"]),
            ],
        )
