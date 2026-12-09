"""Task Manager: resolves DAG dependencies, approval gates, and task statuses."""

from __future__ import annotations

from datetime import datetime, timezone

from core.models import (
    MissionPlan,
    MissionRecord,
    TaskExecutionRecord,
    TaskStatus,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def initialize_task_records(plan: MissionPlan) -> dict[str, TaskExecutionRecord]:
    """Create initial TaskExecutionRecord entries for every TaskSpec in a plan."""
    records: dict[str, TaskExecutionRecord] = {}
    for spec in plan.tasks:
        initial_status = TaskStatus.PENDING
        if not spec.dependencies:
            initial_status = (
                TaskStatus.AWAITING_APPROVAL
                if spec.requires_approval
                else TaskStatus.READY
            )
        records[spec.task_id] = TaskExecutionRecord(spec=spec, status=initial_status)
    return records


def refresh_task_states(mission: MissionRecord) -> list[str]:
    """Recompute READY, AWAITING_APPROVAL, and cascade-FAILED states across the DAG."""
    changed: list[str] = []
    for spec in mission.plan.tasks:
        rec = mission.tasks[spec.task_id]
        if rec.status not in (TaskStatus.PENDING, TaskStatus.RETRYING):
            continue

        dep_records = [mission.tasks[dep_id] for dep_id in spec.dependencies]
        if any(dep.status in (TaskStatus.FAILED, TaskStatus.REJECTED) for dep in dep_records):
            rec.status = TaskStatus.FAILED
            rec.error = "Blocked by failed or rejected upstream dependency."
            rec.updated_at = _now_iso()
            changed.append(spec.task_id)
            continue

        if all(dep.status == TaskStatus.COMPLETED for dep in dep_records):
            if spec.requires_approval and rec.approved is None:
                rec.status = TaskStatus.AWAITING_APPROVAL
            elif rec.approved is False:
                rec.status = TaskStatus.REJECTED
            else:
                rec.status = TaskStatus.READY
            rec.updated_at = _now_iso()
            changed.append(spec.task_id)

    return changed


def get_next_runnable_task(mission: MissionRecord) -> TaskExecutionRecord | None:
    """Return the next READY or RETRYING task in plan order, if any."""
    for spec in mission.plan.tasks:
        rec = mission.tasks[spec.task_id]
        if rec.status in (TaskStatus.READY, TaskStatus.RETRYING):
            return rec
    return None


def get_pending_approvals(mission: MissionRecord) -> list[TaskExecutionRecord]:
    """Return all tasks currently paused awaiting human approval."""
    return [
        mission.tasks[spec.task_id]
        for spec in mission.plan.tasks
        if mission.tasks[spec.task_id].status == TaskStatus.AWAITING_APPROVAL
    ]


def apply_approval_decision(
    mission: MissionRecord,
    task_id: str,
    *,
    approved: bool,
    reason: str = "",
) -> TaskExecutionRecord:
    """Record a human approval/rejection decision for a paused task."""
    if task_id not in mission.tasks:
        raise KeyError(f"Unknown task_id '{task_id}'.")

    rec = mission.tasks[task_id]
    if rec.status != TaskStatus.AWAITING_APPROVAL:
        raise ValueError(f"Task '{task_id}' is not awaiting approval (status={rec.status.value}).")

    rec.approved = approved
    rec.updated_at = _now_iso()
    if approved:
        rec.status = TaskStatus.READY
    else:
        rec.status = TaskStatus.REJECTED
        rec.error = reason.strip() or "Action rejected by user."

    refresh_task_states(mission)
    return rec


def topological_layers(plan: MissionPlan) -> list[list[str]]:
    """Group task_ids into topological depth levels for clean DAG visualization."""
    depths: dict[str, int] = {}

    def _depth(task_id: str) -> int:
        if task_id in depths:
            return depths[task_id]
        spec = next(t for t in plan.tasks if t.task_id == task_id)
        if not spec.dependencies:
            depths[task_id] = 0
        else:
            depths[task_id] = 1 + max(_depth(dep) for dep in spec.dependencies)
        return depths[task_id]

    for spec in plan.tasks:
        _depth(spec.task_id)

    max_layer = max(depths.values(), default=0)
    layers: list[list[str]] = [[] for _ in range(max_layer + 1)]
    for spec in plan.tasks:
        layers[depths[spec.task_id]].append(spec.task_id)
    return layers


def is_task_verified(record: TaskExecutionRecord) -> bool:
    """Return True only if a task passed Evaluator verification."""
    return (
        record.status == TaskStatus.COMPLETED
        and record.evaluation is not None
        and record.evaluation.passed is True
        and record.evaluation.verdict == "PASS"
    )


def compute_overall_mission_status(mission: MissionRecord) -> str:
    """Derive mission-level status from current task execution states."""
    records = list(mission.tasks.values())
    statuses = [rec.status for rec in records]
    if not statuses:
        return "planned"
    if any(s in (TaskStatus.RUNNING, TaskStatus.EVALUATING) for s in statuses):
        return "running"
    if any(s == TaskStatus.AWAITING_APPROVAL for s in statuses) and not any(
        s in (TaskStatus.READY, TaskStatus.RETRYING) for s in statuses
    ):
        return "awaiting_approval"
    if all(is_task_verified(rec) for rec in records):
        return "completed"
    if any(s in (TaskStatus.READY, TaskStatus.RETRYING, TaskStatus.PENDING) for s in statuses):
        return "in_progress"
    if any(s in (TaskStatus.FAILED, TaskStatus.REJECTED) for s in statuses):
        return "completed_with_issues"
    return "planned"
