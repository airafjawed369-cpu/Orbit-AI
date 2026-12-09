"""Central ORBIT Orchestrator coordinating Planner, Researcher, Executor, and Evaluator."""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any, Callable

from agents.evaluator import MAX_EVALUATOR_RETRIES, evaluate_task_output
from agents.executor import execute_task
from agents.planner import plan_mission
from agents.researcher import run_research_task_with_logs
from core.execution_engine import AgentExecutionError, MissingApiKeyError
from core.models import (
    AssignedAgent,
    FinalReportMetadata,
    MissionPlan,
    MissionRecord,
    TaskExecutionRecord,
    TaskStatus,
)
from core.task_manager import (
    apply_approval_decision,
    compute_overall_mission_status,
    get_next_runnable_task,
    initialize_task_records,
    is_task_verified,
    refresh_task_states,
)
from database.firebase import MissionStore, get_mission_store
from utils.config import Settings, get_settings
from utils.report_generator import generate_mission_pdf

MAX_REPLANS = 1


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(
    mission: MissionRecord,
    message: str,
    *,
    level: str = "info",
    task_id: str | None = None,
    event_type: str = "orchestrator",
    duration_seconds: float | None = None,
) -> None:
    entry: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S"),
        "level": level,
        "event_type": event_type,
        "task_id": task_id,
        "message": message,
    }
    if duration_seconds is not None:
        entry["duration_seconds"] = round(duration_seconds, 3)
    mission.logs.append(entry)
    if event_type in ("task_retry", "evaluation_retry", "task_failed", "replan_created"):
        mission.retry_history.append(entry)


class MissionOrchestrator:
    """Deterministic multi-agent coordinator with bounded loops, retries, replanning, and approvals."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        store: MissionStore | None = None,
        runner_factory: Any = None,
        auto_replan: bool = False,
        max_replans: int = MAX_REPLANS,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store or get_mission_store(self.settings)
        self.runner_factory = runner_factory
        self.auto_replan = auto_replan
        self.max_replans = min(max(0, max_replans), MAX_REPLANS)

    def create_mission(self, raw_mission: str, context: str | None = None) -> MissionRecord:
        """Steps 1–3: Receive mission, invoke Planner Agent, and initialize validated DAG."""
        t0 = time.perf_counter()
        plan = plan_mission(
            raw_mission,
            context=context,
            settings=self.settings,
            runner_factory=self.runner_factory,
        )
        plan_duration = round(time.perf_counter() - t0, 3)

        tasks = initialize_task_records(plan)
        mission = MissionRecord(
            raw_mission=raw_mission.strip(),
            status="planned",
            plan=plan,
            tasks=tasks,
            total_duration_seconds=plan_duration,
        )
        mission.status = compute_overall_mission_status(mission)
        _log(
            mission,
            f"Planner decomposed mission into {len(plan.tasks)} tasks.",
            event_type="plan_created",
            duration_seconds=plan_duration,
        )
        self.store.save_mission(mission)
        return mission

    def approve_or_reject_task(
        self,
        mission: MissionRecord,
        task_id: str,
        *,
        approved: bool,
        reason: str = "",
    ) -> MissionRecord:
        """Apply human-in-the-loop decision and persist updated mission state."""
        apply_approval_decision(mission, task_id, approved=approved, reason=reason)
        verb = "APPROVED" if approved else "REJECTED"
        _log(
            mission,
            f"User {verb} task '{task_id}'.",
            level="info" if approved else "warning",
            task_id=task_id,
            event_type="human_approval",
        )
        mission.status = compute_overall_mission_status(mission)
        self.store.save_mission(mission)
        return mission

    def retry_failed_task(self, mission: MissionRecord, task_id: str) -> MissionRecord:
        """Reset a failed task for a fresh manual retry without discarding completed work."""
        rec = mission.tasks.get(task_id)
        if rec is None:
            raise KeyError(f"Unknown task_id '{task_id}'.")
        rec.status = TaskStatus.READY
        rec.attempts = 0
        rec.error = None
        refresh_task_states(mission)
        mission.status = compute_overall_mission_status(mission)
        _log(
            mission,
            f"User queued manual retry for failed task '{task_id}'.",
            level="info",
            task_id=task_id,
            event_type="task_retry",
        )
        self.store.save_mission(mission)
        return mission

    def replan_failed_task(self, mission: MissionRecord, failed_task_id: str) -> bool:
        """Re-invoke Planner Agent once to recover from a failed task without infinite loops."""
        if mission.replan_count >= self.max_replans:
            return False

        failed_rec = mission.tasks.get(failed_task_id)
        if failed_rec is None:
            return False

        completed_summary = "\n".join(
            f"- {tid} ({rec.spec.title}): COMPLETED"
            for tid, rec in mission.tasks.items()
            if is_task_verified(rec)
        ) or "- None yet"

        replan_context = (
            f"REPLAN REQUEST (attempt {mission.replan_count + 1}/{self.max_replans}):\n"
            f"Task '{failed_task_id}' ({failed_rec.spec.title}) failed with reason: "
            f"{failed_rec.error or 'Verification failure'}.\n"
            f"Already verified completed tasks:\n{completed_summary}\n"
            "Produce an adjusted, simpler fallback MissionPlan to achieve the mission objective."
        )

        t0 = time.perf_counter()
        try:
            new_plan: MissionPlan = plan_mission(
                mission.raw_mission,
                context=replan_context,
                settings=self.settings,
                runner_factory=self.runner_factory,
            )
        except Exception as exc:
            _log(
                mission,
                f"Replanning failed after error on {failed_task_id}: {exc}",
                level="error",
                task_id=failed_task_id,
                event_type="replan_failed",
            )
            self.store.save_mission(mission)
            return False

        replan_duration = round(time.perf_counter() - t0, 3)
        mission.replan_count += 1
        mission.total_duration_seconds = round(mission.total_duration_seconds + replan_duration, 3)

        # Preserve verified completed tasks from prior plan when IDs match; initialize new tasks cleanly
        prior_verified: dict[str, TaskExecutionRecord] = {
            tid: rec for tid, rec in mission.tasks.items() if is_task_verified(rec)
        }
        new_records = initialize_task_records(new_plan)
        for tid, rec in prior_verified.items():
            if tid in new_records and new_records[tid].spec.title == rec.spec.title:
                new_records[tid] = rec

        mission.plan = new_plan
        mission.tasks = new_records
        refresh_task_states(mission)
        mission.status = compute_overall_mission_status(mission)
        _log(
            mission,
            f"Replanned mission ({len(new_plan.tasks)} tasks) following failure on {failed_task_id}.",
            level="warning",
            task_id=failed_task_id,
            event_type="replan_created",
            duration_seconds=replan_duration,
        )
        self.store.save_mission(mission)
        return True

    def generate_final_report(self, mission: MissionRecord) -> str | None:
        """Step 11: Generate the final ReportLab PDF mission deliverable safely."""
        try:
            pdf_path = generate_mission_pdf(mission)
            mission.final_report_path = str(pdf_path)
            mission.final_report_metadata = FinalReportMetadata(
                report_path=str(pdf_path),
                filename=pdf_path.name,
                bytes_written=pdf_path.stat().st_size if pdf_path.exists() else 0,
                verified_tasks_count=sum(
                    1 for rec in mission.tasks.values() if is_task_verified(rec)
                ),
                total_tasks_count=len(mission.plan.tasks),
            )
            _log(
                mission,
                f"Generated final PDF deliverable: {pdf_path.name}",
                event_type="report_generated",
            )
            self.store.save_mission(mission)
            return mission.final_report_path
        except Exception as exc:
            _log(
                mission,
                f"PDF report generation failed: {exc}",
                level="warning",
                event_type="report_error",
            )
            self.store.save_mission(mission)
            return None

    def step_mission(self, mission: MissionRecord) -> tuple[MissionRecord, bool]:
        """Steps 4–11 for one runnable task: dispatch, execute, evaluate, retry/replan, report."""
        refresh_task_states(mission)
        next_task = get_next_runnable_task(mission)
        if next_task is None:
            mission.status = compute_overall_mission_status(mission)
            self.store.save_mission(mission)
            return mission, False

        spec = next_task.spec
        feedback = (
            next_task.evaluation.feedback
            if next_task.evaluation and not next_task.evaluation.passed
            else None
        )
        dep_outputs = {
            dep_id: mission.tasks[dep_id].output
            for dep_id in spec.dependencies
            if dep_id in mission.tasks
            and is_task_verified(mission.tasks[dep_id])
            and mission.tasks[dep_id].output
        }

        task_start_perf = time.perf_counter()
        if next_task.started_at is None:
            next_task.started_at = _now_iso()
        next_task.status = TaskStatus.RUNNING
        next_task.attempts += 1
        next_task.error = None
        mission.status = "running"
        _log(
            mission,
            f"Dispatching {spec.task_id} ({spec.title}) to {spec.assigned_agent.value} [attempt {next_task.attempts}].",
            task_id=spec.task_id,
            event_type="task_dispatched",
        )
        self.store.save_mission(mission)

        effective_max_retries = min(self.settings.max_retries, MAX_EVALUATOR_RETRIES)

        try:
            if spec.assigned_agent == AssignedAgent.RESEARCHER:
                output, tool_logs = run_research_task_with_logs(
                    spec,
                    dependency_outputs=dep_outputs,
                    feedback=feedback,
                    settings=self.settings,
                    runner_factory=self.runner_factory,
                )
                artifacts: list[str] = []
                next_task.tool_executions = tool_logs
                if tool_logs:
                    _log(
                        mission,
                        f"Recorded {len(tool_logs)} research tool call(s) on {spec.task_id}.",
                        task_id=spec.task_id,
                        event_type="tools_recorded",
                    )
            else:
                exec_res = execute_task(
                    spec,
                    dependency_outputs=dep_outputs,
                    feedback=feedback,
                    settings=self.settings,
                    runner_factory=self.runner_factory,
                )
                output = exec_res.summary
                artifacts = exec_res.artifacts
                next_task.tool_executions = exec_res.tool_executions
                if exec_res.tool_executions:
                    _log(
                        mission,
                        f"Recorded {len(exec_res.tool_executions)} tool call(s) on {spec.task_id}.",
                        task_id=spec.task_id,
                        event_type="tools_recorded",
                    )
            next_task.output = output
            for art in artifacts:
                if art not in next_task.artifacts:
                    next_task.artifacts.append(art)
        except MissingApiKeyError:
            raise
        except (AgentExecutionError, Exception) as exc:
            elapsed = round(time.perf_counter() - task_start_perf, 3)
            next_task.duration_seconds = round((next_task.duration_seconds or 0.0) + elapsed, 3)
            mission.total_duration_seconds = round(mission.total_duration_seconds + elapsed, 3)
            next_task.error = str(exc)

            if next_task.attempts <= effective_max_retries:
                next_task.status = TaskStatus.RETRYING
                _log(
                    mission,
                    f"Execution error on {spec.task_id}; queued retry ({exc}).",
                    level="warning",
                    task_id=spec.task_id,
                    event_type="task_retry",
                    duration_seconds=elapsed,
                )
            else:
                next_task.status = TaskStatus.FAILED
                next_task.completed_at = _now_iso()
                _log(
                    mission,
                    f"Task {spec.task_id} failed after {next_task.attempts} attempts: {exc}",
                    level="error",
                    task_id=spec.task_id,
                    event_type="task_failed",
                    duration_seconds=elapsed,
                )
                if self.auto_replan and self.replan_failed_task(mission, spec.task_id):
                    return mission, True

            refresh_task_states(mission)
            mission.status = compute_overall_mission_status(mission)
            self.store.save_mission(mission)
            return mission, True

        # Step 8: Evaluation phase (maximum of 2 retries per task; never mark unverified tasks completed)
        next_task.status = TaskStatus.EVALUATING
        _log(
            mission,
            f"Evaluator reviewing {spec.task_id} output.",
            task_id=spec.task_id,
            event_type="evaluation_started",
        )
        try:
            eval_res = evaluate_task_output(
                spec,
                next_task.output,
                constraints=mission.plan.constraints,
                artifacts=next_task.artifacts,
                tool_executions=next_task.tool_executions,
                settings=self.settings,
                runner_factory=self.runner_factory,
            )
            elapsed = round(time.perf_counter() - task_start_perf, 3)
            next_task.duration_seconds = round((next_task.duration_seconds or 0.0) + elapsed, 3)
            mission.total_duration_seconds = round(mission.total_duration_seconds + elapsed, 3)
            next_task.evaluation = eval_res

            if eval_res.passed and eval_res.verdict == "PASS":
                next_task.status = TaskStatus.COMPLETED
                next_task.completed_at = _now_iso()
                _log(
                    mission,
                    f"Task {spec.task_id} {eval_res.verdict} ({eval_res.score}/100): {eval_res.feedback}",
                    task_id=spec.task_id,
                    event_type="task_completed",
                    duration_seconds=elapsed,
                )
            elif next_task.attempts <= effective_max_retries:
                next_task.status = TaskStatus.RETRYING
                correction_hint = (
                    "; ".join(eval_res.suggested_corrections)
                    if eval_res.suggested_corrections
                    else eval_res.feedback
                )
                _log(
                    mission,
                    f"Task {spec.task_id} {eval_res.verdict} ({eval_res.score}/100) — "
                    f"retry {next_task.attempts}/{effective_max_retries}: {correction_hint}",
                    level="warning",
                    task_id=spec.task_id,
                    event_type="task_retry",
                    duration_seconds=elapsed,
                )
            else:
                next_task.status = TaskStatus.FAILED
                next_task.completed_at = _now_iso()
                next_task.error = f"Failed evaluation after {effective_max_retries} retries: {eval_res.feedback}"
                _log(
                    mission,
                    f"Task {spec.task_id} {eval_res.verdict} after max retries ({eval_res.score}/100).",
                    level="error",
                    task_id=spec.task_id,
                    event_type="task_failed",
                    duration_seconds=elapsed,
                )
                if self.auto_replan and self.replan_failed_task(mission, spec.task_id):
                    return mission, True
        except Exception as exc:
            elapsed = round(time.perf_counter() - task_start_perf, 3)
            next_task.duration_seconds = round((next_task.duration_seconds or 0.0) + elapsed, 3)
            mission.total_duration_seconds = round(mission.total_duration_seconds + elapsed, 3)
            next_task.error = f"Evaluator error: {exc}"

            if next_task.attempts <= effective_max_retries:
                next_task.status = TaskStatus.RETRYING
                _log(
                    mission,
                    f"Evaluator error on {spec.task_id}; retrying ({exc}).",
                    level="warning",
                    task_id=spec.task_id,
                    event_type="evaluation_retry",
                    duration_seconds=elapsed,
                )
            else:
                next_task.status = TaskStatus.FAILED
                next_task.completed_at = _now_iso()
                _log(
                    mission,
                    f"Evaluator failed on {spec.task_id}: {exc}",
                    level="error",
                    task_id=spec.task_id,
                    event_type="evaluation_failed",
                    duration_seconds=elapsed,
                )

        refresh_task_states(mission)
        mission.status = compute_overall_mission_status(mission)
        if mission.status in ("completed", "completed_with_issues"):
            self.generate_final_report(mission)
        else:
            self.store.save_mission(mission)
        return mission, True

    def run_until_pause(
        self,
        mission: MissionRecord,
        on_update: Callable[[MissionRecord], None] | None = None,
    ) -> MissionRecord:
        """Advance tasks up to max_steps until complete or paused for approval."""
        steps = 0
        while steps < self.settings.max_steps:
            mission, progressed = self.step_mission(mission)
            if on_update is not None:
                on_update(mission)
            if not progressed:
                break
            steps += 1
            # Gentle pacing on live API runs to stay within Gemini Free Tier 15 RPM
            if self.runner_factory is None:
                time.sleep(1.5)

        if steps >= self.settings.max_steps and mission.status in ("in_progress", "running"):
            _log(
                mission,
                f"Execution halted at safety cap ({self.settings.max_steps} steps).",
                level="warning",
                event_type="step_limit_reached",
            )
            mission.status = "stopped_step_limit"
            self.generate_final_report(mission)
            if on_update is not None:
                on_update(mission)

        return mission

    def execute_mission(
        self,
        raw_mission: str,
        *,
        context: str | None = None,
        on_update: Callable[[MissionRecord], None] | None = None,
    ) -> MissionRecord:
        """Execute full Steps 1–11 mission pipeline from natural-language input to report."""
        mission = self.create_mission(raw_mission, context=context)
        if on_update is not None:
            on_update(mission)
        return self.run_until_pause(mission, on_update=on_update)


def run_orbit_mission(
    raw_mission: str,
    *,
    context: str | None = None,
    settings: Settings | None = None,
    store: MissionStore | None = None,
    runner_factory: Any = None,
    auto_replan: bool = False,
) -> MissionRecord:
    """Functional entrypoint to run a complete ORBIT AI mission end-to-end."""
    orchestrator = MissionOrchestrator(
        settings=settings,
        store=store,
        runner_factory=runner_factory,
        auto_replan=auto_replan,
    )
    return orchestrator.execute_mission(raw_mission, context=context)
