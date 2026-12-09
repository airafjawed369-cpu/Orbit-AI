"""Evaluator Agent: hybrid deterministic + Gemini ADK verification with bounded retries."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any

from google.adk.agents import LlmAgent

from core.execution_engine import AgentExecutionError, run_adk_agent
from core.models import EvaluationResult, TaskSpec, ToolExecutionLog
from utils.config import Settings, get_settings

MAX_EVALUATOR_RETRIES = 2

EVALUATOR_INSTRUCTION = """You are the Evaluator Agent for ORBIT AI.

Your job is to perform qualitative verification of a completed task output against its expected output, completion criteria, and user constraints.

Review checklist:
1. Completeness: Does the output deliver everything requested in `expected_output` and `completion_criteria`?
2. User Constraints: Does the output respect every constraint listed under `USER CONSTRAINTS`?
3. Missing Information: Identify any missing facts, calculations, deliverables, or citations.
4. Grounding: For research tasks, verify dataset sources (e.g. `sample_data/...`) are cited or gaps are explicitly stated rather than invented.
5. Verdict & Corrections:
   - Set `passed = true`, `verdict = "PASS"`, and `score >= 70` ONLY if requirements and constraints are satisfied without fabricated claims.
   - Otherwise set `passed = false`, `verdict = "FAIL"`, list concrete `issues`, `missing_information`, `constraint_violations`, `suggested_corrections`, and actionable `feedback`.
"""

_BUDGET_CAP_RE = re.compile(
    r"(?:budget|cost|spend|cap|under|below|max(?:imum)?|<=)\s*[^$\d]{0,15}\$\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)


def build_evaluator_agent(model_name: str | None = None) -> LlmAgent:
    """Construct the Google ADK LlmAgent configured for structured EvaluationResult."""
    resolved_model = model_name or get_settings().model_name
    return LlmAgent(
        name="evaluator_agent",
        model=resolved_model,
        description="Verifies task outputs using deterministic checks and Gemini qualitative review.",
        instruction=EVALUATOR_INSTRUCTION,
        output_schema=EvaluationResult,
        output_key="evaluation_result",
    )


def _extract_budget_cap(constraints: list[str]) -> float | None:
    caps: list[float] = []
    for item in constraints:
        for match in _BUDGET_CAP_RE.findall(item or ""):
            try:
                caps.append(float(match.replace(",", "")))
            except ValueError:
                continue
    return min(caps) if caps else None


def run_deterministic_checks(
    task: TaskSpec,
    output: str,
    *,
    constraints: list[str] | None = None,
    artifacts: list[str] | None = None,
    tool_executions: list[ToolExecutionLog] | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Run deterministic structural, artifact, numerical, and constraint checks.

    Returns (checks_run, issues, constraint_violations, suggested_corrections).
    """
    checks_run: list[str] = []
    issues: list[str] = []
    constraint_violations: list[str] = []
    corrections: list[str] = []

    clean_output = (output or "").strip()
    checks_run.append("output_presence_check")
    if len(clean_output) < 15:
        issues.append("Task output is empty or too short to satisfy expected deliverables.")
        corrections.append("Re-run the task and produce a complete response addressing expected_output.")

    # Verify recorded artifact paths exist on disk
    if artifacts:
        checks_run.append("artifact_existence_check")
        for art in artifacts:
            if not Path(art).exists():
                issues.append(f"Expected artifact file does not exist on disk: '{art}'.")
                corrections.append(f"Regenerate missing artifact '{art}' using document tools.")

    # Verify recorded deterministic tool outputs & numerical consistency
    budget_cap = _extract_budget_cap(constraints or [])
    for log in tool_executions or []:
        if log.status == "error":
            issues.append(f"Tool '{log.tool_name}' failed: {log.error or 'unknown error'}.")
            corrections.append(f"Fix invalid arguments to '{log.tool_name}' and re-execute.")
            continue

        res = log.result or {}
        if log.tool_name == "calculate_budget" and res.get("status") == "ok":
            checks_run.append("numerical_budget_validation")
            total = float(res.get("total_budget", 0.0))
            allocated = float(res.get("allocated_total", 0.0))
            reserve = float(res.get("unallocated_reserve", 0.0))
            breakdown = res.get("breakdown", [])
            pct_total = sum(float(row.get("percentage", 0.0)) for row in breakdown)

            if pct_total > 100.001:
                issues.append(f"Budget percentages sum to {pct_total:.2f}%, exceeding 100%.")
                corrections.append("Adjust category percentages so their sum is <= 100%.")

            if abs((allocated + reserve) - total) > 0.05:
                issues.append(
                    f"Budget total mismatch: allocated ({allocated}) + reserve ({reserve}) != total ({total})."
                )
                corrections.append("Re-run calculate_budget with consistent percentages.")

            for row in breakdown:
                expected_amt = round(total * float(row.get("percentage", 0.0)) / 100.0, 2)
                actual_amt = float(row.get("amount", row.get("amount_usd", 0.0)))
                if abs(expected_amt - actual_amt) > 0.05:
                    issues.append(
                        f"Budget arithmetic mismatch for '{row.get('category')}': "
                        f"expected {expected_amt}, got {actual_amt}."
                    )
                    corrections.append("Recalculate category amounts deterministically with calculate_budget.")

            if budget_cap is not None and total > budget_cap + 0.01:
                msg = f"Planned budget ${total:,.2f} exceeds user constraint cap of ${budget_cap:,.2f}."
                issues.append(msg)
                constraint_violations.append(msg)
                corrections.append(f"Reduce total_budget to <= ${budget_cap:,.2f} and recompute.")

        elif log.tool_name == "generate_timeline" and res.get("status") == "ok":
            checks_run.append("numerical_timeline_validation")
            milestones = res.get("milestones", [])
            total_days = int(res.get("total_duration_days", 0))
            sum_days = sum(int(m.get("duration_days", 0)) for m in milestones)
            if milestones and sum_days != total_days:
                issues.append(
                    f"Timeline duration mismatch: sum of phases ({sum_days}) != total ({total_days})."
                )
                corrections.append("Recompute sequential milestone dates with generate_timeline.")
            try:
                p_start = datetime.strptime(str(res.get("project_start", "")), "%Y-%m-%d").date()
                p_end = datetime.strptime(str(res.get("project_end", "")), "%Y-%m-%d").date()
                if p_end < p_start:
                    issues.append("Timeline project_end precedes project_start.")
                    corrections.append("Fix start_date and durations in generate_timeline.")
            except ValueError:
                issues.append("Timeline dates are not valid YYYY-MM-DD strings.")
                corrections.append("Provide valid YYYY-MM-DD dates using generate_timeline.")

        elif log.tool_name == "analyze_research" and res.get("status") == "ok":
            checks_run.append("research_audit_validation")
            total_f = int(res.get("total_findings", 0))
            cited_f = int(res.get("cited_findings_count", 0))
            uncited_f = int(res.get("uncited_findings_count", 0))
            if cited_f + uncited_f != total_f:
                issues.append("Research finding counts do not reconcile.")
                corrections.append("Re-run analyze_research with clean findings.")

    return checks_run, issues, constraint_violations, corrections


def evaluate_task_output(
    task: TaskSpec,
    output: str,
    *,
    constraints: list[str] | None = None,
    artifacts: list[str] | None = None,
    tool_executions: list[ToolExecutionLog] | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
) -> EvaluationResult:
    """Evaluate a task using deterministic validation plus Gemini qualitative review."""
    checks_run, det_issues, det_violations, det_corrections = run_deterministic_checks(
        task,
        output,
        constraints=constraints,
        artifacts=artifacts,
        tool_executions=tool_executions,
    )

    if not (output or "").strip():
        return EvaluationResult(
            passed=False,
            verdict="FAIL",
            score=0,
            issues=det_issues,
            missing_information=["Complete task output is missing."],
            constraint_violations=det_violations,
            suggested_corrections=det_corrections,
            deterministic_checks=checks_run,
            feedback="; ".join(det_corrections) or "Produce a valid non-empty output.",
        )

    cfg = settings or get_settings()
    agent = build_evaluator_agent(model_name=cfg.model_name)

    constraints_text = "\n".join(f"- {c}" for c in (constraints or [])) or "- None specified"
    artifacts_text = ", ".join(artifacts or []) or "None"
    checks_summary = (
        f"Checks executed: {', '.join(checks_run)}. "
        f"Deterministic issues: {det_issues or 'None'}."
    )

    prompt = (
        f"TASK ID: {task.task_id}\n"
        f"ASSIGNED AGENT: {task.assigned_agent.value}\n"
        f"DESCRIPTION: {task.description}\n"
        f"EXPECTED OUTPUT: {task.expected_output}\n"
        f"COMPLETION CRITERIA: {task.completion_criteria}\n\n"
        f"USER CONSTRAINTS:\n{constraints_text}\n\n"
        f"RECORDED ARTIFACTS: {artifacts_text}\n"
        f"DETERMINISTIC CHECK SUMMARY: {checks_summary}\n\n"
        f"PRODUCED OUTPUT:\n{output}\n\n"
        "Return the structured EvaluationResult JSON."
    )

    kwargs: dict[str, Any] = {
        "app_name": "orbit_ai_evaluator",
        "output_model": EvaluationResult,
        "settings": cfg,
    }
    if runner_factory is not None:
        kwargs["runner_factory"] = runner_factory

    result = run_adk_agent(agent, prompt, **kwargs)
    if not isinstance(result.parsed, EvaluationResult):
        raise AgentExecutionError("Evaluator did not return a valid EvaluationResult.")

    eval_res = result.parsed
    eval_res.deterministic_checks = checks_run

    # Merge any deterministic failures so numerical/structural errors always FAIL
    if det_issues:
        eval_res.passed = False
        eval_res.score = min(eval_res.score, 45)
        eval_res.issues = list(dict.fromkeys([*det_issues, *eval_res.issues]))
        eval_res.constraint_violations = list(
            dict.fromkeys([*det_violations, *eval_res.constraint_violations])
        )
        eval_res.suggested_corrections = list(
            dict.fromkeys([*det_corrections, *eval_res.suggested_corrections])
        )
        combined_fix = "; ".join(eval_res.suggested_corrections)
        eval_res.feedback = f"{combined_fix}. {eval_res.feedback}".strip()
    elif eval_res.score < 70:
        eval_res.passed = False

    eval_res.verdict = "PASS" if eval_res.passed else "FAIL"
    return eval_res
