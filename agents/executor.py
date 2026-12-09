"""Executor Agent: performs deterministic Python calculations, schedules, and documents."""

from __future__ import annotations

import re
from typing import Any

from google.adk.agents import LlmAgent

from core.execution_engine import run_adk_agent
from core.models import ExecutorResult, TaskSpec, ToolExecutionLog
from tools.calculation_tools import (
    analyze_research,
    calculate_budget,
    generate_timeline,
)
from tools.document_tools import create_task_checklist, generate_document
from utils.config import Settings, get_settings

EXECUTOR_INSTRUCTION = """You are the Executor Agent for ORBIT AI.

Your job is to execute assigned tasks strictly using your deterministic Python tools:
1. `calculate_budget(total_budget, categories, percentages, currency)` — exact budget allocations.
2. `generate_timeline(start_date, task_names, duration_days)` — sequential milestone dates.
3. `create_task_checklist(filename, title, items, owners, priorities)` — actionable task checklists saved in outputs/.
4. `generate_document(filename, title, sections, doc_format)` — structured Markdown/text reports saved in outputs/.
5. `analyze_research(findings, metric_labels, metric_values)` — deterministic audit and statistics over research findings.

Rules you MUST follow:
1. NEVER perform mental math or invent calculation results. Always call the matching Python tool.
2. Inspect every tool response for `"status": "error"`. If a tool returns an input validation error, fix the arguments and retry once, or report the error clearly without inventing values.
3. When a file artifact is created, report the exact `artifact_path` returned by the tool.
4. Keep your final response clear, structured, and strictly grounded in the recorded tool outputs.
"""

_ARTIFACT_RE = re.compile(r"outputs[\\/][a-zA-Z0-9_.-]+\.(?:md|txt|csv|pdf)")


def _handle_tool_error(
    tool: Any,
    args: dict[str, Any],
    tool_context: Any,
    error: Exception,
) -> dict[str, Any]:
    """Return a structured error dict to ADK if a tool raises an unexpected exception."""
    return {
        "status": "error",
        "tool": getattr(tool, "name", str(tool)),
        "error": str(error),
    }


def build_executor_agent(model_name: str | None = None) -> LlmAgent:
    """Construct the Google ADK LlmAgent equipped with the 5 deterministic Python tools."""
    resolved_model = model_name or get_settings().model_name
    return LlmAgent(
        name="executor_agent",
        model=resolved_model,
        description=(
            "Performs deterministic Python calculations, timelines, checklists, "
            "research analysis, and document generation."
        ),
        instruction=EXECUTOR_INSTRUCTION,
        tools=[
            calculate_budget,
            generate_timeline,
            create_task_checklist,
            generate_document,
            analyze_research,
        ],
        on_tool_error_callback=_handle_tool_error,
    )


def _extract_artifacts(text: str, tool_logs: list[ToolExecutionLog]) -> list[str]:
    found: list[str] = []
    for log in tool_logs:
        art = log.result.get("artifact_path")
        if isinstance(art, str) and art.strip():
            norm = art.strip().replace("\\", "/")
            if norm not in found:
                found.append(norm)

    for match in _ARTIFACT_RE.findall(text or ""):
        norm = match.replace("\\", "/")
        if norm not in found:
            found.append(norm)
    return found


def execute_task(
    task: TaskSpec,
    *,
    dependency_outputs: dict[str, str] | None = None,
    feedback: str | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
) -> ExecutorResult:
    """Execute a TaskSpec via Google ADK and return a structured ExecutorResult."""
    cfg = settings or get_settings()
    agent = build_executor_agent(model_name=cfg.model_name)

    dep_block = ""
    if dependency_outputs:
        joined = "\n\n".join(
            f"[{dep_id} output]:\n{out}" for dep_id, out in dependency_outputs.items()
        )
        dep_block = f"\n\nUPSTREAM DEPENDENCY CONTEXT:\n{joined}"

    retry_block = ""
    if feedback:
        retry_block = f"\n\nEVALUATOR REVISION FEEDBACK (address these gaps):\n{feedback}"

    prompt = (
        f"TASK ID: {task.task_id}\n"
        f"TITLE: {task.title}\n"
        f"DESCRIPTION: {task.description}\n"
        f"EXPECTED OUTPUT: {task.expected_output}\n"
        f"COMPLETION CRITERIA: {task.completion_criteria}"
        f"{dep_block}{retry_block}\n\n"
        "Invoke the appropriate deterministic Python tools and summarize the verified results."
    )

    kwargs: dict[str, Any] = {"app_name": "orbit_ai_executor", "settings": cfg}
    if runner_factory is not None:
        kwargs["runner_factory"] = runner_factory

    run_res = run_adk_agent(agent, prompt, **kwargs)

    tool_logs = [ToolExecutionLog.model_validate(item) for item in run_res.tool_calls]
    errors = [log.error for log in tool_logs if log.status == "error" and log.error]
    artifacts = _extract_artifacts(run_res.raw_text, tool_logs)

    overall_status = "ok"
    if errors and not any(log.status == "ok" for log in tool_logs):
        overall_status = "error"
    elif errors:
        overall_status = "partial_error"

    return ExecutorResult(
        task_id=task.task_id,
        status=overall_status,
        summary=run_res.raw_text,
        tool_executions=tool_logs,
        artifacts=artifacts,
        errors=errors,
    )


def run_executor_task(
    task: TaskSpec,
    *,
    dependency_outputs: dict[str, str] | None = None,
    feedback: str | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
) -> tuple[str, list[str]]:
    """Execute an executor TaskSpec and return (summary_text, artifact_paths)."""
    res = execute_task(
        task,
        dependency_outputs=dependency_outputs,
        feedback=feedback,
        settings=settings,
        runner_factory=runner_factory,
    )
    return res.summary, res.artifacts
