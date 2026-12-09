"""Research Agent: gathers evidence-backed findings using permitted tools."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent

from core.execution_engine import run_adk_agent
from core.models import TaskSpec, ToolExecutionLog
from tools.research_tools import (
    get_benchmark_record,
    list_available_datasets,
    search_knowledge_base,
)
from utils.config import Settings, get_settings

RESEARCHER_INSTRUCTION = """You are the Research Agent for ORBIT AI.

Your job is to complete research tasks strictly using the provided tools (`list_available_datasets`, `search_knowledge_base`, `get_benchmark_record`).

Rules you MUST follow:
1. Always call `search_knowledge_base` (and/or `list_available_datasets` / `get_benchmark_record`) before answering.
2. NEVER fabricate statistics, studies, quotes, URLs, or numbers.
3. Cite exact dataset sources returned by tools (e.g., `sample_data/benchmarks.json#campus_study_ai` or `sample_data/vendor_pricing.csv#row_2`).
4. If the dataset does not contain a requested metric, explicitly state what is missing rather than guessing.
5. Structure your final response clearly with Key Findings, Evidence & Citations, and Data Gaps (if any).
"""


def build_research_agent(model_name: str | None = None) -> LlmAgent:
    """Construct the Google ADK LlmAgent equipped with grounded research tools."""
    resolved_model = model_name or get_settings().model_name
    return LlmAgent(
        name="research_agent",
        model=resolved_model,
        description="Researches benchmark and vendor data using permitted local dataset tools.",
        instruction=RESEARCHER_INSTRUCTION,
        tools=[list_available_datasets, search_knowledge_base, get_benchmark_record],
    )


def run_research_task_with_logs(
    task: TaskSpec,
    *,
    dependency_outputs: dict[str, str] | None = None,
    feedback: str | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
) -> tuple[str, list[ToolExecutionLog]]:
    """Execute a research TaskSpec through Google ADK and return (findings, tool_logs)."""
    cfg = settings or get_settings()
    agent = build_research_agent(model_name=cfg.model_name)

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
        "Use the research tools and return concise, cited findings."
    )

    kwargs: dict[str, Any] = {"app_name": "orbit_ai_researcher", "settings": cfg}
    if runner_factory is not None:
        kwargs["runner_factory"] = runner_factory

    result = run_adk_agent(agent, prompt, **kwargs)
    tool_logs = [ToolExecutionLog.model_validate(item) for item in result.tool_calls]
    return result.raw_text, tool_logs


def run_research_task(
    task: TaskSpec,
    *,
    dependency_outputs: dict[str, str] | None = None,
    feedback: str | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
) -> str:
    """Execute a research TaskSpec through Google ADK and return cited findings."""
    text, _ = run_research_task_with_logs(
        task,
        dependency_outputs=dependency_outputs,
        feedback=feedback,
        settings=settings,
        runner_factory=runner_factory,
    )
    return text
