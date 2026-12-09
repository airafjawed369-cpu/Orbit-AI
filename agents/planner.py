"""Planner Agent: converts natural-language missions into structured task DAGs."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent

from core.execution_engine import AgentExecutionError, run_adk_agent
from core.models import MissionPlan
from utils.config import Settings, get_settings

PLANNER_INSTRUCTION = """You are the Planner Agent for ORBIT AI, an Autonomous Goal Execution Platform.

Your responsibility is to analyze a user's natural-language mission, extract objectives and constraints, and decompose the mission into a clear, executable Directed Acyclic Graph (DAG) of tasks.

Rules you MUST follow:
1. Break the mission into 3 to 7 focused, non-overlapping executable tasks (never exceed 10).
2. Assign sequential snake_case IDs (`task_1`, `task_2`, ...).
3. Assign each task to the most appropriate execution agent:
   - "researcher": gathering evidence, benchmarking, market/technical comparisons, finding constraints or facts using research tools.
   - "executor": deterministic Python/Pandas calculations, budgets, ROI/metrics, schedules, timelines, or generating documents/deliverables.
4. Define explicit `dependencies` using exact `task_id` strings so tasks execute in a valid, cycle-free order (root tasks have `[]`).
5. Every task MUST include a concise `title`, detailed `description`, `assigned_agent`, `dependencies`, concrete `expected_output`, and measurable `completion_criteria`.
6. Set `requires_approval` to `true` ONLY for tasks representing external, irreversible, or high-impact actions (e.g., publishing, sending communications, committing budgets, final external deployment); keep internal research/analysis/drafting as `false`.
7. Never invent research findings or numeric results inside the plan—describe what the assigned agent must retrieve or compute.
"""


def build_planner_agent(model_name: str | None = None) -> LlmAgent:
    """Construct the Google ADK LlmAgent configured for structured MissionPlan output."""
    resolved_model = model_name or get_settings().model_name
    return LlmAgent(
        name="planner_agent",
        model=resolved_model,
        description=(
            "Understands user objectives and constraints and decomposes missions "
            "into a structured task dependency graph."
        ),
        instruction=PLANNER_INSTRUCTION,
        output_schema=MissionPlan,
        output_key="mission_plan",
    )


def _build_planner_prompt(mission: str, context: str | None = None) -> str:
    """Format the mission and optional user constraints into a planner prompt."""
    clean_mission = mission.strip()
    if context and context.strip():
        return (
            f"USER MISSION:\n{clean_mission}\n\n"
            f"ADDITIONAL CONTEXT / CONSTRAINTS:\n{context.strip()}\n\n"
            "Return the structured MissionPlan JSON."
        )
    return (
        f"USER MISSION:\n{clean_mission}\n\n"
        "Return the structured MissionPlan JSON."
    )


def plan_mission(
    mission: str,
    *,
    context: str | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
) -> MissionPlan:
    """Decompose a natural-language mission into a validated MissionPlan DAG."""
    if not mission or not mission.strip():
        raise ValueError("Mission text cannot be empty.")

    cfg = settings or get_settings()
    agent = build_planner_agent(model_name=cfg.model_name)
    prompt = _build_planner_prompt(mission, context=context)

    kwargs: dict[str, Any] = {
        "app_name": "orbit_ai_planner",
        "output_model": MissionPlan,
        "settings": cfg,
    }
    if runner_factory is not None:
        kwargs["runner_factory"] = runner_factory

    result = run_adk_agent(agent, prompt, **kwargs)
    if not isinstance(result.parsed, MissionPlan):
        raise AgentExecutionError("Planner did not return a valid MissionPlan.")
    return result.parsed


def plan_mission_json(
    mission: str,
    *,
    context: str | None = None,
    settings: Settings | None = None,
    runner_factory: Any = None,
    indent: int = 2,
) -> str:
    """Return the planned mission directly as a formatted JSON string."""
    plan = plan_mission(
        mission,
        context=context,
        settings=settings,
        runner_factory=runner_factory,
    )
    return plan.model_dump_json(indent=indent)
