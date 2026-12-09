"""ORBIT AI – Autonomous Goal Execution Platform (Streamlit Operations Dashboard).

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from core.execution_engine import AgentExecutionError, MissingApiKeyError
from core.models import AssignedAgent, MissionRecord, TaskStatus
from core.orchestrator import MissionOrchestrator
from core.task_manager import (
    get_next_runnable_task,
    get_pending_approvals,
    is_task_verified,
)
from database.firebase import get_mission_store
from utils.config import Settings, get_settings
from utils.dag_chart import (
    build_execution_timeline_figure,
    build_mission_dag_figure,
)
from utils.report_generator import generate_mission_markdown, generate_mission_pdf
from utils.ui_theme import inject_orbit_styles, render_kpi_card, status_badge_html

PAGES = [
    "COMMAND CENTER",
    "MISSION PLANNER",
    "LIVE OPERATIONS",
    "VERIFICATION",
    "MISSION REPORT",
]

SAMPLE_PROMPTS = {
    "Campus AI Study Launch": (
        "Plan a 4-week MVP launch for a campus AI study assistant with a $2,000 budget. "
        "Research student pain points from benchmarks, calculate budget allocation, "
        "generate a 4-week timeline, create a launch checklist, and prepare an outreach brief requiring approval."
    ),
    "Serverless Cloud Cost Plan": (
        "Design a low-cost serverless deployment plan for an AI web platform under $50/month. "
        "Research cloud and LLM vendor pricing, run deterministic cost calculations, and generate an architecture document."
    ),
    "Hackathon Prototype Sprint": (
        "Coordinate a 3-day hackathon build for an autonomous goal execution app. "
        "Research risk control guidelines, build a day-by-day schedule, and create a sprint checklist."
    ),
}


def _make_orchestrator(settings: Settings, auto_replan: bool = False) -> MissionOrchestrator:
    store = get_mission_store(settings)
    return MissionOrchestrator(settings=settings, store=store, auto_replan=auto_replan)


def _render_sidebar(settings: Settings) -> str:
    store = get_mission_store(settings)
    with st.sidebar:
        st.markdown(
            "<h2 class='orbit-brand' style='margin-bottom:0;color:#38BDF8;'>🛰️ ORBIT AI</h2>"
            "<p style='color:#94A3B8;font-size:0.8rem;margin-top:2px;'>Autonomous Goal Execution</p>",
            unsafe_allow_html=True,
        )

        if "nav_page" not in st.session_state:
            st.session_state["nav_page"] = PAGES[0]

        page = st.radio(
            "Navigation",
            PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.caption("SYSTEM TELEMETRY")
        st.write(f"**Model:** `{settings.model_name}`")
        st.write(f"**Storage:** `{store.backend_name}`")
        if getattr(store, "last_error", None):
            st.warning(store.last_error)
        st.write(f"**Caps:** `{settings.max_steps}` steps | `{settings.max_retries}` retries")

        if settings.google_api_key:
            st.success("Gemini API Key: Configured")
        else:
            st.error("Gemini API Key missing — add `GOOGLE_API_KEY` to `.env`")

        st.divider()
        st.caption("MISSION HISTORY")
        history = store.list_missions(limit=15)
        if not history:
            st.caption("No saved missions yet.")
        else:
            for item in history:
                label = f"{item.mission_id} • {item.status}"
                if st.button(label, key=f"hist_{item.mission_id}", use_container_width=True):
                    st.session_state["active_mission"] = item
                    st.rerun()

    return page


def _render_hero_header(page_title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="orbit-hero">
            <div style="font-size:0.75rem;letter-spacing:0.12em;color:#38BDF8;font-weight:600;">
                ORBIT AI // OPERATIONS CONSOLE
            </div>
            <h1 style="margin:0.15rem 0 0.25rem 0;color:#F8FAFC;font-size:1.85rem;">
                {escape(page_title)}
            </h1>
            <p style="margin:0;color:#CBD5E1;font-size:0.95rem;">{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_no_mission_notice() -> None:
    st.markdown(
        """
        <div class="orbit-card">
            <h4 style="margin:0 0 0.35rem 0;color:#38BDF8;">No Active Mission Loaded</h4>
            <p style="margin:0;color:#CBD5E1;">
                Launch a mission from <b>COMMAND CENTER</b> or select a saved mission from the sidebar history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _go_to_page(target_page: str) -> None:
    st.session_state["nav_page"] = target_page


def _render_command_center(settings: Settings) -> None:
    _render_hero_header(
        "Command Center",
        "Submit a natural-language mission and constraints to initialize the Google ADK multi-agent pipeline.",
    )

    if "mission_draft" not in st.session_state:
        st.session_state["mission_draft"] = SAMPLE_PROMPTS["Campus AI Study Launch"]
    if "constraints_draft" not in st.session_state:
        st.session_state["constraints_draft"] = (
            "Strict $2,000 budget cap; 4-week timeline; require approval for external actions."
        )

    st.caption("QUICK MISSION TEMPLATES (prefills input only)")
    cols = st.columns(len(SAMPLE_PROMPTS))
    for col, (label, prompt_text) in zip(cols, SAMPLE_PROMPTS.items()):
        if col.button(label, use_container_width=True):
            st.session_state["mission_draft"] = prompt_text
            st.rerun()

    with st.form("command_center_form"):
        mission_input = st.text_area(
            "Mission Objective",
            value=st.session_state["mission_draft"],
            height=120,
            placeholder="Describe the objective ORBIT AI should plan, execute, and verify...",
        )
        constraints_input = st.text_area(
            "Mission Constraints",
            value=st.session_state["constraints_draft"],
            height=75,
            placeholder="Budget limits, deadlines, required citations, approval rules...",
        )
        auto_replan = st.checkbox(
            "Enable bounded auto-replan on task failure (max 1 replan)",
            value=False,
        )
        start_clicked = st.form_submit_button("Start Mission", type="primary", use_container_width=True)

    if start_clicked:
        if not mission_input.strip():
            st.error("Mission objective cannot be empty.")
            return

        st.session_state["mission_draft"] = mission_input
        st.session_state["constraints_draft"] = constraints_input
        st.session_state["auto_replan"] = auto_replan

        orch = _make_orchestrator(settings, auto_replan=auto_replan)
        try:
            with st.status("Initializing ORBIT AI Orchestrator...", expanded=True) as status_box:
                status_box.write("Planner Agent decomposing mission into a validated DAG...")
                mission = orch.create_mission(
                    mission_input,
                    context=constraints_input.strip() or None,
                )
                status_box.write(
                    f"Planned {len(mission.plan.tasks)} tasks in {mission.total_duration_seconds:.2f}s. "
                    "Executing ready tasks..."
                )

                def _on_step(updated: MissionRecord) -> None:
                    if updated.logs:
                        latest = updated.logs[-1]
                        status_box.write(f"[{latest['timestamp']}] {latest['message']}")

                mission = orch.run_until_pause(mission, on_update=_on_step)
                status_box.update(
                    label=f"Mission {mission.mission_id} reached status: {mission.status}",
                    state="complete",
                )

            st.session_state["active_mission"] = mission
            st.success(f"Mission `{mission.mission_id}` processed (`{mission.status}`).")
        except MissingApiKeyError as exc:
            st.error(str(exc))
        except AgentExecutionError as exc:
            st.error(f"Agent execution failed: {exc}")
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")

    active: MissionRecord | None = st.session_state.get("active_mission")
    if active is not None:
        st.divider()
        c1, c2, c3, c4 = st.columns(4)
        verified_count = sum(1 for r in active.tasks.values() if is_task_verified(r))
        with c1:
            render_kpi_card("Active Mission", active.mission_id, "#38BDF8")
        with c2:
            render_kpi_card("Status", active.status.replace("_", " ").upper(), "#8B5CF6")
        with c3:
            render_kpi_card("Verified Tasks", f"{verified_count} / {len(active.plan.tasks)}", "#10B981")
        with c4:
            render_kpi_card("Total Duration", f"{active.total_duration_seconds:.2f}s", "#38BDF8")

        if active.status == "awaiting_approval":
            st.warning("Human approval is required before remaining tasks can execute.")
            st.button(
                "Go to Verification & Approval Controls",
                type="primary",
                on_click=_go_to_page,
                args=("VERIFICATION",),
            )
        else:
            j1, j2 = st.columns(2)
            j1.button(
                "Inspect Live Operations",
                on_click=_go_to_page,
                args=("LIVE OPERATIONS",),
                use_container_width=True,
            )
            j2.button(
                "Open Mission Report",
                on_click=_go_to_page,
                args=("MISSION REPORT",),
                use_container_width=True,
            )


def _render_mission_planner(mission: MissionRecord | None) -> None:
    _render_hero_header(
        "Mission Planner",
        "Inspect the Planner Agent's structured task decomposition, dependency graph, and agent assignments.",
    )
    if mission is None:
        _render_no_mission_notice()
        return

    st.markdown(
        f"""
        <div class="orbit-card">
            <div class="orbit-kpi-label">Mission Objective</div>
            <div style="color:#F8FAFC;font-size:1.05rem;font-weight:500;">{escape(mission.plan.mission_objective)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_con, c_assump = st.columns(2)
    with c_con:
        st.markdown("**Extracted Constraints**")
        if mission.plan.constraints:
            for item in mission.plan.constraints:
                st.markdown(f"- {item}")
        else:
            st.caption("None specified.")
    with c_assump:
        st.markdown("**Planner Assumptions**")
        if mission.plan.assumptions:
            for item in mission.plan.assumptions:
                st.markdown(f"- {item}")
        else:
            st.caption("None specified.")

    st.subheader("Task Dependency Graph (DAG)")
    st.plotly_chart(build_mission_dag_figure(mission), use_container_width=True)

    st.subheader("Generated Tasks & Dependencies")
    rows = []
    for spec in mission.plan.tasks:
        rec = mission.tasks.get(spec.task_id)
        rows.append(
            {
                "Task ID": spec.task_id,
                "Title": spec.title,
                "Assigned Agent": spec.assigned_agent.value,
                "Dependencies": ", ".join(spec.dependencies) if spec.dependencies else "None",
                "Approval Gate": "Yes" if spec.requires_approval else "No",
                "Current Status": rec.status.value if rec else TaskStatus.PENDING.value,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    for spec in mission.plan.tasks:
        rec = mission.tasks.get(spec.task_id)
        status = rec.status if rec else TaskStatus.PENDING
        deps = ", ".join(spec.dependencies) if spec.dependencies else "None"
        gate = " • APPROVAL REQUIRED" if spec.requires_approval else ""
        st.markdown(
            f"""
            <div class="orbit-card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                    <strong style="color:#F8FAFC;font-size:1rem;">{escape(spec.task_id)} — {escape(spec.title)}</strong>
                    {status_badge_html(status)}
                </div>
                <div style="color:#38BDF8;font-size:0.82rem;margin-bottom:0.4rem;">
                    Agent: <b>{escape(spec.assigned_agent.value.upper())}</b> &nbsp;|&nbsp;
                    Dependencies: <b>{escape(deps)}</b>{escape(gate)}
                </div>
                <div style="color:#CBD5E1;font-size:0.9rem;margin-bottom:0.35rem;">{escape(spec.description)}</div>
                <div style="color:#94A3B8;font-size:0.82rem;">
                    <b>Expected Output:</b> {escape(spec.expected_output)}<br/>
                    <b>Completion Criteria:</b> {escape(spec.completion_criteria)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _derive_agent_activity(mission: MissionRecord) -> list[dict[str, str]]:
    """Derive actual agent activity strictly from recorded logs and task states."""
    agent_states: dict[str, dict[str, str]] = {
        "Planner": {"Agent": "Planner Agent", "State": "Idle", "Last Event": "—"},
        "Researcher": {"Agent": "Research Agent", "State": "Idle", "Last Event": "—"},
        "Executor": {"Agent": "Executor Agent", "State": "Idle", "Last Event": "—"},
        "Evaluator": {"Agent": "Evaluator Agent", "State": "Idle", "Last Event": "—"},
    }

    for entry in mission.logs:
        ev = entry.get("event_type", "")
        msg = str(entry.get("message", ""))
        ts = str(entry.get("timestamp", ""))
        if ev in ("plan_created", "replan_created", "replan_failed"):
            agent_states["Planner"]["State"] = "Completed" if ev != "replan_failed" else "Error"
            agent_states["Planner"]["Last Event"] = f"[{ts}] {msg}"
        elif ev in ("evaluation_started", "evaluation_retry", "evaluation_failed", "task_completed"):
            agent_states["Evaluator"]["State"] = "Active" if ev == "evaluation_started" else "Verified"
            agent_states["Evaluator"]["Last Event"] = f"[{ts}] {msg}"

    for spec in mission.plan.tasks:
        rec = mission.tasks.get(spec.task_id)
        if rec is None:
            continue
        key = "Researcher" if spec.assigned_agent == AssignedAgent.RESEARCHER else "Executor"
        if rec.status == TaskStatus.RUNNING:
            agent_states[key]["State"] = f"Running {spec.task_id}"
        elif rec.attempts > 0 and agent_states[key]["State"] == "Idle":
            agent_states[key]["State"] = f"Executed ({rec.status.value})"

        task_logs = [l for l in mission.logs if l.get("task_id") == spec.task_id]
        if task_logs:
            last = task_logs[-1]
            agent_states[key]["Last Event"] = f"[{last.get('timestamp', '')}] {last.get('message', '')}"

    return list(agent_states.values())


def _render_live_operations(mission: MissionRecord | None, settings: Settings) -> None:
    _render_hero_header(
        "Live Operations",
        "Real-time agent activity, active task controls, measured execution timeline, and recorded Python tool outputs.",
    )
    if mission is None:
        _render_no_mission_notice()
        return

    auto_replan = bool(st.session_state.get("auto_replan", False))
    next_runnable = get_next_runnable_task(mission)
    pending_approvals = get_pending_approvals(mission)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Mission Status", mission.status.replace("_", " ").upper(), "#38BDF8")
    with c2:
        current_label = next_runnable.spec.task_id if next_runnable else (
            pending_approvals[0].spec.task_id if pending_approvals else "None"
        )
        render_kpi_card("Current Task", current_label, "#8B5CF6")
    with c3:
        render_kpi_card("Measured Duration", f"{mission.total_duration_seconds:.2f}s", "#10B981")
    with c4:
        tool_count = sum(len(r.tool_executions) for r in mission.tasks.values())
        render_kpi_card("Recorded Tool Calls", str(tool_count), "#38BDF8")

    # Real backend execution controls
    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        if st.button(
            "Step Next Ready Task",
            disabled=(next_runnable is None),
            type="primary",
            use_container_width=True,
        ):
            orch = _make_orchestrator(settings, auto_replan=auto_replan)
            try:
                with st.spinner(f"Executing {next_runnable.spec.task_id}..."):
                    updated, _ = orch.step_mission(mission)
                st.session_state["active_mission"] = updated
                st.rerun()
            except Exception as exc:
                st.error(f"Step execution error: {exc}")
    with ctrl2:
        if st.button(
            "Run All Ready Tasks Until Pause",
            disabled=(next_runnable is None),
            use_container_width=True,
        ):
            orch = _make_orchestrator(settings, auto_replan=auto_replan)
            try:
                with st.spinner("Running orchestrator pipeline..."):
                    updated = orch.run_until_pause(mission)
                st.session_state["active_mission"] = updated
                st.rerun()
            except Exception as exc:
                st.error(f"Pipeline execution error: {exc}")

    # Current task & Agent activity
    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        st.subheader("Agent Activity")
        st.dataframe(
            pd.DataFrame(_derive_agent_activity(mission)),
            use_container_width=True,
            hide_index=True,
        )
    with col_right:
        st.subheader("Current Task Focus")
        focus_rec = next_runnable or (pending_approvals[0] if pending_approvals else None)
        if focus_rec is not None:
            st.markdown(
                f"""
                <div class="orbit-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="color:#F8FAFC;">{escape(focus_rec.spec.task_id)}: {escape(focus_rec.spec.title)}</strong>
                        {status_badge_html(focus_rec.status)}
                    </div>
                    <p style="color:#CBD5E1;margin:0.5rem 0 0.25rem 0;">{escape(focus_rec.spec.description)}</p>
                    <div style="color:#94A3B8;font-size:0.82rem;">
                        Assigned Agent: <b>{escape(focus_rec.spec.assigned_agent.value)}</b> |
                        Attempts: <b>{focus_rec.attempts}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("No task is currently queued or awaiting execution.")

    st.subheader("Execution Timeline (Measured Task Durations)")
    st.plotly_chart(build_execution_timeline_figure(mission), use_container_width=True)

    st.subheader("Task Statuses & Recorded Tool Call Results")
    for spec in mission.plan.tasks:
        rec = mission.tasks.get(spec.task_id)
        status = rec.status if rec else TaskStatus.PENDING
        dur_str = f"{rec.duration_seconds:.2f}s" if rec and rec.duration_seconds is not None else "—"
        with st.expander(
            f"{spec.task_id}: {spec.title} [{status.value.upper()}] • {dur_str}",
            expanded=(status in (TaskStatus.RUNNING, TaskStatus.RETRYING, TaskStatus.AWAITING_APPROVAL)),
        ):
            st.markdown(status_badge_html(status), unsafe_allow_html=True)
            st.write(f"**Agent:** `{spec.assigned_agent.value}` | **Attempts:** `{rec.attempts if rec else 0}` | **Duration:** `{dur_str}`")
            if rec and rec.output:
                st.markdown("**Execution Output:**")
                st.markdown(rec.output)
            if rec and rec.tool_executions:
                st.markdown("**Tool Call Results:**")
                for tool_log in rec.tool_executions:
                    st.json(tool_log.model_dump(mode="json"))
            if rec and rec.error:
                st.error(rec.error)

    st.subheader("Execution Event Log")
    if mission.logs:
        st.dataframe(pd.DataFrame(mission.logs), use_container_width=True, hide_index=True)
    else:
        st.caption("No events logged yet.")


def _render_verification_page(mission: MissionRecord | None, settings: Settings) -> None:
    _render_hero_header(
        "Verification & Control",
        "Deterministic + Gemini Evaluator verdicts, failed tasks, retry audit trail, and human approval gates.",
    )
    if mission is None:
        _render_no_mission_notice()
        return

    auto_replan = bool(st.session_state.get("auto_replan", False))
    pending_approvals = get_pending_approvals(mission)

    st.subheader("Human Approval Controls")
    if not pending_approvals:
        st.caption("No tasks are currently paused awaiting human approval.")
    else:
        for rec in pending_approvals:
            with st.container(border=True):
                st.markdown(f"**Approval Required — `{rec.spec.task_id}`: {rec.spec.title}**")
                st.write(rec.spec.description)
                st.caption(f"Expected Output: {rec.spec.expected_output}")
                reason = st.text_input(
                    "Decision note / rejection reason",
                    key=f"verify_reason_{mission.mission_id}_{rec.spec.task_id}",
                )
                c_app, c_rej = st.columns(2)
                if c_app.button(
                    f"Approve & Resume ({rec.spec.task_id})",
                    type="primary",
                    key=f"verify_app_{mission.mission_id}_{rec.spec.task_id}",
                    use_container_width=True,
                ):
                    orch = _make_orchestrator(settings, auto_replan=auto_replan)
                    updated = orch.approve_or_reject_task(
                        mission, rec.spec.task_id, approved=True, reason=reason
                    )
                    with st.spinner("Resuming pipeline..."):
                        updated = orch.run_until_pause(updated)
                    st.session_state["active_mission"] = updated
                    st.rerun()
                if c_rej.button(
                    f"Reject ({rec.spec.task_id})",
                    key=f"verify_rej_{mission.mission_id}_{rec.spec.task_id}",
                    use_container_width=True,
                ):
                    orch = _make_orchestrator(settings, auto_replan=auto_replan)
                    updated = orch.approve_or_reject_task(
                        mission, rec.spec.task_id, approved=False, reason=reason
                    )
                    updated = orch.run_until_pause(updated)
                    st.session_state["active_mission"] = updated
                    st.rerun()

    st.subheader("Evaluation Results")
    evaluated = [
        mission.tasks[s.task_id]
        for s in mission.plan.tasks
        if s.task_id in mission.tasks and mission.tasks[s.task_id].evaluation is not None
    ]
    if not evaluated:
        st.caption("No tasks have been evaluated yet.")
    else:
        for rec in evaluated:
            ev = rec.evaluation
            assert ev is not None
            border_color = "#10B981" if ev.passed else "#EF4444"
            st.markdown(
                f"""
                <div class="orbit-card" style="border-left: 4px solid {border_color};">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <strong style="color:#F8FAFC;">{escape(rec.spec.task_id)} — {escape(rec.spec.title)}</strong>
                        <span style="color:{border_color};font-weight:700;">{escape(ev.verdict)} ({ev.score}/100)</span>
                    </div>
                    <p style="color:#CBD5E1;margin:0.45rem 0 0.25rem 0;">{escape(ev.feedback)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            with st.expander(f"Verification Details: {rec.spec.task_id}"):
                st.write("**Deterministic Checks:**", ", ".join(ev.deterministic_checks) or "None")
                if ev.issues:
                    st.warning("Issues: " + " | ".join(ev.issues))
                if ev.missing_information:
                    st.write("**Missing Information:**", ev.missing_information)
                if ev.constraint_violations:
                    st.error("Constraint Violations: " + " | ".join(ev.constraint_violations))
                if ev.suggested_corrections:
                    st.info("Suggested Corrections: " + " | ".join(ev.suggested_corrections))

    st.subheader("Failed / Rejected Tasks")
    failed_tasks = [
        mission.tasks[s.task_id]
        for s in mission.plan.tasks
        if s.task_id in mission.tasks
        and mission.tasks[s.task_id].status in (TaskStatus.FAILED, TaskStatus.REJECTED)
    ]
    if not failed_tasks:
        st.success("No failed or rejected tasks.")
    else:
        for rec in failed_tasks:
            st.error(f"**{rec.spec.task_id} ({rec.spec.title})** — {rec.error or 'Verification failed.'}")
            if rec.status == TaskStatus.FAILED:
                f1, f2 = st.columns(2)
                if f1.button(
                    f"Retry Failed Task ({rec.spec.task_id})",
                    type="primary",
                    key=f"manual_retry_{mission.mission_id}_{rec.spec.task_id}",
                    use_container_width=True,
                ):
                    orch = _make_orchestrator(settings, auto_replan=False)
                    updated = orch.retry_failed_task(mission, rec.spec.task_id)
                    with st.spinner(f"Retrying {rec.spec.task_id}..."):
                        updated = orch.run_until_pause(updated)
                    st.session_state["active_mission"] = updated
                    st.rerun()

                if mission.replan_count < 1 and f2.button(
                    f"Replan Remaining Work from {rec.spec.task_id}",
                    key=f"replan_{mission.mission_id}_{rec.spec.task_id}",
                    use_container_width=True,
                ):
                    orch = _make_orchestrator(settings, auto_replan=False)
                    if orch.replan_failed_task(mission, rec.spec.task_id):
                        with st.spinner("Executing replanned tasks..."):
                            updated = orch.run_until_pause(mission)
                        st.session_state["active_mission"] = updated
                        st.rerun()
                    else:
                        st.warning("Replan did not produce an updated plan.")

    st.subheader("Retry History")
    retry_logs = [
        entry
        for entry in mission.logs
        if entry.get("event_type") in ("task_retry", "evaluation_retry", "task_failed", "replan_created")
    ]
    if retry_logs:
        st.dataframe(pd.DataFrame(retry_logs), use_container_width=True, hide_index=True)
    else:
        st.caption("No retries or replans recorded for this mission.")


def _render_mission_report(mission: MissionRecord | None) -> None:
    _render_hero_header(
        "Mission Report",
        "Verified deliverables, execution summary, and downloadable PDF & Markdown mission reports.",
    )
    if mission is None:
        _render_no_mission_notice()
        return

    verified_tasks = [
        mission.tasks[s.task_id]
        for s in mission.plan.tasks
        if s.task_id in mission.tasks and is_task_verified(mission.tasks[s.task_id])
    ]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Final Status", mission.status.replace("_", " ").upper(), "#38BDF8")
    with c2:
        render_kpi_card("Verified Deliverables", f"{len(verified_tasks)} / {len(mission.plan.tasks)}", "#10B981")
    with c3:
        render_kpi_card("Total Duration", f"{mission.total_duration_seconds:.2f}s", "#8B5CF6")
    with c4:
        render_kpi_card("Replans", str(mission.replan_count), "#38BDF8")

    if mission.status not in ("completed", "completed_with_issues", "stopped_step_limit"):
        st.warning(
            f"Mission status is `{mission.status}`. This report previews verified progress so far."
        )

    md_report = generate_mission_markdown(mission)
    pdf_path = Path(mission.final_report_path) if mission.final_report_path else None
    if pdf_path is None or not pdf_path.exists():
        pdf_path = generate_mission_pdf(mission)
        if mission.status in ("completed", "completed_with_issues", "stopped_step_limit"):
            mission.final_report_path = str(pdf_path)

    st.subheader("Downloadable Reports")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download ReportLab PDF Report",
        data=pdf_path.read_bytes(),
        file_name=pdf_path.name,
        mime="application/pdf",
        type="primary",
        use_container_width=True,
    )
    d2.download_button(
        "Download Markdown Report",
        data=md_report,
        file_name=f"orbit_report_{mission.mission_id}.md",
        mime="text/markdown",
        use_container_width=True,
    )

    artifacts = sorted(
        {art for rec in mission.tasks.values() for art in rec.artifacts if Path(art).exists()}
    )
    if artifacts:
        st.subheader("Completed Deliverable Files")
        for art_str in artifacts:
            art_path = Path(art_str)
            st.download_button(
                f"Download {art_path.name}",
                data=art_path.read_bytes(),
                file_name=art_path.name,
                key=f"rep_dl_{mission.mission_id}_{art_path.name}",
            )

    st.subheader("Completed Deliverables & Execution Summary")
    st.markdown(md_report)


def main() -> None:
    st.set_page_config(
        page_title="ORBIT AI – Autonomous Goal Execution Platform",
        page_icon="🛰️",
        layout="wide",
    )
    inject_orbit_styles()

    settings = get_settings()
    active_page = _render_sidebar(settings)
    active_mission: MissionRecord | None = st.session_state.get("active_mission")

    if active_page == "COMMAND CENTER":
        _render_command_center(settings)
    elif active_page == "MISSION PLANNER":
        _render_mission_planner(active_mission)
    elif active_page == "LIVE OPERATIONS":
        _render_live_operations(active_mission, settings)
    elif active_page == "VERIFICATION":
        _render_verification_page(active_mission, settings)
    elif active_page == "MISSION REPORT":
        _render_mission_report(active_mission)


if __name__ == "__main__":
    main()
