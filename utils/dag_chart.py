"""Plotly dark-theme DAG and timeline charts for ORBIT AI."""

from __future__ import annotations

import plotly.graph_objects as go

from core.models import MissionRecord, TaskStatus
from core.task_manager import topological_layers
from utils.ui_theme import STATUS_COLORS


def build_mission_dag_figure(mission: MissionRecord) -> go.Figure:
    """Create a dark-navy Plotly directed graph showing task dependencies and live statuses."""
    layers = topological_layers(mission.plan)
    positions: dict[str, tuple[float, float]] = {}

    for layer_idx, task_ids in enumerate(layers):
        count = len(task_ids)
        for row_idx, task_id in enumerate(task_ids):
            y_pos = (count - 1) / 2.0 - row_idx
            positions[task_id] = (float(layer_idx * 2.2), float(y_pos))

    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for spec in mission.plan.tasks:
        x1, y1 = positions[spec.task_id]
        for dep_id in spec.dependencies:
            x0, y0 = positions[dep_id]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=2, color="rgba(139, 92, 246, 0.55)"),
        hoverinfo="none",
        showlegend=False,
    )

    node_x: list[float] = []
    node_y: list[float] = []
    node_colors: list[str] = []
    node_labels: list[str] = []
    node_hovers: list[str] = []

    for spec in mission.plan.tasks:
        rec = mission.tasks.get(spec.task_id)
        status = rec.status if rec else TaskStatus.PENDING
        score = f"{rec.evaluation.score}/100" if rec and rec.evaluation else "Not evaluated"
        attempts = rec.attempts if rec else 0
        dur = f"{rec.duration_seconds:.2f}s" if rec and rec.duration_seconds is not None else "—"

        x, y = positions[spec.task_id]
        node_x.append(x)
        node_y.append(y)
        node_colors.append(STATUS_COLORS.get(status, "#64748B"))
        node_labels.append(f"<b>{spec.task_id}</b><br>{spec.title[:22]}")
        node_hovers.append(
            f"<b>{spec.task_id}: {spec.title}</b><br>"
            f"Agent: {spec.assigned_agent.value}<br>"
            f"Status: {status.value}<br>"
            f"Attempts: {attempts}<br>"
            f"Duration: {dur}<br>"
            f"Eval Score: {score}<br>"
            f"Approval Gate: {'Yes' if spec.requires_approval else 'No'}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        textfont=dict(color="#E2E8F0", size=11),
        hovertext=node_hovers,
        hoverinfo="text",
        marker=dict(
            size=30,
            color=node_colors,
            line=dict(width=2, color="#38BDF8"),
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    for spec in mission.plan.tasks:
        x1, y1 = positions[spec.task_id]
        for dep_id in spec.dependencies:
            x0, y0 = positions[dep_id]
            fig.add_annotation(
                x=x1,
                y=y1,
                ax=x0,
                ay=y0,
                xref="x",
                yref="y",
                axref="x",
                ayref="y",
                showarrow=True,
                arrowhead=2,
                arrowsize=1.2,
                arrowwidth=1.6,
                arrowcolor="#38BDF8",
                standoff=19,
                startstandoff=19,
            )

    fig.update_layout(
        margin=dict(l=24, r=24, t=28, b=20),
        height=340,
        plot_bgcolor="rgba(11, 17, 32, 0.75)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def build_execution_timeline_figure(mission: MissionRecord) -> go.Figure:
    """Create a dark-themed horizontal bar chart of real measured task durations."""
    labels: list[str] = []
    durations: list[float] = []
    bar_colors: list[str] = []
    hover_texts: list[str] = []

    for spec in mission.plan.tasks:
        rec = mission.tasks.get(spec.task_id)
        if rec is None:
            continue
        dur = float(rec.duration_seconds or 0.0)
        labels.append(f"{spec.task_id} ({spec.assigned_agent.value})")
        durations.append(dur)
        bar_colors.append(STATUS_COLORS.get(rec.status, "#64748B"))
        hover_texts.append(
            f"{spec.title}<br>Status: {rec.status.value}<br>"
            f"Attempts: {rec.attempts}<br>Duration: {dur:.2f}s"
        )

    fig = go.Figure(
        data=[
            go.Bar(
                x=durations,
                y=labels[::-1] if False else labels,
                orientation="h",
                marker=dict(color=bar_colors, line=dict(width=1, color="#0F172A")),
                hovertext=hover_texts,
                hoverinfo="text",
            )
        ]
    )
    fig.update_layout(
        margin=dict(l=16, r=16, t=24, b=24),
        height=max(220, 48 * max(1, len(labels))),
        plot_bgcolor="rgba(11, 17, 32, 0.75)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1", size=11),
        xaxis=dict(title="Duration (seconds)", gridcolor="rgba(148, 163, 184, 0.14)"),
        yaxis=dict(autorange="reversed", gridcolor="rgba(148, 163, 184, 0.08)"),
    )
    return fig
