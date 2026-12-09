"""Report Generator: builds downloadable ReportLab PDF and Markdown mission reports."""

from __future__ import annotations

from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.models import MissionRecord
from utils.config import OUTPUTS_DIR


def generate_mission_markdown(mission: MissionRecord) -> str:
    """Render a complete Markdown summary of a mission's plan, outputs, and audits."""
    lines = [
        f"# ORBIT AI Mission Report ({mission.mission_id})",
        "",
        f"**Status:** `{mission.status}`  ",
        f"**Total Duration:** `{mission.total_duration_seconds:.2f}s` | **Replans:** `{mission.replan_count}`  ",
        f"**Created At:** {mission.created_at}",
        "",
        "## Objective",
        mission.plan.mission_objective,
        "",
        "## Original Mission Input",
        mission.raw_mission,
        "",
    ]

    if mission.plan.constraints:
        lines.append("## Constraints")
        lines.extend(f"- {item}" for item in mission.plan.constraints)
        lines.append("")

    lines.append("## Task Execution Summary")
    for task_spec in mission.plan.tasks:
        rec = mission.tasks.get(task_spec.task_id)
        status = rec.status.value if rec else "pending"
        attempts = rec.attempts if rec else 0
        score = rec.evaluation.score if rec and rec.evaluation else "N/A"
        dur = f"{rec.duration_seconds:.2f}s" if rec and rec.duration_seconds is not None else "N/A"
        lines.append(
            f"### {task_spec.task_id}: {task_spec.title} (`{task_spec.assigned_agent.value}`)"
        )
        lines.append(
            f"- **Status:** `{status}` | **Attempts:** {attempts} | **Eval Score:** {score} | **Duration:** {dur}"
        )
        if task_spec.dependencies:
            lines.append(f"- **Dependencies:** {', '.join(task_spec.dependencies)}")
        if rec and rec.output:
            lines.append("")
            lines.append(rec.output.strip())
        if rec and rec.artifacts:
            lines.append("")
            lines.append("**Artifacts:** " + ", ".join(rec.artifacts))
        if rec and rec.evaluation:
            lines.append("")
            lines.append(f"**Evaluator Notes:** {rec.evaluation.feedback}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def generate_mission_pdf(
    mission: MissionRecord,
    output_filename: str | None = None,
) -> Path:
    """Generate a formatted ReportLab PDF deliverable for a MissionRecord."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_name = output_filename or f"orbit_report_{mission.mission_id}.pdf"
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(raw_name).stem).strip("_") or "orbit_report"
    pdf_path = OUTPUTS_DIR / f"{safe_stem}.pdf"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "OrbitTitle",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=10,
        textColor=colors.HexColor("#0F172A"),
    )
    h2_style = ParagraphStyle(
        "OrbitH2",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=12,
        spaceAfter=6,
        textColor=colors.HexColor("#1E3A8A"),
    )
    body_style = ParagraphStyle(
        "OrbitBody",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
    )

    story = [
        Paragraph(f"ORBIT AI – Mission Execution Report ({escape(mission.mission_id)})", title_style),
        Paragraph(
            f"<b>Status:</b> {escape(mission.status.upper())} &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Total Duration:</b> {mission.total_duration_seconds:.2f}s &nbsp;&nbsp;|&nbsp;&nbsp; "
            f"<b>Created:</b> {escape(mission.created_at)}",
            body_style,
        ),
        Spacer(1, 0.15 * inch),
        Paragraph("Mission Objective", h2_style),
        Paragraph(escape(mission.plan.mission_objective), body_style),
        Spacer(1, 0.1 * inch),
        Paragraph("Original Request", h2_style),
        Paragraph(escape(mission.raw_mission), body_style),
    ]

    if mission.plan.constraints:
        story.append(Paragraph("Constraints", h2_style))
        for constraint in mission.plan.constraints:
            story.append(Paragraph(f"• {escape(constraint)}", body_style))

    story.append(Paragraph("Task Execution Matrix", h2_style))
    table_data = [["Task ID", "Title", "Agent", "Status", "Attempts", "Eval Score"]]
    for task_spec in mission.plan.tasks:
        rec = mission.tasks.get(task_spec.task_id)
        status = rec.status.value if rec else "pending"
        attempts = str(rec.attempts) if rec else "0"
        score = str(rec.evaluation.score) if rec and rec.evaluation else "-"
        table_data.append(
            [
                task_spec.task_id,
                task_spec.title[:32],
                task_spec.assigned_agent.value,
                status,
                attempts,
                score,
            ]
        )

    table = Table(
        table_data,
        colWidths=[0.8 * inch, 2.2 * inch, 0.9 * inch, 1.15 * inch, 0.7 * inch, 0.75 * inch],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(table)

    story.append(Paragraph("Detailed Task Deliverables", h2_style))
    for task_spec in mission.plan.tasks:
        rec = mission.tasks.get(task_spec.task_id)
        story.append(
            Paragraph(
                f"<b>{escape(task_spec.task_id)} — {escape(task_spec.title)}</b> "
                f"({escape(task_spec.assigned_agent.value)})",
                body_style,
            )
        )
        output_text = (rec.output if rec and rec.output else "No output recorded.").strip()
        story.append(Paragraph(escape(output_text).replace("\n", "<br/>"), body_style))
        if rec and rec.evaluation:
            story.append(
                Paragraph(
                    f"<i>Evaluator ({rec.evaluation.score}/100):</i> {escape(rec.evaluation.feedback)}",
                    body_style,
                )
            )
        story.append(Spacer(1, 0.1 * inch))

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    doc.build(story)
    return pdf_path
