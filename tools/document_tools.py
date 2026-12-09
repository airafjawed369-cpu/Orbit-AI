"""Document tools: writes structured checklists, documents, and CSV schedules to outputs/."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd

from utils.config import OUTPUTS_DIR

_VALID_PRIORITIES = {"high", "medium", "low"}


def _safe_output_path(filename: str, expected_ext: str) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", stem).strip("_") or "deliverable"
    return OUTPUTS_DIR / f"{safe_stem}{expected_ext}"


def create_task_checklist(
    filename: str,
    title: str,
    items: list[str],
    owners: list[str] | None = None,
    priorities: list[str] | None = None,
) -> dict[str, Any]:
    """Create a validated Markdown task checklist in outputs/ and return structured items.

    Args:
        filename: Output filename (saved safely inside outputs/).
        title: Checklist document title.
        items: Non-empty list of actionable checklist tasks.
        owners: Optional list of owners matching items length.
        priorities: Optional list of priority levels ('high', 'medium', 'low').
    """
    clean_title = (title or "").strip()
    clean_items = [str(item).strip() for item in items if str(item).strip()]
    if not clean_title or not clean_items or len(clean_items) != len(items):
        return {
            "status": "error",
            "tool": "create_task_checklist",
            "error": "title and all checklist items must be non-empty.",
        }

    resolved_owners = owners if owners is not None else ["Unassigned"] * len(clean_items)
    if len(resolved_owners) != len(clean_items):
        return {
            "status": "error",
            "tool": "create_task_checklist",
            "error": "owners length must match items length.",
        }

    resolved_priorities = priorities if priorities is not None else ["medium"] * len(clean_items)
    if len(resolved_priorities) != len(clean_items):
        return {
            "status": "error",
            "tool": "create_task_checklist",
            "error": "priorities length must match items length.",
        }

    norm_priorities: list[str] = []
    for p in resolved_priorities:
        norm = str(p).strip().lower()
        if norm not in _VALID_PRIORITIES:
            return {
                "status": "error",
                "tool": "create_task_checklist",
                "error": f"Invalid priority '{p}'. Must be one of: high, medium, low.",
            }
        norm_priorities.append(norm)

    target = _safe_output_path(filename, ".md")
    lines = [f"# {clean_title}", ""]
    structured_items: list[dict[str, Any]] = []

    for idx, (task_text, owner, priority) in enumerate(
        zip(clean_items, resolved_owners, norm_priorities), start=1
    ):
        clean_owner = str(owner).strip() or "Unassigned"
        lines.append(f"- [ ] **[{priority.upper()}]** {task_text} *(Owner: {clean_owner})*")
        structured_items.append(
            {
                "index": idx,
                "item": task_text,
                "owner": clean_owner,
                "priority": priority,
                "completed": False,
            }
        )

    content = "\n".join(lines).strip() + "\n"
    target.write_text(content, encoding="utf-8")

    return {
        "status": "ok",
        "tool": "create_task_checklist",
        "title": clean_title,
        "total_items": len(structured_items),
        "items": structured_items,
        "artifact_path": str(target),
        "bytes_written": len(content.encode("utf-8")),
    }


def generate_document(
    filename: str,
    title: str,
    sections: list[str],
    doc_format: str = "md",
) -> dict[str, Any]:
    """Generate a structured Markdown or plain-text document inside outputs/.

    Args:
        filename: Output filename (saved safely inside outputs/).
        title: Document title.
        sections: Non-empty ordered list of content sections.
        doc_format: 'md' (default) or 'txt'.
    """
    clean_title = (title or "").strip()
    clean_sections = [str(s).strip() for s in sections if str(s).strip()]
    fmt = (doc_format or "md").strip().lower()

    if not clean_title or not clean_sections:
        return {
            "status": "error",
            "tool": "generate_document",
            "error": "title and sections cannot be empty.",
        }
    if fmt not in ("md", "txt"):
        return {
            "status": "error",
            "tool": "generate_document",
            "error": "doc_format must be 'md' or 'txt'.",
        }

    ext = f".{fmt}"
    target = _safe_output_path(filename, ext)
    if fmt == "md":
        lines = [f"# {clean_title}", ""]
    else:
        lines = [clean_title, "=" * len(clean_title), ""]

    for idx, section in enumerate(clean_sections, start=1):
        lines.append(section)
        if idx < len(clean_sections):
            lines.append("")

    content = "\n".join(lines).strip() + "\n"
    target.write_text(content, encoding="utf-8")

    return {
        "status": "ok",
        "tool": "generate_document",
        "title": clean_title,
        "format": fmt,
        "section_count": len(clean_sections),
        "word_count": len(content.split()),
        "artifact_path": str(target),
        "bytes_written": len(content.encode("utf-8")),
    }


def create_markdown_deliverable(
    filename: str,
    title: str,
    sections: list[str],
) -> dict[str, Any]:
    """Backward-compatible wrapper around generate_document."""
    return generate_document(
        filename=filename,
        title=title,
        sections=sections,
        doc_format="md",
    )


def export_schedule_csv(
    filename: str,
    task_names: list[str],
    start_dates: list[str],
    end_dates: list[str],
    owners: list[str],
) -> dict[str, Any]:
    """Export a structured project schedule to a CSV file inside outputs/."""
    lengths = {len(task_names), len(start_dates), len(end_dates), len(owners)}
    if not task_names or len(lengths) != 1:
        return {
            "status": "error",
            "error": "All schedule lists must be non-empty and of equal length.",
        }

    target = _safe_output_path(filename, ".csv")
    df = pd.DataFrame(
        {
            "task": task_names,
            "start_date": start_dates,
            "end_date": end_dates,
            "owner": owners,
        }
    )
    df.to_csv(target, index=False)

    return {
        "status": "ok",
        "artifact_path": str(target),
        "rows": len(df),
    }
