"""Calculation tools: deterministic Python & Pandas budgets, timelines, and analysis."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
import re
from typing import Any

import pandas as pd


def calculate_budget(
    total_budget: float,
    categories: list[str],
    percentages: list[float],
    currency: str = "USD",
) -> dict[str, Any]:
    """Deterministically allocate a total budget across categories using exact percentages.

    Args:
        total_budget: Total available budget (> 0).
        categories: Non-empty list of category names.
        percentages: Matching list of percentage shares summing to <= 100.
        currency: Currency code (e.g. 'USD').
    """
    clean_currency = (currency or "USD").strip().upper()
    if not clean_currency:
        return {"status": "error", "tool": "calculate_budget", "error": "currency cannot be empty."}
    if not math.isfinite(total_budget) or total_budget <= 0:
        return {
            "status": "error",
            "tool": "calculate_budget",
            "error": "total_budget must be a finite number greater than 0.",
        }
    if not categories or len(categories) != len(percentages):
        return {
            "status": "error",
            "tool": "calculate_budget",
            "error": "categories and percentages must be non-empty lists of equal length.",
        }
    clean_categories = [str(c).strip() for c in categories]
    if any(not c for c in clean_categories):
        return {
            "status": "error",
            "tool": "calculate_budget",
            "error": "categories cannot contain empty labels.",
        }
    if any((not math.isfinite(p)) or p < 0 for p in percentages):
        return {
            "status": "error",
            "tool": "calculate_budget",
            "error": "percentages must be finite non-negative numbers.",
        }

    pct_sum = round(sum(percentages), 4)
    if pct_sum > 100.0001:
        return {
            "status": "error",
            "tool": "calculate_budget",
            "error": f"percentages sum to {pct_sum}%, which exceeds 100%.",
        }

    df = pd.DataFrame({"category": clean_categories, "percentage": percentages})
    df["amount"] = (df["percentage"] / 100.0 * total_budget).round(2)
    df["amount_usd"] = df["amount"]

    allocated_total = round(float(df["amount"].sum()), 2)
    unallocated_reserve = round(total_budget - allocated_total, 2)

    return {
        "status": "ok",
        "tool": "calculate_budget",
        "currency": clean_currency,
        "total_budget": round(total_budget, 2),
        "total_budget_usd": round(total_budget, 2),
        "allocated_percentage": pct_sum,
        "allocated_total": allocated_total,
        "allocated_total_usd": allocated_total,
        "unallocated_reserve": unallocated_reserve,
        "unallocated_reserve_usd": unallocated_reserve,
        "breakdown": df.to_dict(orient="records"),
    }


def calculate_budget_breakdown(
    total_budget: float,
    categories: list[str],
    percentages: list[float],
) -> dict[str, Any]:
    """Backward-compatible wrapper around calculate_budget."""
    return calculate_budget(
        total_budget=total_budget,
        categories=categories,
        percentages=percentages,
        currency="USD",
    )


def generate_timeline(
    start_date: str,
    task_names: list[str],
    duration_days: list[int],
) -> dict[str, Any]:
    """Generate deterministic sequential milestone start/end dates from a YYYY-MM-DD start date.

    Args:
        start_date: Project start date formatted as YYYY-MM-DD.
        task_names: Non-empty list of milestone/task names.
        duration_days: Matching list of positive integer durations in days (1..3650).
    """
    if not task_names or len(task_names) != len(duration_days):
        return {
            "status": "error",
            "tool": "generate_timeline",
            "error": "task_names and duration_days must be non-empty lists of equal length.",
        }
    clean_names = [str(name).strip() for name in task_names]
    if any(not name for name in clean_names):
        return {
            "status": "error",
            "tool": "generate_timeline",
            "error": "task_names cannot contain blank entries.",
        }
    try:
        cursor = datetime.strptime(start_date.strip(), "%Y-%m-%d").date()
    except ValueError:
        return {
            "status": "error",
            "tool": "generate_timeline",
            "error": "start_date must be formatted as YYYY-MM-DD.",
        }

    if any((not isinstance(d, int)) or isinstance(d, bool) or d < 1 or d > 3650 for d in duration_days):
        return {
            "status": "error",
            "tool": "generate_timeline",
            "error": "Each duration_days entry must be an integer between 1 and 3650.",
        }

    milestones: list[dict[str, Any]] = []
    project_start = cursor
    for idx, (name, days) in enumerate(zip(clean_names, duration_days), start=1):
        end = cursor + timedelta(days=days - 1)
        milestones.append(
            {
                "phase": idx,
                "task": name,
                "duration_days": days,
                "start_date": cursor.isoformat(),
                "end_date": end.isoformat(),
            }
        )
        cursor = end + timedelta(days=1)

    total_days = (cursor - project_start).days
    return {
        "status": "ok",
        "tool": "generate_timeline",
        "project_start": project_start.isoformat(),
        "project_end": (cursor - timedelta(days=1)).isoformat(),
        "total_duration_days": total_days,
        "milestone_count": len(milestones),
        "milestones": milestones,
    }


def build_timeline_schedule(
    start_date: str,
    task_names: list[str],
    duration_days: list[int],
) -> dict[str, Any]:
    """Backward-compatible wrapper around generate_timeline."""
    return generate_timeline(
        start_date=start_date,
        task_names=task_names,
        duration_days=duration_days,
    )


def analyze_research(
    findings: list[str],
    metric_labels: list[str] | None = None,
    metric_values: list[float] | None = None,
) -> dict[str, Any]:
    """Deterministically audit research findings and compute statistics on numeric metrics.

    Args:
        findings: Non-empty list of research finding statements.
        metric_labels: Optional list of metric names extracted strictly from research.
        metric_values: Optional list of numeric metric values matching metric_labels.
    """
    clean_findings = [str(f).strip() for f in findings if str(f).strip()]
    if not clean_findings:
        return {
            "status": "error",
            "tool": "analyze_research",
            "error": "findings must be a non-empty list of research statements.",
        }

    labels = metric_labels or []
    values = metric_values or []
    if len(labels) != len(values):
        return {
            "status": "error",
            "tool": "analyze_research",
            "error": "metric_labels and metric_values must have equal length when provided.",
        }
    if any(not math.isfinite(float(v)) for v in values):
        return {
            "status": "error",
            "tool": "analyze_research",
            "error": "metric_values must contain finite numbers only.",
        }

    citation_pattern = re.compile(r"(sample_data/[^\s)`]+|#[a-zA-Z0-9_-]+|https?://[^\s)]+)")
    cited_findings = [f for f in clean_findings if citation_pattern.search(f)]
    uncited_count = len(clean_findings) - len(cited_findings)
    extracted_sources = sorted(
        {match for f in clean_findings for match in citation_pattern.findall(f)}
    )

    metric_summary: dict[str, Any] | None = None
    if labels:
        metric_summary = analyze_tabular_metrics(labels, [float(v) for v in values], metric_name="metric_value")

    return {
        "status": "ok",
        "tool": "analyze_research",
        "total_findings": len(clean_findings),
        "cited_findings_count": len(cited_findings),
        "uncited_findings_count": uncited_count,
        "citation_coverage_pct": round((len(cited_findings) / len(clean_findings)) * 100.0, 2),
        "sources_detected": extracted_sources,
        "metric_summary": metric_summary,
    }


def calculate_roi_projection(
    initial_cost: float,
    monthly_operating_cost: float,
    monthly_revenue: float,
    months: int = 12,
) -> dict[str, Any]:
    """Compute month-by-month deterministic cashflow, net profit, ROI %, and break-even month."""
    if months < 1 or months > 60:
        return {"status": "error", "error": "months must be between 1 and 60."}
    if initial_cost < 0 or monthly_operating_cost < 0 or monthly_revenue < 0:
        return {"status": "error", "error": "Cost and revenue inputs cannot be negative."}

    rows: list[dict[str, Any]] = []
    cum_cost = initial_cost
    cum_rev = 0.0
    break_even_month: int | None = None

    for month in range(1, months + 1):
        cum_cost += monthly_operating_cost
        cum_rev += monthly_revenue
        net = cum_rev - cum_cost
        if break_even_month is None and net >= 0:
            break_even_month = month
        rows.append(
            {
                "month": month,
                "cumulative_cost_usd": round(cum_cost, 2),
                "cumulative_revenue_usd": round(cum_rev, 2),
                "net_profit_usd": round(net, 2),
            }
        )

    total_cost = round(cum_cost, 2)
    total_revenue = round(cum_rev, 2)
    net_profit = round(total_revenue - total_cost, 2)
    roi_pct = round((net_profit / total_cost) * 100.0, 2) if total_cost > 0 else 0.0

    return {
        "status": "ok",
        "months": months,
        "total_cost_usd": total_cost,
        "total_revenue_usd": total_revenue,
        "net_profit_usd": net_profit,
        "roi_percent": roi_pct,
        "break_even_month": break_even_month,
        "monthly_projection": rows,
    }


def analyze_tabular_metrics(
    labels: list[str],
    values: list[float],
    metric_name: str = "value",
) -> dict[str, Any]:
    """Run Pandas descriptive statistics over numeric items without LLM estimation."""
    if not labels or len(labels) != len(values):
        return {
            "status": "error",
            "error": "labels and values must be non-empty lists of equal length.",
        }

    df = pd.DataFrame({"label": labels, metric_name: values})
    series = df[metric_name].astype(float)
    top_idx = int(series.idxmax())
    min_idx = int(series.idxmin())

    return {
        "status": "ok",
        "metric_name": metric_name,
        "count": int(series.count()),
        "sum": round(float(series.sum()), 4),
        "mean": round(float(series.mean()), 4),
        "median": round(float(series.median()), 4),
        "min": {"label": str(df.loc[min_idx, "label"]), "value": float(series.min())},
        "max": {"label": str(df.loc[top_idx, "label"]), "value": float(series.max())},
        "records": df.to_dict(orient="records"),
    }
