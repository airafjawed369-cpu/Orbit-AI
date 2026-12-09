"""Unit tests for deterministic research, calculation, document, and PDF tools."""

from pathlib import Path

from core.models import (
    AssignedAgent,
    EvaluationResult,
    MissionPlan,
    MissionRecord,
    TaskExecutionRecord,
    TaskSpec,
    TaskStatus,
)
from tools.calculation_tools import (
    analyze_tabular_metrics,
    build_timeline_schedule,
    calculate_budget_breakdown,
    calculate_roi_projection,
)
from tools.document_tools import create_markdown_deliverable, export_schedule_csv
from tools.research_tools import (
    get_benchmark_record,
    list_available_datasets,
    search_knowledge_base,
)
from utils.report_generator import generate_mission_markdown, generate_mission_pdf


def test_research_tools_return_cited_records() -> None:
    ds = list_available_datasets()
    assert ds["status"] == "ok"
    assert len(ds["datasets"]) == 2

    res = search_knowledge_base("campus study student exam")
    assert res["status"] == "ok"
    assert res["benchmark_matches"][0]["topic_id"] == "campus_study_ai"

    exact = get_benchmark_record("saas_mvp_launch")
    assert exact["status"] == "ok"
    assert exact["record"]["metrics"]["median_mvp_build_days"] == 21


def test_calculation_tools_are_deterministic() -> None:
    budget = calculate_budget_breakdown(2000.0, ["Infra", "Marketing", "Reserve"], [25.0, 35.0, 40.0])
    assert budget["status"] == "ok"
    assert budget["allocated_total_usd"] == 2000.0
    assert budget["unallocated_reserve_usd"] == 0.0

    roi = calculate_roi_projection(1000.0, 200.0, 500.0, months=6)
    assert roi["status"] == "ok"
    assert roi["break_even_month"] == 4
    assert roi["net_profit_usd"] == 800.0

    stats = analyze_tabular_metrics(["A", "B", "C"], [10.0, 20.0, 30.0], "cost")
    assert stats["sum"] == 60.0
    assert stats["mean"] == 20.0
    assert stats["max"]["label"] == "C"

    sched = build_timeline_schedule("2026-12-10", ["Design", "Build"], [3, 5])
    assert sched["status"] == "ok"
    assert sched["project_start"] == "2026-12-10"
    assert sched["project_end"] == "2026-12-17"
    assert sched["total_duration_days"] == 8


def test_document_and_pdf_generation(tmp_path: Path, monkeypatch) -> None:
    import tools.document_tools as doc_mod
    import utils.report_generator as rep_mod

    monkeypatch.setattr(doc_mod, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(rep_mod, "OUTPUTS_DIR", tmp_path)

    md_res = create_markdown_deliverable("launch_brief", "Launch Brief", ["## Summary", "Ready."])
    assert md_res["status"] == "ok"
    assert Path(md_res["artifact_path"]).exists()

    csv_res = export_schedule_csv(
        "schedule",
        ["Design", "Build"],
        ["2026-12-10", "2026-12-13"],
        ["2026-12-12", "2026-12-17"],
        ["Alice", "Bob"],
    )
    assert csv_res["status"] == "ok"
    assert Path(csv_res["artifact_path"]).exists()

    t1 = TaskSpec(
        task_id="task_1",
        title="Research Benchmarks",
        description="Find launch benchmarks.",
        assigned_agent=AssignedAgent.RESEARCHER,
        dependencies=[],
        expected_output="Cited summary",
        completion_criteria="Citations included",
    )
    mission = MissionRecord(
        mission_id="demo123",
        raw_mission="Launch campus study app",
        status="completed",
        plan=MissionPlan(mission_objective="Launch MVP", tasks=[t1]),
        tasks={
            "task_1": TaskExecutionRecord(
                spec=t1,
                status=TaskStatus.COMPLETED,
                attempts=1,
                output="Median build time is 21 days (sample_data/benchmarks.json#saas_mvp_launch).",
                evaluation=EvaluationResult(
                    passed=True, score=92, issues=[], feedback="Verified against dataset."
                ),
            )
        },
    )
    md_text = generate_mission_markdown(mission)
    assert "ORBIT AI Mission Report (demo123)" in md_text

    pdf_path = generate_mission_pdf(mission)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 1000
