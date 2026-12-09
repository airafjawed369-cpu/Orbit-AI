# 🛰️ ORBIT AI – Autonomous Goal Execution Platform

**Live Demo:** `<paste-your-streamlit-cloud-url-here>`  
**GitHub Repository:** `<paste-your-github-repo-url-here>`

---

## Overview

**ORBIT AI** is a multi-agent autonomous goal execution platform that converts natural-language user objectives and constraints into a validated task dependency graph (DAG), coordinates specialized **Google Agent Development Kit (ADK)** agents powered by **Gemini**, executes deterministic Python/Pandas tools, verifies outputs against criteria, enforces human-in-the-loop approval gates, and generates downloadable **ReportLab PDF** deliverables.

---

## Problem Statement

Single-prompt AI assistants often struggle with multi-step objectives: they lose track of dependencies, hallucinate research statistics, perform unreliable mental math, and execute high-impact actions without oversight.

ORBIT AI solves this by separating **AI reasoning** (Google ADK + Gemini) from **deterministic orchestration, math, and verification** (Python + Pandas + hybrid Evaluator).

---

## Multi-Agent Architecture

1. **Planner Agent (`agents/planner.py`)**
   - Uses Google ADK `LlmAgent` with strict Pydantic `output_schema=MissionPlan`.
   - Extracts objectives, constraints, and assumptions, then decomposes the mission into a validated, cycle-free DAG of tasks with `assigned_agent`, `dependencies`, `expected_output`, `completion_criteria`, and `requires_approval` flags.

2. **Research Agent (`agents/researcher.py`)**
   - Queries curated local benchmark and vendor pricing datasets (`sample_data/benchmarks.json`, `sample_data/vendor_pricing.csv`) using grounded Python lookup tools (`list_available_datasets`, `search_knowledge_base`, `get_benchmark_record`).
   - Enforces source citations and explicitly reports missing data instead of fabricating findings.

3. **Executor Agent (`agents/executor.py`)**
   - Executes tasks deterministically using five Python/Pandas tools (`calculate_budget`, `generate_timeline`, `create_task_checklist`, `generate_document`, `analyze_research`) with input validation, error handling, and full tool-call recording.

4. **Evaluator Agent (`agents/evaluator.py`)**
   - Combines **deterministic numerical/structural validation** (output presence, artifact existence, budget arithmetic, constraint cap checks, timeline reconciliation) with **Gemini qualitative review**.
   - Returns explicit `PASS` or `FAIL` verdicts, quality scores, issues, missing information, and suggested corrections, capped at a maximum of **2 retries per task**.

5. **Central ORBIT Orchestrator (`core/orchestrator.py` & `core/task_manager.py`)**
   - Coordinates all four agents, tracks per-task and total execution duration, resolves satisfied dependencies, prevents infinite loops (`ORBIT_MAX_STEPS`, `ORBIT_MAX_RETRIES`, bounded replanning), handles Gemini `429`/`503` rate-limit backoff, pauses on `AWAITING_APPROVAL` gates, and compiles the final ReportLab PDF mission report.

---

## Key Features

- **5-Page Futuristic Operations Dashboard (`app.py`)**
  1. **Command Center:** Mission objective, constraints, template presets, and live orchestrator launch.
  2. **Mission Planner:** Interactive dark-themed Plotly Task Dependency Graph (DAG) and agent assignment cards.
  3. **Live Operations:** Real agent activity, step/run controls, measured execution timeline chart, recorded Python tool outputs, and timestamped audit logs.
  4. **Verification:** Hybrid evaluation verdicts, failed task retry & bounded replanning controls, retry history, and human approval gates.
  5. **Mission Report:** Verified deliverables preview and one-click **ReportLab PDF**, Markdown, and artifact downloads.
- **Resilient Persistence (`database/firebase.py`):** Supports **Firebase Cloud Firestore** via environment/secret configuration with automatic **Local JSON** fallback (`sample_data/local_missions.json`) when Firebase is unconfigured or unreachable.
- **Security by Design:** API keys and service-account credentials are loaded server-side via environment variables or Streamlit `st.secrets` and are never exposed in frontend code.

---

## Tech Stack

- **Agent Framework & AI:** Google Agent Development Kit (`google-adk`), Google Gemini API (`gemini-3.5-flash-lite`)
- **Backend & Data:** Python 3.11+, Pydantic, Pandas
- **Frontend & Visualization:** Streamlit, Plotly
- **Persistence:** Firebase Cloud Firestore (`firebase-admin`) + Local JSON fallback
- **Reporting & Testing:** ReportLab, Pytest

---

## Running Locally

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure environment variables
Copy-Item .env.example .env
# Add your GOOGLE_API_KEY in .env

# 3. Run unit tests
python -m pytest -v

# 4. Start the Streamlit dashboard
streamlit run app.py
```
