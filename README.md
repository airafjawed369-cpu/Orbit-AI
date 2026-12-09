# 🛰️ ORBIT AI – Autonomous Goal Execution Platform

ORBIT AI converts natural-language objectives into a structured task dependency graph (DAG), coordinates specialized **Google ADK** agents powered by **Gemini**, executes deterministic Python/Pandas tools, verifies outputs via a hybrid Evaluator Agent with bounded retries, enforces human-in-the-loop approval gates, persists missions to **Firebase Cloud Firestore** (with automatic Local JSON fallback), and exports downloadable **ReportLab PDF** deliverables.

## Architecture

- **Planner Agent (`agents/planner.py`):** ADK `LlmAgent` with `output_schema=MissionPlan` producing a validated, cycle-free task DAG.
- **Research Agent (`agents/researcher.py`):** ADK `LlmAgent` querying grounded local datasets (`sample_data/benchmarks.json`, `sample_data/vendor_pricing.csv`) with strict citations.
- **Executor Agent (`agents/executor.py`):** ADK `LlmAgent` invoking deterministic Python/Pandas tools (`calculate_budget`, `generate_timeline`, `create_task_checklist`, `generate_document`, `analyze_research`) with tool-call recording.
- **Evaluator Agent (`agents/evaluator.py`):** Hybrid deterministic + Gemini ADK verifier returning explicit `PASS`/`FAIL` verdicts with up to 2 retries per task.
- **Orchestrator & Task Manager (`core/`):** Central coordinator tracking duration, dependencies, bounded retries/replans, loop caps (`ORBIT_MAX_STEPS`), and `AWAITING_APPROVAL` pause/resume gates.
- **Persistence (`database/firebase.py`):** Firebase Cloud Firestore store (`FIREBASE_CREDENTIALS_PATH`) with transparent Local JSON fallback (`sample_data/local_missions.json`) if Firebase is unavailable.
- **5-Page Operations Dashboard (`app.py`, `utils/ui_theme.py`, `utils/dag_chart.py`):** Command Center, Mission Planner, Live Operations, Verification, and Mission Report.

## Local Setup

```powershell
# 1. Activate the Python 3.14 virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Configure environment variables
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your_gemini_api_key>

# 3. Run unit & integration tests
python -m pytest -v

# 4. Launch ORBIT AI locally
streamlit run app.py
```

## Optional Firebase Cloud Firestore Setup

1. Create a Firebase Service Account JSON key in the Firebase Console and save it outside version control (`.gitignore` excludes `*firebase*.json` and `*serviceAccount*.json`).
2. Set in `.env`:
   ```env
   FIREBASE_CREDENTIALS_PATH=D:\path\to\serviceAccountKey.json
   FIREBASE_PROJECT_ID=your-firebase-project-id
   FIREBASE_COLLECTION=orbit_missions
   ```
3. If `FIREBASE_CREDENTIALS_PATH` is unset or Firebase is unreachable, ORBIT AI automatically falls back to `sample_data/local_missions.json` so local execution continues uninterrupted.
