# Project Backlog

Shared backlog for tracking upcoming modeling, data engineering, and application improvements.

## Conventions
- **IDs**: Sequential (`BL-001`, `BL-002`, ...) so items are easy to reference in conversation (e.g., *"Let's plan `BL-001`"*).
- **Priorities**: `P1` (Next up / high impact), `P2` (Planned), `P3` (Exploratory / nice-to-have).
- **Workflow**: When an item is completed, move it to **Done** with the completion date and key files modified.

---

## Next (`P1`)

### BL-001 — Weekly KNN Eval Metric Tracking & PR Summary Integration `[P1]`
- **Goal**: Automatically compute V2 KNN evaluation metrics on every weekly retrain, persist historical evaluation runs over time, and surface before/after eval deltas in the weekly market refresh PR report.
- **Scope / Acceptance Criteria**:
  - Add a reusable vintage 5-fold CV & catalog diversity evaluator (e.g., `src/evaluate.py` or a dedicated module invoked by `src/train.py` / `scripts/weekly_refresh.py`) computing:
    - Vintage 5-fold CV **Spearman rank correlation ($\rho$)**
    - Vintage 5-fold CV **Log-MAE**
    - Vintage 5-fold CV **Within-2x accuracy (%)**
    - **Unique modern feature vectors (%)** and **unique vintage neighbor diversity** across modern chase cards
  - Persist timestamped eval snapshots (e.g., `models/eval_history.json` and/or embedded in `models/model_meta.json`) so model quality drift can be tracked week-over-week as market prices shift.
  - Add a **Model Evaluation (Before vs. After)** section to the Markdown summary produced by `scripts/weekly_refresh.py` (`refresh_summary.md` → GitHub PR body & Step Summary).
  - Add optional regression guardrails in `validate_pipeline()` (e.g., warn or fail if Spearman $\rho$ or Within-2x accuracy regresses beyond a configurable threshold).
- **Affected Files**: `src/evaluate.py` (new) or `src/train.py`, `scripts/weekly_refresh.py`, `models/model_meta.json`, `models/eval_history.json` (new), `docs/03-training-and-inference.md`

---

## Later (`P2`–`P3`)

### BL-002 — Time-Series Price Velocity & Maturation Curves `[P2]`
- **Goal**: Leverage historical dated snapshots in `data/pricing/{YYYY-MM-DD}.json(.gz)` to compute short-term price momentum, volatility, and post-release depreciation/appreciation curves (J-curve dynamics).
- **Scope / Acceptance Criteria**:
  - Aggregate weekly/daily snapshots into a compact analytics table (e.g., `data/pricing/history.parquet`) for fast time-series queries.
  - Compute 30d/90d price velocity, rolling volatility, and months-since-release maturation curves.
  - Expose trend indicators in the API (`src/api.py`) and React UI (`frontend/src/App.jsx`).
- **Affected Files**: `scripts/ingest_to_tabular.py` (or new time-series builder), `src/inference.py`, `src/api.py`, `frontend/src/App.jsx`

### BL-003 — Set Supply & Era Scarcity Multipliers `[P3]`
- **Goal**: Incorporate era-level print-run estimates or set-level median chase values to calibrate maturation multipliers across eras (e.g., late-WOTC e-Card scarcity vs. XY/Modern print runs).
- **Scope / Acceptance Criteria**:
  - Quantify set/era scarcity baselines strictly using `< 2016` vintage calibration signals (zero modern leakage).
  - Evaluate impact on vintage 5-fold CV Log-MAE and Within-2x accuracy before adopting in production.
- **Affected Files**: `src/features.py`, `src/train.py`, `docs/02-feature-engineering.md`

---

## Done

### BL-000 — Automated Weekly TCG Market Data Refresh Pipeline *(Completed 2026-12-04)*
- **Summary**: Built end-to-end weekly TCGdex ingestion (`scripts/fetch_tcgdex_market.py`), incremental set metadata caching (`scripts/ingest_to_tabular.py`), refresh orchestrator + validation gate (`scripts/weekly_refresh.py`), gzipped historical snapshots (`data/pricing/{YYYY-MM-DD}.json.gz`), and scheduled Sunday GitHub Actions PR workflow (`.github/workflows/weekly-market-refresh.yml`).
