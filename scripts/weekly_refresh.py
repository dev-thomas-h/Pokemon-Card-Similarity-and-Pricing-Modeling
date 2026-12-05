#!/usr/bin/env python3
"""
scripts/weekly_refresh.py
End-to-end weekly TCG market data refresh orchestrator (Stages 0 -> 1 -> 2 -> Validation).

Used identically by GitHub Actions (.github/workflows/weekly-market-refresh.yml) and
manual local runs:
    python3 scripts/weekly_refresh.py
    python3 scripts/weekly_refresh.py --skip-fetch --report-out refresh_summary.md

Pipeline stages:
  0. Live TCGdex fetch (scripts/fetch_tcgdex_market.py)
  1. Tabular ingestion (scripts/ingest_to_tabular.py)
  2. V2 KNN model training & artifact export (python3 -m src.train)
  3. Data & inference validation gate (CardSimilarityEngine smoke check)
  4. Markdown diff & metrics report generation (for PR description / step summary)
"""

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

BENCHMARK_CARD_ID = "sv03.5-199"


def capture_metrics(base_dir: str) -> Dict[str, Any]:
    """Captures key dataset and model counts for before/after comparison."""
    sets_path = os.path.join(base_dir, "data", "sets.json")
    tabular_path = os.path.join(base_dir, "data", "cards_tabular.parquet")
    meta_path = os.path.join(base_dir, "models", "model_meta.json")
    status_path = os.path.join(base_dir, "data", "pricing", "status.json")

    metrics: Dict[str, Any] = {
        "sets_count": None,
        "set_ids": [],
        "total_cards": None,
        "priced_cards": None,
        "priced_pct": None,
        "median_market_price": None,
        "mean_market_price": None,
        "train_cards_count": None,
        "query_cards_count": None,
        "latest_pricing_date": None,
        "trained_at": None,
    }

    if os.path.exists(sets_path):
        with open(sets_path, "r", encoding="utf-8") as f:
            sets_list = json.load(f)
        metrics["sets_count"] = len(sets_list)
        metrics["set_ids"] = [s["id"] for s in sets_list if "id" in s]

    if os.path.exists(tabular_path):
        df = pd.read_parquet(tabular_path, columns=["card_id", "market_price"])
        metrics["total_cards"] = int(len(df))
        priced = df["market_price"].dropna()
        metrics["priced_cards"] = int(len(priced))
        metrics["priced_pct"] = round(float(len(priced) / len(df)) * 100.0, 2) if len(df) else 0.0
        metrics["median_market_price"] = round(float(priced.median()), 2) if len(priced) else None
        metrics["mean_market_price"] = round(float(priced.mean()), 2) if len(priced) else None

    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        metrics["train_cards_count"] = meta.get("train_cards_count")
        metrics["query_cards_count"] = meta.get("query_cards_count")
        metrics["trained_at"] = meta.get("trained_at")

    if os.path.exists(status_path):
        with open(status_path, "r", encoding="utf-8") as f:
            status_doc = json.load(f)
        metrics["latest_pricing_date"] = status_doc.get("latest_date")

    return metrics


def run_step(label: str, cmd: List[str], cwd: str) -> float:
    """Runs a subprocess stage, streaming output live, and raises on non-zero exit."""
    print(f"\n{'=' * 72}", flush=True)
    print(f"STAGE: {label}", flush=True)
    print(f"CMD:   {' '.join(cmd)}", flush=True)
    print(f"{'=' * 72}", flush=True)
    t0 = time.monotonic()
    result = subprocess.run(cmd, cwd=cwd)
    elapsed = round(time.monotonic() - t0, 2)
    if result.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {result.returncode} after {elapsed}s.")
    print(f"Stage '{label}' completed in {elapsed}s.", flush=True)
    return elapsed


def validate_pipeline(
    before: Dict[str, Any],
    after: Dict[str, Any],
    min_priced_pct: float = 70.0,
) -> Dict[str, Any]:
    """
    Post-refresh validation gate:
    1. Ensures dataset & model card counts did not drop unexpectedly (>2% regression).
    2. Ensures market_price coverage meets health threshold.
    3. Loads CardSimilarityEngine and validates canonical appraisal + Top Gems output.
    """
    from src.inference import CardSimilarityEngine

    errors: List[str] = []

    if after["total_cards"] is None or after["total_cards"] == 0:
        errors.append("cards_tabular.parquet is empty or missing.")
    elif before["total_cards"] and after["total_cards"] < int(before["total_cards"] * 0.98):
        errors.append(
            f"Total cards dropped unexpectedly: {before['total_cards']:,} -> {after['total_cards']:,}"
        )

    if before["train_cards_count"] and after["train_cards_count"]:
        if after["train_cards_count"] < int(before["train_cards_count"] * 0.98):
            errors.append(
                f"Vintage training pool dropped >2%: "
                f"{before['train_cards_count']:,} -> {after['train_cards_count']:,}"
            )

    if before["query_cards_count"] and after["query_cards_count"]:
        if after["query_cards_count"] < int(before["query_cards_count"] * 0.98):
            errors.append(
                f"Modern query pool dropped >2%: "
                f"{before['query_cards_count']:,} -> {after['query_cards_count']:,}"
            )

    if after["priced_pct"] is not None and after["priced_pct"] < min_priced_pct:
        errors.append(f"Market price coverage {after['priced_pct']:.1f}% is below threshold {min_priced_pct:.1f}%.")

    engine = CardSimilarityEngine()
    benchmark = engine.find_similar(BENCHMARK_CARD_ID, k=5)
    if not benchmark:
        errors.append(f"Benchmark card '{BENCHMARK_CARD_ID}' not found in refreshed engine.")
    else:
        proj = benchmark.get("projections", {})
        neighbors = benchmark.get("vintage_neighbors", [])
        if len(neighbors) != 5:
            errors.append(f"Expected 5 vintage neighbors for {BENCHMARK_CARD_ID}, got {len(neighbors)}.")
        if not proj.get("vintage_median_price") or proj["vintage_median_price"] <= 0:
            errors.append(f"Invalid projected median price for {BENCHMARK_CARD_ID}: {proj}")
        # Verify strict JSON serializability (no NaN/Infinity leakage)
        json.dumps(benchmark, allow_nan=False)

    gems = engine.get_top_gems(limit=5)
    if not gems:
        errors.append("get_top_gems(limit=5) returned empty results.")
    else:
        json.dumps(gems, allow_nan=False)

    if errors:
        raise RuntimeError("Post-refresh validation failed:\n  - " + "\n  - ".join(errors))

    return {
        "benchmark": benchmark,
        "top_gem": gems[0] if gems else None,
        "engine_vintage_count": len(engine.train_df),
        "engine_modern_count": len(engine.query_df),
    }


def fmt_delta(before_val: Optional[float], after_val: Optional[float], is_currency: bool = False, is_pct: bool = False) -> str:
    if before_val is None or after_val is None:
        return "—"
    diff = after_val - before_val
    if abs(diff) < 1e-9:
        return "0"
    sign = "+" if diff > 0 else ""
    if is_currency:
        return f"{sign}${diff:,.2f}"
    if is_pct:
        return f"{sign}{diff:.2f} pp"
    return f"{sign}{int(diff):,}"


def fmt_val(val: Optional[Any], is_currency: bool = False, is_pct: bool = False) -> str:
    if val is None:
        return "—"
    if is_currency:
        return f"${val:,.2f}"
    if is_pct:
        return f"{val:.2f}%"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


def build_markdown_report(
    run_date: str,
    trigger: str,
    skipped_fetch: bool,
    fetch_summary: Optional[Dict[str, Any]],
    before: Dict[str, Any],
    after: Dict[str, Any],
    validation: Dict[str, Any],
    timings: Dict[str, float],
) -> str:
    """Builds a structured Markdown summary suitable for GitHub PR bodies & Step Summaries."""
    new_set_ids = sorted(set(after.get("set_ids", [])) - set(before.get("set_ids", [])))
    lines: List[str] = [
        f"## Weekly TCG Market Data Refresh ({run_date})",
        "",
        f"- **Trigger**: `{trigger}` | **Live Fetch**: `{'skipped (--skip-fetch)' if skipped_fetch else 'enabled'}`",
        f"- **Latest Pricing Snapshot**: `{after.get('latest_pricing_date') or run_date}`",
        f"- **Total Runtime**: `{sum(timings.values()):.1f}s` "
        + "("
        + ", ".join(f"{k}: {v:.1f}s" for k, v in timings.items())
        + ")",
        "",
        "### Dataset & Model Metrics (Before vs. After)",
        "",
        "| Metric | Before | After | Delta |",
        "| :--- | ---: | ---: | ---: |",
        f"| Physical Sets (`sets.json`) | {fmt_val(before['sets_count'])} | {fmt_val(after['sets_count'])} | {fmt_delta(before['sets_count'], after['sets_count'])} |",
        f"| Total Cards (`cards_tabular.parquet`) | {fmt_val(before['total_cards'])} | {fmt_val(after['total_cards'])} | {fmt_delta(before['total_cards'], after['total_cards'])} |",
        f"| Priced Cards (`market_price > 0`) | {fmt_val(before['priced_cards'])} | {fmt_val(after['priced_cards'])} | {fmt_delta(before['priced_cards'], after['priced_cards'])} |",
        f"| Priced Coverage | {fmt_val(before['priced_pct'], is_pct=True)} | {fmt_val(after['priced_pct'], is_pct=True)} | {fmt_delta(before['priced_pct'], after['priced_pct'], is_pct=True)} |",
        f"| Median Market Price (USD) | {fmt_val(before['median_market_price'], is_currency=True)} | {fmt_val(after['median_market_price'], is_currency=True)} | {fmt_delta(before['median_market_price'], after['median_market_price'], is_currency=True)} |",
        f"| Mean Market Price (USD) | {fmt_val(before['mean_market_price'], is_currency=True)} | {fmt_val(after['mean_market_price'], is_currency=True)} | {fmt_delta(before['mean_market_price'], after['mean_market_price'], is_currency=True)} |",
        f"| Vintage Training Pool (`< 2016`) | {fmt_val(before['train_cards_count'])} | {fmt_val(after['train_cards_count'])} | {fmt_delta(before['train_cards_count'], after['train_cards_count'])} |",
        f"| Modern Query Pool (`>= 2016`) | {fmt_val(before['query_cards_count'])} | {fmt_val(after['query_cards_count'])} | {fmt_delta(before['query_cards_count'], after['query_cards_count'])} |",
        "",
    ]

    if new_set_ids:
        lines.append(f"### Newly Discovered Physical Sets ({len(new_set_ids)})")
        lines.append("")
        lines.append(", ".join(f"`{sid}`" for sid in new_set_ids))
        lines.append("")

    if fetch_summary:
        cov = fetch_summary.get("coverage", {})
        lines.extend([
            "### TCGdex Fetch Diagnostics",
            "",
            f"- **Completion**: `{fetch_summary.get('fetched_cards', 0):,}/{fetch_summary.get('expected_cards', 0):,}` "
            f"(`{fetch_summary.get('completion_ratio', 0.0) * 100:.2f}%`, "
            f"`{len(fetch_summary.get('permanent_404', []))}` permanent 404s, "
            f"`{fetch_summary.get('failed_cards_count', 0)}` failed)",
            f"- **TCG Pocket Excluded**: `{fetch_summary.get('tcgp_sets_excluded', 0)}` sets",
            f"- **Marketplace Coverage**: Full=`{cov.get('full', 0):,}`, "
            f"TCGplayer-only=`{cov.get('tcgplayer_only', 0):,}`, "
            f"Cardmarket-only=`{cov.get('cardmarket_only', 0):,}`, "
            f"None=`{cov.get('none', 0):,}`",
            f"- **Upstream Date**: `{fetch_summary.get('upstream_date')}` "
            f"(share: `{fetch_summary.get('upstream_share', 0.0) * 100:.2f}%`, "
            f"stale: `{fetch_summary.get('stale_upstream')}`)",
            f"- **Catalog Changes**: `{fetch_summary.get('new_cards_count', 0):,}` new cards, "
            f"`{fetch_summary.get('updated_cards_count', 0):,}` metadata updates "
            f"(`cards.json` rewritten: `{fetch_summary.get('cards_json_rewritten')}`)",
            "",
        ])

    bm = validation.get("benchmark")
    if bm:
        tc = bm["target_card"]
        proj = bm["projections"]
        top_nbr = bm["vintage_neighbors"][0]
        curr_str = f"${tc['current_market_price']:,.2f}" if tc.get("current_market_price") else "N/A"
        upside_str = f"{proj['upside_multiplier']}x" if proj.get("upside_multiplier") else "N/A"
        lines.extend([
            "### Post-Train Inference Validation Gate",
            "",
            "- All count, coverage, and JSON serialization assertions **PASSED**.",
            f"- **Benchmark Appraisal (`{tc['card_id']}` — {tc['name']})**: "
            f"Current `{curr_str}` → Projected Vintage Median `${proj['vintage_median_price']:,.2f}` "
            f"(`{upside_str}` upside; top match: `{top_nbr['card_id']}` {top_nbr['name']} @ `{top_nbr['similarity_score']}%` / `${top_nbr['market_price']:,.2f}`).",
            "",
        ])

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full weekly TCG market data refresh, tabular ingestion, model training, and validation."
    )
    parser.add_argument("--skip-fetch", action="store_true", help="Skip Stage 0 live TCGdex fetch and rebuild from existing data/")
    parser.add_argument("--date", type=str, default=None, help="Snapshot date YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent TCGdex API requests (default: 16)")
    parser.add_argument("--min-completion", type=float, default=0.98, help="Completeness threshold for Stage 0 (default: 0.98)")
    parser.add_argument("--no-resume", action="store_true", help="Start Stage 0 without resuming prior checkpoint")
    parser.add_argument(
        "--trigger",
        type=str,
        default="manual",
        choices=["manual", "scheduled"],
        help="Trigger label recorded in status.json and report",
    )
    parser.add_argument(
        "--report-out",
        type=str,
        default=None,
        help="Optional path to write the Markdown summary report (e.g. refresh_summary.md)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    python_exe = sys.executable

    print(f"Starting Weekly Market Data Refresh ({run_date}) in {BASE_DIR}...", flush=True)
    before_metrics = capture_metrics(BASE_DIR)
    timings: Dict[str, float] = {}
    fetch_summary: Optional[Dict[str, Any]] = None

    # Stage 0: Live TCGdex Market Fetch
    if not args.skip_fetch:
        with tempfile.NamedTemporaryFile(prefix="tcgdex_fetch_", suffix=".json", delete=False) as tf:
            summary_json_path = tf.name
        try:
            fetch_cmd = [
                python_exe,
                os.path.join("scripts", "fetch_tcgdex_market.py"),
                "--date", run_date,
                "--concurrency", str(args.concurrency),
                "--min-completion", str(args.min_completion),
                "--trigger", args.trigger,
                "--summary-json", summary_json_path,
            ]
            if args.no_resume:
                fetch_cmd.append("--no-resume")
            timings["fetch"] = run_step("Stage 0 — Live TCGdex Fetch", fetch_cmd, cwd=BASE_DIR)
            if os.path.exists(summary_json_path):
                with open(summary_json_path, "r", encoding="utf-8") as f:
                    fetch_summary = json.load(f)
        finally:
            if os.path.exists(summary_json_path):
                try:
                    os.remove(summary_json_path)
                except OSError:
                    pass
    else:
        print("Skipping Stage 0 (--skip-fetch specified).", flush=True)

    # Stage 1: Tabular Ingestion
    timings["ingest"] = run_step(
        "Stage 1 — Tabular Ingestion",
        [python_exe, os.path.join("scripts", "ingest_to_tabular.py")],
        cwd=BASE_DIR,
    )

    # Stage 2: V2 Model Training
    timings["train"] = run_step(
        "Stage 2 — V2 KNN Model Training",
        [python_exe, "-m", "src.train"],
        cwd=BASE_DIR,
    )

    # Stage 3: Validation Gate
    print(f"\n{'=' * 72}", flush=True)
    print("STAGE: Stage 3 — Post-Refresh Validation Gate", flush=True)
    print(f"{'=' * 72}", flush=True)
    t_val = time.monotonic()
    after_metrics = capture_metrics(BASE_DIR)
    validation = validate_pipeline(before_metrics, after_metrics)
    timings["validate"] = round(time.monotonic() - t_val, 2)
    print(f"Stage 3 validation PASSED in {timings['validate']}s.", flush=True)

    # Stage 4: Markdown Report
    report_md = build_markdown_report(
        run_date=run_date,
        trigger=args.trigger,
        skipped_fetch=args.skip_fetch,
        fetch_summary=fetch_summary,
        before=before_metrics,
        after=after_metrics,
        validation=validation,
        timings=timings,
    )

    print("\n" + report_md, flush=True)

    if args.report_out:
        out_path = os.path.abspath(args.report_out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(report_md + "\n")
        print(f"Saved Markdown summary report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
