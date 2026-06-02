#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export matrix-aggregate paper metrics for unified preprocessing runs")
    p.add_argument("--output-root", required=True, help="Unified run root containing analysis/preproc_four_patterns_* artifacts")
    p.add_argument("--selection-json", default="")
    p.add_argument("--run-summary-csv", default="")
    p.add_argument("--condition-summary-csv", default="")
    p.add_argument("--paired-delta-csv", default="")
    p.add_argument("--variance-csv", default="")
    p.add_argument("--latex", action="store_true", help="Also write macros_unified_generated.tex")
    p.add_argument("--allow-partial", action="store_true", help="Allow export even when selected condition has no completed rows")
    return p.parse_args()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _f(v: Any) -> float | None:
    try:
        x = float(v)
    except Exception:
        return None
    if not np.isfinite(x):
        return None
    return float(x)


def _summary_delta(df: pd.DataFrame, selected_cond: str) -> list[dict[str, Any]]:
    if df.empty or "preprocess_condition" not in df.columns:
        return []
    sub = df[df["preprocess_condition"].astype(str) == str(selected_cond)].copy()
    if sub.empty:
        return []
    rows: list[dict[str, Any]] = []
    for metric, g in sub.groupby("metric", dropna=False):
        vals = g["delta_vs_reference"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if vals.empty:
            continue
        mean = float(vals.mean())
        std = float(vals.std(ddof=0))
        n = int(len(vals))
        se = float(std / np.sqrt(max(n, 1)))
        rows.append(
            {
                "metric": str(metric),
                "n_cells": n,
                "mean_delta_vs_reference": mean,
                "std_delta_vs_reference": std,
                "ci95_low": float(mean - 1.96 * se),
                "ci95_high": float(mean + 1.96 * se),
            }
        )
    rows.sort(key=lambda r: r["metric"])
    return rows


def _write_macros(path: Path, payload: dict[str, Any]) -> None:
    sel = payload.get("selected_condition_summary", {}) or {}
    lines = [
        f"\\newcommand{{\\UnifiedSelectedCondition}}{{{payload.get('selected_preprocess_condition', 'NA')}}}",
        f"\\newcommand{{\\UnifiedSelectionStatus}}{{{payload.get('selection_status', 'unknown')}}}",
        f"\\newcommand{{\\UnifiedCompletedRunsOverall}}{{{payload.get('completed_runs_overall', 0)}}}",
        f"\\newcommand{{\\UnifiedCompletedRunsSelected}}{{{payload.get('completed_runs_selected', 0)}}}",
    ]

    def _mac(name: str, key: str, digits: int = 4) -> None:
        v = _f(sel.get(key))
        if v is None:
            return
        lines.append(f"\\newcommand{{\\{name}}}{{{v:.{digits}f}}}")

    _mac("UnifiedSelectedAurocMean", "test_auroc_mean")
    _mac("UnifiedSelectedAurocStd", "test_auroc_std")
    _mac("UnifiedSelectedF1Mean", "test_f1_mean")
    _mac("UnifiedSelectedLosoN20Mean", "loso_n20_mean")
    _mac("UnifiedSelectedNetworkMean", "network_spearman_mean")
    _mac("UnifiedSelectedSpcTopConsistency", "spc_top_method_consistency")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_csv(path: Path, df: pd.DataFrame, *, columns: list[str] | None = None) -> None:
    if columns is not None:
        for col in columns:
            if col not in df.columns:
                df[col] = np.nan
        df = df[columns]
    df.to_csv(path, index=False)


def main() -> int:
    args = parse_args()
    out_root = Path(args.output_root).resolve()
    analysis = out_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)

    selection_json = Path(args.selection_json).resolve() if str(args.selection_json).strip() else analysis / "preproc_four_patterns_selection_rule.json"
    run_summary_csv = Path(args.run_summary_csv).resolve() if str(args.run_summary_csv).strip() else analysis / "preproc_four_patterns_run_summary.csv"
    condition_summary_csv = Path(args.condition_summary_csv).resolve() if str(args.condition_summary_csv).strip() else analysis / "preproc_four_patterns_condition_summary.csv"
    paired_delta_csv = Path(args.paired_delta_csv).resolve() if str(args.paired_delta_csv).strip() else analysis / "preproc_four_patterns_paired_deltas.csv"
    variance_csv = Path(args.variance_csv).resolve() if str(args.variance_csv).strip() else analysis / "preproc_four_patterns_variance_decomposition.csv"

    required = [selection_json, run_summary_csv, condition_summary_csv, paired_delta_csv, variance_csv]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing unified export inputs:\n  - " + "\n  - ".join(missing))

    selection = json.loads(selection_json.read_text(encoding="utf-8"))
    run_summary = pd.read_csv(run_summary_csv)
    condition_summary = pd.read_csv(condition_summary_csv)
    paired = pd.read_csv(paired_delta_csv)
    variance = pd.read_csv(variance_csv)

    selected = str(selection.get("selected_preprocess_condition", "")).strip()
    selection_status = str(selection.get("status", "unknown"))
    if not selected and not args.allow_partial:
        raise ValueError("selected_preprocess_condition is empty. Re-run after completed compute stage.")

    completed = run_summary[run_summary["run_status"].astype(str) == "completed"].copy()
    completed_selected = completed[completed["preprocess_condition"].astype(str) == selected].copy()

    selected_row = pd.DataFrame()
    if selected:
        selected_row = condition_summary[condition_summary["preprocess_condition"].astype(str) == selected].copy()
    if selected and selected_row.empty and not args.allow_partial:
        raise ValueError(
            f"selected_preprocess_condition={selected} was not found in condition_summary "
            "(likely due to incomplete/failed runs)."
        )

    selected_summary = selected_row.iloc[0].to_dict() if not selected_row.empty else {}
    paired_summary = _summary_delta(paired, selected_cond=selected) if selected else []
    variance_rows = variance.to_dict(orient="records")
    selected_condition_row = {
        "selected_preprocess_condition": selected,
        "selection_status": selection_status,
        "selection_rule_label": "pre_specified_tolerance_rule",
        "selection_rule_role": "heuristic_governance_rule_non_inferential",
        "main_text_numeric_source": "matrix_aggregate_only",
        "anchor_usage": "supplementary_provenance_only",
        "completed_runs_overall": int(len(completed)),
        "completed_runs_selected": int(len(completed_selected)),
        **selected_summary,
    }

    payload = {
        "generated_at_utc": _utc_now(),
        "output_root": str(out_root),
        "source_priority": [
            "analysis/preproc_four_patterns_condition_summary.csv",
            "analysis/preproc_four_patterns_paired_deltas.csv",
            "analysis/preproc_four_patterns_variance_decomposition.csv",
            "analysis/preproc_four_patterns_selection_rule.json",
            "analysis/preproc_four_patterns_run_summary.csv",
        ],
        "selection_status": selection_status,
        "selected_preprocess_condition": selected,
        "selection_rule": selection,
        "completed_runs_overall": int(len(completed)),
        "completed_runs_selected": int(len(completed_selected)),
        "selected_condition_summary": selected_summary,
        "paired_delta_selected_vs_reference_summary": paired_summary,
        "variance_decomposition": variance_rows,
        "selection_governance": {
            "selection_rule_label": "pre_specified_tolerance_rule",
            "selection_rule_role": "heuristic_governance_rule_non_inferential",
            "interpretation_boundary": "selection_rule_is_not_inferential_superiority_testing",
        },
        "claim_boundary": {
            "main_text_numeric_source": "matrix_aggregate_only",
            "anchor_run_usage": "supplementary_provenance_only",
            "selection_policy": "pre_specified_tolerance_rule_no_best_auroc_shortcut",
            "selection_policy_role": "heuristic_governance_rule_non_inferential",
            "confound_positioning": "held_out_cohort_internal_cv_proxy_contextual_analysis",
            "subgroup_scope": "image_model_predictions_only",
            "paired_delta_ci_scope": "approximate_ci_across_aligned_design_cells",
        },
        "evidence_paths": {
            "selection_json": str(selection_json),
            "run_summary_csv": str(run_summary_csv),
            "condition_summary_csv": str(condition_summary_csv),
            "paired_delta_csv": str(paired_delta_csv),
            "variance_csv": str(variance_csv),
        },
    }

    out_json = analysis / "paper_metrics_unified.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out_json}")

    selected_condition_csv = analysis / "paper_metrics_unified_selected_condition.csv"
    _write_csv(
        selected_condition_csv,
        pd.DataFrame([selected_condition_row]),
        columns=[
            "selected_preprocess_condition",
            "selection_status",
            "selection_rule_label",
            "selection_rule_role",
            "main_text_numeric_source",
            "anchor_usage",
            "completed_runs_overall",
            "completed_runs_selected",
            "preprocess_condition",
            "n_runs",
            "test_auroc_mean",
            "test_auroc_std",
            "test_f1_mean",
            "test_f1_std",
            "loso_n20_mean",
            "network_spearman_mean",
            "spc_top_method_mode",
            "spc_top_method_consistency",
        ],
    )
    print(f"Saved: {selected_condition_csv}")

    paired_summary_csv = analysis / "paper_metrics_unified_paired_delta_summary.csv"
    _write_csv(
        paired_summary_csv,
        pd.DataFrame(paired_summary),
        columns=[
            "metric",
            "n_cells",
            "mean_delta_vs_reference",
            "std_delta_vs_reference",
            "ci95_low",
            "ci95_high",
        ],
    )
    print(f"Saved: {paired_summary_csv}")

    variance_export_csv = analysis / "paper_metrics_unified_variance_decomposition.csv"
    _write_csv(
        variance_export_csv,
        pd.DataFrame(variance_rows),
        columns=[
            "metric",
            "n",
            "total_variance",
            "share_preprocess",
            "share_training_seed",
            "share_split_repeat",
            "share_residual",
        ],
    )
    print(f"Saved: {variance_export_csv}")

    if args.latex:
        out_tex = analysis / "macros_unified_generated.tex"
        _write_macros(out_tex, payload)
        print(f"Saved: {out_tex}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
