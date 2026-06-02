#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import load_config  # noqa: E402
from utils import to_json, write_csv  # noqa: E402


BASE_METRICS = ["raw", "neg", "abs", "trapz"]
EXT_METRICS = ["raw", "neg", "abs", "trapz", "auc_norm", "max_drop", "median_delta"]


def _metric_matrix_from_inputs(detail_df: pd.DataFrame, subj_df: pd.DataFrame) -> pd.DataFrame:
    base = subj_df[["subject_id", "method", "spc_auc"]].copy()
    base["subject_id"] = base["subject_id"].astype(str)
    base["method"] = base["method"].astype(str)
    base["raw"] = base["spc_auc"].astype(float)
    base["neg"] = -base["raw"]
    base["abs"] = base["raw"].abs()

    rows = []
    if hasattr(np, "trapezoid"):
        trapz_fn = np.trapezoid  # NumPy >= 2.0
    elif hasattr(np, "trapz"):
        trapz_fn = np.trapz
    else:
        # Compatibility fallback when both helpers are unavailable.
        def trapz_fn(y: np.ndarray, x: np.ndarray) -> float:
            return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) * 0.5))

    for (subject_id, method), gdf in detail_df.groupby(["subject_id", "method"], sort=False):
        g = gdf.sort_values("k_percent")
        x = g["k_percent"].astype(float).values / 100.0
        y = g["delta_logit"].astype(float).values
        if len(y) == 0:
            trapz = np.nan
            max_drop = np.nan
            median_delta = np.nan
        elif len(y) == 1:
            trapz = float(y[0])
            max_drop = float(y[0])
            median_delta = float(y[0])
        else:
            trapz = float(trapz_fn(y, x))
            max_drop = float(np.min(y))
            median_delta = float(np.median(y))
        auc_norm = float(trapz / (x.max() - x.min() + 1e-12)) if np.isfinite(trapz) else np.nan
        rows.append(
            {
                "subject_id": str(subject_id),
                "method": str(method),
                "trapz": trapz,
                "auc_norm": auc_norm,
                "max_drop": max_drop,
                "median_delta": median_delta,
            }
        )

    ext_df = pd.DataFrame(rows)
    out = base.merge(ext_df, on=["subject_id", "method"], how="left", validate="one_to_one")
    return out[
        ["subject_id", "method", "raw", "neg", "abs", "trapz", "auc_norm", "max_drop", "median_delta"]
    ]


def _aggregate_metric(metric_df: pd.DataFrame, metric: str, rank_order: str) -> pd.DataFrame:
    sub = metric_df[["subject_id", "method", metric]].rename(columns={metric: "score"}).dropna()
    if sub.empty:
        return pd.DataFrame(
            columns=["metric", "method", "score_mean", "score_std", "n", "score_se", "ci_low", "ci_high", "rank"]
        )

    agg = (
        sub.groupby("method", dropna=False)["score"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "score_mean", "std": "score_std", "count": "n"})
    )
    agg["score_std"] = agg["score_std"].fillna(0.0)
    agg["score_se"] = agg["score_std"] / np.sqrt(agg["n"].clip(lower=1))
    agg["ci_low"] = agg["score_mean"] - 1.96 * agg["score_se"]
    agg["ci_high"] = agg["score_mean"] + 1.96 * agg["score_se"]
    ascending = str(rank_order).lower() == "asc"
    agg = agg.sort_values(["score_mean", "method"], ascending=[ascending, True]).reset_index(drop=True)
    agg["rank"] = np.arange(1, len(agg) + 1)
    agg.insert(0, "metric", metric)
    return agg[["metric", "method", "score_mean", "score_std", "n", "score_se", "ci_low", "ci_high", "rank"]]


def _pairwise(metric_df: pd.DataFrame, metric: str) -> pd.DataFrame:
    sub = metric_df[["subject_id", "method", metric]].rename(columns={metric: "score"}).dropna()
    methods = sorted(sub["method"].astype(str).unique().tolist())
    rows = []
    for i, ma in enumerate(methods):
        for mb in methods[i + 1 :]:
            a = sub[sub["method"] == ma][["subject_id", "score"]].rename(columns={"score": "a"})
            b = sub[sub["method"] == mb][["subject_id", "score"]].rename(columns={"score": "b"})
            m = a.merge(b, on="subject_id", how="inner", validate="one_to_one")
            if len(m) < 5:
                continue
            diff = m["a"].values - m["b"].values
            try:
                t_stat, t_p = ttest_rel(m["a"].values, m["b"].values)
            except Exception:
                t_stat, t_p = np.nan, np.nan
            try:
                w_stat, w_p = wilcoxon(m["a"].values, m["b"].values)
            except Exception:
                w_stat, w_p = np.nan, np.nan
            dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
            rows.append(
                {
                    "metric": metric,
                    "method_A": ma,
                    "method_B": mb,
                    "n": int(len(m)),
                    "mean_diff_A_minus_B": float(np.mean(diff)),
                    "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
                    "t_p": float(t_p) if np.isfinite(t_p) else np.nan,
                    "wilcoxon_stat": float(w_stat) if np.isfinite(w_stat) else np.nan,
                    "wilcoxon_p": float(w_p) if np.isfinite(w_p) else np.nan,
                    "dz": dz,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "metric",
            "method_A",
            "method_B",
            "n",
            "mean_diff_A_minus_B",
            "t_stat",
            "t_p",
            "wilcoxon_stat",
            "wilcoxon_p",
            "dz",
        ],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-aggregate SPC metrics with alternative definitions")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument("--extended", action="store_true", help="Also compute extended metric set for mode2 package")
    return p.parse_args()


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _compute_set(
    *,
    metric_df: pd.DataFrame,
    expected_methods: list[str],
    metrics: list[str],
    rank_order: str,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    summary_frames = []
    pair_frames = []
    top_methods: dict[str, str] = {}

    for metric in metrics:
        s = _aggregate_metric(metric_df, metric=metric, rank_order=rank_order)
        methods_here = sorted(s["method"].astype(str).unique().tolist())
        if methods_here != expected_methods:
            raise ValueError(f"Metric {metric} methods mismatch. expected={expected_methods}, actual={methods_here}")
        summary_frames.append(s)
        pair_frames.append(_pairwise(metric_df, metric=metric))
        top_methods[metric] = str(s.iloc[0]["method"])

    summary = pd.concat(summary_frames, ignore_index=True)
    pairwise = pd.concat(pair_frames, ignore_index=True)
    top_counts = Counter(top_methods.values())
    consensus, count = top_counts.most_common(1)[0]
    top1_agreement_rate = float(count / len(metrics))
    status = "stable" if top1_agreement_rate >= threshold else "unstable"

    summary["top_method"] = summary["metric"].map(top_methods)
    summary["top1_consensus_method"] = consensus
    summary["top1_agreement_rate"] = top1_agreement_rate
    summary["convergence_status"] = status
    return summary, pairwise, {
        "metric_set": metrics,
        "top_method_by_metric": top_methods,
        "top1_consensus_method": consensus,
        "top1_agreement_rate": top1_agreement_rate,
        "threshold": threshold,
        "status": status,
    }


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    analysis_dir = cfg.paths.output_root / "analysis"
    detail_path = analysis_dir / "spc_cf_detail.csv"
    subj_path = analysis_dir / "spc_auc_subject.csv"

    if not detail_path.exists() or not subj_path.exists():
        print("Missing input files for SPC reaggregation.")
        return 1

    detail_df = pd.read_csv(detail_path)
    subj_df = pd.read_csv(subj_path)
    if detail_df.empty or subj_df.empty:
        print("SPC inputs are empty; reaggregation requires non-empty computed data.")
        return 1

    expected_methods = sorted(cfg.saliency.methods)
    actual_methods = sorted(subj_df["method"].dropna().astype(str).unique().tolist())
    if actual_methods != expected_methods:
        print(f"Method mismatch. expected={expected_methods}, actual={actual_methods}")
        return 1

    metric_df = _metric_matrix_from_inputs(detail_df, subj_df)
    threshold = float(cfg.analysis.spc_convergence_thresholds["reaggregation_top1_agreement_min"])

    base_summary, base_pair, base_info = _compute_set(
        metric_df=metric_df,
        expected_methods=expected_methods,
        metrics=BASE_METRICS,
        rank_order=cfg.analysis.spc_rank_order,
        threshold=threshold,
    )
    write_csv(
        base_summary,
        analysis_dir / "spc_reaggregation_summary.csv",
        columns=[
            "metric",
            "method",
            "score_mean",
            "score_std",
            "n",
            "score_se",
            "ci_low",
            "ci_high",
            "rank",
            "top_method",
            "top1_consensus_method",
            "top1_agreement_rate",
            "convergence_status",
        ],
    )
    write_csv(
        base_pair,
        analysis_dir / "spc_reaggregation_pairwise.csv",
        columns=[
            "metric",
            "method_A",
            "method_B",
            "n",
            "mean_diff_A_minus_B",
            "t_stat",
            "t_p",
            "wilcoxon_stat",
            "wilcoxon_p",
            "dz",
        ],
    )

    # Preserve existing outputs consumed by earlier pipeline.
    def_audit_path = analysis_dir / "spc_definition_audit.json"
    base_audit = json.loads(def_audit_path.read_text(encoding="utf-8")) if def_audit_path.exists() else {}
    base_audit.update(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "spc_delta_definition": cfg.analysis.spc_delta_definition,
            "spc_k_list": [int(k) for k in cfg.analysis.spc_k_list],
            "spc_subject_scope": cfg.analysis.spc_subject_scope,
            "spc_rank_metric": cfg.analysis.spc_rank_metric,
            "spc_rank_order": cfg.analysis.spc_rank_order,
            "spc_tie_break": cfg.analysis.spc_tie_break,
            "reaggregation": {
                **base_info,
                "n_subjects": int(metric_df["subject_id"].nunique()),
                "n_methods": int(metric_df["method"].nunique()),
                "source_files": {
                    "spc_cf_detail": str(detail_path),
                    "spc_auc_subject": str(subj_path),
                },
            },
        }
    )
    to_json(base_audit, def_audit_path)

    ranking_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spc_rank_metric": cfg.analysis.spc_rank_metric,
        "spc_rank_order": cfg.analysis.spc_rank_order,
        "spc_tie_break": cfg.analysis.spc_tie_break,
        "ranking": [
            {
                "rank": int(r["rank"]),
                "method": str(r["method"]),
                "metric_name": "raw",
                "metric_value": float(r["score_mean"]),
            }
            for _, r in base_summary[base_summary["metric"] == "raw"].sort_values("rank").iterrows()
        ],
        "reaggregation_rankings": {
            metric: [
                {"rank": int(r["rank"]), "method": str(r["method"]), "score_mean": float(r["score_mean"])}
                for _, r in base_summary[base_summary["metric"] == metric].sort_values("rank").iterrows()
            ]
            for metric in BASE_METRICS
        },
    }
    to_json(ranking_payload, analysis_dir / "spc_ranking_rule.json")

    seed_report_path = analysis_dir / "seed20_sensitivity_report.json"
    preproc_report_path = analysis_dir / "preprocess_factorial_report.json"
    superiority_report_path = analysis_dir / "spc_superiority_report.json"
    seed_report = _load_optional_json(seed_report_path)
    preproc_report = _load_optional_json(preproc_report_path)
    superiority_report = _load_optional_json(superiority_report_path)

    dep_status = {
        "seed_sensitivity": "missing" if seed_report is None else str(seed_report.get("status", "unknown")),
        "preprocess_factorial": "missing" if preproc_report is None else str(preproc_report.get("status", "unknown")),
        "spc_superiority": "missing" if superiority_report is None else str(superiority_report.get("status", "unknown")),
    }
    required_dep_keys = ["seed_sensitivity", "preprocess_factorial"]
    dep_insufficient = any(
        str(dep_status.get(k, "")).startswith("insufficient") or str(dep_status.get(k, "")) == "missing"
        for k in required_dep_keys
    )
    dep_unstable = any(
        str(dep_status.get(k, "")) in {"unstable", "high_variance", "fail_fast_stop"}
        for k in required_dep_keys
    )

    if dep_insufficient:
        conv_status = "insufficient_execution"
        conv_reason = (
            "dependency reports are missing/insufficient: "
            "seed={seed}, preprocess={preprocess}".format(
                seed=dep_status["seed_sensitivity"],
                preprocess=dep_status["preprocess_factorial"],
            )
        )
        conv_cause = "execution"
    elif base_info["status"] != "stable" or dep_unstable:
        conv_status = "unstable"
        conv_reason = (
            f"top1_agreement_rate={base_info['top1_agreement_rate']:.3f} < {threshold:.3f} "
            "or dependency instability remains"
        )
        conv_cause = "result"
    else:
        conv_status = "stable"
        conv_reason = (
            f"top1_agreement_rate={base_info['top1_agreement_rate']:.3f} "
            f"(>= {threshold:.3f}) with stable dependencies"
        )
        conv_cause = "none"

    convergence_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": conv_status,
        "cause_class": conv_cause,
        "reason": conv_reason,
        "thresholds": cfg.analysis.spc_convergence_thresholds,
        "dependency_status": dep_status,
        "evidence": {
            "reaggregation": base_info,
            "seed_sensitivity": seed_report,
            "preprocess_factorial": preproc_report,
            "spc_superiority": superiority_report,
        },
        "evidence_paths": {
            "reaggregation_summary": str(analysis_dir / "spc_reaggregation_summary.csv"),
            "seed_sensitivity": str(seed_report_path),
            "preprocess_factorial": str(preproc_report_path),
            "spc_superiority": str(superiority_report_path),
        },
    }
    to_json(convergence_payload, analysis_dir / "spc_convergence_decision.json")

    if args.extended:
        ext_summary, ext_pair, ext_info = _compute_set(
            metric_df=metric_df,
            expected_methods=expected_methods,
            metrics=EXT_METRICS,
            rank_order=cfg.analysis.spc_rank_order,
            threshold=threshold,
        )
        ext_summary_path = analysis_dir / "spc_reaggregation_extended_summary.csv"
        ext_pair_path = analysis_dir / "spc_reaggregation_extended_pairwise.csv"
        write_csv(
            ext_summary,
            ext_summary_path,
            columns=[
                "metric",
                "method",
                "score_mean",
                "score_std",
                "n",
                "score_se",
                "ci_low",
                "ci_high",
                "rank",
                "top_method",
                "top1_consensus_method",
                "top1_agreement_rate",
                "convergence_status",
            ],
        )
        write_csv(
            ext_pair,
            ext_pair_path,
            columns=[
                "metric",
                "method_A",
                "method_B",
                "n",
                "mean_diff_A_minus_B",
                "t_stat",
                "t_p",
                "wilcoxon_stat",
                "wilcoxon_p",
                "dz",
            ],
        )

        if dep_insufficient:
            ext_status = "insufficient_execution"
            ext_cause = "execution"
            ext_pass = False
            ext_reason = (
                "dependency reports are missing/insufficient: "
                f"seed={dep_status['seed_sensitivity']}, preprocess={dep_status['preprocess_factorial']}"
            )
        elif ext_info["status"] != "stable" or dep_unstable:
            ext_status = "unstable"
            ext_cause = "result"
            ext_pass = False
            ext_reason = (
                f"top1_agreement_rate={ext_info['top1_agreement_rate']:.3f} < {threshold:.3f} "
                "or dependency instability remains"
            )
        else:
            ext_status = "stable"
            ext_cause = "none"
            ext_pass = True
            ext_reason = (
                f"top1_agreement_rate={ext_info['top1_agreement_rate']:.3f} "
                f"(>= {threshold:.3f}) with stable dependencies"
            )

        ext_report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(Path(args.config).resolve()),
            "canonical_output_root": str(cfg.paths.output_root.resolve()),
            "status": ext_status,
            "cause_class": ext_cause,
            "pass": ext_pass,
            "reason": ext_reason,
            "thresholds": {"reaggregation_top1_agreement_min": threshold},
            "top1_agreement_rate": ext_info["top1_agreement_rate"],
            "metric_set": ext_info["metric_set"],
            "dependency_status": dep_status,
            "evidence_paths": {
                "summary_csv": str(ext_summary_path),
                "pairwise_csv": str(ext_pair_path),
                "spc_cf_detail": str(detail_path),
                "spc_auc_subject": str(subj_path),
            },
        }
        to_json(ext_report, analysis_dir / "spc_reaggregation_extended_report.json")
        print(f"Saved: {ext_summary_path}")
        print(f"Saved: {ext_pair_path}")
        print(f"Saved: {analysis_dir / 'spc_reaggregation_extended_report.json'}")

    print(f"Saved: {analysis_dir / 'spc_reaggregation_summary.csv'}")
    print(f"Saved: {analysis_dir / 'spc_reaggregation_pairwise.csv'}")
    print(f"Saved: {analysis_dir / 'spc_definition_audit.json'}")
    print(f"Saved: {analysis_dir / 'spc_ranking_rule.json'}")
    print(f"Saved: {analysis_dir / 'spc_convergence_decision.json'}")
    if conv_status == "insufficient_execution":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
