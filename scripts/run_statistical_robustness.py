#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run statistical robustness checks with bootstrap CIs")
    p.add_argument(
        "--config",
        default=str(ROOT / "configs" / "experiment_full_strict.yaml"),
        help="Experiment config path, or robustness config path (compat mode)",
    )
    p.add_argument("--robust-config", default=str(ROOT / "configs" / "statistical_robustness.yaml"))
    return p.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_iter: int,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[float, float, float] | None:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    point = float(stat_fn(vals))
    if not math.isfinite(point):
        return None
    if vals.size == 1:
        return point, point, point

    stats = np.empty(int(n_iter), dtype=float)
    for i in range(int(n_iter)):
        idx = rng.integers(0, vals.size, size=vals.size)
        sample = vals[idx]
        stats[i] = float(stat_fn(sample))
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return None

    low_q = 100.0 * (alpha / 2.0)
    high_q = 100.0 * (1.0 - alpha / 2.0)
    ci_low = float(np.percentile(stats, low_q))
    ci_high = float(np.percentile(stats, high_q))
    return point, ci_low, ci_high


def _pass_ge(ci_low: float, threshold: float) -> bool:
    return bool(ci_low >= threshold)


def _extract_seed_inputs(analysis: Path) -> tuple[np.ndarray, np.ndarray]:
    p = analysis / "seed20_sensitivity_report.json"
    if not p.exists():
        return np.array([], dtype=float), np.array([], dtype=float)
    payload = _read_json(p)

    pair_vals = []
    for row in payload.get("rank_spearman_pairs", []):
        v = row.get("rank_spearman")
        if v is None:
            continue
        try:
            fv = float(v)
        except Exception:
            continue
        if math.isfinite(fv):
            pair_vals.append(fv)

    top_methods = [str(r.get("top_method")) for r in payload.get("runs", []) if str(r.get("status")) == "pass" and r.get("top_method")]
    if len(top_methods) == 0:
        return np.asarray(pair_vals, dtype=float), np.array([], dtype=float)

    # Encode top-method agreement as Bernoulli samples relative to consensus method.
    consensus = pd.Series(top_methods).value_counts().index[0]
    bern = np.asarray([1.0 if tm == consensus else 0.0 for tm in top_methods], dtype=float)
    return np.asarray(pair_vals, dtype=float), bern


def _extract_reaggregation_inputs(analysis: Path) -> np.ndarray:
    p = analysis / "spc_reaggregation_extended_summary.csv"
    if not p.exists():
        return np.array([], dtype=float)
    df = pd.read_csv(p)
    if df.empty or "metric" not in df.columns or "top_method" not in df.columns:
        return np.array([], dtype=float)
    top_by_metric = df.groupby("metric", as_index=False).first()[["metric", "top_method"]]
    if top_by_metric.empty:
        return np.array([], dtype=float)
    consensus = top_by_metric["top_method"].value_counts().index[0]
    bern = np.asarray((top_by_metric["top_method"] == consensus).astype(float).tolist(), dtype=float)
    return bern


def _extract_model_family_inputs(analysis: Path) -> np.ndarray:
    p = analysis / "model_family_robustness_report.json"
    if not p.exists():
        return np.array([], dtype=float)
    payload = _read_json(p)
    vals = []
    for row in payload.get("pairwise_rank_corr", []):
        v = row.get("rank_corr")
        if v is None:
            continue
        try:
            fv = float(v)
        except Exception:
            continue
        if math.isfinite(fv):
            vals.append(fv)
    return np.asarray(vals, dtype=float)


def _to_float_array(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        return np.array([], dtype=float)
    return pd.to_numeric(df[column], errors="coerce").astype(float).to_numpy()


def _extract_external_inputs(analysis: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loso_path = analysis / "loso_jaccard_lwar.csv"
    net_path = analysis / "network_spearman_lwar.csv"
    if not loso_path.exists() or not net_path.exists():
        return np.array([], dtype=float), np.array([], dtype=float), np.array([], dtype=float)

    loso = pd.read_csv(loso_path)
    net = pd.read_csv(net_path)
    loso_all = _to_float_array(loso, "jaccard")
    if "top_n" in loso.columns and "jaccard" in loso.columns:
        top_n = pd.to_numeric(loso["top_n"], errors="coerce")
        jaccard = pd.to_numeric(loso["jaccard"], errors="coerce")
        mask = top_n == 10
        loso_n10 = jaccard[mask].astype(float).to_numpy()
    else:
        loso_n10 = np.array([], dtype=float)
    net_vals = _to_float_array(net, "spearman_r")
    sign = np.asarray((loso_all > 0.0).astype(float), dtype=float) if loso_all.size > 0 else np.array([], dtype=float)
    return sign, net_vals, loso_n10


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    raw_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    robust_cfg_path = Path(args.robust_config).resolve()

    # Compatibility: allow --config to point directly to robustness config.
    if "paths" in raw_cfg and isinstance(raw_cfg.get("paths"), dict):
        cfg = raw_cfg
        robust_cfg = yaml.safe_load(robust_cfg_path.read_text(encoding="utf-8")) or {}
    else:
        cfg = yaml.safe_load((ROOT / "configs" / "experiment_full_strict.yaml").read_text(encoding="utf-8")) or {}
        robust_cfg_path = config_path
        robust_cfg = raw_cfg

    out_root = Path(cfg["paths"]["output_root"]).resolve()
    analysis = out_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)

    bs = dict(robust_cfg.get("bootstrap") or {})
    n_iter = int(bs.get("n_iter", 2000))
    alpha = float(bs.get("alpha", 0.05))
    rng = np.random.default_rng(int(bs.get("random_seed", 42)))

    th = dict(robust_cfg.get("thresholds") or {})

    dependency_reports = {
        "seed20_sensitivity": analysis / "seed20_sensitivity_report.json",
        "preprocess_factorial": analysis / "preprocess_factorial_report.json",
        "spc_reaggregation_extended": analysis / "spc_reaggregation_extended_report.json",
        "model_family_robustness": analysis / "model_family_robustness_report.json",
        "external_validity": analysis / "external_validity_report.json",
    }
    blocked_by_execution: dict[str, str] = {}
    for name, path in dependency_reports.items():
        if not path.exists():
            blocked_by_execution[name] = "missing_report"
            continue
        payload = _read_json(path)
        st = str(payload.get("status", "unknown"))
        if st.startswith("insufficient"):
            blocked_by_execution[name] = st

    seed_spr_samples, seed_top1_bern = _extract_seed_inputs(analysis)
    reagg_bern = _extract_reaggregation_inputs(analysis)
    model_corr = _extract_model_family_inputs(analysis)
    sign_consistency, net_vals, loso_n10 = _extract_external_inputs(analysis)

    metric_specs = [
        ("seed_rank_spearman_mean", seed_spr_samples, np.mean, float(th.get("seed_rank_spearman_mean_min", 0.80)), "analysis/seed20_sensitivity_report.json"),
        ("seed_top1_agreement_rate", seed_top1_bern, np.mean, float(th.get("seed_top1_agreement_min", 0.67)), "analysis/seed20_sensitivity_report.json"),
        ("reaggregation_top1_agreement_rate", reagg_bern, np.mean, float(th.get("reaggregation_top1_agreement_min", 0.75)), "analysis/spc_reaggregation_extended_summary.csv"),
        ("model_family_mean_rank_corr", model_corr, np.mean, float(th.get("model_family_mean_rank_corr_min", 0.70)), "analysis/model_family_robustness_report.json"),
        ("external_sign_consistency_rate", sign_consistency, np.mean, float(th.get("external_sign_consistency_min", 0.80)), "analysis/loso_jaccard_lwar.csv"),
        ("external_network_spearman_mean", net_vals, np.mean, float(th.get("external_network_spearman_mean_min", 0.60)), "analysis/network_spearman_lwar.csv"),
        ("external_loso_n10_mean", loso_n10, np.mean, float(th.get("external_loso_n10_mean_min", 0.50)), "analysis/loso_jaccard_lwar.csv"),
    ]

    if blocked_by_execution:
        detail_rows: list[dict[str, Any]] = []
        failed_metrics: list[str] = []
        failed_metrics_detail: dict[str, str] = {}
        evidence_paths: dict[str, str] = {}
        block_reason = "; ".join(f"{k}={v}" for k, v in blocked_by_execution.items())
        for metric_name, _samples, _stat_fn, threshold, rel_src in metric_specs:
            src_path = str((analysis.parent / rel_src).resolve())
            evidence_paths[metric_name] = src_path
            failed_metrics.append(metric_name)
            failed_metrics_detail[metric_name] = f"blocked_by_execution: {block_reason}"
            detail_rows.append(
                {
                    "experiment_id": str(robust_cfg.get("experiment_id", "statistical_robustness")),
                    "condition_id": "bootstrap_ci",
                    "metric": metric_name,
                    "value": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "threshold": float(threshold),
                    "pass": False,
                    "failure_reason": failed_metrics_detail[metric_name],
                    "source_file": src_path,
                }
            )

        summary_df = pd.DataFrame(detail_rows)
        summary_path = analysis / "statistical_robustness_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(robust_cfg_path),
            "canonical_output_root": str(out_root),
            "status": "insufficient_execution",
            "thresholds": th,
            "pass": False,
            "reason": f"dependency reports insufficient: {block_reason}",
            "blocked_by_execution": blocked_by_execution,
            "evidence_paths": evidence_paths,
            "bootstrap": {
                "n_iter": n_iter,
                "alpha": alpha,
            },
            "failed_metrics": failed_metrics,
            "failed_metrics_detail": failed_metrics_detail,
            "summary_csv": str(summary_path),
        }
        report_path = analysis / "statistical_robustness_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {summary_path}")
        print(f"Saved: {report_path}")
        print("Statistical robustness status: insufficient_execution")
        return 1

    detail_rows: list[dict[str, Any]] = []
    failed_metrics: list[str] = []
    failed_metrics_detail: dict[str, str] = {}
    evidence_paths: dict[str, str] = {}

    for metric_name, samples, stat_fn, threshold, rel_src in metric_specs:
        finite_samples = np.asarray(samples, dtype=float)
        finite_samples = finite_samples[np.isfinite(finite_samples)]
        ci = _bootstrap_ci(finite_samples, stat_fn, n_iter=n_iter, alpha=alpha, rng=rng)
        src_path = str((analysis.parent / rel_src).resolve())
        evidence_paths[metric_name] = src_path

        if ci is None:
            fail_reason = "no_finite_samples" if finite_samples.size == 0 else "ci_unavailable_from_samples"
            row = {
                "experiment_id": str(robust_cfg.get("experiment_id", "statistical_robustness")),
                "condition_id": "bootstrap_ci",
                "metric": metric_name,
                "value": np.nan,
                "ci_low": np.nan,
                "ci_high": np.nan,
                "threshold": float(threshold),
                "pass": False,
                "failure_reason": fail_reason,
                "source_file": src_path,
            }
            failed_metrics.append(metric_name)
            failed_metrics_detail[metric_name] = fail_reason
        else:
            point, ci_low, ci_high = ci
            ok = _pass_ge(ci_low, float(threshold))
            row = {
                "experiment_id": str(robust_cfg.get("experiment_id", "statistical_robustness")),
                "condition_id": "bootstrap_ci",
                "metric": metric_name,
                "value": float(point),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "threshold": float(threshold),
                "pass": bool(ok),
                "failure_reason": "" if ok else f"ci_low={ci_low:.6g} < threshold={float(threshold):.6g}",
                "source_file": src_path,
            }
            if not ok:
                failed_metrics.append(metric_name)
                failed_metrics_detail[metric_name] = str(row["failure_reason"])

        detail_rows.append(row)

    summary_df = pd.DataFrame(detail_rows)
    summary_path = analysis / "statistical_robustness_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    pass_all = len(failed_metrics) == 0
    status = "stable" if pass_all else "unstable"
    reason = "bootstrap lower CI satisfies all thresholds" if pass_all else f"failed metrics: {failed_metrics}"

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(robust_cfg_path),
        "canonical_output_root": str(out_root),
        "status": status,
        "thresholds": th,
        "pass": bool(pass_all),
        "reason": reason,
        "blocked_by_execution": blocked_by_execution,
        "evidence_paths": evidence_paths,
        "bootstrap": {
            "n_iter": n_iter,
            "alpha": alpha,
        },
        "failed_metrics": failed_metrics,
        "failed_metrics_detail": failed_metrics_detail,
        "summary_csv": str(summary_path),
    }
    report_path = analysis / "statistical_robustness_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved: {summary_path}")
    print(f"Saved: {report_path}")
    print(f"Statistical robustness status: {status}")
    return 0 if pass_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
