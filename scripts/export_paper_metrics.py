#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import ExperimentConfig, load_config  # noqa: E402
from utils import to_json  # noqa: E402

PLACEHOLDER_STRINGS = {"na", "n/a", "null", "none", "nan", "dummy", "pseudo", "placeholder"}
CLAIMS_PATH_DEFAULT = ROOT / "configs" / "paper_claims.yaml"
CANONICAL_OUTPUT_ROOT = ROOT / "outputs" / "sal2510_repro_full_strict"
MODE2_INPUT_REPORTS = {
    "seed20_sensitivity": "seed20_sensitivity_report.json",
    "preprocess_factorial": "preprocess_factorial_report.json",
    "spc_reaggregation_extended": "spc_reaggregation_extended_report.json",
    "spc_superiority": "spc_superiority_report.json",
    "model_family_robustness": "model_family_robustness_report.json",
    "external_validity": "external_validity_report.json",
    "statistical_robustness": "statistical_robustness_report.json",
}


def _as_float(v) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except Exception:
        return None
    if not np.isfinite(x):
        return None
    return x


def _summary_stats(series: pd.Series, *, strict: bool, label: str) -> dict[str, float | int | None]:
    if len(series) == 0:
        if strict:
            raise ValueError(f"{label} is empty in strict mode")
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {
        "n": int(len(series)),
        "mean": _as_float(series.mean()),
        "min": _as_float(series.min()),
        "max": _as_float(series.max()),
    }


def _latex_float(v: float, digits: int = 3) -> str:
    return f"{v:.{digits}f}"


def _strict_zero_note(name: str, value: float, *, n: int) -> None:
    if abs(value) < 1e-12:
        print(f"[strict] {name}=0.0 (computed from non-empty data, n={n})")


def _scan_invalid_values(value: Any, path: str = "root") -> list[str]:
    issues: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            issues.extend(_scan_invalid_values(v, f"{path}.{k}"))
        return issues
    if isinstance(value, list):
        for i, v in enumerate(value):
            issues.extend(_scan_invalid_values(v, f"{path}[{i}]"))
        return issues

    if value is None:
        issues.append(f"{path}: null")
        return issues

    if isinstance(value, str):
        s = value.strip().lower()
        if s in PLACEHOLDER_STRINGS:
            issues.append(f"{path}: placeholder string '{value}'")
        return issues

    if isinstance(value, (int, np.integer)):
        return issues

    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            issues.append(f"{path}: non-finite number {value}")
        return issues

    return issues


def _require_nonnull_numeric(name: str, value, *, strict: bool) -> float | None:
    fv = _as_float(value)
    if strict and fv is None:
        raise ValueError(f"{name} is missing/NaN in strict mode")
    return fv


def _validate_metrics_schema(metrics: dict[str, Any], *, strict: bool) -> None:
    required_top = {
        "generated_at_utc",
        "config_path",
        "output_root",
        "meta_method",
        "loso_jaccard",
        "network_spearman",
        "spc_auc_ranking",
        "spc_auc_table",
        "roi_counts",
    }
    missing = sorted(required_top - set(metrics.keys()))
    if missing:
        raise ValueError(f"paper_metrics.json missing required keys: {missing}")

    for n_key in ("10", "20", "30"):
        obj = metrics["loso_jaccard"].get(n_key)
        if obj is None:
            raise ValueError(f"paper_metrics.json missing loso_jaccard[{n_key}]")
        for k in ("n", "mean", "min", "max"):
            if k not in obj:
                raise ValueError(f"paper_metrics.json missing loso_jaccard[{n_key}].{k}")

    for k in ("n", "mean", "min", "max"):
        if k not in metrics["network_spearman"]:
            raise ValueError(f"paper_metrics.json missing network_spearman.{k}")

    for k in ("initial", "qc_non_null", "meta_target"):
        if k not in metrics["roi_counts"]:
            raise ValueError(f"paper_metrics.json missing roi_counts.{k}")

    if strict:
        issues = _scan_invalid_values(metrics)
        if issues:
            raise ValueError("paper_metrics.json contains invalid values:\n  - " + "\n  - ".join(issues))


def _compare_metrics(existing: dict[str, Any], computed: dict[str, Any], *, tol: float = 1e-9) -> None:
    def _cmp_float(label: str, a, b) -> None:
        fa = _as_float(a)
        fb = _as_float(b)
        if fa is None or fb is None:
            raise ValueError(f"Mismatch {label}: non-numeric existing={a}, computed={b}")
        if abs(fa - fb) > tol:
            raise ValueError(f"Mismatch {label}: existing={fa}, computed={fb}")

    for n_key in ("10", "20", "30"):
        ea = existing["loso_jaccard"][n_key]
        ca = computed["loso_jaccard"][n_key]
        if int(ea["n"]) != int(ca["n"]):
            raise ValueError(f"Mismatch loso_jaccard[{n_key}].n: existing={ea['n']}, computed={ca['n']}")
        for field in ("mean", "min", "max"):
            _cmp_float(f"loso_jaccard[{n_key}].{field}", ea[field], ca[field])

    en = existing["network_spearman"]
    cn = computed["network_spearman"]
    if int(en["n"]) != int(cn["n"]):
        raise ValueError(f"Mismatch network_spearman.n: existing={en['n']}, computed={cn['n']}")
    for field in ("mean", "min", "max"):
        _cmp_float(f"network_spearman.{field}", en[field], cn[field])

    if existing.get("spc_auc_ranking", []) != computed.get("spc_auc_ranking", []):
        raise ValueError(
            "Mismatch spc_auc_ranking: "
            f"existing={existing.get('spc_auc_ranking')}, computed={computed.get('spc_auc_ranking')}"
        )

    er = existing["roi_counts"]
    cr = computed["roi_counts"]
    for k in ("initial", "qc_non_null", "meta_target"):
        if int(er[k]) != int(cr[k]):
            raise ValueError(f"Mismatch roi_counts.{k}: existing={er[k]}, computed={cr[k]}")


def _write_macros(out_path: Path, metrics: dict, *, strict: bool) -> None:
    lines = []

    for n_key in ("10", "20", "30"):
        obj = metrics["loso_jaccard"].get(n_key, {})
        mean_v = _require_nonnull_numeric(f"loso_jaccard[{n_key}].mean", obj.get("mean"), strict=strict)
        min_v = _require_nonnull_numeric(f"loso_jaccard[{n_key}].min", obj.get("min"), strict=strict)
        max_v = _require_nonnull_numeric(f"loso_jaccard[{n_key}].max", obj.get("max"), strict=strict)

        if mean_v is None or min_v is None or max_v is None:
            if strict:
                raise ValueError(f"Cannot write LaTeX macros for top_n={n_key}: missing values")
            continue

        _strict_zero_note(f"loso_jaccard[{n_key}].mean", mean_v, n=int(obj.get("n", 0)))
        _strict_zero_note(f"loso_jaccard[{n_key}].min", min_v, n=int(obj.get("n", 0)))
        _strict_zero_note(f"loso_jaccard[{n_key}].max", max_v, n=int(obj.get("n", 0)))

        lines.append(f"\\newcommand{{\\SalLosoJaccardN{n_key}Mean}}{{{_latex_float(mean_v)}}}")
        lines.append(f"\\newcommand{{\\SalLosoJaccardN{n_key}Min}}{{{_latex_float(min_v)}}}")
        lines.append(f"\\newcommand{{\\SalLosoJaccardN{n_key}Max}}{{{_latex_float(max_v)}}}")

    spearman = metrics["network_spearman"]
    sp_mean = _require_nonnull_numeric("network_spearman.mean", spearman.get("mean"), strict=strict)
    sp_min = _require_nonnull_numeric("network_spearman.min", spearman.get("min"), strict=strict)
    sp_max = _require_nonnull_numeric("network_spearman.max", spearman.get("max"), strict=strict)
    if sp_mean is None or sp_min is None or sp_max is None:
        if strict:
            raise ValueError("Cannot write LaTeX macros for network spearman: missing values")
    else:
        _strict_zero_note("network_spearman.mean", sp_mean, n=int(spearman.get("n", 0)))
        _strict_zero_note("network_spearman.min", sp_min, n=int(spearman.get("n", 0)))
        _strict_zero_note("network_spearman.max", sp_max, n=int(spearman.get("n", 0)))
        lines.append(f"\\newcommand{{\\SalNetworkSpearmanMean}}{{{_latex_float(sp_mean)}}}")
        lines.append(f"\\newcommand{{\\SalNetworkSpearmanMin}}{{{_latex_float(sp_min)}}}")
        lines.append(f"\\newcommand{{\\SalNetworkSpearmanMax}}{{{_latex_float(sp_max)}}}")

    ranking = metrics.get("spc_auc_ranking", [])
    if strict and len(ranking) == 0:
        raise ValueError("spc_auc_ranking is empty in strict mode")
    top_method = ranking[0] if ranking else "NA"
    if strict and str(top_method).strip().lower() in PLACEHOLDER_STRINGS:
        raise ValueError(f"Invalid top method in strict mode: {top_method}")
    lines.append(f"\\newcommand{{\\SalSpcTopMethod}}{{{top_method}}}")

    roi = metrics.get("roi_counts", {})
    for key in ("initial", "qc_non_null", "meta_target"):
        val = roi.get(key)
        if strict and (val is None or int(val) <= 0):
            raise ValueError(f"roi_counts.{key} must be >0 in strict mode")
    lines.append(f"\\newcommand{{\\SalRoiInitial}}{{{roi.get('initial')}}}")
    lines.append(f"\\newcommand{{\\SalRoiQc}}{{{roi.get('qc_non_null')}}}")
    lines.append(f"\\newcommand{{\\SalRoiMeta}}{{{roi.get('meta_target')}}}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_metrics(cfg: ExperimentConfig, *, strict: bool) -> dict[str, Any]:
    out_root = cfg.paths.output_root
    analysis_dir = out_root / "analysis"

    loso_path = analysis_dir / f"loso_jaccard_{cfg.analysis.meta_method}.csv"
    net_path = analysis_dir / f"network_spearman_{cfg.analysis.meta_method}.csv"
    spc_path = analysis_dir / "spc_auc_method_summary.csv"
    roi_meta_path = analysis_dir / f"roi_meta_{cfg.analysis.meta_method}.csv"
    roi_long_path = out_root / "roi" / "roi_scores_long.csv"
    roi_labels_path = out_root / "atlas" / "roi_labels.csv"

    required = [loso_path, net_path, spc_path, roi_meta_path, roi_long_path, roi_labels_path]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files for metric export:\n  - " + "\n  - ".join(missing)
        )

    loso = pd.read_csv(loso_path)
    net = pd.read_csv(net_path)
    spc = pd.read_csv(spc_path)
    roi_meta = pd.read_csv(roi_meta_path)
    roi_long = pd.read_csv(roi_long_path)
    roi_labels = pd.read_csv(roi_labels_path)

    loso_metrics: dict[str, dict[str, float | int | None]] = {}
    for n in (10, 20, 30):
        s = loso.loc[loso["top_n"] == n, "jaccard"] if "top_n" in loso.columns else pd.Series(dtype=float)
        loso_metrics[str(n)] = _summary_stats(s.dropna(), strict=strict, label=f"loso_jaccard top_n={n}")

    net_series = net["spearman_r"].dropna() if "spearman_r" in net.columns else pd.Series(dtype=float)
    net_metrics = _summary_stats(net_series, strict=strict, label="network_spearman")

    if spc.empty or "method" not in spc.columns or "spc_auc_mean" not in spc.columns:
        if strict:
            raise ValueError("SPC summary is empty or missing required columns in strict mode")
        ranking = []
        spc_rows = []
    else:
        rank_order = str(cfg.analysis.spc_rank_order).lower()
        ascending = rank_order == "asc"
        spc_sorted = spc.sort_values([cfg.analysis.spc_rank_metric, "method"], ascending=[ascending, True]).reset_index(drop=True)
        ranking = spc_sorted["method"].astype(str).tolist()
        spc_rows = spc_sorted.to_dict(orient="records")

        if strict:
            expected_methods = sorted(cfg.saliency.methods)
            actual_methods = sorted(spc_sorted["method"].astype(str).unique().tolist())
            if actual_methods != expected_methods:
                raise ValueError(
                    f"SPC methods mismatch in strict mode. expected={expected_methods}, actual={actual_methods}"
                )
            numeric_cols = ["spc_auc_mean", "spc_auc_std", "n", "spc_auc_se", "spc_auc_ci_low", "spc_auc_ci_high"]
            for col in numeric_cols:
                if col not in spc_sorted.columns or spc_sorted[col].isna().any():
                    raise ValueError(f"SPC column {col} missing/NaN in strict mode")

    initial_roi = int(roi_labels["roi_id"].nunique()) if "roi_id" in roi_labels.columns else 0
    if roi_long.empty:
        qc_roi = 0
    else:
        filt = roi_long.copy()
        if "method" in filt.columns:
            filt = filt[filt["method"] == cfg.analysis.meta_method]
        filt = filt.dropna(subset=["roi_score"]) if "roi_score" in filt.columns else filt
        qc_roi = int(filt["roi_id"].nunique()) if "roi_id" in filt.columns else 0
    meta_roi = int(roi_meta["roi_id"].nunique()) if "roi_id" in roi_meta.columns else 0

    if strict:
        if initial_roi <= 0 or qc_roi <= 0 or meta_roi <= 0:
            raise ValueError(
                f"ROI counts must be >0 in strict mode. initial={initial_roi}, qc_non_null={qc_roi}, meta_target={meta_roi}"
            )
        for n_key, obj in loso_metrics.items():
            if int(obj.get("n", 0)) <= 0:
                raise ValueError(f"loso_jaccard[{n_key}] has no data in strict mode")
            for field in ("mean", "min", "max"):
                if obj.get(field) is None:
                    raise ValueError(f"loso_jaccard[{n_key}].{field} is missing in strict mode")
        if int(net_metrics.get("n", 0)) <= 0:
            raise ValueError("network_spearman has no data in strict mode")
        for field in ("mean", "min", "max"):
            if net_metrics.get(field) is None:
                raise ValueError(f"network_spearman.{field} is missing in strict mode")

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(cfg.paths.workspace_root / "configs"),
        "output_root": str(out_root.resolve()),
        "meta_method": cfg.analysis.meta_method,
        "loso_jaccard": loso_metrics,
        "network_spearman": net_metrics,
        "spc_auc_ranking": ranking,
        "spc_auc_table": spc_rows,
        "roi_counts": {
            "initial": initial_roi,
            "qc_non_null": qc_roi,
            "meta_target": meta_roi,
        },
    }
    return metrics


def _load_existing_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_get(obj: dict[str, Any], key: str, default: Any = None) -> Any:
    if key not in obj:
        return default
    return obj[key]


def _build_spc_convergence_decision(cfg: ExperimentConfig, analysis_dir: Path) -> dict[str, Any]:
    thresholds = dict(cfg.analysis.spc_convergence_thresholds)
    def_audit_path = analysis_dir / "spc_definition_audit.json"
    reagg_report_path = analysis_dir / "spc_reaggregation_extended_report.json"
    seed_report_path = analysis_dir / "seed20_sensitivity_report.json"
    preproc_report_path = analysis_dir / "preprocess_factorial_report.json"
    seed_legacy_path = analysis_dir / "seed_sensitivity_report.json"
    preproc_legacy_path = analysis_dir / "preprocess_equiv_report.json"

    reagg = None
    if reagg_report_path.exists():
        reagg = _load_existing_metrics(reagg_report_path)
    elif def_audit_path.exists():
        payload = _load_existing_metrics(def_audit_path)
        if isinstance(payload.get("reaggregation"), dict):
            reagg = payload["reaggregation"]

    if seed_report_path.exists():
        seed = _load_existing_metrics(seed_report_path)
    elif seed_legacy_path.exists():
        seed = _load_existing_metrics(seed_legacy_path)
    else:
        seed = None

    if preproc_report_path.exists():
        preproc = _load_existing_metrics(preproc_report_path)
    elif preproc_legacy_path.exists():
        preproc = _load_existing_metrics(preproc_legacy_path)
    else:
        preproc = None

    missing = []
    if reagg is None:
        missing.append("reaggregation")
    if seed is None:
        missing.append("seed_sensitivity")
    if preproc is None:
        missing.append("preprocess_equiv")

    reasons: list[str] = []
    status = "pending_followup"

    if not missing:
        reagg_ok = bool(reagg.get("status") == "stable")
        seed_ok = bool(seed.get("status") == "stable")
        preproc_status = str(preproc.get("status", "unknown"))

        if not reagg_ok:
            status = "unstable"
            reasons.append("SPC reaggregation top1 agreement did not reach threshold")
        elif not seed_ok:
            status = "high_variance"
            reasons.append("Seed sensitivity failed top1/spearman stability thresholds")
        elif preproc_status == "material":
            status = "material"
            reasons.append("Preprocess-equivalent run caused material metric changes")
        else:
            status = "stable"
            reasons.append("All follow-up criteria satisfied")
    else:
        reasons.append("Missing follow-up reports: " + ", ".join(missing))

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reason": "; ".join(reasons),
        "thresholds": thresholds,
        "evidence": {
            "reaggregation": reagg,
            "seed_sensitivity": seed,
            "preprocess_equiv": preproc,
            "missing": missing,
        },
        "evidence_paths": {
            "reaggregation": str(reagg_report_path if reagg_report_path.exists() else def_audit_path),
            "seed_sensitivity": str(seed_report_path if seed_report_path.exists() else seed_legacy_path),
            "preprocess_equiv": str(preproc_report_path if preproc_report_path.exists() else preproc_legacy_path),
        },
    }


def _build_discussion_weighted_factors(cfg: ExperimentConfig, convergence: dict[str, Any]) -> dict[str, Any]:
    weights = {
        "implementation_diff": 0.45,
        "split_diff": 0.30,
        "preprocessing_diff": 0.20,
        "randomness_diff": 0.05,
    }
    th = cfg.analysis.spc_convergence_thresholds
    evidence = convergence.get("evidence", {})
    reagg = evidence.get("reaggregation") if isinstance(evidence, dict) else None
    seed = evidence.get("seed_sensitivity") if isinstance(evidence, dict) else None
    preproc = evidence.get("preprocess_equiv") if isinstance(evidence, dict) else None

    def _clip(v: float) -> float:
        return float(min(max(v, 0.0), 1.0))

    impl_score = 0.0
    impl_rate = _as_float(_safe_get(reagg or {}, "top1_agreement_rate"))
    if impl_rate is not None:
        thr = float(th["reaggregation_top1_agreement_min"])
        impl_score = _clip((thr - impl_rate) / max(thr, 1e-12)) if impl_rate < thr else 0.0

    split_score = 0.0
    seed_top1 = _as_float(_safe_get(seed or {}, "top1_agreement_rate"))
    seed_spr = _as_float(_safe_get(seed or {}, "rank_spearman_mean"))
    if seed_top1 is not None:
        thr_top1 = float(th["seed_top1_agreement_min"])
        split_score = max(split_score, _clip((thr_top1 - seed_top1) / max(thr_top1, 1e-12)) if seed_top1 < thr_top1 else 0.0)
    if seed_spr is not None:
        thr_spr = float(th["seed_rank_spearman_mean_min"])
        split_score = max(split_score, _clip((thr_spr - seed_spr) / max(thr_spr, 1e-12)) if seed_spr < thr_spr else 0.0)

    preproc_status = str(_safe_get(preproc or {}, "status", "unknown"))
    preproc_score = 1.0 if preproc_status == "material" else 0.2

    randomness_score = 0.0
    if seed_spr is not None:
        randomness_score = _clip(1.0 - seed_spr)

    factors = [
        {
            "factor": "implementation_diff",
            "weight": weights["implementation_diff"],
            "score": impl_score,
            "weighted_score": weights["implementation_diff"] * impl_score,
            "evidence": {
                "top1_agreement_rate": impl_rate,
                "threshold": th["reaggregation_top1_agreement_min"],
            },
        },
        {
            "factor": "split_diff",
            "weight": weights["split_diff"],
            "score": split_score,
            "weighted_score": weights["split_diff"] * split_score,
            "evidence": {
                "top1_agreement_rate": seed_top1,
                "rank_spearman_mean": seed_spr,
                "threshold_top1": th["seed_top1_agreement_min"],
                "threshold_spearman": th["seed_rank_spearman_mean_min"],
            },
        },
        {
            "factor": "preprocessing_diff",
            "weight": weights["preprocessing_diff"],
            "score": preproc_score,
            "weighted_score": weights["preprocessing_diff"] * preproc_score,
            "evidence": {
                "status": preproc_status,
            },
        },
        {
            "factor": "randomness_diff",
            "weight": weights["randomness_diff"],
            "score": randomness_score,
            "weighted_score": weights["randomness_diff"] * randomness_score,
            "evidence": {
                "rank_spearman_mean": seed_spr,
            },
        },
    ]

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "weights": weights,
        "factors": factors,
        "total_weighted_score": float(sum(f["weighted_score"] for f in factors)),
    }


def _load_expected_top_method() -> tuple[str, Path | None]:
    if not CLAIMS_PATH_DEFAULT.exists():
        return "unknown", None
    try:
        payload = yaml.safe_load(CLAIMS_PATH_DEFAULT.read_text(encoding="utf-8")) or {}
    except Exception:
        return "unknown", CLAIMS_PATH_DEFAULT

    expected = payload.get("spc_expected_order")
    if isinstance(expected, list) and len(expected) > 0:
        return str(expected[0]), CLAIMS_PATH_DEFAULT
    return "unknown", CLAIMS_PATH_DEFAULT


def _build_spc_adoption_decision(
    metrics: dict[str, Any],
    convergence: dict[str, Any],
    superiority: dict[str, Any] | None,
    *,
    analysis_dir: Path,
) -> dict[str, Any]:
    ranking = [str(x) for x in metrics.get("spc_auc_ranking", [])]
    observed = ranking[0] if ranking else "unknown"
    expected, expected_path = _load_expected_top_method()

    status = str(convergence.get("status", "unknown")).strip() or "unknown"
    convergence_reason = str(convergence.get("reason", "")).strip()
    superiority_status = str((superiority or {}).get("status", "missing")).strip() or "missing"
    superiority_pass = bool((superiority or {}).get("pass", False))
    superiority_reason = str((superiority or {}).get("reason", "")).strip()

    if status == "stable" and superiority_pass and superiority_status == "stable":
        recommendation = "adopt_observed"
        reason = (
            "SPC convergence is stable and superiority test passed; "
            "observed ranking can be adopted."
        )
    else:
        recommendation = "hold_for_revision"
        if convergence_reason and superiority_reason:
            reason = (
                f"SPC convergence status={status}; superiority status={superiority_status}, "
                f"superiority_pass={superiority_pass}; {convergence_reason}; {superiority_reason}"
            )
        elif convergence_reason:
            reason = (
                f"SPC convergence status={status}; superiority status={superiority_status}, "
                f"superiority_pass={superiority_pass}; {convergence_reason}"
            )
        elif superiority_reason:
            reason = (
                f"SPC convergence status={status}; superiority status={superiority_status}, "
                f"superiority_pass={superiority_pass}; {superiority_reason}"
            )
        else:
            reason = (
                f"SPC convergence status={status}; superiority status={superiority_status}, "
                f"superiority_pass={superiority_pass}; hold automatic adoption for revision."
            )

    evidence_paths = {
        "paper_metrics": str(analysis_dir / "paper_metrics.json"),
        "spc_convergence_decision": str(analysis_dir / "spc_convergence_decision.json"),
        "spc_auc_method_summary": str(analysis_dir / "spc_auc_method_summary.csv"),
        "spc_auc_pairwise": str(analysis_dir / "spc_auc_pairwise.csv"),
        "spc_definition_audit": str(analysis_dir / "spc_definition_audit.json"),
        "spc_ranking_rule": str(analysis_dir / "spc_ranking_rule.json"),
        "spc_superiority_report": str(analysis_dir / "spc_superiority_report.json"),
    }
    if expected_path is not None:
        evidence_paths["paper_claims"] = str(expected_path)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "reason": reason,
        "top_method_observed": observed,
        "top_method_expected": expected,
        "recommendation": recommendation,
        "superiority_pass": superiority_pass,
        "superiority_status": superiority_status,
        "evidence_paths": evidence_paths,
    }


def _build_numeric_source_contract(*, metrics: dict[str, Any], analysis_dir: Path) -> dict[str, Any]:
    macro_map = {
        "loso_jaccard_n10_mean": "\\SalLosoJaccardN10Mean",
        "loso_jaccard_n10_min": "\\SalLosoJaccardN10Min",
        "loso_jaccard_n10_max": "\\SalLosoJaccardN10Max",
        "loso_jaccard_n20_mean": "\\SalLosoJaccardN20Mean",
        "loso_jaccard_n20_min": "\\SalLosoJaccardN20Min",
        "loso_jaccard_n20_max": "\\SalLosoJaccardN20Max",
        "loso_jaccard_n30_mean": "\\SalLosoJaccardN30Mean",
        "loso_jaccard_n30_min": "\\SalLosoJaccardN30Min",
        "loso_jaccard_n30_max": "\\SalLosoJaccardN30Max",
        "network_spearman_mean": "\\SalNetworkSpearmanMean",
        "network_spearman_min": "\\SalNetworkSpearmanMin",
        "network_spearman_max": "\\SalNetworkSpearmanMax",
        "spc_top_method": "\\SalSpcTopMethod",
        "roi_initial": "\\SalRoiInitial",
        "roi_qc_non_null": "\\SalRoiQc",
        "roi_meta_target": "\\SalRoiMeta",
    }

    metric_source_map: dict[str, Any] = {}
    for metric_name, macro_name in macro_map.items():
        metric_source_map[metric_name] = {
            "preferred_source": "analysis/macros_generated.tex",
            "fallback_source": "analysis/paper_metrics.json",
            "macro_name": macro_name,
        }

    metric_source_map["spc_ranking_order"] = {
        "preferred_source": "analysis/paper_metrics.json",
        "fallback_source": None,
        "macro_name": None,
    }
    metric_source_map["spc_convergence_status"] = {
        "preferred_source": "analysis/spc_convergence_decision.json",
        "fallback_source": None,
        "macro_name": None,
    }
    metric_source_map["spc_adoption_recommendation"] = {
        "preferred_source": "analysis/spc_adoption_decision.json",
        "fallback_source": None,
        "macro_name": None,
    }

    prior_adoption = (
        _load_existing_metrics(analysis_dir / "spc_adoption_decision.json")
        if (analysis_dir / "spc_adoption_decision.json").exists()
        else {}
    )
    observed_reco = str(_safe_get(prior_adoption, "recommendation", "hold_for_revision"))
    required_reco = observed_reco if observed_reco in {"hold_for_revision", "adopt_observed"} else "hold_for_revision"

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_output_root": str(CANONICAL_OUTPUT_ROOT.resolve()),
        "source_priority": [
            "analysis/macros_generated.tex",
            "analysis/paper_metrics.json",
            "analysis/*(audit_only)",
        ],
        "macro_map": macro_map,
        "metric_source_map": metric_source_map,
        "evidence_paths": {
            "paper_metrics": str(analysis_dir / "paper_metrics.json"),
            "macros": str(analysis_dir / "macros_generated.tex"),
            "spc_convergence_decision": str(analysis_dir / "spc_convergence_decision.json"),
            "spc_adoption_decision": str(analysis_dir / "spc_adoption_decision.json"),
        },
        "spc_hold_policy": {
            "required_recommendation": required_reco,
            "observed_recommendation": observed_reco,
        },
        "metrics_digest": {
            "loso_jaccard": metrics.get("loso_jaccard", {}),
            "network_spearman": metrics.get("network_spearman", {}),
            "spc_top_method": metrics.get("spc_auc_ranking", [None])[0] if metrics.get("spc_auc_ranking") else None,
            "roi_counts": metrics.get("roi_counts", {}),
        },
    }


def _build_paper_metrics_extended(*, metrics: dict[str, Any], analysis_dir: Path) -> dict[str, Any]:
    mode2_inputs: dict[str, Any] = {}
    for key, file_name in MODE2_INPUT_REPORTS.items():
        p = analysis_dir / file_name
        if not p.exists():
            mode2_inputs[key] = {
                "exists": False,
                "status": "not_run",
                "pass": False,
                "reason": f"missing file: {file_name}",
                "source_file": str(p),
            }
            continue
        payload = _load_existing_metrics(p)
        mode2_inputs[key] = {
            "exists": True,
            "status": str(payload.get("status", "unknown")),
            "pass": bool(payload.get("pass", False)),
            "reason": str(payload.get("reason", "")),
            "source_file": str(p),
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(metrics.get("config_path", "")),
        "canonical_output_root": str(CANONICAL_OUTPUT_ROOT.resolve()),
        "source_priority": [
            "analysis/macros_generated.tex",
            "analysis/paper_metrics.json",
            "analysis/*(audit_only)",
        ],
        "mode2_inputs": mode2_inputs,
        "paper_metrics_ref": str(analysis_dir / "paper_metrics.json"),
        "numeric_source_contract_ref": str(analysis_dir / "numeric_source_contract.json"),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export paper-level summary metrics from SAL2510 outputs")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"), help="Path to experiment config")
    p.add_argument("--latex", action="store_true", help="Also write LaTeX macros file")
    p.add_argument("--strict", action="store_true", help="Fail on missing/NaN/empty metrics")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    out_root = cfg.paths.output_root
    analysis_dir = out_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    paper_metrics_path = analysis_dir / "paper_metrics.json"

    computed_metrics = _compute_metrics(cfg, strict=args.strict)
    computed_metrics["config_path"] = str(Path(args.config).resolve())

    if args.strict:
        if not paper_metrics_path.exists():
            print("[strict] required input missing: analysis/paper_metrics.json")
            print("Run non-strict export first to generate paper_metrics.json, then rerun with --strict.")
            return 1

        existing_metrics = _load_existing_metrics(paper_metrics_path)
        _validate_metrics_schema(existing_metrics, strict=True)
        _compare_metrics(existing_metrics, computed_metrics)
        metrics = existing_metrics
        print(f"[strict] input metrics audit passed: {paper_metrics_path}")

        for n_key in ("10", "20", "30"):
            obj = metrics["loso_jaccard"][n_key]
            _strict_zero_note(f"loso_jaccard[{n_key}].mean", float(obj["mean"]), n=int(obj["n"]))
            _strict_zero_note(f"loso_jaccard[{n_key}].min", float(obj["min"]), n=int(obj["n"]))
            _strict_zero_note(f"loso_jaccard[{n_key}].max", float(obj["max"]), n=int(obj["n"]))
        net = metrics["network_spearman"]
        _strict_zero_note("network_spearman.mean", float(net["mean"]), n=int(net["n"]))
        _strict_zero_note("network_spearman.min", float(net["min"]), n=int(net["n"]))
        _strict_zero_note("network_spearman.max", float(net["max"]), n=int(net["n"]))

    else:
        metrics = computed_metrics
        _validate_metrics_schema(metrics, strict=False)
        to_json(metrics, paper_metrics_path)
        print(f"Saved: {paper_metrics_path}")

    if args.latex:
        out_tex = analysis_dir / "macros_generated.tex"
        _write_macros(out_tex, metrics, strict=args.strict)
        print(f"Saved: {out_tex}")

    convergence = _build_spc_convergence_decision(cfg, analysis_dir)
    to_json(convergence, analysis_dir / "spc_convergence_decision.json")
    print(f"Saved: {analysis_dir / 'spc_convergence_decision.json'}")

    discussion = _build_discussion_weighted_factors(cfg, convergence)
    to_json(discussion, analysis_dir / "discussion_weighted_factors.json")
    print(f"Saved: {analysis_dir / 'discussion_weighted_factors.json'}")

    superiority_path = analysis_dir / "spc_superiority_report.json"
    superiority = _load_existing_metrics(superiority_path) if superiority_path.exists() else None
    adoption = _build_spc_adoption_decision(metrics, convergence, superiority, analysis_dir=analysis_dir)
    to_json(adoption, analysis_dir / "spc_adoption_decision.json")
    print(f"Saved: {analysis_dir / 'spc_adoption_decision.json'}")

    source_contract = _build_numeric_source_contract(metrics=metrics, analysis_dir=analysis_dir)
    to_json(source_contract, analysis_dir / "numeric_source_contract.json")
    print(f"Saved: {analysis_dir / 'numeric_source_contract.json'}")

    extended = _build_paper_metrics_extended(metrics=metrics, analysis_dir=analysis_dir)
    to_json(extended, analysis_dir / "paper_metrics_extended.json")
    print(f"Saved: {analysis_dir / 'paper_metrics_extended.json'}")

    missing_followup = convergence["evidence"].get("missing", [])
    if args.strict and missing_followup:
        print("[strict] follow-up reports not found (convergence stays pending):")
        for m in missing_followup:
            print(f"  - {m}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
