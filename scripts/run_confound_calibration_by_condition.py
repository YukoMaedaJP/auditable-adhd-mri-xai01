#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
COMPARATOR_SCOPE_TAG = "heldout_internal_cv_proxy_contextual"
COMPARATOR_SCOPE_LABEL = "held-out cohort internal CV proxy"
ANALYSIS_POSITIONING_TAG = "contextual_confound_analysis"
ANALYSIS_POSITIONING_LABEL = "contextual confound analysis"
SUBGROUP_SCOPE_TAG = "image_model_predictions_only"
SUBGROUP_SCOPE_LABEL = "subgroup CI for image-model predictions"
PAIRED_DELTA_CI_METHOD = "approximate_normal_ci_across_aligned_design_cells"


@dataclass
class ConditionRow:
    condition_id: str
    preprocess_condition: str
    training_seed: int
    split_repeat_index: int
    design_cell: str
    output_root: Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Confound-aware and calibration analysis by preprocessing condition")
    p.add_argument("--matrix-config", required=True)
    p.add_argument("--output-dir", default="")
    p.add_argument("--reference-condition", default="bet_045")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--random-seed", type=int, default=42)
    return p.parse_args()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, p))


def _ece_score(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        if not np.any(m):
            continue
        conf = float(np.mean(p[m]))
        acc = float(np.mean(y[m]))
        ece += float(np.sum(m)) / max(n, 1) * abs(acc - conf)
    return float(ece)


def _calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    x = np.log(p / (1.0 - p)).reshape(-1, 1)
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    try:
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(x, y)
        return float(lr.coef_[0][0]), float(lr.intercept_[0])
    except Exception:
        return np.nan, np.nan


def _bootstrap_auroc_ci(y: np.ndarray, p: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if len(y) <= 3:
        return np.nan, np.nan
    vals: list[float] = []
    n = len(y)
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        pb = p[idx]
        if len(np.unique(yb)) < 2:
            continue
        try:
            vals.append(float(roc_auc_score(yb, pb)))
        except Exception:
            continue
    if len(vals) < max(50, int(0.05 * n_boot)):
        return np.nan, np.nan
    arr = np.array(vals, dtype=float)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def _cv_predict_proba(df: pd.DataFrame, *, y_col: str, num_cols: list[str], cat_cols: list[str]) -> tuple[np.ndarray, str]:
    y = df[y_col].astype(int).values
    if len(np.unique(y)) < 2:
        return np.array([]), "single_class"

    X = df[num_cols + cat_cols].copy()
    min_class_n = int(pd.Series(y).value_counts().min())
    n_splits = int(min(5, max(2, min_class_n)))
    if min_class_n < 2 or len(df) < 20:
        return np.array([]), "insufficient_samples"

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    clf = Pipeline(
        steps=[
            ("pre", pre),
            ("lr", LogisticRegression(max_iter=1000)),
        ]
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    try:
        pred = cross_val_predict(clf, X, y, cv=cv, method="predict_proba", n_jobs=1)
        return pred[:, 1].astype(float), "ok"
    except Exception as exc:  # noqa: BLE001
        return np.array([]), f"cv_failed:{exc}"


def _load_condition_dataset(output_root: Path) -> tuple[pd.DataFrame, str]:
    pred_path = output_root / "evaluation" / "test_subject_predictions.csv"
    manifest_path = output_root / "manifest" / "subjects_manifest.csv"
    if not pred_path.exists():
        return pd.DataFrame(), f"missing:{pred_path}"
    if not manifest_path.exists():
        return pd.DataFrame(), f"missing:{manifest_path}"

    pred = pd.read_csv(pred_path)
    man = pd.read_csv(manifest_path)

    pred["subject_id"] = pred["subject_id"].astype(str)
    man["subject_id"] = man["subject_id"].astype(str)

    merged = pred.merge(man, on="subject_id", how="left", validate="one_to_one")
    merged = merged.dropna(subset=["label", "prob_1"]).copy()
    merged["label"] = merged["label"].astype(int)
    merged["prob_1"] = merged["prob_1"].astype(float)
    return merged, "ok"


def _extract_cols(df: pd.DataFrame) -> tuple[str | None, str | None, str | None, str | None]:
    site_col = "site_collapsed" if "site_collapsed" in df.columns else ("site" if "site" in df.columns else None)

    gender_candidates = ["gender_label", "sex", "gender", "sex_label"]
    gender_col = next((c for c in gender_candidates if c in df.columns), None)

    age_candidates = ["age", "age_years"]
    age_col = next((c for c in age_candidates if c in df.columns), None)

    handedness_candidates = [
        "handedness",
        "handedness_label",
        "handedness_clean",
        "handedness_manual",
        "laterality",
        "dominant_hand",
        "hand",
        "handed",
    ]
    handedness_col = next((c for c in handedness_candidates if c in df.columns), None)

    return site_col, gender_col, age_col, handedness_col


def _demographics_qc(
    df: pd.DataFrame,
    *,
    site_col: str | None,
    age_col: str | None,
    gender_col: str | None,
    handedness_col: str | None,
) -> dict[str, Any]:
    n_total = int(len(df))
    out: dict[str, Any] = {
        "n_subjects_total": n_total,
        "site_column": site_col or "",
        "age_column": age_col or "",
        "gender_column": gender_col or "",
        "handedness_column": handedness_col or "",
        "site_column_present": bool(site_col),
        "age_column_present": bool(age_col),
        "gender_column_present": bool(gender_col),
        "handedness_column_present": bool(handedness_col),
        "site_non_null_n": 0,
        "site_non_null_rate": 0.0,
        "site_n_levels": 0,
        "age_non_null_n": 0,
        "age_non_null_rate": 0.0,
        "gender_non_null_n": 0,
        "gender_non_null_rate": 0.0,
        "gender_n_levels": 0,
        "handedness_non_null_n": 0,
        "handedness_non_null_rate": 0.0,
        "handedness_n_levels": 0,
    }
    if site_col is not None and site_col in df.columns:
        s = df[site_col]
        out["site_non_null_n"] = int(s.notna().sum())
        out["site_non_null_rate"] = float(out["site_non_null_n"] / max(n_total, 1))
        out["site_n_levels"] = int(s.dropna().astype(str).nunique())
    if age_col is not None and age_col in df.columns:
        out["age_non_null_n"] = int(df[age_col].notna().sum())
        out["age_non_null_rate"] = float(out["age_non_null_n"] / max(n_total, 1))
    if gender_col is not None and gender_col in df.columns:
        s = df[gender_col]
        out["gender_non_null_n"] = int(s.notna().sum())
        out["gender_non_null_rate"] = float(out["gender_non_null_n"] / max(n_total, 1))
        out["gender_n_levels"] = int(s.dropna().astype(str).nunique())
    if handedness_col is not None and handedness_col in df.columns:
        s = df[handedness_col]
        out["handedness_non_null_n"] = int(s.notna().sum())
        out["handedness_non_null_rate"] = float(out["handedness_non_null_n"] / max(n_total, 1))
        out["handedness_n_levels"] = int(s.dropna().astype(str).nunique())
    return out


def _empty_demographics_qc() -> dict[str, Any]:
    return {
        "n_subjects_total": 0,
        "site_column": "",
        "age_column": "",
        "gender_column": "",
        "handedness_column": "",
        "site_column_present": False,
        "age_column_present": False,
        "gender_column_present": False,
        "handedness_column_present": False,
        "site_non_null_n": 0,
        "site_non_null_rate": 0.0,
        "site_n_levels": 0,
        "age_non_null_n": 0,
        "age_non_null_rate": 0.0,
        "gender_non_null_n": 0,
        "gender_non_null_rate": 0.0,
        "gender_n_levels": 0,
        "handedness_non_null_n": 0,
        "handedness_non_null_rate": 0.0,
        "handedness_n_levels": 0,
    }


def _evaluate_one(
    df: pd.DataFrame,
    *,
    model_name: str,
    score: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    y = df["label"].astype(int).values
    p = np.clip(np.asarray(score).astype(float), 1e-6, 1 - 1e-6)
    if len(p) != len(y):
        return {
            "model_name": model_name,
            "status": "failed",
            "reason": "score_length_mismatch",
        }

    auroc = _safe_auroc(y, p)
    ci_low, ci_high = _bootstrap_auroc_ci(y, p, n_bootstrap, rng)
    brier = float(brier_score_loss(y, p)) if len(np.unique(y)) >= 2 else np.nan
    ece = _ece_score(y, p, n_bins=10)
    cal_slope, cal_intercept = _calibration_slope_intercept(y, p)

    return {
        "model_name": model_name,
        "status": "ok",
        "reason": "",
        "n": int(len(y)),
        "auroc": float(auroc) if np.isfinite(auroc) else np.nan,
        "auroc_ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
        "auroc_ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
        "brier": float(brier) if np.isfinite(brier) else np.nan,
        "ece": float(ece) if np.isfinite(ece) else np.nan,
        "calibration_slope": float(cal_slope) if np.isfinite(cal_slope) else np.nan,
        "calibration_intercept": float(cal_intercept) if np.isfinite(cal_intercept) else np.nan,
    }


def _compute_subgroup_rows(
    df: pd.DataFrame,
    *,
    model_name: str,
    preprocess_condition: str,
    condition_id: str,
    training_seed: int,
    split_repeat_index: int,
    design_cell: str,
    score: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    site_col, gender_col, _, handedness_col = _extract_cols(df)

    subgroup_defs: list[tuple[str, str]] = []
    if site_col is not None:
        subgroup_defs.append(("site", site_col))
    if gender_col is not None:
        subgroup_defs.append(("gender", gender_col))
    if handedness_col is not None:
        subgroup_defs.append(("handedness", handedness_col))

    y_all = df["label"].astype(int).values
    p_all = np.asarray(score).astype(float)

    for subgroup_type, col in subgroup_defs:
        tmp = df[[col]].copy()
        tmp["label"] = y_all
        tmp["score"] = p_all
        for group_value, g in tmp.groupby(col, dropna=False):
            y = g["label"].astype(int).values
            p = g["score"].astype(float).values
            if len(g) < 15 or len(np.unique(y)) < 2:
                continue
            auroc = _safe_auroc(y, p)
            ci_low, ci_high = _bootstrap_auroc_ci(y, p, n_bootstrap, rng)
            rows.append(
                    {
                        "condition_id": condition_id,
                        "preprocess_condition": preprocess_condition,
                        "training_seed": int(training_seed),
                        "split_repeat_index": int(split_repeat_index),
                        "design_cell": design_cell,
                        "model_name": model_name,
                        "comparator_scope": COMPARATOR_SCOPE_TAG,
                        "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
                        "analysis_positioning": ANALYSIS_POSITIONING_TAG,
                        "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
                        "subgroup_scope": SUBGROUP_SCOPE_TAG,
                        "subgroup_scope_label": SUBGROUP_SCOPE_LABEL,
                        "subgroup_type": subgroup_type,
                        "subgroup_value": str(group_value),
                        "n": int(len(g)),
                    "auroc": float(auroc) if np.isfinite(auroc) else np.nan,
                    "auroc_ci_low": float(ci_low) if np.isfinite(ci_low) else np.nan,
                    "auroc_ci_high": float(ci_high) if np.isfinite(ci_high) else np.nan,
                }
            )
    return rows


def _parse_matrix_conditions(matrix_path: Path) -> list[ConditionRow]:
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    out: list[ConditionRow] = []
    for raw in list(matrix.get("conditions") or []):
        out.append(
            ConditionRow(
                condition_id=str(raw.get("condition_id", "")),
                preprocess_condition=str(raw.get("preprocess_condition", "")),
                training_seed=int(raw.get("training_seed", 0)),
                split_repeat_index=int(raw.get("split_repeat_index", 0)),
                design_cell=str(raw.get("design_cell", "")),
                output_root=Path(raw.get("output_root", "")).resolve(),
            )
        )
    return out


def main() -> int:
    args = parse_args()
    matrix_path = Path(args.matrix_config).resolve()
    if not matrix_path.exists():
        raise FileNotFoundError(matrix_path)

    rows_cfg = _parse_matrix_conditions(matrix_path)
    if not rows_cfg:
        raise ValueError(f"No conditions in matrix: {matrix_path}")

    if str(args.output_dir).strip():
        out_dir = Path(args.output_dir).resolve()
    else:
        first_parent = rows_cfg[0].output_root.parents[1] if len(rows_cfg[0].output_root.parents) >= 2 else rows_cfg[0].output_root
        out_dir = first_parent / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(args.random_seed))

    summary_rows: list[dict[str, Any]] = []
    subgroup_rows: list[dict[str, Any]] = []

    for c in rows_cfg:
        df, load_status = _load_condition_dataset(c.output_root)
        if load_status != "ok" or df.empty:
            for name in ["image_only", "site_only", "demographics_only", "image_demographics"]:
                summary_rows.append(
                    {
                        "condition_id": c.condition_id,
                        "preprocess_condition": c.preprocess_condition,
                        "training_seed": int(c.training_seed),
                        "split_repeat_index": int(c.split_repeat_index),
                        "design_cell": c.design_cell,
                        "model_name": name,
                        "comparator_scope": COMPARATOR_SCOPE_TAG,
                        "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
                        "analysis_positioning": ANALYSIS_POSITIONING_TAG,
                        "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
                        **_empty_demographics_qc(),
                        "status": "failed",
                        "reason": load_status,
                        "n": 0,
                        "auroc": np.nan,
                        "auroc_ci_low": np.nan,
                        "auroc_ci_high": np.nan,
                        "brier": np.nan,
                        "ece": np.nan,
                        "calibration_slope": np.nan,
                        "calibration_intercept": np.nan,
                        "source_file": str((c.output_root / "evaluation" / "test_subject_predictions.csv").resolve()),
                    }
                )
            continue

        site_col, gender_col, age_col, handedness_col = _extract_cols(df)
        demo_qc = _demographics_qc(
            df,
            site_col=site_col,
            age_col=age_col,
            gender_col=gender_col,
            handedness_col=handedness_col,
        )

        # image-only
        image_score = df["prob_1"].astype(float).values
        image_eval = _evaluate_one(df, model_name="image_only", score=image_score, n_bootstrap=args.n_bootstrap, rng=rng)
        summary_rows.append(
            {
                "condition_id": c.condition_id,
                "preprocess_condition": c.preprocess_condition,
                "training_seed": int(c.training_seed),
                "split_repeat_index": int(c.split_repeat_index),
                "design_cell": c.design_cell,
                "source_file": str((c.output_root / "evaluation" / "test_subject_predictions.csv").resolve()),
                "comparator_scope": COMPARATOR_SCOPE_TAG,
                "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
                "analysis_positioning": ANALYSIS_POSITIONING_TAG,
                "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
                **demo_qc,
                **image_eval,
            }
        )
        subgroup_rows.extend(
            _compute_subgroup_rows(
                df,
                model_name="image_only",
                preprocess_condition=c.preprocess_condition,
                condition_id=c.condition_id,
                training_seed=c.training_seed,
                split_repeat_index=c.split_repeat_index,
                design_cell=c.design_cell,
                score=image_score,
                n_bootstrap=int(args.n_bootstrap),
                rng=rng,
            )
        )

        # site-only
        if site_col is not None:
            pred, status = _cv_predict_proba(df, y_col="label", num_cols=[], cat_cols=[site_col])
            if status == "ok":
                ev = _evaluate_one(df, model_name="site_only", score=pred, n_bootstrap=args.n_bootstrap, rng=rng)
            else:
                ev = {
                    "model_name": "site_only",
                    "status": "failed",
                    "reason": status,
                    "n": int(len(df)),
                    "auroc": np.nan,
                    "auroc_ci_low": np.nan,
                    "auroc_ci_high": np.nan,
                    "brier": np.nan,
                    "ece": np.nan,
                    "calibration_slope": np.nan,
                    "calibration_intercept": np.nan,
                }
        else:
            ev = {
                "model_name": "site_only",
                "status": "failed",
                "reason": "site_column_missing",
                "n": int(len(df)),
                "auroc": np.nan,
                "auroc_ci_low": np.nan,
                "auroc_ci_high": np.nan,
                "brier": np.nan,
                "ece": np.nan,
                "calibration_slope": np.nan,
                "calibration_intercept": np.nan,
            }
        summary_rows.append(
            {
                "condition_id": c.condition_id,
                "preprocess_condition": c.preprocess_condition,
                "training_seed": int(c.training_seed),
                "split_repeat_index": int(c.split_repeat_index),
                "design_cell": c.design_cell,
                "source_file": str((c.output_root / "evaluation" / "test_subject_predictions.csv").resolve()),
                "comparator_scope": COMPARATOR_SCOPE_TAG,
                "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
                "analysis_positioning": ANALYSIS_POSITIONING_TAG,
                "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
                **demo_qc,
                **ev,
            }
        )

        # demographics-only
        demo_num = [age_col] if age_col is not None else []
        demo_cat = [c for c in [gender_col, handedness_col] if c is not None]
        if demo_num or demo_cat:
            pred, status = _cv_predict_proba(df, y_col="label", num_cols=demo_num, cat_cols=demo_cat)
            if status == "ok":
                ev = _evaluate_one(df, model_name="demographics_only", score=pred, n_bootstrap=args.n_bootstrap, rng=rng)
            else:
                ev = {
                    "model_name": "demographics_only",
                    "status": "failed",
                    "reason": status,
                    "n": int(len(df)),
                    "auroc": np.nan,
                    "auroc_ci_low": np.nan,
                    "auroc_ci_high": np.nan,
                    "brier": np.nan,
                    "ece": np.nan,
                    "calibration_slope": np.nan,
                    "calibration_intercept": np.nan,
                }
        else:
            ev = {
                "model_name": "demographics_only",
                "status": "failed",
                "reason": "demographics_columns_missing",
                "n": int(len(df)),
                "auroc": np.nan,
                "auroc_ci_low": np.nan,
                "auroc_ci_high": np.nan,
                "brier": np.nan,
                "ece": np.nan,
                "calibration_slope": np.nan,
                "calibration_intercept": np.nan,
            }
        summary_rows.append(
            {
                "condition_id": c.condition_id,
                "preprocess_condition": c.preprocess_condition,
                "training_seed": int(c.training_seed),
                "split_repeat_index": int(c.split_repeat_index),
                "design_cell": c.design_cell,
                "source_file": str((c.output_root / "evaluation" / "test_subject_predictions.csv").resolve()),
                "comparator_scope": COMPARATOR_SCOPE_TAG,
                "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
                "analysis_positioning": ANALYSIS_POSITIONING_TAG,
                "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
                **demo_qc,
                **ev,
            }
        )

        # image + demographics
        img_demo_num = ["prob_1"] + ([age_col] if age_col is not None else [])
        img_demo_cat = [c for c in [gender_col, handedness_col] if c is not None]
        pred, status = _cv_predict_proba(df, y_col="label", num_cols=img_demo_num, cat_cols=img_demo_cat)
        if status == "ok":
            ev = _evaluate_one(df, model_name="image_demographics", score=pred, n_bootstrap=args.n_bootstrap, rng=rng)
        else:
            ev = {
                "model_name": "image_demographics",
                "status": "failed",
                "reason": status,
                "n": int(len(df)),
                "auroc": np.nan,
                "auroc_ci_low": np.nan,
                "auroc_ci_high": np.nan,
                "brier": np.nan,
                "ece": np.nan,
                "calibration_slope": np.nan,
                "calibration_intercept": np.nan,
            }
        summary_rows.append(
            {
                "condition_id": c.condition_id,
                "preprocess_condition": c.preprocess_condition,
                "training_seed": int(c.training_seed),
                "split_repeat_index": int(c.split_repeat_index),
                "design_cell": c.design_cell,
                "source_file": str((c.output_root / "evaluation" / "test_subject_predictions.csv").resolve()),
                "comparator_scope": COMPARATOR_SCOPE_TAG,
                "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
                "analysis_positioning": ANALYSIS_POSITIONING_TAG,
                "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
                **demo_qc,
                **ev,
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = out_dir / "preproc_confound_calibration_summary.csv"
    summary.to_csv(summary_path, index=False)

    subgroup_df = pd.DataFrame(subgroup_rows)
    subgroup_path = out_dir / "preproc_confound_subgroup_ci.csv"
    subgroup_df.to_csv(subgroup_path, index=False)

    # Paired delta vs reference, aligned by design_cell and model.
    ok_df = summary[(summary["status"] == "ok") & summary["auroc"].notna()].copy()
    pair_rows: list[dict[str, Any]] = []
    for (cell, model_name), g in ok_df.groupby(["design_cell", "model_name"], dropna=False):
        ref = g[g["preprocess_condition"] == args.reference_condition]
        if ref.empty:
            continue
        ref_auroc = float(ref.iloc[0]["auroc"])
        for _, row in g.iterrows():
            cond = str(row["preprocess_condition"])
            if cond == args.reference_condition:
                continue
            pair_rows.append(
                {
                    "design_cell": str(cell),
                    "model_name": str(model_name),
                    "reference_condition": str(args.reference_condition),
                    "preprocess_condition": cond,
                    "delta_auroc": float(row["auroc"] - ref_auroc),
                    "training_seed": int(row["training_seed"]),
                    "split_repeat_index": int(row["split_repeat_index"]),
                }
            )
    pair_df = pd.DataFrame(pair_rows)
    pair_path = out_dir / "preproc_confound_calibration_paired_delta.csv"
    pair_df.to_csv(pair_path, index=False)

    if pair_df.empty:
        pair_sum = pd.DataFrame(
            columns=[
                "model_name",
                "preprocess_condition",
                "reference_condition",
                "ci_method",
                "n_cells",
                "mean_delta_auroc",
                "std_delta_auroc",
                "ci95_low",
                "ci95_high",
            ]
        )
    else:
        rows: list[dict[str, Any]] = []
        for (model_name, cond), g in pair_df.groupby(["model_name", "preprocess_condition"], dropna=False):
            arr = g["delta_auroc"].astype(float).values
            mean = float(np.mean(arr))
            std = float(np.std(arr, ddof=0))
            se = float(std / np.sqrt(max(len(arr), 1)))
            rows.append(
                {
                    "model_name": str(model_name),
                    "preprocess_condition": str(cond),
                    "reference_condition": str(args.reference_condition),
                    "ci_method": PAIRED_DELTA_CI_METHOD,
                    "n_cells": int(len(arr)),
                    "mean_delta_auroc": mean,
                    "std_delta_auroc": std,
                    "ci95_low": float(mean - 1.96 * se),
                    "ci95_high": float(mean + 1.96 * se),
                }
            )
        pair_sum = pd.DataFrame(rows)
    pair_sum_path = out_dir / "preproc_confound_calibration_paired_delta_summary.csv"
    pair_sum.to_csv(pair_sum_path, index=False)

    report = {
        "generated_at_utc": _utc_now(),
        "matrix_config": str(matrix_path),
        "reference_condition": str(args.reference_condition),
        "n_bootstrap": int(args.n_bootstrap),
        "random_seed": int(args.random_seed),
        "n_conditions": int(len(rows_cfg)),
        "n_summary_rows": int(len(summary)),
        "comparator_scope": COMPARATOR_SCOPE_TAG,
        "comparator_scope_label": COMPARATOR_SCOPE_LABEL,
        "analysis_positioning": ANALYSIS_POSITIONING_TAG,
        "analysis_positioning_label": ANALYSIS_POSITIONING_LABEL,
        "subgroup_scope": SUBGROUP_SCOPE_TAG,
        "subgroup_scope_label": SUBGROUP_SCOPE_LABEL,
        "paired_delta_ci_method": PAIRED_DELTA_CI_METHOD,
        "paired_delta_ci_label": "approximate CI across aligned design cells",
        "outputs": {
            "summary_csv": str(summary_path),
            "subgroup_ci_csv": str(subgroup_path),
            "paired_delta_csv": str(pair_path),
            "paired_delta_summary_csv": str(pair_sum_path),
        },
    }
    report_path = out_dir / "preproc_confound_calibration_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved: {summary_path}")
    print(f"Saved: {subgroup_path}")
    print(f"Saved: {pair_path}")
    print(f"Saved: {pair_sum_path}")
    print(f"Saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
