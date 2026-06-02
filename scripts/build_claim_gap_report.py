#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import load_config  # noqa: E402
from utils import to_json, write_csv  # noqa: E402

CANONICAL_OUTPUT_ROOT = ROOT / "outputs" / "sal2510_repro_full_strict"
MODE2_CHECK_FILES = {
    "spc_convergence": "spc_convergence_decision.json",
    "spc_adoption": "spc_adoption_decision.json",
    "seed20_sensitivity": "seed20_sensitivity_report.json",
    "preprocess_factorial": "preprocess_factorial_report.json",
    "spc_reaggregation_extended": "spc_reaggregation_extended_report.json",
    "spc_superiority": "spc_superiority_report.json",
    "model_family_robustness": "model_family_robustness_report.json",
    "external_validity": "external_validity_report.json",
    "statistical_robustness": "statistical_robustness_report.json",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build observed-vs-claimed gap report for manuscript audit")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument("--claims", default=str(ROOT / "configs" / "paper_claims.yaml"))
    p.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help="Allow execution on non-canonical output roots (for mode2_dev track).",
    )
    return p.parse_args()


def _load_yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")))


def _fmt_list(items: list[str]) -> str:
    return "|".join(items)


def _as_float(v: Any) -> float:
    return float(v)


def _build_spc_gap(metrics: dict[str, Any], claims: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = [str(x) for x in claims.get("spc_expected_order", [])]
    observed = [str(x) for x in metrics.get("spc_auc_ranking", [])]
    criteria_cfg = dict(claims.get("validation_criteria", {}).get("spc", {}))
    must_match = bool(
        criteria_cfg.get(
            "order_must_match",
            claims.get("pass_thresholds", {}).get("spc_order_must_match", True),
        )
    )

    mismatch_positions = [
        idx + 1
        for idx, (e, o) in enumerate(zip(expected, observed))
        if e != o
    ]
    mismatch_count = len(mismatch_positions) + abs(len(expected) - len(observed))
    passed = (expected == observed) if must_match else (mismatch_count == 0)

    payload = {
        "expected_order": expected,
        "observed_order": observed,
        "pass": bool(passed),
        "criterion": "exact_match" if must_match else "no_mismatch",
        "mismatch_count": int(mismatch_count),
        "mismatch_positions_1based": mismatch_positions,
        "criteria": {
            "order_must_match": must_match,
        },
    }

    row = {
        "category": "spc",
        "metric": "ranking_order",
        "expected": _fmt_list(expected),
        "observed": _fmt_list(observed),
        "abs_diff": float(mismatch_count),
        "tolerance": 0.0,
        "pass": bool(passed),
        "criterion": payload["criterion"],
        "note": "exact ranking match required",
    }
    return payload, row


def _build_loso_gap(metrics: dict[str, Any], claims: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    criteria_cfg = dict(claims.get("validation_criteria", {}).get("loso", {}))
    tol = float(
        criteria_cfg.get(
            "mean_abs_tolerance",
            claims.get("pass_thresholds", {}).get("loso_mean_abs_tolerance", 0.02),
        )
    )
    require_all = bool(criteria_cfg.get("require_all_criteria", True))
    ci_enabled = bool(criteria_cfg.get("ci_enabled", False))
    ci_tol = float(criteria_cfg.get("ci_tolerance", tol))
    expected_map = {str(k): _as_float(v) for k, v in dict(claims.get("loso_expected_mean", {})).items()}
    expected_ci_map = {str(k): dict(v) for k, v in dict(claims.get("loso_expected_ci", {})).items()}
    observed_map = dict(metrics.get("loso_jaccard", {}))

    per_n: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    all_pass = True

    for n_key in ("10", "20", "30"):
        expected = expected_map[n_key]
        observed = _as_float(observed_map[n_key]["mean"])
        abs_diff = abs(observed - expected)
        pass_mean = abs_diff <= tol

        ci_low = None
        ci_high = None
        pass_ci = True
        ci_note = "disabled"
        if ci_enabled:
            exp_ci = dict(expected_ci_map.get(n_key, {}))
            if "low" in exp_ci and "high" in exp_ci:
                ci_low = float(exp_ci["low"])
                ci_high = float(exp_ci["high"])
                pass_ci = (observed >= (ci_low - ci_tol)) and (observed <= (ci_high + ci_tol))
                ci_note = f"observed_mean in [{ci_low-ci_tol:.4f}, {ci_high+ci_tol:.4f}]"
            else:
                pass_ci = False
                ci_note = "enabled but loso_expected_ci missing"

        passed = bool(pass_mean and pass_ci) if require_all else bool(pass_mean or pass_ci)
        all_pass = all_pass and passed
        per_n[n_key] = {
            "expected_mean": expected,
            "observed_mean": observed,
            "abs_diff": abs_diff,
            "tolerance": tol,
            "criteria": {
                "pass_mean_abs": bool(pass_mean),
                "ci_enabled": ci_enabled,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "ci_tolerance": ci_tol,
                "pass_ci": bool(pass_ci),
                "require_all_criteria": require_all,
                "ci_note": ci_note,
            },
            "pass": bool(passed),
            "n_sites": int(observed_map[n_key]["n"]),
        }
        rows.append(
            {
                "category": "loso",
                "metric": f"jaccard_mean_n{n_key}",
                "expected": expected,
                "observed": observed,
                "abs_diff": abs_diff,
                "tolerance": tol,
                "pass": bool(passed),
                "criterion": (
                    f"{'AND' if require_all else 'OR'}(abs_diff <= {tol:.3f}, ci_check={ci_enabled})"
                ),
                "note": ci_note,
            }
        )

    return {
        "pass": bool(all_pass),
        "criteria": {
            "mean_abs_tolerance": tol,
            "ci_enabled": ci_enabled,
            "ci_tolerance": ci_tol,
            "require_all_criteria": require_all,
        },
        "per_top_n": per_n,
    }, rows


def _build_spearman_gap(metrics: dict[str, Any], claims: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    criteria_cfg = dict(claims.get("validation_criteria", {}).get("spearman", {}))
    tol = float(
        criteria_cfg.get(
            "bound_tolerance",
            claims.get("pass_thresholds", {}).get("spearman_bound_tolerance", 0.01),
        )
    )
    require_mean_min = bool(criteria_cfg.get("require_mean_min", False))
    mean_min = float(criteria_cfg.get("mean_min", 0.0))
    exp = dict(claims.get("spearman_expected_range", {}))
    exp_min = _as_float(exp["min"])
    exp_max = _as_float(exp["max"])

    obs = dict(metrics.get("network_spearman", {}))
    obs_min = _as_float(obs["min"])
    obs_max = _as_float(obs["max"])
    obs_mean = _as_float(obs["mean"])

    pass_min = obs_min >= (exp_min - tol)
    pass_max = obs_max <= (exp_max + tol)
    pass_mean = True if not require_mean_min else bool(obs_mean >= mean_min)
    passed = bool(pass_min and pass_max and pass_mean)

    payload = {
        "expected_min": exp_min,
        "expected_max": exp_max,
        "observed_min": obs_min,
        "observed_max": obs_max,
        "observed_mean": obs_mean,
        "tolerance": tol,
        "pass_min": bool(pass_min),
        "pass_max": bool(pass_max),
        "pass_mean_min": bool(pass_mean),
        "pass": bool(passed),
        "n_sites": int(obs["n"]),
        "criteria": {
            "bound_tolerance": tol,
            "require_mean_min": require_mean_min,
            "mean_min": mean_min if require_mean_min else None,
        },
    }

    rows = [
        {
            "category": "spearman",
            "metric": "range_min",
            "expected": exp_min,
            "observed": obs_min,
            "abs_diff": abs(obs_min - exp_min),
            "tolerance": tol,
            "pass": bool(pass_min),
            "criterion": f"observed_min >= expected_min - {tol:.3f}",
            "note": "",
        },
        {
            "category": "spearman",
            "metric": "range_max",
            "expected": exp_max,
            "observed": obs_max,
            "abs_diff": abs(obs_max - exp_max),
            "tolerance": tol,
            "pass": bool(pass_max),
            "criterion": f"observed_max <= expected_max + {tol:.3f}",
            "note": "",
        },
    ]
    if require_mean_min:
        rows.append(
            {
                "category": "spearman",
                "metric": "mean_min",
                "expected": mean_min,
                "observed": obs_mean,
                "abs_diff": abs(obs_mean - mean_min),
                "tolerance": 0.0,
                "pass": bool(pass_mean),
                "criterion": f"observed_mean >= {mean_min:.3f}",
                "note": "",
            }
        )
    return payload, rows


def _build_mode2_blockers(analysis_dir: Path, *, overall_claim_gap_pass: bool) -> list[dict[str, Any]]:
    blockers: list[dict[str, Any]] = []
    if not overall_claim_gap_pass:
        blockers.append(
            {
                "blocker_id": "claim_gap_overall",
                "pass": False,
                "reason": "paper_claim_gap.overall_pass=false",
                "evidence_path": str(analysis_dir / "paper_claim_gap.json"),
            }
        )

    for key, rel in MODE2_CHECK_FILES.items():
        p = analysis_dir / rel
        if not p.exists():
            blockers.append(
                {
                    "blocker_id": key,
                    "pass": False,
                    "reason": f"missing file: {rel}",
                    "evidence_path": str(p),
                }
            )
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        if key == "spc_convergence":
            ok = str(payload.get("status", "")) == "stable"
            if not ok:
                blockers.append(
                    {
                        "blocker_id": key,
                        "pass": False,
                        "reason": f"status={payload.get('status')}",
                        "evidence_path": str(p),
                    }
                )
        elif key == "spc_adoption":
            ok = str(payload.get("recommendation", "")) == "adopt_observed"
            if not ok:
                blockers.append(
                    {
                        "blocker_id": key,
                        "pass": False,
                        "reason": f"recommendation={payload.get('recommendation')}",
                        "evidence_path": str(p),
                    }
                )
        else:
            ok = bool(payload.get("pass", False))
            if not ok:
                blockers.append(
                    {
                        "blocker_id": key,
                        "pass": False,
                        "reason": str(payload.get("reason", "pass=false")),
                        "evidence_path": str(p),
                    }
                )
    return blockers


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    out_root = cfg.paths.output_root.resolve()
    canonical = CANONICAL_OUTPUT_ROOT.resolve()
    if (out_root != canonical) and (not args.allow_noncanonical):
        raise ValueError(
            "This report is canonical-only. "
            f"config output_root={out_root} must equal {canonical}. "
            "Use --allow-noncanonical for mode2_dev execution."
        )

    claims_path = Path(args.claims).resolve()
    claims = _load_yaml(claims_path)

    analysis_dir = out_root / "analysis"
    paper_metrics_path = analysis_dir / "paper_metrics.json"
    if not paper_metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics source: {paper_metrics_path}")

    metrics = json.loads(paper_metrics_path.read_text(encoding="utf-8"))

    spc_gap, spc_row = _build_spc_gap(metrics, claims)
    loso_gap, loso_rows = _build_loso_gap(metrics, claims)
    spearman_gap, spearman_rows = _build_spearman_gap(metrics, claims)

    overall_pass = bool(spc_gap["pass"] and loso_gap["pass"] and spearman_gap["pass"])
    mode2_blockers = _build_mode2_blockers(analysis_dir, overall_claim_gap_pass=overall_pass)
    rows = [spc_row, *loso_rows, *spearman_rows]
    rows.extend(
        [
            {
                "category": "mode2",
                "metric": b["blocker_id"],
                "expected": "pass",
                "observed": "fail",
                "abs_diff": 1.0,
                "tolerance": 0.0,
                "pass": False,
                "criterion": "mode2 prerequisite",
                "note": b["reason"],
            }
            for b in mode2_blockers
        ]
    )
    gap_df = pd.DataFrame(rows)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(Path(args.config).resolve()),
        "claims_path": str(claims_path),
        "output_root": str(out_root),
        "canonical_output_root": str(canonical),
        "pass_thresholds": claims.get("pass_thresholds", {}),
        "checks": {
            "spc": spc_gap,
            "loso": loso_gap,
            "spearman": spearman_gap,
        },
        "overall_pass": overall_pass,
        "mode2_blockers": mode2_blockers,
    }

    out_json = analysis_dir / "paper_claim_gap.json"
    out_csv = analysis_dir / "paper_claim_gap.csv"
    to_json(json_payload, out_json)
    write_csv(
        gap_df,
        out_csv,
        columns=["category", "metric", "expected", "observed", "abs_diff", "tolerance", "pass", "criterion", "note"],
    )
    print(f"Saved: {out_json}")
    print(f"Saved: {out_csv}")
    print(f"overall_pass={overall_pass}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
