#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import load_config  # noqa: E402


@dataclass
class Contract:
    rel_path: str
    required_columns: list[str]
    min_rows: int


@dataclass
class ValidationResult:
    file: str
    ok: bool
    detail: str


BASE_CONTRACTS = [
    Contract("manifest/subjects_manifest.csv", ["subject_id", "label", "site_collapsed", "image_path"], 1),
    Contract("preprocessed/slice_manifest.csv", ["subject_id", "slice_id", "axis", "png_path", "slice_order"], 1),
    Contract("saliency/saliency_index.csv", ["subject_id", "method", "saliency_npz", "n_slices"], 1),
    Contract("roi/roi_scores_long.csv", ["subject_id", "method", "roi_id", "roi_label", "roi_score", "label", "site"], 1),
    Contract(
        "analysis/roi_meta_lwar.csv",
        ["roi_id", "roi_label", "k_site", "g_re", "se", "ci_low", "ci_high", "tau2", "Q", "I2", "p_value", "abs_g_re"],
        0,
    ),
    Contract("analysis/loso_jaccard_lwar.csv", ["leave_out_site", "top_n", "jaccard"], 0),
    Contract("analysis/network_spearman_lwar.csv", ["leave_out_site", "spearman_r", "p_value", "n_networks"], 0),
    Contract(
        "analysis/spc_auc_method_summary.csv",
        ["method", "spc_auc_mean", "spc_auc_std", "n", "spc_auc_se", "spc_auc_ci_low", "spc_auc_ci_high"],
        0,
    ),
]

FULL_STRICT_EXTRA_CONTRACTS = [
    Contract(
        "analysis/spc_auc_pairwise.csv",
        ["method_A", "method_B", "n", "mean_diff_A_minus_B", "t_stat", "t_p", "wilcoxon_stat", "wilcoxon_p", "dz"],
        1,
    )
]

STRICT_NONEMPTY_FILES = {
    "analysis/roi_meta_lwar.csv",
    "analysis/loso_jaccard_lwar.csv",
    "analysis/network_spearman_lwar.csv",
    "analysis/spc_auc_method_summary.csv",
    "analysis/spc_auc_pairwise.csv",
}

FULL_STRICT_JSON_REQUIRED_KEYS: dict[str, list[str]] = {
    "analysis/spc_definition_audit.json": [
        "spc_delta_definition",
        "spc_k_list",
        "spc_rank_metric",
        "spc_rank_order",
        "spc_tie_break",
    ],
    "analysis/spc_ranking_rule.json": [
        "spc_rank_metric",
        "spc_rank_order",
        "spc_tie_break",
        "ranking",
    ],
    "analysis/spc_convergence_decision.json": [
        "status",
        "reason",
        "thresholds",
    ],
}

IMRAD_REQUIRED_FILES = [
    "analysis/numeric_source_contract.json",
    "analysis/submission_gate_decision.json",
    "analysis/editor_bundle/metrics_snapshot.csv",
    "analysis/editor_bundle/methods_insert.md",
    "analysis/editor_bundle/results_insert.md",
    "analysis/editor_bundle/discussion_insert.md",
    "analysis/editor_bundle/caption_insert.md",
    "analysis/imrad_audit_report.json",
    "analysis/imrad_audit_report.md",
    "analysis/imrad_manual_signoff.json",
]

IMRAD_JSON_REQUIRED_KEYS: dict[str, list[str]] = {
    "analysis/numeric_source_contract.json": [
        "generated_at_utc",
        "canonical_output_root",
        "source_priority",
        "macro_map",
        "metric_source_map",
    ],
    "analysis/imrad_audit_report.json": [
        "overall_pass",
        "checks",
        "summary",
        "generated_at_utc",
        "canonical_output_root",
    ],
    "analysis/imrad_manual_signoff.json": [
        "reviewer_id",
        "reviewed_at_utc",
        "checklist",
        "decision",
        "comment",
    ],
    "analysis/submission_gate_decision.json": [
        "final_mode",
        "mode1",
        "mode2",
        "canonical_output_root",
    ],
}

MODE2_PACK_REQUIRED_FILES = [
    "analysis/shared_artifact_contract.json",
    "analysis/shared_artifact_hashes.json",
    "analysis/seed20_sensitivity_summary.csv",
    "analysis/seed20_sensitivity_report.json",
    "analysis/preprocess_factorial_summary.csv",
    "analysis/preprocess_factorial_report.json",
    "analysis/preprocess_factorial_factor_breakdown.csv",
    "analysis/spc_reaggregation_extended_summary.csv",
    "analysis/spc_reaggregation_extended_pairwise.csv",
    "analysis/spc_reaggregation_extended_report.json",
    "analysis/spc_superiority_pairwise.csv",
    "analysis/spc_superiority_report.json",
    "analysis/model_family_robustness_summary.csv",
    "analysis/model_family_robustness_report.json",
    "analysis/external_validity_summary.csv",
    "analysis/external_validity_report.json",
    "analysis/statistical_robustness_summary.csv",
    "analysis/statistical_robustness_report.json",
    "analysis/final_gate_command_status.json",
    "analysis/paper_metrics_extended.json",
    "analysis/mode2_root_cause_report.json",
    "analysis/mode2_root_cause_report.csv",
]

EXPLORATORY_SEED_GATE_DIR = "exploratory/seed_gates"

MODE2_REPORT_REQUIRED_KEYS = [
    "generated_at_utc",
    "config_path",
    "canonical_output_root",
    "status",
    "thresholds",
    "pass",
    "reason",
    "evidence_paths",
]

MODE2_PACK_JSON_REQUIRED_KEYS: dict[str, list[str]] = {
    "analysis/shared_artifact_contract.json": [
        "generated_at_utc",
        "shared_source_root",
        "required_checks",
        "source_checks",
        "per_run_checks",
        "overall_pass",
    ],
    "analysis/shared_artifact_hashes.json": [
        "generated_at_utc",
        "shared_source_root",
    ],
    "analysis/seed20_sensitivity_report.json": MODE2_REPORT_REQUIRED_KEYS
    + [
        "gate_snapshot",
        "publication_eligible",
        "snapshot_scope",
        "stage_gate_action",
        "n_requested_runs",
        "n_completed_runs",
        "runs",
        "status_counts",
    ],
    "analysis/preprocess_factorial_report.json": MODE2_REPORT_REQUIRED_KEYS
    + [
        "status_per_condition",
        "n_conditions_total",
        "n_evaluated_conditions",
        "n_not_evaluated_conditions",
        "instability_factors",
        "factor_breakdown",
    ],
    "analysis/spc_reaggregation_extended_report.json": MODE2_REPORT_REQUIRED_KEYS + ["top1_agreement_rate", "metric_set"],
    "analysis/spc_superiority_report.json": MODE2_REPORT_REQUIRED_KEYS
    + [
        "primary_method",
        "comparisons",
    ],
    "analysis/model_family_robustness_report.json": MODE2_REPORT_REQUIRED_KEYS
    + [
        "n_models_total",
        "n_models_with_valid_rankings",
        "mean_rank_corr",
    ],
    "analysis/external_validity_report.json": MODE2_REPORT_REQUIRED_KEYS + ["sign_consistency_rate"],
    "analysis/statistical_robustness_report.json": MODE2_REPORT_REQUIRED_KEYS + ["failed_metrics", "failed_metrics_detail"],
    "analysis/final_gate_command_status.json": [
        "generated_at_utc",
        "config_path",
        "guard_path",
        "canonical_output_root",
        "commands",
        "all_exit_zero",
    ],
    "analysis/paper_metrics_extended.json": [
        "generated_at_utc",
        "canonical_output_root",
        "source_priority",
        "mode2_inputs",
    ],
    "analysis/mode2_root_cause_report.json": [
        "generated_at_utc",
        "canonical_output_root",
        "mode2_go",
        "final_mode",
        "summary",
        "blockers",
    ],
}

MODE2_INSUFFICIENCY_STATUS_REPORTS = {
    "analysis/seed20_sensitivity_report.json": ["n_completed_runs"],
    "analysis/preprocess_factorial_report.json": ["n_evaluated_conditions", "n_not_evaluated_conditions"],
    "analysis/spc_superiority_report.json": ["primary_method"],
    "analysis/model_family_robustness_report.json": ["n_models_with_valid_rankings", "n_models_total"],
    "analysis/statistical_robustness_report.json": ["blocked_by_execution", "failed_metrics"],
}

MODE2_SUMMARY_CSV_REQUIRED_COLUMNS = ["experiment_id", "condition_id", "metric", "value", "threshold", "pass", "source_file"]
MODE2_PACK_CSV_REQUIRED_COLUMNS: dict[str, list[str]] = {
    "analysis/seed20_sensitivity_summary.csv": MODE2_SUMMARY_CSV_REQUIRED_COLUMNS,
    "analysis/preprocess_factorial_summary.csv": MODE2_SUMMARY_CSV_REQUIRED_COLUMNS,
    "analysis/preprocess_factorial_factor_breakdown.csv": [
        "factor",
        "n_conditions",
        "n_material",
        "material_rate",
        "top_method_agreement_rate",
        "is_instability_driver",
    ],
    "analysis/spc_reaggregation_extended_summary.csv": [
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
    "analysis/spc_reaggregation_extended_pairwise.csv": [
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
    "analysis/spc_superiority_pairwise.csv": [
        "primary_method",
        "comparison_method",
        "n",
        "effect",
        "ci_low",
        "ci_high",
        "p_bootstrap_one_sided",
        "p_adj",
        "pass",
        "status",
        "reason",
    ],
    "analysis/model_family_robustness_summary.csv": MODE2_SUMMARY_CSV_REQUIRED_COLUMNS,
    "analysis/external_validity_summary.csv": MODE2_SUMMARY_CSV_REQUIRED_COLUMNS,
    "analysis/statistical_robustness_summary.csv": MODE2_SUMMARY_CSV_REQUIRED_COLUMNS,
    "analysis/mode2_root_cause_report.csv": [
        "blocker_id",
        "class",
        "pass",
        "observed",
        "threshold_or_expected",
        "evidence_path",
        "next_action",
    ],
}


def _validate_one(output_root: Path, spec: Contract) -> ValidationResult:
    file_path = output_root / spec.rel_path
    if not file_path.exists():
        return ValidationResult(spec.rel_path, False, "missing file")

    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        return ValidationResult(spec.rel_path, False, f"failed to read CSV: {exc}")

    missing_cols = [c for c in spec.required_columns if c not in df.columns]
    if missing_cols:
        return ValidationResult(spec.rel_path, False, f"missing columns: {missing_cols}")

    if len(df) < spec.min_rows:
        return ValidationResult(spec.rel_path, False, f"row count {len(df)} < required {spec.min_rows}")

    if spec.rel_path == "preprocessed/slice_manifest.csv" and (len(df) % 11) != 0:
        return ValidationResult(spec.rel_path, False, f"row count {len(df)} is not a multiple of 11 slices")

    if spec.rel_path == "saliency/saliency_index.csv":
        invalid = df["n_slices"].dropna().astype(int)
        if (invalid != 11).any():
            return ValidationResult(spec.rel_path, False, "n_slices contains values other than 11")

    return ValidationResult(spec.rel_path, True, f"ok (rows={len(df)})")


def _load_split_counts(output_root: Path) -> dict[str, int]:
    split_path = output_root / "split" / "subject_split.json"
    if not split_path.exists():
        return {}
    try:
        d = json.loads(split_path.read_text(encoding="utf-8"))
        return {
            "train": len(d.get("train_subjects", [])),
            "test": len(d.get("test_subjects", [])),
        }
    except Exception:
        return {}


def _validate_json_required_keys(output_root: Path, rel_path: str, required_keys: list[str]) -> ValidationResult:
    file_path = output_root / rel_path
    if not file_path.exists():
        return ValidationResult(rel_path, False, "missing file")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ValidationResult(rel_path, False, f"failed to parse JSON: {exc}")
    missing = [k for k in required_keys if k not in payload]
    if missing:
        return ValidationResult(rel_path, False, f"missing keys: {missing}")
    return ValidationResult(rel_path, True, "ok")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate SAL2510 output contract")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"), help="Path to experiment config")
    p.add_argument("--profile", choices=["standard", "full_strict"], default="standard", help="Validation profile")
    p.add_argument("--require-nonempty", action="store_true", help="Fail when strict-target files are empty")
    p.add_argument(
        "--require-imrad",
        action="store_true",
        help="Require IMRAD compliance artifacts (audit outputs and editor bundle) for full_strict",
    )
    p.add_argument(
        "--require-mode2-pack",
        action="store_true",
        help="Require mode2 package artifacts (5 experiments + final gate status) for full_strict",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    output_root = cfg.paths.output_root

    contracts = list(BASE_CONTRACTS)
    if args.profile == "full_strict":
        contracts.extend(FULL_STRICT_EXTRA_CONTRACTS)

    print(f"Validate output root: {output_root}")
    print(f"Profile: {args.profile}")
    print(f"Require nonempty: {args.require_nonempty}")
    print(f"Require IMRAD artifacts: {args.require_imrad}")
    print(f"Require mode2 pack: {args.require_mode2_pack}")

    failures = 0
    frames: dict[str, pd.DataFrame] = {}
    for spec in contracts:
        res = _validate_one(output_root, spec)
        status = "PASS" if res.ok else "FAIL"
        print(f"[{status}] {res.file}: {res.detail}")
        if not res.ok:
            failures += 1
        else:
            frames[spec.rel_path] = pd.read_csv(output_root / spec.rel_path)

    if args.require_nonempty:
        for rel in sorted(STRICT_NONEMPTY_FILES):
            df = frames.get(rel)
            if df is None:
                print(f"[FAIL] {rel}: missing or unreadable")
                failures += 1
                continue
            if len(df) == 0:
                print(f"[FAIL] {rel}: empty table is not allowed with --require-nonempty")
                failures += 1
            else:
                print(f"[PASS] {rel}: nonempty (rows={len(df)})")

    if args.profile == "full_strict":
        manifest = frames.get("manifest/subjects_manifest.csv", pd.DataFrame())
        slice_manifest = frames.get("preprocessed/slice_manifest.csv", pd.DataFrame())
        sal_idx = frames.get("saliency/saliency_index.csv", pd.DataFrame())
        loso = frames.get("analysis/loso_jaccard_lwar.csv", pd.DataFrame())
        spc_summary = frames.get("analysis/spc_auc_method_summary.csv", pd.DataFrame())
        spc_pair = frames.get("analysis/spc_auc_pairwise.csv", pd.DataFrame())

        manifest_n = len(manifest)
        if manifest_n != 947:
            print(f"[FAIL] manifest rows must be 947, got {manifest_n}")
            failures += 1
        else:
            print("[PASS] manifest rows == 947")

        slice_n = len(slice_manifest)
        expected_slice_n = manifest_n * 11
        if slice_n != expected_slice_n:
            print(f"[FAIL] slice_manifest rows must be manifest*11={expected_slice_n}, got {slice_n}")
            failures += 1
        else:
            print("[PASS] slice_manifest rows == manifest*11")

        split_counts = _load_split_counts(output_root)
        if cfg.saliency.subject_scope == "all":
            subject_n = manifest_n
        elif cfg.saliency.subject_scope == "train":
            subject_n = split_counts.get("train", 0)
        elif cfg.saliency.subject_scope == "test":
            subject_n = split_counts.get("test", 0)
        else:
            subject_n = 0

        expected_sal_idx_n = subject_n * len(cfg.saliency.methods)
        if len(sal_idx) != expected_sal_idx_n:
            print(f"[FAIL] saliency_index rows must be {expected_sal_idx_n}, got {len(sal_idx)}")
            failures += 1
        else:
            print("[PASS] saliency_index rows == subjects*methods")

        expected_top_n = sorted(int(x) for x in cfg.analysis.top_n_list)
        actual_top_n = sorted(int(x) for x in loso["top_n"].dropna().unique().tolist()) if not loso.empty else []
        if actual_top_n != expected_top_n:
            print(f"[FAIL] loso top_n mismatch. expected={expected_top_n}, actual={actual_top_n}")
            failures += 1
        else:
            print("[PASS] loso top_n matches config")

        expected_methods = sorted(cfg.saliency.methods)
        sal_methods = sorted(sal_idx["method"].dropna().astype(str).unique().tolist()) if not sal_idx.empty else []
        if sal_methods != expected_methods:
            print(f"[FAIL] saliency methods mismatch. expected={expected_methods}, actual={sal_methods}")
            failures += 1
        else:
            print("[PASS] saliency methods include all configured methods")

        spc_methods = sorted(spc_summary["method"].dropna().astype(str).unique().tolist()) if not spc_summary.empty else []
        if spc_methods != expected_methods:
            print(f"[FAIL] spc summary methods mismatch. expected={expected_methods}, actual={spc_methods}")
            failures += 1
        else:
            print("[PASS] spc method summary includes all 6 methods")

        pair_methods = set()
        if not spc_pair.empty:
            pair_methods = set(spc_pair["method_A"].astype(str).tolist() + spc_pair["method_B"].astype(str).tolist())
        if sorted(pair_methods) != expected_methods:
            print(f"[FAIL] spc pairwise methods mismatch. expected={expected_methods}, actual={sorted(pair_methods)}")
            failures += 1
        else:
            print("[PASS] spc pairwise covers all 6 methods")

        for rel_path, req_keys in FULL_STRICT_JSON_REQUIRED_KEYS.items():
            jres = _validate_json_required_keys(output_root, rel_path, req_keys)
            status = "PASS" if jres.ok else "FAIL"
            print(f"[{status}] {jres.file}: {jres.detail}")
            if not jres.ok:
                failures += 1
                continue
            if rel_path == "analysis/spc_ranking_rule.json":
                payload = json.loads((output_root / rel_path).read_text(encoding="utf-8"))
                ranking = payload.get("ranking", [])
                ranked_methods = sorted({str(r.get("method")) for r in ranking})
                if ranked_methods != expected_methods:
                    print(
                        f"[FAIL] spc_ranking_rule methods mismatch. expected={expected_methods}, actual={ranked_methods}"
                    )
                    failures += 1
                else:
                    print("[PASS] spc_ranking_rule covers all 6 methods")

    if args.require_imrad:
        if args.profile != "full_strict":
            print("[FAIL] --require-imrad is only valid with --profile full_strict")
            failures += 1
        for rel_path in IMRAD_REQUIRED_FILES:
            file_path = output_root / rel_path
            if not file_path.exists():
                print(f"[FAIL] {rel_path}: missing file")
                failures += 1
            else:
                print(f"[PASS] {rel_path}: exists")

        for rel_path, req_keys in IMRAD_JSON_REQUIRED_KEYS.items():
            jres = _validate_json_required_keys(output_root, rel_path, req_keys)
            status = "PASS" if jres.ok else "FAIL"
            print(f"[{status}] {jres.file}: {jres.detail}")
            if not jres.ok:
                failures += 1
                continue
            if rel_path == "analysis/imrad_audit_report.json":
                payload = json.loads((output_root / rel_path).read_text(encoding="utf-8"))
                if not bool(payload.get("overall_pass", False)):
                    print("[FAIL] analysis/imrad_audit_report.json: overall_pass must be true")
                    failures += 1
                else:
                    print("[PASS] analysis/imrad_audit_report.json: overall_pass=true")
            if rel_path == "analysis/imrad_manual_signoff.json":
                payload = json.loads((output_root / rel_path).read_text(encoding="utf-8"))
                decision = str(payload.get("decision", "")).strip().lower()
                if decision != "approve":
                    print("[FAIL] analysis/imrad_manual_signoff.json: decision must be approve")
                    failures += 1
                else:
                    print("[PASS] analysis/imrad_manual_signoff.json: decision=approve")
            if rel_path == "analysis/submission_gate_decision.json":
                payload = json.loads((output_root / rel_path).read_text(encoding="utf-8"))
                final_mode = str(payload.get("final_mode", ""))
                if final_mode not in {"mode1_go", "mode2_go"}:
                    print("[FAIL] analysis/submission_gate_decision.json: final_mode must be mode1_go or mode2_go")
                    failures += 1
                else:
                    print(f"[PASS] analysis/submission_gate_decision.json: final_mode={final_mode}")

    if args.require_mode2_pack:
        if args.profile != "full_strict":
            print("[FAIL] --require-mode2-pack is only valid with --profile full_strict")
            failures += 1

        for rel_path in MODE2_PACK_REQUIRED_FILES:
            file_path = output_root / rel_path
            if not file_path.exists():
                print(f"[FAIL] {rel_path}: missing file")
                failures += 1
            else:
                print(f"[PASS] {rel_path}: exists")

        for rel_path, req_cols in MODE2_PACK_CSV_REQUIRED_COLUMNS.items():
            file_path = output_root / rel_path
            if not file_path.exists():
                continue
            try:
                df = pd.read_csv(file_path)
            except Exception as exc:
                print(f"[FAIL] {rel_path}: failed to read CSV: {exc}")
                failures += 1
                continue
            missing_cols = [c for c in req_cols if c not in df.columns]
            if missing_cols:
                print(f"[FAIL] {rel_path}: missing columns {missing_cols}")
                failures += 1
            elif len(df) == 0:
                print(f"[FAIL] {rel_path}: empty table")
                failures += 1
            else:
                print(f"[PASS] {rel_path}: schema ok (rows={len(df)})")

        for rel_path, req_keys in MODE2_PACK_JSON_REQUIRED_KEYS.items():
            jres = _validate_json_required_keys(output_root, rel_path, req_keys)
            status = "PASS" if jres.ok else "FAIL"
            print(f"[{status}] {jres.file}: {jres.detail}")
            if not jres.ok:
                failures += 1
                continue
            if rel_path.endswith("_report.json") and "pass" in req_keys:
                payload = json.loads((output_root / rel_path).read_text(encoding="utf-8"))
                if not isinstance(payload.get("pass"), bool):
                    print(f"[FAIL] {rel_path}: 'pass' must be bool")
                    failures += 1
                else:
                    print(f"[PASS] {rel_path}: pass key type is bool")
                rep_status = str(payload.get("status", ""))
                if rep_status.startswith("insufficient"):
                    details = {
                        k: payload.get(k)
                        for k in MODE2_INSUFFICIENCY_STATUS_REPORTS.get(rel_path, [])
                    }
                    print(f"[FAIL] {rel_path}: status={rep_status}, detail={details}")
                    failures += 1
                elif rel_path in MODE2_INSUFFICIENCY_STATUS_REPORTS:
                    details = {
                        k: payload.get(k)
                        for k in MODE2_INSUFFICIENCY_STATUS_REPORTS.get(rel_path, [])
                    }
                    print(f"[PASS] {rel_path}: status={rep_status}, detail={details}")
                if rel_path == "analysis/model_family_robustness_report.json" and rep_status == "implementation_mismatch":
                    print("[FAIL] analysis/model_family_robustness_report.json: implementation_mismatch must be resolved")
                    failures += 1

        seed_report_path = output_root / "analysis" / "seed20_sensitivity_report.json"
        if seed_report_path.exists():
            try:
                seed_payload = json.loads(seed_report_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[FAIL] analysis/seed20_sensitivity_report.json: parse error: {exc}")
                failures += 1
                seed_payload = {}
            gate_snapshot = int(seed_payload.get("gate_snapshot", -1)) if seed_payload else -1
            publication_eligible = bool(seed_payload.get("publication_eligible", False)) if seed_payload else False
            snapshot_scope = str(seed_payload.get("snapshot_scope", "")) if seed_payload else ""
            if gate_snapshot != 20:
                print(f"[FAIL] analysis/seed20_sensitivity_report.json: gate_snapshot must be 20, got {gate_snapshot}")
                failures += 1
            else:
                print("[PASS] analysis/seed20_sensitivity_report.json: gate_snapshot=20")
            if not publication_eligible:
                print("[FAIL] analysis/seed20_sensitivity_report.json: publication_eligible must be true")
                failures += 1
            else:
                print("[PASS] analysis/seed20_sensitivity_report.json: publication_eligible=true")
            if snapshot_scope != "canonical":
                print(
                    "[FAIL] analysis/seed20_sensitivity_report.json: "
                    f"snapshot_scope must be canonical, got {snapshot_scope!r}"
                )
                failures += 1
            else:
                print("[PASS] analysis/seed20_sensitivity_report.json: snapshot_scope=canonical")

        exploratory_dir = output_root / EXPLORATORY_SEED_GATE_DIR
        if exploratory_dir.exists():
            exploratory_reports = sorted(exploratory_dir.glob("seed_gate_n*_report.json"))
            print(f"[PASS] {EXPLORATORY_SEED_GATE_DIR}: discovered {len(exploratory_reports)} exploratory report(s)")
            for p in exploratory_reports:
                try:
                    payload = json.loads(p.read_text(encoding="utf-8"))
                except Exception as exc:
                    print(f"[FAIL] {p.relative_to(output_root)}: parse error: {exc}")
                    failures += 1
                    continue
                if bool(payload.get("publication_eligible", False)):
                    print(f"[FAIL] {p.relative_to(output_root)}: exploratory report must not be publication_eligible")
                    failures += 1
                else:
                    print(f"[PASS] {p.relative_to(output_root)}: publication_eligible=false")
        else:
            print(f"[PASS] {EXPLORATORY_SEED_GATE_DIR}: not present (no exploratory snapshots)")

        # Consistency check across evaluate_submission_gate and root-cause report.
        gate_path = output_root / "analysis" / "submission_gate_decision.json"
        root_cause_path = output_root / "analysis" / "mode2_root_cause_report.json"
        if gate_path.exists() and root_cause_path.exists():
            gate = json.loads(gate_path.read_text(encoding="utf-8"))
            root_cause = json.loads(root_cause_path.read_text(encoding="utf-8"))
            mode2 = dict(gate.get("mode2") or {})
            mode2_condition_names = {str(c.get("name", "")) for c in list(mode2.get("conditions") or [])}
            if "spc_superiority_pass" not in mode2_condition_names:
                print("[FAIL] submission_gate_decision.mode2.conditions must include spc_superiority_pass")
                failures += 1
            else:
                print("[PASS] submission_gate_decision.mode2.conditions includes spc_superiority_pass")
            failed_conditions = [c for c in list(mode2.get("conditions") or []) if not bool(c.get("pass", False))]
            expected_blockers = int(len(failed_conditions))
            actual_blockers = int(((root_cause.get("summary") or {}).get("n_blockers", 0)))
            if expected_blockers != actual_blockers:
                print(
                    "[FAIL] mode2 blocker consistency mismatch: "
                    f"submission_gate failed={expected_blockers}, root_cause n_blockers={actual_blockers}"
                )
                failures += 1
            else:
                print("[PASS] mode2 blocker consistency: submission_gate and root_cause agree")

            consistency_failures = int(((root_cause.get("summary") or {}).get("status_class_consistency_failures", 0)))
            if consistency_failures != 0:
                print(
                    "[FAIL] mode2 blocker class consistency failures: "
                    f"status_class_consistency_failures={consistency_failures}"
                )
                failures += 1
            else:
                print("[PASS] mode2 blocker class consistency failures == 0")

    if failures > 0:
        print(f"\nValidation FAILED ({failures} issue(s)).")
        return 1

    print("\nValidation PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
