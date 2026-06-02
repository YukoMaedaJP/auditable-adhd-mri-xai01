#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import load_config  # noqa: E402
from utils import to_json  # noqa: E402


NUMERIC_COMPARE_TOL = 5e-4
METRIC_NUMERIC_KEYS = {
    "loso_jaccard_n10_mean",
    "loso_jaccard_n20_mean",
    "loso_jaccard_n30_mean",
    "network_spearman_mean",
    "network_spearman_min",
    "network_spearman_max",
    "roi_initial",
    "roi_qc_non_null",
    "roi_meta_target",
}
MIX_BANNED_PATTERNS = [
    "sal2510_repro_smoke",
    "sal2510_repro_full_strict_seed",
    "sal2510_repro_preproc_equiv",
    "exploratory/seed_gates",
]


@dataclass
class AuditCheck:
    check_id: str
    passed: bool
    actual: Any
    expected: Any
    evidence_path: str
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "pass": bool(self.passed),
            "actual": self.actual,
            "expected": self.expected,
            "evidence_path": self.evidence_path,
            "detail": self.detail,
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Audit IMRAD manuscript compliance for canonical full_strict outputs")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument("--guard", default=str(ROOT / "configs" / "imrad_guard.yaml"))
    p.add_argument("--strict", action="store_true", help="Reserved for strict CI wiring")
    p.add_argument("--skip-qcg003", action="store_true", help="Skip QCG-003 check (used by run_final_gate_checks)")
    return p.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def _as_float(v: Any) -> float | None:
    try:
        x = float(v)
    except Exception:
        return None
    if not math.isfinite(x):
        return None
    return x


def _parse_macros(path: Path) -> dict[str, str]:
    pattern = re.compile(r"\\newcommand\{\\(?P<name>[A-Za-z0-9]+)\}\{(?P<val>[^}]*)\}")
    macros: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        macros[m.group("name")] = m.group("val")
    return macros


def _flatten_numeric_values(payload: Any, out: set[float]) -> None:
    if isinstance(payload, dict):
        for value in payload.values():
            _flatten_numeric_values(value, out)
        return
    if isinstance(payload, list):
        for value in payload:
            _flatten_numeric_values(value, out)
        return
    x = _as_float(payload)
    if x is not None:
        out.add(float(x))


def _collect_allowed_numbers(
    *,
    paper_metrics: dict[str, Any],
    macros: dict[str, str],
    allowed_constants: list[float],
) -> set[str]:
    vals: set[float] = set(float(v) for v in allowed_constants)
    _flatten_numeric_values(paper_metrics, vals)
    for v in macros.values():
        x = _as_float(v)
        if x is not None:
            vals.add(float(x))

    allowed: set[str] = set()
    for x in vals:
        allowed.add(str(int(x)) if abs(x - round(x)) < 1e-12 else str(x))
        allowed.add(f"{x:.1f}")
        allowed.add(f"{x:.2f}")
        allowed.add(f"{x:.3f}")
        allowed.add(f"{x:.4f}")
    return allowed


def _extract_numeric_tokens(text: str) -> list[str]:
    scrubbed = re.sub(r"`[^`]*`", " ", text)
    scrubbed = re.sub(r"/[^\s)]+", " ", scrubbed)
    tokens: list[str] = []
    for raw_line in scrubbed.splitlines():
        line = re.sub(r"^\s*\d+\.\s+", "", raw_line)
        if re.match(r"^\s*##\s+Caption\s+\d+\b", line):
            continue
        tokens.extend(re.findall(r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])", line))
    return tokens


def _snapshot_map(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        metric = str(row.get("metric", "")).strip()
        if not metric:
            continue
        out[metric] = {
            "value": row.get("value"),
            "source_file": str(row.get("source_file", "")),
        }
    return out


def _expected_metric_map(metrics: dict[str, Any]) -> dict[str, Any]:
    loso = metrics.get("loso_jaccard", {})
    net = metrics.get("network_spearman", {})
    ranking = list(metrics.get("spc_auc_ranking", []))
    roi = metrics.get("roi_counts", {})
    return {
        "loso_jaccard_n10_mean": loso.get("10", {}).get("mean"),
        "loso_jaccard_n20_mean": loso.get("20", {}).get("mean"),
        "loso_jaccard_n30_mean": loso.get("30", {}).get("mean"),
        "network_spearman_mean": net.get("mean"),
        "network_spearman_min": net.get("min"),
        "network_spearman_max": net.get("max"),
        "spc_top_method": ranking[0] if ranking else None,
        "spc_ranking_order": "|".join(str(x) for x in ranking),
        "roi_initial": roi.get("initial"),
        "roi_qc_non_null": roi.get("qc_non_null"),
        "roi_meta_target": roi.get("meta_target"),
    }


def _check_can_001(
    *,
    canonical_root: Path,
    cfg_output_root: Path,
    source_contract: dict[str, Any],
    snapshot_df: pd.DataFrame,
) -> AuditCheck:
    invalid_source_files = []
    if "source_file" in snapshot_df.columns:
        for p in snapshot_df["source_file"].dropna().astype(str).tolist():
            if not p.startswith(str(canonical_root)):
                invalid_source_files.append(p)

    contract_root = str(source_contract.get("canonical_output_root", ""))
    passed = (
        cfg_output_root == canonical_root
        and contract_root == str(canonical_root)
        and len(invalid_source_files) == 0
    )
    return AuditCheck(
        check_id="CAN-001",
        passed=passed,
        actual={
            "config_output_root": str(cfg_output_root),
            "contract_canonical_output_root": contract_root,
            "invalid_source_files": invalid_source_files,
        },
        expected={"canonical_output_root": str(canonical_root), "invalid_source_files": []},
        evidence_path="analysis/editor_bundle/metrics_snapshot.csv",
        detail="Canonical source root must be full_strict only.",
    )


def _check_src_001(*, source_contract: dict[str, Any], snapshot: dict[str, dict[str, Any]]) -> AuditCheck:
    metric_source_map = dict(source_contract.get("metric_source_map") or {})
    macro_pref_metrics = []
    for name, spec in metric_source_map.items():
        if isinstance(spec, dict) and str(spec.get("preferred_source", "")).endswith("analysis/macros_generated.tex"):
            macro_pref_metrics.append(str(name))

    offenders: list[dict[str, Any]] = []
    missing: list[str] = []
    for metric_name in sorted(macro_pref_metrics):
        row = snapshot.get(metric_name)
        if row is None:
            missing.append(metric_name)
            continue
        src = str(row.get("source_file", ""))
        if not src.endswith("/analysis/macros_generated.tex"):
            offenders.append({"metric": metric_name, "source_file": src})

    passed = len(offenders) == 0 and len(missing) == 0
    return AuditCheck(
        check_id="SRC-001",
        passed=passed,
        actual={"missing_metrics": missing, "non_macro_sources": offenders},
        expected={"all_macro_priority_metrics_source": "analysis/macros_generated.tex"},
        evidence_path="analysis/editor_bundle/metrics_snapshot.csv",
        detail="Metrics with macro mapping must cite macros as primary source.",
    )


def _check_src_002(*, paper_metrics: dict[str, Any], snapshot: dict[str, dict[str, Any]]) -> AuditCheck:
    expected_map = _expected_metric_map(paper_metrics)
    mismatches: list[dict[str, Any]] = []
    missing: list[str] = []
    for metric_name, expected in expected_map.items():
        row = snapshot.get(metric_name)
        if row is None:
            missing.append(metric_name)
            continue
        actual_value = row.get("value")
        if metric_name in METRIC_NUMERIC_KEYS:
            fe = _as_float(expected)
            fa = _as_float(actual_value)
            if fe is None or fa is None or abs(fe - fa) > NUMERIC_COMPARE_TOL:
                mismatches.append(
                    {"metric": metric_name, "actual": actual_value, "expected": expected, "tol": NUMERIC_COMPARE_TOL}
                )
        else:
            if str(actual_value) != str(expected):
                mismatches.append({"metric": metric_name, "actual": actual_value, "expected": expected, "tol": 0.0})

    return AuditCheck(
        check_id="SRC-002",
        passed=len(missing) == 0 and len(mismatches) == 0,
        actual={"missing_metrics": missing, "mismatches": mismatches},
        expected={"all_metrics_match_paper_metrics_json_with_tol": NUMERIC_COMPARE_TOL},
        evidence_path="analysis/paper_metrics.json",
        detail="Snapshot metrics must match canonical paper_metrics values.",
    )


def _check_src_003(*, snapshot_df: pd.DataFrame) -> AuditCheck:
    offenders: list[str] = []
    if "source_file" in snapshot_df.columns:
        for src in snapshot_df["source_file"].dropna().astype(str).tolist():
            if "/exploratory/" in src.replace("\\\\", "/"):
                offenders.append(src)
    return AuditCheck(
        check_id="SRC-003",
        passed=len(offenders) == 0,
        actual={"exploratory_source_files": offenders},
        expected={"exploratory_source_files": []},
        evidence_path="analysis/editor_bundle/metrics_snapshot.csv",
        detail="Exploratory seed-gate artifacts must not be used as manuscript numeric sources.",
    )


def _check_txt_001(*, insert_texts: dict[str, str], allowed_numbers: set[str]) -> AuditCheck:
    violations: list[dict[str, Any]] = []
    for file_name, text in insert_texts.items():
        tokens = _extract_numeric_tokens(text)
        bad = sorted({tok for tok in tokens if tok not in allowed_numbers})
        if bad:
            violations.append({"file": file_name, "tokens": bad})
    return AuditCheck(
        check_id="TXT-001",
        passed=len(violations) == 0,
        actual={"violations": violations},
        expected={"approved_set": "macro_values + paper_metrics_values + allowed_constants"},
        evidence_path="analysis/editor_bundle",
        detail="Hand-typed numbers outside approved set are forbidden.",
    )


def _check_spc_001(
    *,
    recommendation: str,
    required_recommendation: str,
    forbidden_patterns: list[str],
    scan_texts: dict[str, str],
) -> AuditCheck:
    hits: list[dict[str, str]] = []
    if recommendation == required_recommendation:
        for file_name, text in scan_texts.items():
            lower = text.lower()
            for pat in forbidden_patterns:
                if pat.lower() in lower:
                    hits.append({"file": file_name, "pattern": pat})
    return AuditCheck(
        check_id="SPC-001",
        passed=len(hits) == 0,
        actual={"recommendation": recommendation, "forbidden_hits": hits},
        expected={"recommendation": required_recommendation, "forbidden_hits": []},
        evidence_path="analysis/editor_bundle/results_insert.md",
        detail="When hold_for_revision, superiority wording is forbidden.",
    )


def _check_spc_002(
    *,
    recommendation: str,
    required_recommendation: str,
    required_sentence_id: str,
    required_sentence_text: str,
    results_text: str,
) -> AuditCheck:
    must_have = recommendation == required_recommendation
    has_id = required_sentence_id in results_text
    has_exact = required_sentence_text in results_text
    passed = True if not must_have else (has_id and has_exact)
    return AuditCheck(
        check_id="SPC-002",
        passed=passed,
        actual={"recommendation": recommendation, "has_id": has_id, "has_exact_sentence": has_exact},
        expected={
            "required_sentence_id": required_sentence_id,
            "required_sentence_text": required_sentence_text,
            "must_have": must_have,
        },
        evidence_path="analysis/editor_bundle/results_insert.md",
        detail="When hold_for_revision, the required SPC sentence must match exactly.",
    )


def _check_dis_001(*, discussion_json: dict[str, Any], fixed_weights: dict[str, float]) -> AuditCheck:
    actual_weights = dict(discussion_json.get("weights") or {})
    mismatches = []
    for k, expected_v in fixed_weights.items():
        actual_v = _as_float(actual_weights.get(k))
        if actual_v is None or abs(actual_v - float(expected_v)) > 1e-12:
            mismatches.append({"factor": k, "actual": actual_weights.get(k), "expected": expected_v})
    passed = len(mismatches) == 0 and set(actual_weights.keys()) == set(fixed_weights.keys())
    return AuditCheck(
        check_id="DIS-001",
        passed=passed,
        actual={"weights": actual_weights, "mismatches": mismatches},
        expected={"weights": fixed_weights},
        evidence_path="analysis/discussion_weighted_factors.json",
        detail="Discussion factor weights must be fixed 45/30/20/5.",
    )


def _check_dis_002(*, discussion_text: str, required_sections: list[str]) -> AuditCheck:
    missing = [sec for sec in required_sections if sec not in discussion_text]
    return AuditCheck(
        check_id="DIS-002",
        passed=len(missing) == 0,
        actual={"missing_sections": missing},
        expected={"required_sections": required_sections},
        evidence_path="analysis/editor_bundle/discussion_insert.md",
        detail="Discussion insert must separate reproduction facts and interpretation sections.",
    )


def _check_cap_001(*, caption_text: str, required_source_tag: str) -> AuditCheck:
    heading_count = len(re.findall(r"^##\s+", caption_text, flags=re.MULTILINE))
    tag_count = caption_text.count(required_source_tag)
    passed = heading_count > 0 and tag_count >= heading_count
    return AuditCheck(
        check_id="CAP-001",
        passed=passed,
        actual={"heading_count": heading_count, "source_tag_count": tag_count},
        expected={"source_tag_per_heading": required_source_tag},
        evidence_path="analysis/editor_bundle/caption_insert.md",
        detail="Every caption block must include the fixed source-priority tag.",
    )


def _check_mix_001(*, scan_targets: dict[str, str]) -> AuditCheck:
    hits: list[dict[str, str]] = []
    for file_name, text in scan_targets.items():
        for pat in MIX_BANNED_PATTERNS:
            if pat in text:
                hits.append({"file": file_name, "pattern": pat})
        if re.search(r"outputs/sal2510_repro(?!_full_strict)", text):
            hits.append({"file": file_name, "pattern": "outputs/sal2510_repro"})
    return AuditCheck(
        check_id="MIX-001",
        passed=len(hits) == 0,
        actual={"hits": hits},
        expected={"forbidden_patterns": MIX_BANNED_PATTERNS + ["outputs/sal2510_repro"]},
        evidence_path="analysis/editor_bundle",
        detail="Smoke/legacy/seed/preproc output paths must not mix into manuscript sources.",
    )


def _check_cgp_001(
    *,
    claim_gap_overall_pass: bool,
    required_warning_sentence: str,
    results_text: str,
) -> AuditCheck:
    must_have_warning = not bool(claim_gap_overall_pass)
    has_warning = required_warning_sentence in results_text
    passed = True if not must_have_warning else has_warning
    return AuditCheck(
        check_id="CGP-001",
        passed=passed,
        actual={
            "paper_claim_gap_overall_pass": bool(claim_gap_overall_pass),
            "has_required_warning_sentence": has_warning,
        },
        expected={"required_when_claim_gap_fail": required_warning_sentence},
        evidence_path="analysis/editor_bundle/results_insert.md",
        detail="When claim gap fails, a fixed warning sentence is required in results.",
    )


def _check_cgp_002(
    *,
    claim_gap_overall_pass: bool,
    forbidden_success_patterns: list[str],
    scan_texts: dict[str, str],
) -> AuditCheck:
    hits: list[dict[str, str]] = []
    if not bool(claim_gap_overall_pass):
        for file_name, text in scan_texts.items():
            lower = text.lower()
            for pat in forbidden_success_patterns:
                if pat.lower() in lower:
                    hits.append({"file": file_name, "pattern": pat})
    return AuditCheck(
        check_id="CGP-002",
        passed=len(hits) == 0,
        actual={"paper_claim_gap_overall_pass": bool(claim_gap_overall_pass), "forbidden_hits": hits},
        expected={"forbidden_when_claim_gap_fail": forbidden_success_patterns},
        evidence_path="analysis/editor_bundle",
        detail="When claim gap fails, replication-success claims are forbidden.",
    )


def _check_lng_001(
    *,
    forbidden_patterns: list[str],
    scan_texts: dict[str, str],
) -> AuditCheck:
    hits: list[dict[str, str]] = []
    for file_name, text in scan_texts.items():
        lower = text.lower()
        for pat in forbidden_patterns:
            if pat.lower() in lower:
                hits.append({"file": file_name, "pattern": pat})
    return AuditCheck(
        check_id="LNG-001",
        passed=len(hits) == 0,
        actual={"forbidden_hits": hits},
        expected={"forbidden_hits": []},
        evidence_path="analysis/editor_bundle",
        detail="Forbidden claim phrases must not appear in IMRAD inserts.",
    )


def _check_gate_002(*, submission_gate: dict[str, Any], analysis_dir: Path) -> AuditCheck:
    gate_path = analysis_dir / "submission_gate_decision.json"
    if not gate_path.exists():
        return AuditCheck(
            check_id="GATE-002",
            passed=True,
            actual={"missing": str(gate_path), "evaluated": False},
            expected={"mode2_go_requires_all_mode2_conditions_pass": True},
            evidence_path="analysis/submission_gate_decision.json",
            detail="submission_gate_decision.json not found; integrity check skipped until gate evaluation is executed.",
        )

    mode2 = dict(submission_gate.get("mode2") or {})
    mode2_go = bool(mode2.get("go", False))
    mode2_conditions = list(mode2.get("conditions") or [])
    mode2_all = all(bool(c.get("pass", False)) for c in mode2_conditions)
    final_mode = str(submission_gate.get("final_mode", ""))
    mode2_report_map = {
        "seed20_sensitivity_pass": analysis_dir / "seed20_sensitivity_report.json",
        "preprocess_factorial_pass": analysis_dir / "preprocess_factorial_report.json",
        "spc_reaggregation_extended_pass": analysis_dir / "spc_reaggregation_extended_report.json",
        "spc_superiority_pass": analysis_dir / "spc_superiority_report.json",
        "model_family_robustness_pass": analysis_dir / "model_family_robustness_report.json",
        "external_validity_pass": analysis_dir / "external_validity_report.json",
        "statistical_robustness_pass": analysis_dir / "statistical_robustness_report.json",
    }

    consistency_failures: list[dict[str, Any]] = []
    for cond in mode2_conditions:
        name = str(cond.get("name", ""))
        report_path = mode2_report_map.get(name)
        if report_path is None or not report_path.exists():
            continue
        try:
            payload = _read_json(report_path)
            status = str(payload.get("status", "")).lower()
        except Exception:
            continue
        expected_class = "result"
        if status.startswith("insufficient") or status.startswith("missing"):
            expected_class = "execution"
        elif "implementation" in status or "mismatch" in status:
            expected_class = "implementation"
        got_class = str(cond.get("blocker_class", "")).strip().lower()
        if bool(cond.get("pass", False)):
            continue
        if got_class != expected_class:
            consistency_failures.append(
                {
                    "condition": name,
                    "status": status,
                    "expected_class": expected_class,
                    "actual_class": got_class,
                    "report_path": str(report_path),
                }
            )

    valid = True
    if mode2_go and not mode2_all:
        valid = False
    if final_mode == "mode2_go" and not mode2_all:
        valid = False
    if mode2_all and final_mode == "mode1_go":
        valid = False
    if consistency_failures:
        valid = False

    return AuditCheck(
        check_id="GATE-002",
        passed=valid,
        actual={
            "mode2_go": mode2_go,
            "mode2_all_conditions_pass": mode2_all,
            "final_mode": final_mode,
            "status_blocker_consistency_failures": consistency_failures,
        },
        expected={"mode2_go_requires_all_mode2_conditions_pass": True},
        evidence_path="analysis/submission_gate_decision.json",
        detail="mode2_go must not be asserted unless all mode2 conditions pass, and blocker_class must match report status class.",
    )


def _check_qcg_001(base_checks: list[AuditCheck]) -> AuditCheck:
    failed = [c.check_id for c in base_checks if not c.passed]
    return AuditCheck(
        check_id="QCG-001",
        passed=len(failed) == 0,
        actual={"failed_auto_checks": failed},
        expected={"failed_auto_checks": []},
        evidence_path="analysis/imrad_audit_report.json",
        detail="Automatic QC passes only when all non-QCG rules pass.",
    )


def _check_qcg_003(
    *,
    analysis_dir: Path,
    skip: bool,
) -> AuditCheck:
    rel = "analysis/final_gate_command_status.json"
    if skip:
        return AuditCheck(
            check_id="QCG-003",
            passed=True,
            actual={"skipped": True},
            expected={"skipped": True},
            evidence_path=rel,
            detail="QCG-003 skipped by --skip-qcg003.",
        )

    p = analysis_dir.parent / rel
    if not p.exists():
        return AuditCheck(
            check_id="QCG-003",
            passed=False,
            actual={"missing": str(p)},
            expected={"audit_imrad_compliance": 0, "evaluate_submission_gate": 0, "validate_outputs": 0},
            evidence_path=rel,
            detail="Final gate command status file is required.",
        )
    try:
        payload = _read_json(p)
    except Exception as exc:
        return AuditCheck(
            check_id="QCG-003",
            passed=False,
            actual={"parse_error": str(exc)},
            expected={"valid_json": True},
            evidence_path=rel,
            detail="Final gate command status JSON is invalid.",
        )

    rows = list(payload.get("commands", []))
    rc = {str(r.get("name", "")): int(r.get("exit_code", 1)) for r in rows}
    expected_rc = {
        "audit_imrad_compliance": 0,
        "evaluate_submission_gate": 0,
        "validate_outputs": 0,
    }
    passed = all(rc.get(k, 1) == v for k, v in expected_rc.items())
    return AuditCheck(
        check_id="QCG-003",
        passed=passed,
        actual={"exit_codes": rc},
        expected={"exit_codes": expected_rc},
        evidence_path=rel,
        detail="Final gate commands must all exit with code 0.",
    )


def _check_qcg_002(
    *,
    analysis_dir: Path,
    required_file: str,
    required_decision: str,
) -> AuditCheck:
    rel = required_file
    signoff_path = Path(rel)
    if not signoff_path.is_absolute():
        signoff_path = (analysis_dir.parent / rel).resolve()

    if not signoff_path.exists():
        return AuditCheck(
            check_id="QCG-002",
            passed=False,
            actual={"missing": str(signoff_path)},
            expected={"required_decision": required_decision},
            evidence_path=rel,
            detail="Manual QC signoff file is required.",
        )

    try:
        payload = _read_json(signoff_path)
    except Exception as exc:
        return AuditCheck(
            check_id="QCG-002",
            passed=False,
            actual={"parse_error": str(exc)},
            expected={"required_decision": required_decision},
            evidence_path=rel,
            detail="Manual QC signoff file must be valid JSON.",
        )

    required_keys = ["reviewer_id", "reviewed_at_utc", "checklist", "decision", "comment"]
    missing_keys = [k for k in required_keys if k not in payload]
    decision = str(payload.get("decision", "")).strip().lower()
    passed = len(missing_keys) == 0 and decision == required_decision.strip().lower()
    return AuditCheck(
        check_id="QCG-002",
        passed=passed,
        actual={"missing_keys": missing_keys, "decision": decision},
        expected={"required_decision": required_decision, "required_keys": required_keys},
        evidence_path=rel,
        detail="Final go requires manual signoff decision=approve.",
    )


def _load_required_files(analysis_dir: Path) -> dict[str, Path]:
    bundle = analysis_dir / "editor_bundle"
    files = {
        "paper_metrics": analysis_dir / "paper_metrics.json",
        "paper_claim_gap": analysis_dir / "paper_claim_gap.json",
        "macros": analysis_dir / "macros_generated.tex",
        "numeric_source_contract": analysis_dir / "numeric_source_contract.json",
        "spc_adoption_decision": analysis_dir / "spc_adoption_decision.json",
        "discussion_weighted_factors": analysis_dir / "discussion_weighted_factors.json",
        "metrics_snapshot": bundle / "metrics_snapshot.csv",
        "methods_insert": bundle / "methods_insert.md",
        "results_insert": bundle / "results_insert.md",
        "discussion_insert": bundle / "discussion_insert.md",
        "caption_insert": bundle / "caption_insert.md",
    }
    missing = [str(path) for path in files.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required IMRAD inputs:\n  - " + "\n  - ".join(missing))
    return files


def _build_md_report(payload: dict[str, Any]) -> str:
    lines = [
        "# IMRAD Compliance Audit",
        "",
        f"- generated_at_utc: {payload['generated_at_utc']}",
        f"- canonical_output_root: {payload['canonical_output_root']}",
        f"- overall_pass: {payload['overall_pass']}",
        "",
        "## Checks",
    ]
    for check in payload["checks"]:
        status = "PASS" if check["pass"] else "FAIL"
        lines.extend(
            [
                "",
                f"### {check['check_id']} [{status}]",
                f"- detail: {check['detail']}",
                f"- expected: `{json.dumps(check['expected'], ensure_ascii=False)}`",
                f"- actual: `{json.dumps(check['actual'], ensure_ascii=False)}`",
                f"- evidence_path: `{check['evidence_path']}`",
            ]
        )
    failed = [c["check_id"] for c in payload["checks"] if not c["pass"]]
    lines.extend(["", "## Summary", f"- failed_checks: {failed}", ""])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    guard = _read_yaml(Path(args.guard))

    canonical_root = Path(guard["canonical_output_root"]).resolve()
    output_root = cfg.paths.output_root.resolve()
    analysis_dir = output_root / "analysis"
    files = _load_required_files(analysis_dir)

    paper_metrics = _read_json(files["paper_metrics"])
    paper_claim_gap = _read_json(files["paper_claim_gap"])
    source_contract = _read_json(files["numeric_source_contract"])
    spc_adoption = _read_json(files["spc_adoption_decision"])
    discussion_json = _read_json(files["discussion_weighted_factors"])
    submission_gate_path = analysis_dir / "submission_gate_decision.json"
    submission_gate = _read_json(submission_gate_path) if submission_gate_path.exists() else {}
    macros = _parse_macros(files["macros"])
    snapshot_df = pd.read_csv(files["metrics_snapshot"])
    snapshot = _snapshot_map(snapshot_df)

    methods_text = files["methods_insert"].read_text(encoding="utf-8")
    results_text = files["results_insert"].read_text(encoding="utf-8")
    discussion_text = files["discussion_insert"].read_text(encoding="utf-8")
    caption_text = files["caption_insert"].read_text(encoding="utf-8")
    insert_texts = {
        "methods_insert.md": methods_text,
        "results_insert.md": results_text,
        "discussion_insert.md": discussion_text,
        "caption_insert.md": caption_text,
    }
    rdc_texts = {
        "results_insert.md": results_text,
        "discussion_insert.md": discussion_text,
        "caption_insert.md": caption_text,
    }

    hold_policy = dict(guard.get("spc_hold_policy") or {})
    recommendation = str(spc_adoption.get("recommendation", ""))
    required_recommendation = str(hold_policy.get("required_recommendation", "hold_for_revision"))
    forbidden_patterns = [str(x) for x in hold_policy.get("forbidden_patterns", [])]
    required_sentence_id = str(hold_policy.get("required_sentence_id", "SPC_HOLD_REVISION_NOTICE_V1"))
    required_sentence_text = str(hold_policy.get("required_sentence_text", ""))

    claim_gap_policy = dict(guard.get("claim_gap_policy") or {})
    required_warning_sentence = str(claim_gap_policy.get("required_warning_sentence", ""))
    forbidden_success_patterns = [str(x) for x in claim_gap_policy.get("forbidden_success_patterns", [])]
    claim_gap_overall_pass = bool(paper_claim_gap.get("overall_pass", False))

    discussion_cfg = dict(guard.get("discussion") or {})
    fixed_weights = {str(k): float(v) for k, v in dict(discussion_cfg.get("fixed_weights") or {}).items()}
    required_sections = [str(x) for x in discussion_cfg.get("required_sections", [])]
    required_source_tag = str((guard.get("caption") or {}).get("required_source_tag", ""))
    allowed_constants = [float(x) for x in (guard.get("numeric_guard") or {}).get("allowed_constants", [])]

    manual_qc = dict(guard.get("manual_qc") or {})
    manual_required_file = str(manual_qc.get("required_file", "analysis/imrad_manual_signoff.json"))
    manual_required_decision = str(manual_qc.get("required_decision", "approve"))

    base_checks = [
        _check_can_001(
            canonical_root=canonical_root,
            cfg_output_root=output_root,
            source_contract=source_contract,
            snapshot_df=snapshot_df,
        ),
        _check_src_001(source_contract=source_contract, snapshot=snapshot),
        _check_src_002(paper_metrics=paper_metrics, snapshot=snapshot),
        _check_src_003(snapshot_df=snapshot_df),
        _check_txt_001(
            insert_texts=insert_texts,
            allowed_numbers=_collect_allowed_numbers(
                paper_metrics=paper_metrics,
                macros=macros,
                allowed_constants=allowed_constants,
            ),
        ),
        _check_spc_001(
            recommendation=recommendation,
            required_recommendation=required_recommendation,
            forbidden_patterns=forbidden_patterns,
            scan_texts=rdc_texts,
        ),
        _check_spc_002(
            recommendation=recommendation,
            required_recommendation=required_recommendation,
            required_sentence_id=required_sentence_id,
            required_sentence_text=required_sentence_text,
            results_text=results_text,
        ),
        _check_dis_001(discussion_json=discussion_json, fixed_weights=fixed_weights),
        _check_dis_002(discussion_text=discussion_text, required_sections=required_sections),
        _check_cap_001(caption_text=caption_text, required_source_tag=required_source_tag),
        _check_mix_001(
            scan_targets={
                "metrics_snapshot.csv": snapshot_df.to_csv(index=False),
                "methods_insert.md": methods_text,
                "results_insert.md": results_text,
                "discussion_insert.md": discussion_text,
                "caption_insert.md": caption_text,
            }
        ),
        _check_cgp_001(
            claim_gap_overall_pass=claim_gap_overall_pass,
            required_warning_sentence=required_warning_sentence,
            results_text=results_text,
        ),
        _check_cgp_002(
            claim_gap_overall_pass=claim_gap_overall_pass,
            forbidden_success_patterns=forbidden_success_patterns,
            scan_texts=rdc_texts,
        ),
        _check_lng_001(
            forbidden_patterns=forbidden_success_patterns,
            scan_texts=rdc_texts,
        ),
        _check_gate_002(
            submission_gate=submission_gate,
            analysis_dir=analysis_dir,
        ),
    ]
    qcg_001 = _check_qcg_001(base_checks)
    qcg_002 = _check_qcg_002(
        analysis_dir=analysis_dir,
        required_file=manual_required_file,
        required_decision=manual_required_decision,
    )
    qcg_003 = _check_qcg_003(
        analysis_dir=analysis_dir,
        skip=bool(args.skip_qcg003),
    )
    checks = [*base_checks, qcg_001, qcg_002, qcg_003]

    overall_pass = bool(qcg_001.passed and qcg_002.passed and qcg_003.passed)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_output_root": str(canonical_root),
        "output_root": str(output_root),
        "overall_pass": overall_pass,
        "summary": {
            "total_checks": len(checks),
            "pass_count": sum(1 for c in checks if c.passed),
            "fail_count": sum(1 for c in checks if not c.passed),
        },
        "checks": [c.as_dict() for c in checks],
    }

    out_json = analysis_dir / "imrad_audit_report.json"
    out_md = analysis_dir / "imrad_audit_report.md"
    to_json(report, out_json)
    out_md.write_text(_build_md_report(report), encoding="utf-8")
    print(f"Saved: {out_json}")
    print(f"Saved: {out_md}")
    print(f"overall_pass={overall_pass}")

    if not overall_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
