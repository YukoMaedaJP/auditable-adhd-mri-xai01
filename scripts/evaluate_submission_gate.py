#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import load_config  # noqa: E402
from utils import to_json  # noqa: E402


MODE2_REPORTS = {
    "seed20_sensitivity_pass": "seed20_sensitivity_report.json",
    "preprocess_factorial_pass": "preprocess_factorial_report.json",
    "spc_reaggregation_extended_pass": "spc_reaggregation_extended_report.json",
    "spc_superiority_pass": "spc_superiority_report.json",
    "model_family_robustness_pass": "model_family_robustness_report.json",
    "external_validity_pass": "external_validity_report.json",
    "statistical_robustness_pass": "statistical_robustness_report.json",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate submission gate mode (mode1/mode2) from evaluated submission artifacts")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument("--guard", default=str(ROOT / "configs" / "imrad_guard.yaml"))
    return p.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_yaml(path: Path) -> dict[str, Any]:
    return dict(yaml.safe_load(path.read_text(encoding="utf-8")) or {})


def _find_check(report: dict[str, Any], check_id: str) -> dict[str, Any] | None:
    for chk in report.get("checks", []):
        if str(chk.get("check_id")) == check_id:
            return chk
    return None


def _cond(
    name: str,
    ok: bool,
    actual: Any,
    expected: Any,
    evidence_path: str = "",
    blocker_class: str = "none",
) -> dict[str, Any]:
    return {
        "name": name,
        "pass": bool(ok),
        "actual": actual,
        "expected": expected,
        "evidence_path": evidence_path,
        "blocker_class": blocker_class if not ok else "none",
    }


def _report_pass(analysis: Path, report_name: str) -> tuple[bool, str, str, str]:
    p = analysis / report_name
    if not p.exists():
        return False, f"missing: {p}", "missing", "missing_report"
    payload = _read_json(p)
    if "pass" not in payload:
        return False, str(p), str(payload.get("status", "unknown")), "missing_key_pass"
    pass_value = payload.get("pass")
    if not isinstance(pass_value, bool):
        return False, str(p), str(payload.get("status", "unknown")), "invalid_pass_type"
    if report_name == "seed20_sensitivity_report.json":
        gate_snapshot = int(payload.get("gate_snapshot", 20))
        publication_eligible = bool(payload.get("publication_eligible", True))
        snapshot_scope = str(payload.get("snapshot_scope", "canonical"))
        if gate_snapshot != 20:
            return False, str(p), str(payload.get("status", "unknown")), "seed_gate_snapshot_must_be_20_for_submission_gate"
        if not publication_eligible:
            return False, str(p), str(payload.get("status", "unknown")), "seed_report_not_publication_eligible"
        if snapshot_scope != "canonical":
            return False, str(p), str(payload.get("status", "unknown")), "seed_report_scope_must_be_canonical"
        if "/exploratory/" in str(p):
            return False, str(p), str(payload.get("status", "unknown")), "exploratory_seed_report_is_not_allowed"
    return bool(pass_value), str(p), str(payload.get("status", "unknown")), str(payload.get("reason", ""))


def _classify_report_blocker(status: str, reason: str) -> str:
    s = str(status).lower()
    r = str(reason).lower()
    if s.startswith("insufficient") or "missing" in s:
        return "execution"
    if "mismatch" in s or "implementation" in s or "config" in r:
        return "implementation"
    return "result"


def _final_gate_all_zero(analysis: Path) -> tuple[bool, Any, str]:
    p = analysis / "final_gate_command_status.json"
    if not p.exists():
        return False, {"missing": str(p)}, str(p)
    payload = _read_json(p)
    cmds = list(payload.get("commands", []))
    if len(cmds) == 0:
        return False, {"commands": []}, str(p)
    rc_map = {str(c.get("name", "")): int(c.get("exit_code", 1)) for c in cmds}
    required = ["audit_imrad_compliance", "evaluate_submission_gate", "validate_outputs"]
    all_exit_zero = bool(payload.get("all_exit_zero", False))
    ok = all_exit_zero and all(rc_map.get(name, 1) == 0 for name in required)
    return ok, {"all_exit_zero": all_exit_zero, "exit_codes": rc_map}, str(p)


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    guard = _read_yaml(Path(args.guard))

    out_root = cfg.paths.output_root.resolve()
    canonical_root = Path(guard.get("canonical_output_root", out_root)).resolve()
    analysis = out_root / "analysis"
    required = {
        "audit": analysis / "imrad_audit_report.json",
        "manual": analysis / "imrad_manual_signoff.json",
        "adoption": analysis / "spc_adoption_decision.json",
        "convergence": analysis / "spc_convergence_decision.json",
        "claim_gap": analysis / "paper_claim_gap.json",
        "results_insert": analysis / "editor_bundle" / "results_insert.md",
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files for submission gate:\n  - " + "\n  - ".join(missing))

    audit = _read_json(required["audit"])
    manual = _read_json(required["manual"])
    adoption = _read_json(required["adoption"])
    convergence = _read_json(required["convergence"])
    claim_gap = _read_json(required["claim_gap"])
    results_text = required["results_insert"].read_text(encoding="utf-8")

    mode_cfg = dict(guard.get("submission_modes") or {})
    mode1_cfg = dict(mode_cfg.get("mode1") or {})
    mode2_cfg = dict(mode_cfg.get("mode2") or {})

    spc_001 = _find_check(audit, "SPC-001") or {}
    spc_hits = (spc_001.get("actual") or {}).get("forbidden_hits", [])
    if not isinstance(spc_hits, list):
        spc_hits = []

    mode1_conditions = [
        _cond(
            "audit_overall_pass",
            bool(audit.get("overall_pass", False)) == bool(mode1_cfg.get("require_audit_overall_pass", True)),
            bool(audit.get("overall_pass", False)),
            bool(mode1_cfg.get("require_audit_overall_pass", True)),
            str(required["audit"]),
        ),
        _cond(
            "manual_decision",
            str(manual.get("decision", "")).strip().lower()
            == str(mode1_cfg.get("require_manual_decision", "approve")).strip().lower(),
            str(manual.get("decision", "")),
            str(mode1_cfg.get("require_manual_decision", "approve")),
            str(required["manual"]),
        ),
        _cond(
            "spc_recommendation",
            str(adoption.get("recommendation", "")) == str(mode1_cfg.get("require_spc_recommendation", "hold_for_revision")),
            str(adoption.get("recommendation", "")),
            str(mode1_cfg.get("require_spc_recommendation", "hold_for_revision")),
            str(required["adoption"]),
        ),
        _cond(
            "spc_notice_text",
            str(mode1_cfg.get("require_spc_notice_text", "")) in results_text,
            str(mode1_cfg.get("require_spc_notice_text", "")) in results_text,
            True,
            str(required["results_insert"]),
        ),
        _cond(
            "claim_gap_warning_text",
            str(mode1_cfg.get("require_claim_gap_warning_text", "")) in results_text,
            str(mode1_cfg.get("require_claim_gap_warning_text", "")) in results_text,
            True,
            str(required["results_insert"]),
        ),
        _cond(
            "spc_forbidden_hits",
            len(spc_hits) <= int(mode1_cfg.get("max_spc_forbidden_hits", 0)),
            len(spc_hits),
            int(mode1_cfg.get("max_spc_forbidden_hits", 0)),
            str(required["audit"]),
        ),
    ]
    mode1_go = all(c["pass"] for c in mode1_conditions)

    mode2_conditions = [
        _cond(
            "audit_overall_pass",
            bool(audit.get("overall_pass", False)) == bool(mode2_cfg.get("require_audit_overall_pass", True)),
            bool(audit.get("overall_pass", False)),
            bool(mode2_cfg.get("require_audit_overall_pass", True)),
            str(required["audit"]),
        ),
        _cond(
            "manual_decision",
            str(manual.get("decision", "")).strip().lower()
            == str(mode2_cfg.get("require_manual_decision", "approve")).strip().lower(),
            str(manual.get("decision", "")),
            str(mode2_cfg.get("require_manual_decision", "approve")),
            str(required["manual"]),
        ),
        _cond(
            "spc_status",
            str(convergence.get("status", "")) == str(mode2_cfg.get("require_spc_status", "stable")),
            str(convergence.get("status", "")),
            str(mode2_cfg.get("require_spc_status", "stable")),
            str(required["convergence"]),
            blocker_class="result",
        ),
        _cond(
            "spc_recommendation",
            str(adoption.get("recommendation", "")) == str(mode2_cfg.get("require_spc_recommendation", "adopt_observed")),
            str(adoption.get("recommendation", "")),
            str(mode2_cfg.get("require_spc_recommendation", "adopt_observed")),
            str(required["adoption"]),
            blocker_class="result",
        ),
        _cond(
            "claim_gap_overall_pass",
            bool(claim_gap.get("overall_pass", False)) == bool(mode2_cfg.get("require_claim_gap_overall_pass", True)),
            bool(claim_gap.get("overall_pass", False)),
            bool(mode2_cfg.get("require_claim_gap_overall_pass", True)),
            str(required["claim_gap"]),
            blocker_class="result",
        ),
    ]

    for cond_name, file_name in MODE2_REPORTS.items():
        ok, evidence, rep_status, rep_reason = _report_pass(analysis, file_name)
        blocker = _classify_report_blocker(rep_status, rep_reason)
        expected_ok = bool(mode2_cfg.get(f"require_{cond_name}", True))
        cond_pass = bool(ok) == expected_ok
        mode2_conditions.append(
            _cond(
                cond_name,
                cond_pass,
                {"pass": ok, "status": rep_status, "reason": rep_reason},
                expected_ok,
                evidence,
                blocker_class=blocker,
            )
        )

    gate_ok, gate_actual, gate_evidence = _final_gate_all_zero(analysis)
    mode2_conditions.append(
        _cond(
            "final_gate_commands_all_zero",
            gate_ok,
            gate_actual,
            "all exit_code=0",
            gate_evidence,
            blocker_class="execution",
        )
    )

    mode2_go = all(c["pass"] for c in mode2_conditions)
    failed_mode2 = [c for c in mode2_conditions if not c["pass"]]
    blocker_class = "none" if len(failed_mode2) == 0 else failed_mode2[0].get("blocker_class", "result")

    if mode2_go:
        final_mode = "mode2_go"
    elif mode1_go:
        final_mode = "mode1_go"
    else:
        final_mode = "hold"

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(Path(args.config).resolve()),
        "guard_path": str(Path(args.guard).resolve()),
        "evaluated_output_root": str(out_root),
        "canonical_output_root": str(canonical_root),
        "root_provenance": {
            "evaluated_output_root": str(out_root),
            "canonical_output_root": str(canonical_root),
            "evaluated_matches_canonical": bool(out_root == canonical_root),
        },
        "source_contract": {
            "seed_report": "analysis/seed20_sensitivity_report.json",
            "exploratory_reports_ignored": True,
        },
        "mode1": {"go": mode1_go, "conditions": mode1_conditions},
        "mode2": {"go": mode2_go, "conditions": mode2_conditions, "blocker_class": blocker_class},
        "final_mode": final_mode,
    }
    out_path = analysis / "submission_gate_decision.json"
    to_json(payload, out_path)
    print(f"Saved: {out_path}")
    print(f"final_mode={final_mode}")

    if final_mode in {"mode1_go", "mode2_go"}:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
