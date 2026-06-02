#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _resolve_canonical_output_root() -> Path:
    env_path = str(os.environ.get("SAL2510_CANONICAL_OUTPUT_ROOT", "")).strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    return (ROOT / "outputs" / "sal2510_repro_full_strict").resolve()


CANONICAL_OUTPUT_ROOT = _resolve_canonical_output_root()
PACKAGE_PRESET_ALIASES = {
    "q2_package": "q2_compute",
    "q1_package": "q1_compute",
}
REPRESENTATIVE_ANCHOR_RULE = (
    "representative_completed_validated_cell_minimizing_distance_to_selected_condition_mean"
)
MAINLINE_BASE_CONFIG_NAME = "experiment_full_strict.yaml"
BLOCKED_LINEAGE_TOKENS = [
    "smoke",
    "mode2",
    "legacy",
    "tmp_unified",
    "request_unified_q2_dry",
]
REQUIRED_UNIFIED_PATHS_BASE = [
    "run_experiment.py",
    "scripts/run_research_unified.py",
    "scripts/run_preproc_four_patterns.py",
    "scripts/run_confound_calibration_by_condition.py",
    "scripts/run_seed_sensitivity.py",
    "scripts/reaggregate_spc.py",
    "scripts/run_statistical_robustness.py",
    "scripts/run_external_validity.py",
    "scripts/export_paper_metrics_unified.py",
    "scripts/export_paper_metrics.py",
    "scripts/export_editor_bundle.py",
    "scripts/validate_outputs.py",
    "scripts/audit_imrad_compliance.py",
    "scripts/evaluate_submission_gate.py",
    "scripts/run_final_gate_checks.py",
    "scripts/generate_manual_gate_template.py",
]


@dataclass(frozen=True)
class ProfilePreset:
    training_seeds: list[int]
    split_repeat_seeds: list[int]
    confound_bootstrap: int


@dataclass(frozen=True)
class WorkflowPreset:
    profile: str
    run_compute_phase: bool
    timestamp_output_root: bool
    execute: bool
    run_external_validity: bool
    run_confound_calibration: bool
    run_spc_followup: bool
    run_reaggregate_spc: bool
    run_statistical_robustness: bool
    run_export_unified_metrics: bool
    run_anchor_export_metrics: bool
    run_export_editor_bundle: bool
    run_quality_gates: bool


PRESETS: dict[str, ProfilePreset] = {
    "q2_min": ProfilePreset(
        training_seeds=[42, 43, 44],
        split_repeat_seeds=[42, 142, 242],
        confound_bootstrap=2000,
    ),
    "q1_extended": ProfilePreset(
        training_seeds=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
        split_repeat_seeds=[42, 142, 242, 342, 442],
        confound_bootstrap=5000,
    ),
}

WORKFLOW_PRESETS: dict[str, WorkflowPreset] = {
    "q2_compute": WorkflowPreset(
        profile="q2_min",
        run_compute_phase=True,
        timestamp_output_root=True,
        execute=True,
        run_external_validity=True,
        run_confound_calibration=True,
        run_spc_followup=True,
        run_reaggregate_spc=True,
        run_statistical_robustness=True,
        run_export_unified_metrics=True,
        run_anchor_export_metrics=False,
        run_export_editor_bundle=False,
        run_quality_gates=False,
    ),
    "q1_compute": WorkflowPreset(
        profile="q1_extended",
        run_compute_phase=True,
        timestamp_output_root=True,
        execute=True,
        run_external_validity=True,
        run_confound_calibration=True,
        run_spc_followup=True,
        run_reaggregate_spc=True,
        run_statistical_robustness=True,
        run_export_unified_metrics=True,
        run_anchor_export_metrics=False,
        run_export_editor_bundle=False,
        run_quality_gates=False,
    ),
    "q2_submission": WorkflowPreset(
        profile="q2_min",
        run_compute_phase=False,
        timestamp_output_root=False,
        execute=False,
        run_external_validity=False,
        run_confound_calibration=False,
        run_spc_followup=False,
        run_reaggregate_spc=False,
        run_statistical_robustness=False,
        run_export_unified_metrics=False,
        run_anchor_export_metrics=False,
        run_export_editor_bundle=True,
        run_quality_gates=True,
    ),
    "q1_submission": WorkflowPreset(
        profile="q1_extended",
        run_compute_phase=False,
        timestamp_output_root=False,
        execute=False,
        run_external_validity=False,
        run_confound_calibration=False,
        run_spc_followup=False,
        run_reaggregate_spc=False,
        run_statistical_robustness=False,
        run_export_unified_metrics=False,
        run_anchor_export_metrics=False,
        run_export_editor_bundle=True,
        run_quality_gates=True,
    ),
    "q2_package": WorkflowPreset(
        profile="q2_min",
        run_compute_phase=True,
        timestamp_output_root=True,
        execute=True,
        run_external_validity=True,
        run_confound_calibration=True,
        run_spc_followup=True,
        run_reaggregate_spc=True,
        run_statistical_robustness=True,
        run_export_unified_metrics=True,
        run_anchor_export_metrics=False,
        run_export_editor_bundle=False,
        run_quality_gates=False,
    ),
    "q1_package": WorkflowPreset(
        profile="q1_extended",
        run_compute_phase=True,
        timestamp_output_root=True,
        execute=True,
        run_external_validity=True,
        run_confound_calibration=True,
        run_spc_followup=True,
        run_reaggregate_spc=True,
        run_statistical_robustness=True,
        run_export_unified_metrics=True,
        run_anchor_export_metrics=False,
        run_export_editor_bundle=False,
        run_quality_gates=False,
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Unified research orchestrator: compute-stage preproc4 aligned experiment + "
            "submission-stage canonical handoff with optional SPC follow-up. "
            "This script reuses existing pipeline/orchestration scripts."
        )
    )
    p.add_argument(
        "--preset",
        choices=[
            "manual",
            "q2_compute",
            "q1_compute",
            "q2_submission",
            "q1_submission",
            "q2_package",
            "q1_package",
        ],
        default="manual",
        help="Workflow preset. q*_package is a backward-compatible alias for q*_compute, not a one-command submission preset.",
    )
    p.add_argument("--profile", choices=["q2_min", "q1_extended", "custom"], default="q2_min")
    p.add_argument("--base-config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument("--mni-template-path", default="")
    p.add_argument("--python-bin", default=".venv/bin/python")
    p.add_argument(
        "--timestamp-output-root",
        action="store_true",
        help="Append UTC timestamp suffix to default output root to avoid stale artifact reuse.",
    )
    p.add_argument(
        "--skip-compute-phase",
        action="store_true",
        help="Skip preproc4 compute/orchestration and run only submission-stage commands.",
    )
    p.add_argument("--execute", action="store_true", help="Execute experiments. If omitted, only config generation/reporting.")
    p.add_argument("--force", action="store_true", help="Pass --force to run_experiment")
    p.add_argument("--steps", nargs="*", default=None)

    p.add_argument("--output-root", default="")
    p.add_argument("--generated-config-dir", default="")
    p.add_argument("--training-seeds", nargs="*", type=int, default=None)
    p.add_argument("--split-repeat-seeds", nargs="*", type=int, default=None)
    p.add_argument("--split-repeat-indices", nargs="*", type=int, default=None)

    p.add_argument("--determinism", choices=["inherit", "confirmatory", "supplementary"], default="confirmatory")
    p.add_argument("--reference-condition", default="bet_045")
    p.add_argument("--selection-auroc-tol", type=float, default=0.01)
    p.add_argument("--selection-loso-n20-tol", type=float, default=0.03)
    p.add_argument("--selection-network-tol", type=float, default=0.03)
    p.add_argument("--validity-config", default=str(ROOT / "configs" / "external_validity.yaml"))
    p.add_argument("--run-external-validity", action="store_true")
    p.add_argument("--run-confound-calibration", action="store_true")
    p.add_argument("--confound-bootstrap", type=int, default=None)

    p.add_argument("--run-spc-followup", action="store_true")
    p.add_argument("--spc-seeds", nargs="*", type=int, default=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51])
    p.add_argument(
        "--spc-split-repeats",
        type=int,
        default=None,
        help="Split repeats for seed sensitivity. If omitted and preset is compute/package, auto-set to len(split_repeat_seeds).",
    )
    p.add_argument("--spc-min-seeds-required", type=int, default=10)
    p.add_argument("--spc-recommended-seeds", type=int, default=20)
    p.add_argument("--spc-output-stem", default="seed10_sensitivity_preproc_selected")
    p.add_argument("--run-reaggregate-spc", action="store_true")
    p.add_argument("--run-statistical-robustness", action="store_true")
    p.add_argument(
        "--run-export-metrics",
        action="store_true",
        help="Run matrix-aggregate main-text export (export_paper_metrics_unified.py).",
    )
    p.add_argument(
        "--run-anchor-export-metrics",
        action="store_true",
        help="Also run anchor-based export_paper_metrics.py (supplementary/provenance only).",
    )
    p.add_argument(
        "--run-export-editor-bundle",
        action="store_true",
        help="Run canonical submission-stage export_editor_bundle on submission config.",
    )
    p.add_argument(
        "--run-quality-gates",
        action="store_true",
        help="Run canonical submission-stage gates on submission config; final decision still requires manual signoff.",
    )
    p.add_argument(
        "--submission-config",
        default="",
        help="Config path used for submission-stage artifacts/gates. Defaults to --base-config.",
    )
    p.add_argument(
        "--strict-submission-gates",
        action="store_true",
        help="Fail if submission-stage prerequisites (canonical root/manual signoff) are missing.",
    )
    p.add_argument("--guard-config", default=str(ROOT / "configs" / "imrad_guard.yaml"))
    p.add_argument(
        "--allow-mixed-lineage",
        action="store_true",
        help=(
            "Allow smoke/mode2/legacy/dev lineage paths. "
            "Do not use for manuscript-safe unified mainline runs."
        ),
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Validate unified script inventory and lineage guards, then exit without running compute/submission.",
    )

    return p.parse_args()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _apply_workflow_preset(args: argparse.Namespace) -> argparse.Namespace:
    if args.preset == "manual":
        return args
    preset = WORKFLOW_PRESETS[args.preset]
    args.profile = str(preset.profile)
    args.skip_compute_phase = not bool(preset.run_compute_phase)
    args.timestamp_output_root = bool(preset.timestamp_output_root)
    args.execute = bool(preset.execute)
    args.run_external_validity = bool(preset.run_external_validity)
    args.run_confound_calibration = bool(preset.run_confound_calibration)
    args.run_spc_followup = bool(preset.run_spc_followup)
    args.run_reaggregate_spc = bool(preset.run_reaggregate_spc)
    args.run_statistical_robustness = bool(preset.run_statistical_robustness)
    args.run_export_metrics = bool(preset.run_export_unified_metrics)
    args.run_anchor_export_metrics = bool(preset.run_anchor_export_metrics)
    args.run_export_editor_bundle = bool(preset.run_export_editor_bundle)
    args.run_quality_gates = bool(preset.run_quality_gates)
    return args


def _default_output_root(profile: str, *, timestamped: bool) -> Path:
    if profile == "q1_extended":
        base = (ROOT / "runs" / "request_unified_q1_preproc4").resolve()
    elif profile == "q2_min":
        base = (ROOT / "runs" / "request_unified_q2_preproc4").resolve()
    else:
        base = (ROOT / "runs" / "request_unified_custom_preproc4").resolve()
    if not timestamped:
        return base
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(str(base) + "_" + ts).resolve()


def _default_generated_cfg_dir(profile: str) -> Path:
    if profile == "q1_extended":
        return (ROOT / "configs" / "generated" / "request_unified_q1_preproc4").resolve()
    if profile == "q2_min":
        return (ROOT / "configs" / "generated" / "request_unified_q2_preproc4").resolve()
    return (ROOT / "configs" / "generated" / "request_unified_custom_preproc4").resolve()


def _resolve_seeds(args: argparse.Namespace) -> tuple[list[int], list[int], int]:
    if args.profile in PRESETS:
        preset = PRESETS[args.profile]
        training_seeds = list(preset.training_seeds)
        split_repeat_seeds = list(preset.split_repeat_seeds)
        confound_bootstrap = int(preset.confound_bootstrap)
    else:
        training_seeds = [42]
        split_repeat_seeds = [42]
        confound_bootstrap = 2000

    if args.training_seeds:
        training_seeds = [int(x) for x in args.training_seeds]
    if args.split_repeat_seeds:
        split_repeat_seeds = [int(x) for x in args.split_repeat_seeds]
    if args.confound_bootstrap is not None:
        confound_bootstrap = int(args.confound_bootstrap)

    if len(training_seeds) == 0:
        raise ValueError("training_seeds is empty")
    if len(split_repeat_seeds) == 0:
        raise ValueError("split_repeat_seeds is empty")

    return training_seeds, split_repeat_seeds, confound_bootstrap


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _blocked_tokens(path: Path) -> list[str]:
    s = str(path.resolve()).lower()
    return [t for t in BLOCKED_LINEAGE_TOKENS if t in s]


def _is_nonempty_dir(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    try:
        next(path.iterdir())
        return True
    except StopIteration:
        return False


def _resolve_python_bin_path(python_bin: str) -> Path:
    p = Path(str(python_bin))
    if p.is_absolute():
        return p
    return (ROOT / p).resolve()


def _required_unified_paths(args: argparse.Namespace) -> list[str]:
    required = set(REQUIRED_UNIFIED_PATHS_BASE)
    if not args.run_spc_followup:
        required.discard("scripts/reaggregate_spc.py")
    if not args.run_export_editor_bundle:
        required.discard("scripts/export_editor_bundle.py")
    if not args.run_quality_gates:
        required.discard("scripts/audit_imrad_compliance.py")
        required.discard("scripts/evaluate_submission_gate.py")
        required.discard("scripts/run_final_gate_checks.py")
        required.discard("scripts/generate_manual_gate_template.py")
    return sorted(required)


def _build_script_inventory(required_paths: list[str]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    for rel in required_paths:
        p = (ROOT / rel).resolve()
        exists = p.exists()
        row: dict[str, Any] = {
            "relative_path": rel,
            "path": str(p),
            "exists": bool(exists),
        }
        if exists:
            st = p.stat()
            row["size_bytes"] = int(st.st_size)
            row["mtime_utc"] = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
            row["sha256"] = _sha256(p)
        else:
            missing.append(rel)
        rows.append(row)
    return {
        "required_paths": [str(x) for x in required_paths],
        "missing_paths": [str(x) for x in missing],
        "items": rows,
    }


def _validate_mainline_contract(
    *,
    args: argparse.Namespace,
    base_config_path: Path,
    output_root: Path,
    generated_cfg_dir: Path,
    submission_config_path: Path,
    submission_output_root: Path,
    run_compute_phase: bool,
) -> dict[str, Any]:
    path_rows: list[dict[str, Any]] = []
    for label, p in [
        ("base_config", base_config_path),
        ("output_root", output_root),
        ("generated_config_dir", generated_cfg_dir),
        ("submission_config", submission_config_path),
        ("submission_output_root", submission_output_root),
    ]:
        blocked = _blocked_tokens(p)
        path_rows.append(
            {
                "label": label,
                "path": str(p),
                "blocked_tokens": blocked,
                "is_mainline_safe": len(blocked) == 0,
            }
        )
        if blocked and (not args.allow_mixed_lineage):
            raise RuntimeError(
                "Lineage guard blocked path with legacy/smoke/mode2 marker: "
                f"{label}={p} blocked_tokens={blocked}. "
                "Use a clean unified path or pass --allow-mixed-lineage only for exploratory runs."
            )

    if (not args.allow_mixed_lineage) and str(args.preset) != "manual":
        if base_config_path.name != MAINLINE_BASE_CONFIG_NAME:
            raise RuntimeError(
                "Preset run requires mainline base config to avoid contradictory tracks: "
                f"{MAINLINE_BASE_CONFIG_NAME}. got={base_config_path.name}. "
                "Use --preset manual for custom tracks or --allow-mixed-lineage for exploratory runs."
            )
        venv_python = (ROOT / ".venv" / "bin" / "python").resolve()
        if venv_python.exists():
            python_bin_req = str(args.python_bin).strip()
            allowed_python_bin = {".venv/bin/python", str(venv_python)}
            if python_bin_req not in allowed_python_bin:
                raise RuntimeError(
                    "Preset run requires .venv python to keep environment lineage single-source in this workspace. "
                    f"got --python-bin={python_bin_req}. "
                    "Use .venv/bin/python or pass --allow-mixed-lineage for exploratory runs."
                )

    if (
        (not args.allow_mixed_lineage)
        and (args.run_quality_gates or args.run_export_editor_bundle or str(args.preset) in {"q2_submission", "q1_submission"})
        and submission_output_root != CANONICAL_OUTPUT_ROOT
    ):
        raise RuntimeError(
            "Submission-stage unified mainline requires canonical output root to avoid mixed provenance. "
            f"submission_output_root={submission_output_root}, canonical={CANONICAL_OUTPUT_ROOT}. "
            "Use canonical config or pass --allow-mixed-lineage for non-manuscript exploratory runs."
        )

    if (
        (not args.allow_mixed_lineage)
        and run_compute_phase
        and bool(args.execute)
        and (not bool(args.check_only))
        and str(args.preset) in {"q2_compute", "q1_compute", "q2_package", "q1_package"}
        and _is_nonempty_dir(output_root)
    ):
        raise RuntimeError(
            "Compute-stage output_root is non-empty and may mix stale artifacts. "
            f"output_root={output_root}. "
            "Use a fresh timestamped root (preset default) or pass --allow-mixed-lineage for exploratory reruns."
        )

    python_bin_resolved = _resolve_python_bin_path(str(args.python_bin))
    if not python_bin_resolved.exists():
        raise RuntimeError(
            f"python_bin does not exist: {python_bin_resolved}. "
            "Set --python-bin to an existing interpreter."
        )

    required_paths = _required_unified_paths(args)
    inventory = _build_script_inventory(required_paths)
    missing_paths = [str(x) for x in list(inventory.get("missing_paths") or [])]
    if missing_paths:
        raise RuntimeError(
            "Unified required scripts are missing: "
            + ", ".join(missing_paths)
        )

    return {
        "status": "ok",
        "allow_mixed_lineage": bool(args.allow_mixed_lineage),
        "blocked_lineage_tokens": [str(x) for x in BLOCKED_LINEAGE_TOKENS],
        "path_checks": path_rows,
        "python_bin_requested": str(args.python_bin),
        "python_bin_resolved": str(python_bin_resolved),
        "python_version": str(platform.python_version()),
        "required_script_count": int(len(required_paths)),
        "script_inventory": inventory,
    }


def _pick_anchor_config(matrix_path: Path, selected_preproc_condition: str) -> dict[str, Any]:
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    conds = list(matrix.get("conditions") or [])
    cands = [c for c in conds if str(c.get("preprocess_condition", "")) == selected_preproc_condition]
    if not cands:
        raise RuntimeError(f"No matrix condition for selected preprocess condition: {selected_preproc_condition}")

    cands = sorted(
        cands,
        key=lambda c: (
            int(c.get("split_repeat_index", 999999)),
            int(c.get("training_seed", 999999)),
            str(c.get("condition_id", "")),
        ),
    )
    return dict(cands[0])


def _pick_anchor_fallback(matrix_path: Path, reference_condition: str) -> dict[str, Any]:
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    conds = list(matrix.get("conditions") or [])
    if not conds:
        raise RuntimeError(f"No conditions found in matrix: {matrix_path}")
    refs = [c for c in conds if str(c.get("preprocess_condition", "")) == str(reference_condition)]
    pool = refs if refs else conds
    pool = sorted(
        pool,
        key=lambda c: (
            int(c.get("split_repeat_index", 999999)),
            int(c.get("training_seed", 999999)),
            str(c.get("condition_id", "")),
        ),
    )
    return dict(pool[0])


def _read_run_summary_rows(run_summary_csv: Path) -> list[dict[str, Any]]:
    if not run_summary_csv.exists():
        return []
    with run_summary_csv.open("r", encoding="utf-8", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        x = float(s)
    except Exception:
        return None
    if not (x == x):  # NaN guard
        return None
    return float(x)


def _to_int(v: Any, default: int = 999999) -> int:
    try:
        return int(v)
    except Exception:
        return int(default)


def _is_validated_anchor_row(row: dict[str, Any]) -> bool:
    out_root = str(row.get("output_root", "")).strip()
    if not out_root:
        return False
    o = Path(out_root)
    required = [
        o / "evaluation" / "test_metrics.json",
        o / "analysis" / "paper_metrics.json",
        o / "analysis" / "spc_auc_method_summary.csv",
    ]
    return all(p.exists() for p in required)


def _pick_representative_anchor_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = ["test_auroc", "loso_n20_mean", "network_spearman_mean"]
    means: dict[str, float] = {}
    for m in metrics:
        vals = [_to_float(r.get(m)) for r in rows]
        vals = [v for v in vals if v is not None]
        if vals:
            means[m] = float(sum(vals) / len(vals))

    ranked: list[tuple[float, int, int, str, dict[str, Any]]] = []
    for r in rows:
        dist = 0.0
        n = 0
        for m, mean_v in means.items():
            rv = _to_float(r.get(m))
            if rv is None:
                continue
            denom = max(abs(mean_v), 1e-6)
            dist += abs(rv - mean_v) / denom
            n += 1
        if n == 0:
            dist = 1e9
        else:
            dist /= float(n)
        ranked.append(
            (
                dist,
                _to_int(r.get("split_repeat_index")),
                _to_int(r.get("training_seed")),
                str(r.get("run_id", "")),
                r,
            )
        )
    ranked.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    return dict(ranked[0][4])


def _pick_anchor_from_run_summary(
    *,
    matrix_path: Path,
    run_summary_csv: Path,
    selected_preproc_condition: str,
    reference_condition: str,
    require_completed: bool,
    require_validated: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = _read_run_summary_rows(run_summary_csv)
    completed = [
        r
        for r in rows
        if str(r.get("preprocess_condition", "")) == str(selected_preproc_condition)
        and ((str(r.get("run_status", "")) == "completed") if require_completed else True)
    ]
    validated = [r for r in completed if _is_validated_anchor_row(r)]
    if require_validated and not validated:
        raise RuntimeError(
            "No completed+validated anchor candidates were found for selected preprocessing condition "
            f"{selected_preproc_condition}. Check run_status and validation artifacts in {run_summary_csv}."
        )

    pool = validated if validated else completed
    if pool:
        rep = _pick_representative_anchor_row(pool)
        anchor = {
            "condition_id": str(rep.get("run_id", "")),
            "preprocess_condition": str(rep.get("preprocess_condition", selected_preproc_condition)),
            "training_seed": _to_int(rep.get("training_seed"), default=0),
            "split_repeat_index": _to_int(rep.get("split_repeat_index"), default=0),
            "split_repeat_seed": _to_int(rep.get("split_repeat_seed"), default=0),
            "design_cell": str(rep.get("design_cell", "")),
            "config_path": str(rep.get("config_path", "")),
            "output_root": str(rep.get("output_root", "")),
        }
        meta = {
            "source": (
                "run_summary_representative_completed_validated"
                if validated
                else "run_summary_representative_completed_unvalidated"
            ),
            "candidate_n": len(completed),
            "validated_candidate_n": len(validated),
            "representative_anchor_rule": REPRESENTATIVE_ANCHOR_RULE,
            "run_summary_csv": str(run_summary_csv),
        }
        return anchor, meta

    fb = _pick_anchor_fallback(matrix_path, reference_condition=reference_condition)
    return fb, {
        "source": "matrix_fallback",
        "candidate_n": 0,
        "validated_candidate_n": 0,
        "representative_anchor_rule": REPRESENTATIVE_ANCHOR_RULE,
        "run_summary_csv": str(run_summary_csv),
    }


def _resolve_submission_config_path(args: argparse.Namespace) -> Path:
    if str(args.submission_config).strip():
        return Path(args.submission_config).resolve()
    return Path(args.base_config).resolve()


def _config_output_root(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    out = str(((cfg.get("paths") or {}).get("output_root")) or "").strip()
    if not out:
        raise RuntimeError(f"paths.output_root missing in config: {config_path}")
    return Path(out).resolve()


def _resolve_anchor_config_path(anchor: dict[str, Any], matrix_path: Path) -> Path:
    cp = str(anchor.get("config_path", "")).strip()
    if cp:
        p = Path(cp).resolve()
        if p.exists():
            return p
    cond_id = str(anchor.get("condition_id", "")).strip()
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    for raw in list(matrix.get("conditions") or []):
        if str(raw.get("condition_id", "")).strip() == cond_id:
            p = Path(str(raw.get("config_path", ""))).resolve()
            if p.exists():
                return p
    raise RuntimeError(f"Unable to resolve anchor config path for condition_id={cond_id}")


def _anchor_output_root(anchor_config_path: Path) -> Path:
    cfg = yaml.safe_load(anchor_config_path.read_text(encoding="utf-8")) or {}
    out = (((cfg.get("paths") or {}).get("output_root")) or "").strip()
    if not out:
        raise RuntimeError(f"paths.output_root is missing in anchor config: {anchor_config_path}")
    return Path(out).resolve()


def main() -> int:
    args = _apply_workflow_preset(parse_args())
    env = os.environ.copy()
    env.setdefault("KMP_USE_SHM", "0")
    base_config_path = Path(args.base_config).resolve()

    output_root = (
        Path(args.output_root).resolve()
        if str(args.output_root).strip()
        else _default_output_root(args.profile, timestamped=bool(args.timestamp_output_root))
    )
    generated_cfg_dir = (
        Path(args.generated_config_dir).resolve()
        if str(args.generated_config_dir).strip()
        else _default_generated_cfg_dir(args.profile)
    )
    submission_config_path = _resolve_submission_config_path(args)
    submission_output_root = _config_output_root(submission_config_path)
    submission_is_canonical = submission_output_root == CANONICAL_OUTPUT_ROOT
    preset_resolved_to = PACKAGE_PRESET_ALIASES.get(str(args.preset), str(args.preset))
    run_compute_phase = not bool(args.skip_compute_phase)
    mainline_preflight = _validate_mainline_contract(
        args=args,
        base_config_path=base_config_path,
        output_root=output_root,
        generated_cfg_dir=generated_cfg_dir,
        submission_config_path=submission_config_path,
        submission_output_root=submission_output_root,
        run_compute_phase=run_compute_phase,
    )
    if args.check_only:
        print("[ok] unified preflight passed (check-only)")
        print(f"[ok] required script count: {mainline_preflight['required_script_count']}")
        print(f"[ok] python_bin: {mainline_preflight['python_bin_resolved']}")
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    generated_cfg_dir.mkdir(parents=True, exist_ok=True)
    analysis_dir = output_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    script_inventory_path = analysis_dir / "unified_script_inventory.json"
    script_inventory_path.write_text(
        json.dumps(mainline_preflight.get("script_inventory", {}), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    training_seeds, split_repeat_seeds, confound_bootstrap = _resolve_seeds(args)
    if args.spc_split_repeats is not None:
        spc_split_repeats = int(args.spc_split_repeats)
    elif args.preset in {"q2_compute", "q1_compute", "q2_package", "q1_package"}:
        spc_split_repeats = int(len(split_repeat_seeds))
    else:
        spc_split_repeats = 1

    matrix_path = generated_cfg_dir / "preproc_four_patterns_matrix.yaml"
    run_summary_csv = output_root / "analysis" / "preproc_four_patterns_run_summary.csv"
    selection_path = output_root / "analysis" / "preproc_four_patterns_selection_rule.json"
    executed_steps: list[dict[str, Any]] = []

    if not args.skip_compute_phase:
        preproc_cmd = [
            args.python_bin,
            "scripts/run_preproc_four_patterns.py",
            "--base-config",
            str(base_config_path),
            "--output-root",
            str(output_root),
            "--generated-config-dir",
            str(generated_cfg_dir),
            "--determinism",
            str(args.determinism),
            "--reference-condition",
            str(args.reference_condition),
            "--selection-auroc-tol",
            str(float(args.selection_auroc_tol)),
            "--selection-loso-n20-tol",
            str(float(args.selection_loso_n20_tol)),
            "--selection-network-tol",
            str(float(args.selection_network_tol)),
            "--training-seeds",
            *[str(x) for x in training_seeds],
            "--split-repeat-seeds",
            *[str(x) for x in split_repeat_seeds],
        ]
        if str(args.mni_template_path).strip():
            preproc_cmd.extend(["--mni-template-path", str(Path(args.mni_template_path).expanduser())])
        if args.split_repeat_indices:
            preproc_cmd.extend(["--split-repeat-indices", *[str(int(x)) for x in args.split_repeat_indices]])
        if args.steps:
            preproc_cmd.extend(["--steps", *[str(x) for x in args.steps]])
        if args.run_external_validity:
            preproc_cmd.extend(["--run-external-validity", "--validity-config", str(Path(args.validity_config).resolve())])
        if args.run_confound_calibration:
            preproc_cmd.extend(["--run-confound-calibration", "--confound-bootstrap", str(int(confound_bootstrap))])
        if args.execute:
            preproc_cmd.append("--execute")
        if args.force:
            preproc_cmd.append("--force")
        _run(preproc_cmd, env)
        executed_steps.append({"step": "preproc4_aligned", "command": preproc_cmd, "status": "done"})

        if not selection_path.exists():
            raise RuntimeError(f"Selection rule not found: {selection_path}")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        selected_preproc = str(selection.get("selected_preprocess_condition", "")).strip()
        selection_status = str(selection.get("status", "unknown"))
        if selected_preproc:
            anchor, anchor_meta = _pick_anchor_from_run_summary(
                matrix_path=matrix_path,
                run_summary_csv=run_summary_csv,
                selected_preproc_condition=selected_preproc,
                reference_condition=str(args.reference_condition),
                require_completed=bool(args.execute),
                require_validated=bool(args.execute),
            )
        else:
            if args.execute:
                raise RuntimeError(
                    "selected_preprocess_condition is empty after execute=True. "
                    f"Check failures in: {output_root / 'analysis' / 'preproc_four_patterns_run_summary.csv'}"
                )
            anchor = _pick_anchor_fallback(matrix_path, reference_condition=str(args.reference_condition))
            anchor_meta = {
                "source": "matrix_fallback_selection_empty",
                "candidate_n": 0,
                "validated_candidate_n": 0,
                "representative_anchor_rule": REPRESENTATIVE_ANCHOR_RULE,
                "run_summary_csv": str(run_summary_csv),
            }
            selected_preproc = str(anchor.get("preprocess_condition", str(args.reference_condition)))

        if args.run_spc_followup and selection_status != "ok":
            raise RuntimeError(
                "SPC follow-up requires selection_rule status=ok. "
                f"Current status={selection_status}. Re-run with --execute and successful completion first."
            )
        anchor_config_path = _resolve_anchor_config_path(anchor, matrix_path=matrix_path)
    else:
        if args.run_spc_followup:
            raise RuntimeError("run_spc_followup requires compute phase. Remove --skip-compute-phase.")
        selection = {}
        selected_preproc = ""
        selection_status = "skipped_compute_phase"
        anchor_config_path = submission_config_path
        anchor = {
            "condition_id": "",
            "preprocess_condition": "",
            "training_seed": 0,
            "split_repeat_index": 0,
            "split_repeat_seed": 0,
            "design_cell": "",
            "config_path": str(anchor_config_path),
            "output_root": str(submission_output_root),
        }
        anchor_meta = {
            "source": "submission_only_anchor_from_submission_config",
            "candidate_n": 0,
            "validated_candidate_n": 0,
            "representative_anchor_rule": REPRESENTATIVE_ANCHOR_RULE,
            "run_summary_csv": str(run_summary_csv),
        }
        executed_steps.append(
            {"step": "compute_phase", "command": [], "status": "skipped_by_flag"}
        )

    if args.run_spc_followup:
        seed_cmd = [
            args.python_bin,
            "scripts/run_seed_sensitivity.py",
            "--config",
            str(anchor_config_path),
            "--seeds",
            *[str(int(x)) for x in args.spc_seeds],
            "--split-repeats",
            str(int(spc_split_repeats)),
            "--min-seeds-required",
            str(int(args.spc_min_seeds_required)),
            "--recommended-seeds",
            str(int(args.spc_recommended_seeds)),
            "--output-stem",
            str(args.spc_output_stem),
        ]
        if args.execute:
            seed_cmd.extend(["--run-missing"])
            if args.force:
                seed_cmd.append("--force")
        else:
            seed_cmd.append("--use-existing-only")
        _run(seed_cmd, env)
        executed_steps.append({"step": "seed_sensitivity_selected_preproc", "command": seed_cmd, "status": "done"})

        if args.run_reaggregate_spc:
            reagg_cmd = [args.python_bin, "scripts/reaggregate_spc.py", "--config", str(anchor_config_path), "--extended"]
            _run(reagg_cmd, env)
            executed_steps.append({"step": "reaggregate_spc_selected_preproc", "command": reagg_cmd, "status": "done"})

        if args.run_statistical_robustness:
            robust_cmd = [
                args.python_bin,
                "scripts/run_statistical_robustness.py",
                "--config",
                str(anchor_config_path),
                "--robust-config",
                str((ROOT / "configs" / "statistical_robustness.yaml").resolve()),
            ]
            _run(robust_cmd, env)
            executed_steps.append({"step": "statistical_robustness_selected_preproc", "command": robust_cmd, "status": "done"})

    if args.run_export_metrics:
        unified_export_cmd = [
            args.python_bin,
            "scripts/export_paper_metrics_unified.py",
            "--output-root",
            str(output_root),
            "--latex",
        ]
        _run(unified_export_cmd, env)
        executed_steps.append({"step": "export_paper_metrics_unified", "command": unified_export_cmd, "status": "done"})

    if args.run_anchor_export_metrics:
        export_cmd_1 = [args.python_bin, "scripts/export_paper_metrics.py", "--config", str(anchor_config_path)]
        export_cmd_2 = [
            args.python_bin,
            "scripts/export_paper_metrics.py",
            "--config",
            str(anchor_config_path),
            "--strict",
            "--latex",
        ]
        _run(export_cmd_1, env)
        _run(export_cmd_2, env)
        executed_steps.append({"step": "export_paper_metrics_anchor", "command": export_cmd_1, "status": "done"})
        executed_steps.append({"step": "export_paper_metrics_anchor_strict_latex", "command": export_cmd_2, "status": "done"})

    if args.run_export_editor_bundle:
        editor_cmd = [args.python_bin, "scripts/export_editor_bundle.py", "--config", str(submission_config_path)]
        if submission_is_canonical:
            _run(editor_cmd, env)
            executed_steps.append({"step": "export_editor_bundle_submission", "command": editor_cmd, "status": "done"})
        elif args.strict_submission_gates:
            raise RuntimeError(
                "submission-stage export requires canonical output root. "
                f"submission_output_root={submission_output_root}, canonical={CANONICAL_OUTPUT_ROOT}"
            )
        else:
            executed_steps.append(
                {
                    "step": "export_editor_bundle_submission",
                    "command": editor_cmd,
                    "status": "skipped_noncanonical_submission_root",
                }
            )

    if args.run_quality_gates:
        guard_cfg = str(Path(args.guard_config).resolve())
        validate_cmd = [
            args.python_bin,
            "scripts/validate_outputs.py",
            "--config",
            str(submission_config_path),
            "--profile",
            "full_strict",
            "--require-nonempty",
            "--require-imrad",
        ]
        audit_cmd = [
            args.python_bin,
            "scripts/audit_imrad_compliance.py",
            "--config",
            str(submission_config_path),
            "--guard",
            guard_cfg,
            "--strict",
        ]
        if submission_is_canonical:
            _run(validate_cmd, env)
            executed_steps.append({"step": "quality_gate:validate_outputs.py", "command": validate_cmd, "status": "done"})
            _run(audit_cmd, env)
            executed_steps.append(
                {"step": "quality_gate:audit_imrad_compliance.py", "command": audit_cmd, "status": "done"}
            )

            manual_signoff = submission_output_root / "analysis" / "imrad_manual_signoff.json"
            if manual_signoff.exists():
                eval_cmd = [
                    args.python_bin,
                    "scripts/evaluate_submission_gate.py",
                    "--config",
                    str(submission_config_path),
                    "--guard",
                    guard_cfg,
                ]
                final_cmd = [
                    args.python_bin,
                    "scripts/run_final_gate_checks.py",
                    "--config",
                    str(submission_config_path),
                    "--guard",
                    guard_cfg,
                ]
                _run(eval_cmd, env)
                executed_steps.append(
                    {"step": "quality_gate:evaluate_submission_gate.py", "command": eval_cmd, "status": "done"}
                )
                _run(final_cmd, env)
                executed_steps.append(
                    {"step": "quality_gate:run_final_gate_checks.py", "command": final_cmd, "status": "done"}
                )
            else:
                template_cmd = [
                    args.python_bin,
                    "scripts/generate_manual_gate_template.py",
                    "--config",
                    str(submission_config_path),
                    "--guard",
                    guard_cfg,
                    "--decision",
                    "pending",
                    "--comment",
                    "Manual signoff pending for submission-stage gate.",
                ]
                _run(template_cmd, env)
                executed_steps.append(
                    {"step": "quality_gate:generate_manual_gate_template.py", "command": template_cmd, "status": "done"}
                )
                if args.strict_submission_gates:
                    raise RuntimeError(
                        "manual signoff was missing; generated template with decision=pending. "
                        "Re-run after human signoff."
                    )
                executed_steps.append(
                    {
                        "step": "quality_gate:submission_gate_pending_manual_signoff",
                        "command": [],
                        "status": "skipped_pending_manual_signoff",
                    }
                )
        elif args.strict_submission_gates:
            raise RuntimeError(
                "submission-stage quality gates require canonical output root. "
                f"submission_output_root={submission_output_root}, canonical={CANONICAL_OUTPUT_ROOT}"
            )
        else:
            executed_steps.append(
                {
                    "step": "quality_gate:submission_stage",
                    "command": [str(submission_config_path)],
                    "status": "skipped_noncanonical_submission_root",
                }
            )

    anchor_output_root = _anchor_output_root(anchor_config_path)
    preflight_report = {
        "status": str(mainline_preflight.get("status", "unknown")),
        "allow_mixed_lineage": bool(mainline_preflight.get("allow_mixed_lineage", False)),
        "blocked_lineage_tokens": [str(x) for x in list(mainline_preflight.get("blocked_lineage_tokens") or [])],
        "path_checks": list(mainline_preflight.get("path_checks") or []),
        "python_bin_requested": str(mainline_preflight.get("python_bin_requested", "")),
        "python_bin_resolved": str(mainline_preflight.get("python_bin_resolved", "")),
        "python_version": str(mainline_preflight.get("python_version", "")),
        "required_script_count": int(mainline_preflight.get("required_script_count", 0)),
        "script_inventory_json": str(script_inventory_path),
        "missing_script_count": int(len(list((mainline_preflight.get("script_inventory") or {}).get("missing_paths") or []))),
    }

    report = {
        "generated_at_utc": _utc_now(),
        "preset": str(args.preset),
        "preset_resolved_to": preset_resolved_to,
        "profile": str(args.profile),
        "skip_compute_phase": bool(args.skip_compute_phase),
        "timestamp_output_root": bool(args.timestamp_output_root),
        "base_config": str(Path(args.base_config).resolve()),
        "submission_config": str(submission_config_path),
        "output_root": str(output_root),
        "generated_config_dir": str(generated_cfg_dir),
        "selected_preprocess_condition": selected_preproc,
        "selection_status": selection_status,
        "anchor_condition_id": str(anchor.get("condition_id", "")),
        "anchor_config_path": str(anchor_config_path),
        "anchor_output_root": str(anchor_output_root),
        "anchor_selection_meta": anchor_meta,
        "spc_split_repeats_effective": int(spc_split_repeats),
        "submission_output_root": str(submission_output_root),
        "submission_is_canonical": bool(submission_is_canonical),
        "mainline_preflight": preflight_report,
        "artifacts": {
            "matrix_config": str(matrix_path),
            "selection_rule_json": str(selection_path),
            "run_summary_csv": str(output_root / "analysis" / "preproc_four_patterns_run_summary.csv"),
            "condition_summary_csv": str(output_root / "analysis" / "preproc_four_patterns_condition_summary.csv"),
            "paired_delta_csv": str(output_root / "analysis" / "preproc_four_patterns_paired_deltas.csv"),
            "variance_decomposition_csv": str(output_root / "analysis" / "preproc_four_patterns_variance_decomposition.csv"),
            "unified_metrics_json": str(output_root / "analysis" / "paper_metrics_unified.json"),
            "unified_selected_condition_csv": str(output_root / "analysis" / "paper_metrics_unified_selected_condition.csv"),
            "unified_paired_delta_summary_csv": str(
                output_root / "analysis" / "paper_metrics_unified_paired_delta_summary.csv"
            ),
            "unified_variance_decomposition_csv": str(
                output_root / "analysis" / "paper_metrics_unified_variance_decomposition.csv"
            ),
            "unified_macros_tex": str(output_root / "analysis" / "macros_unified_generated.tex"),
            "confound_calibration_summary_csv": str(output_root / "analysis" / "preproc_confound_calibration_summary.csv"),
            "confound_calibration_paired_delta_csv": str(output_root / "analysis" / "preproc_confound_calibration_paired_delta.csv"),
            "confound_subgroup_ci_csv": str(output_root / "analysis" / "preproc_confound_subgroup_ci.csv"),
            "unified_script_inventory_json": str(script_inventory_path),
            "submission_gate_json": str(submission_output_root / "analysis" / "submission_gate_decision.json"),
            "submission_imrad_audit_json": str(submission_output_root / "analysis" / "imrad_audit_report.json"),
            "submission_final_gate_status_json": str(submission_output_root / "analysis" / "final_gate_command_status.json"),
        },
        "executed_steps": executed_steps,
        "claim_boundary": {
            "spc_usage": "descriptive_only_until_adoption_threshold",
            "selection_policy": "pre_specified_tolerance_rule_no_best_auroc_shortcut",
            "selection_policy_role": "heuristic_governance_rule_non_inferential",
            "main_text_numeric_source": "matrix_aggregate_only",
            "anchor_usage": "supplementary_provenance_only",
            "confound_positioning": "held_out_cohort_internal_cv_proxy_contextual_analysis",
            "subgroup_scope": "image_model_predictions_only",
            "workflow_stages": {
                "compute_stage": "automated_matrix_compute_and_aggregate_export",
                "submission_stage": "canonical_submission_artifacts_with_manual_signoff",
            },
            "scientific_positioning": "preprocessing_sensitivity_boundary_and_audit_governed_reporting_boundary",
        },
    }
    report_path = output_root / "analysis" / "research_unified_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[ok] selected preprocess condition: {selected_preproc}")
    print(f"[ok] anchor config: {anchor_config_path}")
    print(f"[ok] unified report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
