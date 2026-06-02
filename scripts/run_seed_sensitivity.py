#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import load_config  # noqa: E402
from utils import to_json, write_csv  # noqa: E402


CANONICAL_OUTPUT_ROOT = (ROOT / "outputs" / "sal2510_repro_full_strict").resolve()
_FULL_STEPS = ["manifest", "preprocess", "train", "saliency", "roi", "analysis", "spc"]
DEFAULT_SEED_GATE_POLICY: dict[str, Any] = {
    "publication_gate": 20,
    "gates": {
        "5": {
            "min_completed_runs": 5,
            "missing_metrics_max": 0,
            "invalid_ranking_max": 0,
            "failed_runs_max": 1,
            "status_pass": "healthy",
            "status_fail": "execution_risk",
        },
        "10": {
            "min_completed_runs": 10,
            "rank_spearman_mean_lt": 0.55,
            "top1_agreement_rate_lt": 0.60,
            "status_pass": "continue_recommended",
            "status_fail": "futility_stop_recommended",
        },
        "15": {
            "min_completed_runs": 15,
            "rank_spearman_mean_gte": 0.70,
            "top1_agreement_rate_gte": 0.64,
            "status_pass": "trend_promising",
            "status_fail": "trend_uncertain",
        },
        "20": {
            "min_completed_runs": 20,
            "rank_spearman_mean_gte": 0.80,
            "top1_agreement_rate_gte": 0.67,
            "status_pass": "stable",
            "status_fail": "high_variance",
            "status_insufficient": "insufficient_runs",
        },
    },
}


def _run(cmd: list[str], env: dict[str, str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _ranking_spearman(rank_a: list[str], rank_b: list[str], methods: list[str]) -> float:
    ra = {m: i + 1 for i, m in enumerate(rank_a)}
    rb = {m: i + 1 for i, m in enumerate(rank_b)}
    va = [ra[m] for m in methods]
    vb = [rb[m] for m in methods]
    r, _ = spearmanr(va, vb)
    return float(r)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run seed-sensitivity experiments for canonical full_strict profile")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument(
        "--seed-gate-policy",
        default=str(ROOT / "configs" / "seed_gate_policy.yaml"),
        help="Stage-gate policy YAML (used for gate snapshots 5/10/15/20).",
    )
    p.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    p.add_argument("--output-stem", default="seed_sensitivity", help="Output artifact stem under analysis/")
    p.add_argument("--split-repeats", type=int, default=1, help="Number of repeated split rounds per seed")
    p.add_argument(
        "--steps",
        nargs="*",
        default=None,
        help="Pipeline steps for per-seed execution (default: manifest preprocess train saliency roi analysis spc)",
    )
    p.add_argument(
        "--min-seeds-required",
        "--min-required",
        dest="min_seeds_required",
        type=int,
        default=20,
        help="Minimum completed runs for stable decision",
    )
    p.add_argument(
        "--recommended-seeds",
        "--recommended",
        dest="recommended_seeds",
        type=int,
        default=50,
        help="Recommended completed runs for long-term program",
    )
    p.add_argument(
        "--run-missing",
        action="store_true",
        help="Compatibility flag: execute runs with missing metrics when not in --use-existing-only mode",
    )
    p.add_argument(
        "--use-existing-only",
        action="store_true",
        help="Do not launch training; consume existing per-seed outputs and mark missing runs explicitly",
    )
    p.add_argument(
        "--execute-only",
        action="store_true",
        help="Run selected seeds only (no separate aggregate-only pass required).",
    )
    p.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Aggregate/report only; never trigger run_experiment.",
    )
    p.add_argument(
        "--rerun-status",
        default="missing_existing,missing_metrics,fail,invalid_ranking",
        help="Comma-separated statuses eligible for re-execution in --execute-only mode.",
    )
    p.add_argument(
        "--seed-report-in",
        default="",
        help="Optional prior seed report (json/csv). Used for status-driven rerun selection or aggregate-only context.",
    )
    p.add_argument(
        "--skip-aggregate-artifacts",
        action="store_true",
        help=(
            "Execute/reuse runs but do not write shared aggregate artifacts "
            "(report/summary/runs/shared-contract); emit per-seed worker status only."
        ),
    )
    p.add_argument(
        "--worker-status-dir",
        default="",
        help="Optional directory for per-seed worker status json files.",
    )
    p.add_argument(
        "--worker-id",
        default="",
        help="Optional worker identifier written into per-seed status records.",
    )
    p.add_argument(
        "--require-full-runs",
        action="store_true",
        help="Fail unless all requested runs completed with valid metrics",
    )
    p.add_argument(
        "--strict-canonical-source",
        action="store_true",
        help="Fail when config output_root is not canonical full_strict",
    )
    p.add_argument("--force", action="store_true", help="Pass --force to run_experiment")
    p.add_argument("--clean", action="store_true", help="Remove existing per-seed output roots before run")
    p.add_argument("--fail-fast-after", type=int, default=10, help="Enable fail-fast check after N completed runs")
    p.add_argument(
        "--fail-fast-rank-spearman-min",
        type=float,
        default=0.55,
        help="Fail-fast if running rank_spearman_mean drops below this threshold",
    )
    p.add_argument(
        "--gate-snapshot",
        type=int,
        choices=[5, 10, 15, 20],
        default=20,
        help="Seed gate snapshot stage. Only gate 20 updates canonical seed20_sensitivity artifacts.",
    )
    p.add_argument(
        "--snapshot-output",
        default="",
        help="Optional report output path override for gate snapshot artifact.",
    )
    p.add_argument(
        "--publication-eligible",
        action="store_true",
        help="Mark snapshot as publication-eligible (allowed only for gate-snapshot=20).",
    )
    return p.parse_args()


def _output_root_for(seed: int, repeat_idx: int) -> Path:
    if repeat_idx == 0:
        return ROOT / "outputs" / f"sal2510_repro_full_strict_seed{seed}"
    return ROOT / "outputs" / f"sal2510_repro_full_strict_seed{seed}_r{repeat_idx}"


def _seed_output_root_for(base_output_root: Path, *, seed: int, repeat_idx: int) -> Path:
    stem = str(base_output_root.name).strip() or "sal2510_repro"
    if repeat_idx == 0:
        run_stem = f"{stem}_seed{int(seed)}"
    else:
        run_stem = f"{stem}_seed{int(seed)}_r{int(repeat_idx)}"
    return base_output_root.parent / run_stem


def _safe_stem(raw: str) -> str:
    clean = "".join(ch if (ch.isalnum() or ch in {"_", "-"}) else "_" for ch in str(raw))
    return clean.strip("_") or "experiment"


def _parse_steps(steps: list[str] | None) -> list[str]:
    if not steps:
        return list(_FULL_STEPS)
    got = [str(s) for s in steps]
    invalid = [s for s in got if s not in _FULL_STEPS]
    if invalid:
        raise ValueError(f"Invalid --steps values: {invalid}; allowed={_FULL_STEPS}")
    return got


def _build_run_cfg(
    base: dict[str, Any],
    *,
    seed: int,
    repeat_idx: int,
    out_root: Path,
    steps: list[str],
) -> dict[str, Any]:
    run_cfg = json.loads(json.dumps(base))
    effective_seed = int(seed + 1000 * repeat_idx)
    run_cfg["experiment_name"] = f"{base['experiment_name']}_seed{seed}_r{repeat_idx}"
    run_cfg["seed"] = effective_seed
    run_cfg["paths"]["output_root"] = str(out_root.resolve())
    run_cfg["paths"]["cache_dir"] = str((out_root / "cache").resolve())
    # Pin processor implementation for reproducible strict-full runs across workers.
    run_cfg.setdefault("training", {})
    run_cfg["training"]["image_processor_use_fast"] = bool(
        run_cfg["training"].get("image_processor_use_fast", False)
    )
    run_cfg["runtime"]["max_subjects"] = None
    run_cfg["runtime"]["steps"] = list(steps)
    return run_cfg


def _load_rank_metrics(out_root: Path) -> dict[str, Any]:
    metrics_path = out_root / "analysis" / "paper_metrics.json"
    test_metrics_path = out_root / "evaluation" / "test_metrics.json"

    rank: list[str] = []
    top_method = None
    loso_n10 = np.nan
    net_mean = np.nan
    test_auroc = np.nan

    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        rank = [str(x) for x in m.get("spc_auc_ranking", [])]
        top_method = rank[0] if rank else None
        loso_n10 = float(m.get("loso_jaccard", {}).get("10", {}).get("mean", np.nan))
        net_mean = float(m.get("network_spearman", {}).get("mean", np.nan))

    if test_metrics_path.exists():
        tm = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        test_auroc = float(tm.get("auroc", np.nan))

    return {
        "rank": rank,
        "top_method": top_method,
        "loso_n10_mean": loso_n10,
        "network_spearman_mean": net_mean,
        "test_auroc": test_auroc,
        "has_metrics": metrics_path.exists(),
    }


def _snapshot_status(snapshot: dict[str, Any], methods: list[str], *, missing_label: str) -> str:
    if not bool(snapshot.get("has_metrics", False)):
        return missing_label
    rank = [str(x) for x in snapshot.get("rank", [])]
    if sorted(rank) != methods:
        return "invalid_ranking"
    return "pass"


def _calc_pairwise_spearman(completed_runs: list[dict[str, Any]], methods: list[str]) -> tuple[list[dict[str, Any]], float]:
    pair_rows: list[dict[str, Any]] = []
    values: list[float] = []
    rank_map = {
        f"{int(r['seed'])}_r{int(r['repeat_idx'])}": str(r.get("spc_ranking", "")).split("|")
        for r in completed_runs
        if str(r.get("spc_ranking", ""))
    }
    for a, b in combinations(sorted(rank_map.keys()), 2):
        ra = rank_map.get(a, [])
        rb = rank_map.get(b, [])
        if sorted(ra) != methods or sorted(rb) != methods:
            val = np.nan
        else:
            val = _ranking_spearman(ra, rb, methods)
            values.append(val)
        pair_rows.append({"run_a": a, "run_b": b, "rank_spearman": val})

    mean_val = float(np.nanmean(values)) if values else float("nan")
    return pair_rows, mean_val


def _build_metric_rows(
    *,
    experiment_id: str,
    report_path: Path,
    top1_agreement_rate: float,
    top1_threshold: float,
    rank_spearman_mean: float,
    rank_threshold: float,
    completed_runs: int,
    min_required: int,
) -> pd.DataFrame:
    rows = [
        {
            "experiment_id": experiment_id,
            "condition_id": "seed_expanded",
            "metric": "top1_agreement_rate",
            "value": float(top1_agreement_rate),
            "threshold": float(top1_threshold),
            "pass": bool(top1_agreement_rate >= top1_threshold),
            "source_file": str(report_path),
        },
        {
            "experiment_id": experiment_id,
            "condition_id": "seed_expanded",
            "metric": "rank_spearman_mean",
            "value": float(rank_spearman_mean) if np.isfinite(rank_spearman_mean) else np.nan,
            "threshold": float(rank_threshold),
            "pass": bool(np.isfinite(rank_spearman_mean) and rank_spearman_mean >= rank_threshold),
            "source_file": str(report_path),
        },
        {
            "experiment_id": experiment_id,
            "condition_id": "seed_expanded",
            "metric": "completed_runs",
            "value": float(completed_runs),
            "threshold": float(min_required),
            "pass": bool(completed_runs >= min_required),
            "source_file": str(report_path),
        },
    ]
    return pd.DataFrame(rows)


def _parse_rerun_status(raw: str) -> set[str]:
    items = [x.strip() for x in str(raw).split(",")]
    return {x for x in items if x}


def _load_seed_report_map(path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"seed report not found: {path}")

    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = list(payload.get("runs") or [])
    else:
        df = pd.read_csv(path)
        rows = df.to_dict(orient="records")

    out: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        try:
            key = (int(row.get("seed")), int(row.get("repeat_idx", 0)))
        except Exception:
            continue
        out[key] = row
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        try:
            if dst.is_symlink() and dst.resolve() == src.resolve():
                return "symlink_existing"
            if dst.exists() and _sha256_file(dst) == _sha256_file(src):
                return "file_existing"
        except Exception:
            pass
        dst.unlink()

    try:
        dst.symlink_to(src)
        return "symlink_created"
    except OSError:
        shutil.copy2(src, dst)
        return "copied"


def _shared_source_files(shared_root: Path) -> dict[str, Path]:
    return {
        "manifest": shared_root / "manifest" / "subjects_manifest.csv",
        "slice_manifest": shared_root / "preprocessed" / "slice_manifest.csv",
    }


def _prepare_shared_artifacts(shared_root: Path, out_root: Path) -> dict[str, Any]:
    src = _shared_source_files(shared_root)
    missing = [name for name, p in src.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Shared artifact source missing: {missing} at {shared_root}")

    dst_manifest = out_root / "manifest" / "subjects_manifest.csv"
    dst_slice = out_root / "preprocessed" / "slice_manifest.csv"
    action_manifest = _ensure_link_or_copy(src["manifest"], dst_manifest)
    action_slice = _ensure_link_or_copy(src["slice_manifest"], dst_slice)
    return {
        "manifest": {"source": str(src["manifest"]), "target": str(dst_manifest), "action": action_manifest},
        "slice_manifest": {"source": str(src["slice_manifest"]), "target": str(dst_slice), "action": action_slice},
    }


def _collect_shared_contract(shared_root: Path, run_roots: list[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    src = _shared_source_files(shared_root)
    for p in src.values():
        if not p.exists():
            raise FileNotFoundError(f"Shared artifact source not found: {p}")

    manifest_df = pd.read_csv(src["manifest"], usecols=["subject_id"]).astype({"subject_id": str})
    slice_df = pd.read_csv(src["slice_manifest"], usecols=["subject_id", "slice_id"]).astype({"subject_id": str})

    src_hashes = {
        "manifest_sha256": _sha256_file(src["manifest"]),
        "slice_manifest_sha256": _sha256_file(src["slice_manifest"]),
    }
    src_stats = {
        "manifest_rows": int(len(manifest_df)),
        "slice_manifest_rows": int(len(slice_df)),
        "manifest_subject_count": int(manifest_df["subject_id"].nunique()),
        "slice_manifest_subject_count": int(slice_df["subject_id"].nunique()),
    }
    src_subjects = set(manifest_df["subject_id"].astype(str).tolist())
    slice_subjects = set(slice_df["subject_id"].astype(str).tolist())

    checks = [
        {
            "check_id": "SRC-ROW-001",
            "name": "manifest_rows",
            "actual": src_stats["manifest_rows"],
            "expected": 947,
            "pass": src_stats["manifest_rows"] == 947,
            "evidence_path": str(src["manifest"]),
        },
        {
            "check_id": "SRC-ROW-002",
            "name": "slice_manifest_rows",
            "actual": src_stats["slice_manifest_rows"],
            "expected": 947 * 11,
            "pass": src_stats["slice_manifest_rows"] == 947 * 11,
            "evidence_path": str(src["slice_manifest"]),
        },
        {
            "check_id": "SRC-SUBJ-001",
            "name": "subject_id_set_match_source",
            "actual": len(src_subjects & slice_subjects),
            "expected": len(src_subjects),
            "pass": src_subjects == slice_subjects,
            "evidence_path": str(src["slice_manifest"]),
        },
    ]

    per_run_checks: list[dict[str, Any]] = []
    for run_root in run_roots:
        run_manifest = run_root / "manifest" / "subjects_manifest.csv"
        run_slice = run_root / "preprocessed" / "slice_manifest.csv"
        run_entry = {
            "output_root": str(run_root),
            "manifest_exists": run_manifest.exists(),
            "slice_manifest_exists": run_slice.exists(),
            "manifest_sha256_match": False,
            "slice_manifest_sha256_match": False,
            "manifest_subject_set_match": False,
            "slice_subject_set_match": False,
            "pass": False,
        }
        if run_manifest.exists() and run_slice.exists():
            run_manifest_hash = _sha256_file(run_manifest)
            run_slice_hash = _sha256_file(run_slice)
            run_entry["manifest_sha256_match"] = run_manifest_hash == src_hashes["manifest_sha256"]
            run_entry["slice_manifest_sha256_match"] = run_slice_hash == src_hashes["slice_manifest_sha256"]

            try:
                run_manifest_sub = set(
                    pd.read_csv(run_manifest, usecols=["subject_id"]).astype({"subject_id": str})["subject_id"].tolist()
                )
                run_slice_sub = set(
                    pd.read_csv(run_slice, usecols=["subject_id"]).astype({"subject_id": str})["subject_id"].tolist()
                )
                run_entry["manifest_subject_set_match"] = run_manifest_sub == src_subjects
                run_entry["slice_subject_set_match"] = run_slice_sub == slice_subjects
            except Exception:
                run_entry["manifest_subject_set_match"] = False
                run_entry["slice_subject_set_match"] = False

            run_entry["pass"] = bool(
                run_entry["manifest_sha256_match"]
                and run_entry["slice_manifest_sha256_match"]
                and run_entry["manifest_subject_set_match"]
                and run_entry["slice_subject_set_match"]
            )
        per_run_checks.append(run_entry)

    hashes_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "shared_source_root": str(shared_root),
        "source_files": {
            "manifest": str(src["manifest"]),
            "slice_manifest": str(src["slice_manifest"]),
        },
        "source_hashes": src_hashes,
        "source_stats": src_stats,
    }

    contract_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "shared_source_root": str(shared_root),
        "required_checks": [
            "manifest hash一致",
            "slice_manifest hash一致",
            "manifest行数=947",
            "slice_manifest行数=947*11",
            "subject_id集合一致",
        ],
        "source_checks": checks,
        "per_run_checks": per_run_checks,
        "overall_pass": bool(all(c["pass"] for c in checks) and all(r["pass"] for r in per_run_checks)),
    }
    return hashes_payload, contract_payload


def _load_previous_status(run_map: dict[tuple[int, int], dict[str, Any]], seed: int, repeat_idx: int) -> str | None:
    row = run_map.get((int(seed), int(repeat_idx)))
    if not row:
        return None
    s = row.get("status")
    return str(s) if s is not None else None


def _gate_decisions(
    *,
    n_completed: int,
    top1_agreement_rate: float,
    rank_spearman_mean: float,
    min_required: int,
    recommended: int,
) -> dict[str, Any]:
    gate10_warning = bool(
        n_completed >= 10
        and np.isfinite(rank_spearman_mean)
        and rank_spearman_mean < 0.55
        and top1_agreement_rate < 0.60
    )
    gate20_ready = bool(n_completed >= min_required)
    gate50_recommended = bool(gate20_ready and n_completed < recommended)
    return {
        "gate10": {
            "n_completed": int(n_completed),
            "warning": gate10_warning,
            "condition": {
                "rank_spearman_mean_lt": 0.55,
                "top1_agreement_rate_lt": 0.60,
            },
        },
        "gate20": {
            "n_completed": int(n_completed),
            "required": int(min_required),
            "ready": gate20_ready,
        },
        "gate50": {
            "n_completed": int(n_completed),
            "recommended": int(recommended),
            "recommend_expand": gate50_recommended,
        },
    }


def _load_seed_gate_policy(path: Path) -> dict[str, Any]:
    policy = json.loads(json.dumps(DEFAULT_SEED_GATE_POLICY))
    if not path.exists():
        return policy
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        return policy
    if "publication_gate" in payload:
        try:
            policy["publication_gate"] = int(payload.get("publication_gate"))
        except Exception:
            policy["publication_gate"] = 20
    gates_payload = payload.get("gates")
    if isinstance(gates_payload, dict):
        for key, raw_gate in gates_payload.items():
            gate_key = str(key)
            if gate_key not in policy["gates"] or not isinstance(raw_gate, dict):
                continue
            for k, v in raw_gate.items():
                policy["gates"][gate_key][str(k)] = v
    return policy


def _snapshot_paths(
    *,
    output_root: Path,
    output_stem: str,
    gate_snapshot: int,
    snapshot_output: str,
) -> tuple[Path, Path, Path, Path | None]:
    analysis_dir = output_root / "analysis"
    exploratory_dir = output_root / "exploratory" / "seed_gates"
    if gate_snapshot == 20:
        report_path = analysis_dir / f"{output_stem}_report.json"
        runs_path = analysis_dir / f"{output_stem}_runs.csv"
        summary_path = analysis_dir / f"{output_stem}_summary.csv"
        if snapshot_output:
            report_path = Path(snapshot_output).resolve()
        return report_path, runs_path, summary_path, exploratory_dir / "seed_gate_registry.json"

    exploratory_dir.mkdir(parents=True, exist_ok=True)
    report_path = exploratory_dir / f"seed_gate_n{int(gate_snapshot)}_report.json"
    runs_path = exploratory_dir / f"seed_gate_n{int(gate_snapshot)}_runs.csv"
    summary_path = exploratory_dir / f"seed_gate_n{int(gate_snapshot)}_summary.csv"
    if snapshot_output:
        report_path = Path(snapshot_output).resolve()
    return report_path, runs_path, summary_path, exploratory_dir / "seed_gate_registry.json"


def _evaluate_stage_snapshot(
    *,
    gate_snapshot: int,
    top1_agreement_rate: float,
    rank_spearman_mean: float,
    n_completed: int,
    min_required: int,
    status_counts: dict[str, Any],
    policy: dict[str, Any],
    default_top1_threshold: float,
    default_rank_threshold: float,
) -> dict[str, Any]:
    gate_key = str(int(gate_snapshot))
    gate_cfg = dict((policy.get("gates") or {}).get(gate_key) or {})
    missing_metrics = int(status_counts.get("missing_metrics", 0))
    invalid_ranking = int(status_counts.get("invalid_ranking", 0))
    failed_runs = int(status_counts.get("fail", 0))

    if gate_snapshot == 5:
        required = int(gate_cfg.get("min_completed_runs", 5))
        missing_max = int(gate_cfg.get("missing_metrics_max", 0))
        invalid_max = int(gate_cfg.get("invalid_ranking_max", 0))
        fail_max = int(gate_cfg.get("failed_runs_max", 1))
        passed = bool(
            n_completed >= required
            and missing_metrics <= missing_max
            and invalid_ranking <= invalid_max
            and failed_runs <= fail_max
        )
        status = str(gate_cfg.get("status_pass", "healthy") if passed else gate_cfg.get("status_fail", "execution_risk"))
        reason = (
            f"n_completed={n_completed}/{required}, missing_metrics={missing_metrics}<={missing_max}, "
            f"invalid_ranking={invalid_ranking}<={invalid_max}, failed_runs={failed_runs}<={fail_max}"
        )
        return {
            "gate_snapshot": 5,
            "status": status,
            "pass": passed,
            "cause_class": "none" if passed else "execution",
            "reason": reason,
            "thresholds": {
                "min_completed_runs": required,
                "missing_metrics_max": missing_max,
                "invalid_ranking_max": invalid_max,
                "failed_runs_max": fail_max,
            },
        }

    if gate_snapshot == 10:
        required = int(gate_cfg.get("min_completed_runs", 10))
        rank_lt = float(gate_cfg.get("rank_spearman_mean_lt", 0.55))
        top1_lt = float(gate_cfg.get("top1_agreement_rate_lt", 0.60))
        if n_completed < required:
            return {
                "gate_snapshot": 10,
                "status": "insufficient_runs",
                "pass": False,
                "cause_class": "execution",
                "reason": f"n_completed={n_completed} < required={required}",
                "thresholds": {
                    "min_completed_runs": required,
                    "rank_spearman_mean_lt": rank_lt,
                    "top1_agreement_rate_lt": top1_lt,
                },
            }
        futile = bool(
            np.isfinite(rank_spearman_mean)
            and rank_spearman_mean < rank_lt
            and top1_agreement_rate < top1_lt
        )
        passed = not futile
        status = str(
            gate_cfg.get("status_fail", "futility_stop_recommended")
            if futile
            else gate_cfg.get("status_pass", "continue_recommended")
        )
        reason = (
            f"n_completed={n_completed}/{required}, rank_spearman_mean={rank_spearman_mean:.6f}, "
            f"top1_agreement_rate={top1_agreement_rate:.6f}"
        )
        return {
            "gate_snapshot": 10,
            "status": status,
            "pass": passed,
            "cause_class": "none" if passed else "result",
            "reason": reason,
            "thresholds": {
                "min_completed_runs": required,
                "rank_spearman_mean_lt": rank_lt,
                "top1_agreement_rate_lt": top1_lt,
            },
        }

    if gate_snapshot == 15:
        required = int(gate_cfg.get("min_completed_runs", 15))
        rank_gte = float(gate_cfg.get("rank_spearman_mean_gte", 0.70))
        top1_gte = float(gate_cfg.get("top1_agreement_rate_gte", 0.64))
        if n_completed < required:
            return {
                "gate_snapshot": 15,
                "status": "insufficient_runs",
                "pass": False,
                "cause_class": "execution",
                "reason": f"n_completed={n_completed} < required={required}",
                "thresholds": {
                    "min_completed_runs": required,
                    "rank_spearman_mean_gte": rank_gte,
                    "top1_agreement_rate_gte": top1_gte,
                },
            }
        promising = bool(
            np.isfinite(rank_spearman_mean)
            and rank_spearman_mean >= rank_gte
            and top1_agreement_rate >= top1_gte
        )
        status = str(gate_cfg.get("status_pass", "trend_promising") if promising else gate_cfg.get("status_fail", "trend_uncertain"))
        return {
            "gate_snapshot": 15,
            "status": status,
            "pass": bool(promising),
            "cause_class": "none" if promising else "result",
            "reason": (
                f"n_completed={n_completed}/{required}, rank_spearman_mean={rank_spearman_mean:.6f}, "
                f"top1_agreement_rate={top1_agreement_rate:.6f}"
            ),
            "thresholds": {
                "min_completed_runs": required,
                "rank_spearman_mean_gte": rank_gte,
                "top1_agreement_rate_gte": top1_gte,
            },
        }

    # Gate20 stays backward-compatible with existing mode2 logic.
    required = int(gate_cfg.get("min_completed_runs", min_required))
    rank_gte = float(gate_cfg.get("rank_spearman_mean_gte", default_rank_threshold))
    top1_gte = float(gate_cfg.get("top1_agreement_rate_gte", default_top1_threshold))
    status_insufficient = str(gate_cfg.get("status_insufficient", "insufficient_runs"))
    status_pass = str(gate_cfg.get("status_pass", "stable"))
    status_fail = str(gate_cfg.get("status_fail", "high_variance"))

    enough_runs = n_completed >= required
    stable = bool(
        enough_runs
        and np.isfinite(rank_spearman_mean)
        and rank_spearman_mean >= rank_gte
        and top1_agreement_rate >= top1_gte
    )
    if not enough_runs:
        status = status_insufficient
        passed = False
        cause_class = "execution"
        reason = f"completed_runs={n_completed} < min_required={required}"
    elif stable:
        status = status_pass
        passed = True
        cause_class = "none"
        reason = "seed sensitivity thresholds satisfied"
    else:
        status = status_fail
        passed = False
        cause_class = "result"
        reason = "seed sensitivity thresholds not satisfied"

    return {
        "gate_snapshot": 20,
        "status": status,
        "pass": bool(passed),
        "cause_class": cause_class,
        "reason": reason,
        "thresholds": {
            "min_completed_runs": required,
            "rank_spearman_mean_gte": rank_gte,
            "top1_agreement_rate_gte": top1_gte,
        },
    }


def _derive_stage_action(stage_eval: dict[str, Any]) -> dict[str, Any]:
    gate_snapshot = int(stage_eval.get("gate_snapshot", 20))
    status = str(stage_eval.get("status", "unknown"))
    passed = bool(stage_eval.get("pass", False))
    cause_class = str(stage_eval.get("cause_class", "result"))
    status_l = status.lower()

    action: dict[str, Any] = {
        "gate_snapshot": gate_snapshot,
        "status": status,
        "cause_class": cause_class,
        "continue_pipeline": False,
        "action_code": "hold_for_triage",
        "stop_reason_class": cause_class if cause_class in {"execution", "implementation", "result"} else "result",
        "message": "stage gate did not provide an actionable transition",
        "next_steps": [],
    }

    if status_l.startswith("insufficient") or cause_class == "execution":
        action.update(
            {
                "continue_pipeline": False,
                "action_code": "execution_recovery_required",
                "stop_reason_class": "execution",
                "message": "Execution insufficiency detected. Complete missing runs/metrics before proceeding.",
                "next_steps": [
                    "resolve_missing_or_failed_runs",
                    "recompute_same_gate_snapshot",
                ],
            }
        )
        return action

    if gate_snapshot == 5:
        if passed:
            action.update(
                {
                    "continue_pipeline": True,
                    "action_code": "proceed_to_gate10",
                    "stop_reason_class": "none",
                    "message": "Gate5 healthy. Proceed to n=10 futility check.",
                    "next_steps": ["run_gate10"],
                }
            )
        else:
            action.update(
                {
                    "continue_pipeline": False,
                    "action_code": "stop_execution_risk",
                    "stop_reason_class": "execution",
                    "message": "Gate5 indicates execution risk. Do not scale seeds yet.",
                    "next_steps": ["fix_execution_risk", "rerun_gate5"],
                }
            )
        return action

    if gate_snapshot == 10:
        if status_l == "futility_stop_recommended":
            action.update(
                {
                    "continue_pipeline": False,
                    "action_code": "revise_design_before_more_seeds",
                    "stop_reason_class": "result",
                    "message": "Gate10 futility reached. Prioritize split/preprocess/model redesign before n=15.",
                    "next_steps": ["revise_split_policy", "revise_preprocess_design", "revise_model_family_plan"],
                }
            )
        else:
            action.update(
                {
                    "continue_pipeline": True,
                    "action_code": "proceed_to_gate15",
                    "stop_reason_class": "none",
                    "message": "Gate10 continues. Proceed to n=15 trend check.",
                    "next_steps": ["run_gate15"],
                }
            )
        return action

    if gate_snapshot == 15:
        if status_l == "trend_promising":
            action.update(
                {
                    "continue_pipeline": True,
                    "action_code": "proceed_to_gate20",
                    "stop_reason_class": "none",
                    "message": "Gate15 trend is promising. Proceed to n=20 main decision.",
                    "next_steps": ["run_gate20"],
                }
            )
        else:
            action.update(
                {
                    "continue_pipeline": True,
                    "action_code": "proceed_to_gate20_with_risk_flag",
                    "stop_reason_class": "result",
                    "message": "Gate15 trend is uncertain. Proceed to n=20 with explicit instability risk flag.",
                    "next_steps": ["run_gate20", "prepare_b_d_refinement_branch"],
                }
            )
        return action

    if passed and status_l == "stable":
        action.update(
            {
                "continue_pipeline": True,
                "action_code": "proceed_downstream_mode2",
                "stop_reason_class": "none",
                "message": "Gate20 stable. Proceed to downstream mode2 blocks (B/D/C/superiority/F/gate).",
                "next_steps": ["run_preprocess_factorial", "run_model_family", "run_reaggregation", "run_superiority", "run_statistical_robustness", "run_submission_gate"],
            }
        )
    else:
        action.update(
            {
                "continue_pipeline": False,
                "action_code": "hold_for_revision",
                "stop_reason_class": "result",
                "message": "Gate20 is not stable. Hold mode2 and revise design or data strategy.",
                "next_steps": ["run_root_cause_triage", "revise_design_then_reexecute_stage_a"],
            }
        )
    return action


def _update_seed_gate_registry(
    *,
    registry_path: Path,
    gate_snapshot: int,
    report_path: Path,
    report_payload: dict[str, Any],
) -> None:
    registry: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical_output_root": report_payload.get("canonical_output_root", ""),
        "latest_gate_snapshot": int(gate_snapshot),
        "snapshots": {},
    }
    if registry_path.exists():
        try:
            loaded = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                registry.update({k: v for k, v in loaded.items() if k in {"canonical_output_root", "snapshots"}})
                if not isinstance(registry.get("snapshots"), dict):
                    registry["snapshots"] = {}
        except Exception:
            pass
    snapshots = dict(registry.get("snapshots") or {})
    snapshots[str(int(gate_snapshot))] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "report_path": str(report_path),
        "status": str(report_payload.get("status", "")),
        "pass": bool(report_payload.get("pass", False)),
        "stage_gate_action": dict(report_payload.get("stage_gate_action") or {}),
        "n_completed_runs": int(report_payload.get("n_completed_runs", 0)),
        "top1_agreement_rate": report_payload.get("top1_agreement_rate"),
        "rank_spearman_mean": report_payload.get("rank_spearman_mean"),
        "publication_eligible": bool(report_payload.get("publication_eligible", False)),
    }
    registry["snapshots"] = snapshots
    registry["latest_gate_snapshot"] = int(gate_snapshot)
    to_json(registry, registry_path)


def _write_worker_status(
    *,
    status_dir: Path,
    run_row: dict[str, Any],
    worker_id: str,
) -> None:
    status_dir.mkdir(parents=True, exist_ok=True)
    seed = int(run_row.get("seed", -1))
    repeat_idx = int(run_row.get("repeat_idx", 0))
    now_utc = datetime.now(timezone.utc).isoformat()
    payload = {
        "generated_at_utc": now_utc,
        "seed": seed,
        "repeat_idx": repeat_idx,
        "worker_id": str(worker_id),
        "status": str(run_row.get("status", "")),
        "run_source": str(run_row.get("run_source", "")),
        "output_root": str(run_row.get("output_root", "")),
        "config_path": str(run_row.get("config_path", "")),
        "started_at_utc": str(run_row.get("started_at_utc", "")),
        "ended_at_utc": str(run_row.get("ended_at_utc", "")),
        "metrics": {
            "top_method": run_row.get("top_method"),
            "spc_ranking": run_row.get("spc_ranking"),
            "loso_n10_mean": run_row.get("loso_n10_mean"),
            "network_spearman_mean": run_row.get("network_spearman_mean"),
            "test_auroc": run_row.get("test_auroc"),
        },
    }
    out_path = status_dir / f"seed_{seed}_r{repeat_idx}.json"
    to_json(payload, out_path)

    sentinel_name = "done" if str(run_row.get("status", "")) == "pass" else "fail"
    sentinel_path = status_dir / f"seed_{seed}_r{repeat_idx}.{sentinel_name}.json"
    to_json(payload, sentinel_path)


def main() -> int:
    args = parse_args()
    gate_snapshot = int(args.gate_snapshot)
    if args.execute_only and args.aggregate_only:
        print("[error] --execute-only and --aggregate-only are mutually exclusive")
        return 1
    if args.skip_aggregate_artifacts and args.aggregate_only:
        print("[error] --skip-aggregate-artifacts cannot be used with --aggregate-only")
        return 1

    cfg_path = Path(args.config).resolve()
    seed_gate_policy_path = Path(args.seed_gate_policy).resolve()
    base = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    base_cfg = load_config(cfg_path)
    seed_gate_policy = _load_seed_gate_policy(seed_gate_policy_path)
    publication_gate = int(seed_gate_policy.get("publication_gate", 20))
    publication_eligible = bool(args.publication_eligible or gate_snapshot == publication_gate)
    if publication_eligible and gate_snapshot != publication_gate:
        print(
            "[error] publication eligibility policy violation: "
            f"gate_snapshot={gate_snapshot} but publication_gate={publication_gate}"
        )
        return 1

    if args.strict_canonical_source and base_cfg.paths.output_root.resolve() != CANONICAL_OUTPUT_ROOT:
        print(
            "[error] strict canonical source violation: "
            f"config output_root={base_cfg.paths.output_root.resolve()} "
            f"!= canonical={CANONICAL_OUTPUT_ROOT}"
        )
        return 1
    if args.require_full_runs and args.use_existing_only:
        print("[error] --require-full-runs cannot be used with --use-existing-only")
        return 1
    if args.require_full_runs and args.skip_aggregate_artifacts:
        print("[error] --require-full-runs cannot be used with --skip-aggregate-artifacts")
        return 1

    steps_to_run = _parse_steps(args.steps)
    rerun_status_set = _parse_rerun_status(args.rerun_status)

    env = os.environ.copy()
    env.setdefault("KMP_USE_SHM", "0")

    generated_cfg_dir = ROOT / "configs" / "generated"
    generated_cfg_dir.mkdir(parents=True, exist_ok=True)

    analysis_dir = base_cfg.paths.output_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    worker_status_dir = (
        Path(args.worker_status_dir).resolve()
        if args.worker_status_dir
        else (analysis_dir / "seed_worker_status")
    )

    methods = sorted(base_cfg.saliency.methods)
    requested_runs = [(int(seed), int(rep)) for seed in args.seeds for rep in range(max(int(args.split_repeats), 1))]
    base_output_root = base_cfg.paths.output_root.resolve()
    seed_cfg_stem = _safe_stem(str(base.get("experiment_name", "experiment")))

    previous_map: dict[tuple[int, int], dict[str, Any]] = {}
    if args.seed_report_in:
        previous_map = _load_seed_report_map(Path(args.seed_report_in).resolve())

    reuse_shared = ("manifest" not in steps_to_run) or ("preprocess" not in steps_to_run)
    shared_source_root = base_cfg.paths.output_root.resolve()

    runs: list[dict[str, Any]] = []
    fail_fast_triggered = False
    fail_fast_reason = ""

    for seed, repeat_idx in requested_runs:
        out_root = _seed_output_root_for(base_output_root, seed=seed, repeat_idx=repeat_idx)
        run_cfg = _build_run_cfg(base, seed=seed, repeat_idx=repeat_idx, out_root=out_root, steps=steps_to_run)
        seed_cfg_path = generated_cfg_dir / f"{seed_cfg_stem}_seed{seed}_r{repeat_idx}.yaml"
        seed_cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

        if args.clean and out_root.exists() and not args.use_existing_only and not args.aggregate_only:
            shutil.rmtree(out_root)

        t0 = datetime.now(timezone.utc).isoformat()
        run_status = "pass"
        run_source = "executed"
        shared_prepare = {}
        snapshot = _load_rank_metrics(out_root)
        previous_status = _load_previous_status(previous_map, seed, repeat_idx)

        try:
            if args.aggregate_only:
                run_source = "aggregate_only"
                run_status = _snapshot_status(snapshot, methods, missing_label="missing_existing")
                if run_status == "missing_existing" and previous_status:
                    run_status = previous_status
            elif args.use_existing_only:
                run_source = "use_existing_only"
                run_status = _snapshot_status(snapshot, methods, missing_label="missing_existing")
            else:
                if reuse_shared:
                    shared_prepare = _prepare_shared_artifacts(shared_source_root, out_root)

                existing_status = _snapshot_status(snapshot, methods, missing_label="missing_metrics")
                should_execute = False
                if args.execute_only:
                    status_for_filter = previous_status or existing_status
                    should_execute = bool(args.force or status_for_filter in rerun_status_set)
                    if not should_execute:
                        run_source = "execute_only_skip_status_filter"
                        run_status = status_for_filter
                else:
                    should_execute = bool(
                        args.force
                        or args.clean
                        or (existing_status != "pass" and (args.run_missing or not args.use_existing_only))
                    )
                    if not should_execute:
                        run_source = "reused_existing"
                        run_status = "pass"

                if should_execute:
                    _run([".venv/bin/python", "scripts/preflight_check.py", "--config", str(seed_cfg_path), "--strict"], env)
                    run_cmd = [".venv/bin/python", "run_experiment.py", "--config", str(seed_cfg_path), "--steps", *steps_to_run]
                    if args.force:
                        run_cmd.append("--force")
                    _run(run_cmd, env)
                    _run(
                        [
                            ".venv/bin/python",
                            "scripts/validate_outputs.py",
                            "--config",
                            str(seed_cfg_path),
                            "--profile",
                            "full_strict",
                            "--require-nonempty",
                        ],
                        env,
                    )
                    _run([".venv/bin/python", "scripts/export_paper_metrics.py", "--config", str(seed_cfg_path)], env)
                    _run(
                        [
                            ".venv/bin/python",
                            "scripts/export_paper_metrics.py",
                            "--config",
                            str(seed_cfg_path),
                            "--strict",
                            "--latex",
                        ],
                        env,
                    )
                    snapshot = _load_rank_metrics(out_root)
                    run_status = _snapshot_status(snapshot, methods, missing_label="missing_metrics")
        except subprocess.CalledProcessError as exc:
            print(f"[error] seed={seed}, repeat={repeat_idx} failed with exit code {exc.returncode}")
            run_status = "fail"
            snapshot = _load_rank_metrics(out_root)

        t1 = datetime.now(timezone.utc).isoformat()
        effective_seed = int(seed + 1000 * repeat_idx)

        runs.append(
            {
                "seed": int(seed),
                "repeat_idx": int(repeat_idx),
                "effective_seed": effective_seed,
                "config_path": str(seed_cfg_path),
                "output_root": str(out_root),
                "started_at_utc": t0,
                "ended_at_utc": t1,
                "status": run_status,
                "run_source": run_source,
                "top_method": snapshot.get("top_method"),
                "spc_ranking": "|".join(snapshot.get("rank", [])),
                "loso_n10_mean": snapshot.get("loso_n10_mean"),
                "network_spearman_mean": snapshot.get("network_spearman_mean"),
                "test_auroc": snapshot.get("test_auroc"),
                "shared_manifest_action": str(shared_prepare.get("manifest", {}).get("action", "")),
                "shared_slice_manifest_action": str(shared_prepare.get("slice_manifest", {}).get("action", "")),
            }
        )
        if args.skip_aggregate_artifacts:
            _write_worker_status(
                status_dir=worker_status_dir,
                run_row=runs[-1],
                worker_id=args.worker_id,
            )

        completed_runs = [r for r in runs if str(r.get("status")) == "pass"]
        if (not args.require_full_runs) and len(completed_runs) >= int(args.fail_fast_after):
            _, running_spr = _calc_pairwise_spearman(completed_runs, methods)
            if np.isfinite(running_spr) and running_spr < float(args.fail_fast_rank_spearman_min):
                fail_fast_triggered = True
                fail_fast_reason = (
                    f"fail-fast: rank_spearman_mean={running_spr:.3f} < {float(args.fail_fast_rank_spearman_min):.3f}"
                )
                print(f"[fail-fast] {fail_fast_reason}")
                break

    if args.skip_aggregate_artifacts:
        non_pass = [r for r in runs if str(r.get("status")) != "pass"]
        status_payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "config_path": str(cfg_path),
            "canonical_output_root": str(base_cfg.paths.output_root.resolve()),
            "worker_id": str(args.worker_id),
            "requested_runs": int(len(requested_runs)),
            "completed_runs": int(len([r for r in runs if str(r.get("status")) == "pass"])),
            "non_pass_runs": int(len(non_pass)),
            "seeds_requested": [int(s) for s in args.seeds],
            "seeds_non_pass": [int(r["seed"]) for r in non_pass],
            "status_counts": (
                {str(k): int(v) for k, v in dict(pd.DataFrame(runs)["status"].value_counts()).items()}
                if runs
                else {}
            ),
        }
        to_json(status_payload, worker_status_dir / "worker_summary_latest.json")
        print(f"Saved: {worker_status_dir / 'worker_summary_latest.json'}")
        if non_pass:
            print("[error] execute worker mode completed with non-pass seeds")
            return 1
        print("Seed sensitivity worker phase completed (aggregate artifacts skipped).")
        return 0

    runs_df = pd.DataFrame(runs)
    report_path, runs_path, summary_path, registry_path = _snapshot_paths(
        output_root=base_cfg.paths.output_root.resolve(),
        output_stem=args.output_stem,
        gate_snapshot=gate_snapshot,
        snapshot_output=str(args.snapshot_output),
    )
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_csv(
        runs_df,
        runs_path,
        columns=[
            "seed",
            "repeat_idx",
            "effective_seed",
            "config_path",
            "output_root",
            "started_at_utc",
            "ended_at_utc",
            "status",
            "run_source",
            "top_method",
            "spc_ranking",
            "loso_n10_mean",
            "network_spearman_mean",
            "test_auroc",
            "shared_manifest_action",
            "shared_slice_manifest_action",
        ],
    )

    completed_runs = [r for r in runs if str(r.get("status")) == "pass"]
    n_completed = len(completed_runs)
    tops = [r["top_method"] for r in completed_runs if r.get("top_method")]
    top_counts = pd.Series(tops).value_counts() if tops else pd.Series(dtype=int)
    top1_agreement_rate = float(top_counts.max() / n_completed) if n_completed > 0 and not top_counts.empty else 0.0

    pair_rows, spearman_mean = _calc_pairwise_spearman(completed_runs, methods)

    th_top1 = float(base_cfg.analysis.spc_convergence_thresholds["seed_top1_agreement_min"])
    th_spr = float(base_cfg.analysis.spc_convergence_thresholds["seed_rank_spearman_mean_min"])
    min_required = int(args.min_seeds_required)
    recommended = int(args.recommended_seeds)
    status_counts = {str(k): int(v) for k, v in (runs_df["status"].value_counts(dropna=False).to_dict() if not runs_df.empty else {}).items()}

    stage_eval = _evaluate_stage_snapshot(
        gate_snapshot=gate_snapshot,
        top1_agreement_rate=top1_agreement_rate,
        rank_spearman_mean=spearman_mean,
        n_completed=n_completed,
        min_required=min_required,
        status_counts=status_counts,
        policy=seed_gate_policy,
        default_top1_threshold=th_top1,
        default_rank_threshold=th_spr,
    )

    status = str(stage_eval.get("status", "unknown"))
    reason = str(stage_eval.get("reason", ""))
    cause_class = str(stage_eval.get("cause_class", "result"))
    pass_all = bool(stage_eval.get("pass", False))
    stage_action = _derive_stage_action(stage_eval)
    if fail_fast_triggered:
        status = "fail_fast_stop"
        reason = fail_fast_reason
        cause_class = "result"
        pass_all = False
        stage_action = {
            "gate_snapshot": int(gate_snapshot),
            "status": status,
            "cause_class": cause_class,
            "continue_pipeline": False,
            "action_code": "hold_after_fail_fast",
            "stop_reason_class": "result",
            "message": "Fail-fast triggered during seed expansion. Pause scaling and revise design before continuing.",
            "next_steps": ["run_root_cause_triage", "revise_split_seed_preprocess_model_design", "recompute_stage_snapshot"],
        }

    insufficient_detail = {
        "requested_runs": int(len(requested_runs)),
        "completed_runs": int(n_completed),
        "missing_existing": int(status_counts.get("missing_existing", 0)),
        "missing_metrics": int(status_counts.get("missing_metrics", 0)),
        "invalid_ranking": int(status_counts.get("invalid_ranking", 0)),
        "failed_runs": int(status_counts.get("fail", 0)),
    }
    completed_seed_list = sorted({int(r["seed"]) for r in completed_runs})

    if gate_snapshot == 20:
        shared_hashes_path = analysis_dir / "shared_artifact_hashes.json"
        shared_contract_path = analysis_dir / "shared_artifact_contract.json"
    else:
        shared_hashes_path = report_path.parent / f"seed_gate_n{gate_snapshot}_shared_artifact_hashes.json"
        shared_contract_path = report_path.parent / f"seed_gate_n{gate_snapshot}_shared_artifact_contract.json"
    if reuse_shared:
        run_roots = sorted({Path(r["output_root"]).resolve() for r in runs if str(r.get("status")) != "missing_existing"})
        shared_hashes, shared_contract = _collect_shared_contract(shared_source_root, run_roots)
    else:
        shared_hashes = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "shared_source_root": str(shared_source_root),
            "enabled": False,
            "reason": "steps include manifest and preprocess; shared contract not required in legacy/full-step mode",
        }
        shared_contract = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "shared_source_root": str(shared_source_root),
            "enabled": False,
            "overall_pass": True,
            "required_checks": [],
            "source_checks": [],
            "per_run_checks": [],
            "reason": "steps include manifest and preprocess; shared contract not required in legacy/full-step mode",
        }
    to_json(shared_hashes, shared_hashes_path)
    to_json(shared_contract, shared_contract_path)

    snapshot_scope = "canonical" if gate_snapshot == 20 else "exploratory"
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(cfg_path),
        "seed_gate_policy_path": str(seed_gate_policy_path),
        "canonical_output_root": str(base_cfg.paths.output_root.resolve()),
        "snapshot_scope": snapshot_scope,
        "gate_snapshot": int(gate_snapshot),
        "publication_gate": int(publication_gate),
        "publication_eligible": bool(publication_eligible),
        "status": status,
        "pass": bool(pass_all),
        "reason": reason,
        "cause_class": cause_class,
        "stage_gate_result": stage_eval,
        "stage_gate_action": stage_action,
        "thresholds": {
            "top1_agreement_min": th_top1,
            "rank_spearman_mean_min": th_spr,
            "min_seeds_required": min_required,
            "recommended_seeds": recommended,
            "fail_fast_after": int(args.fail_fast_after),
            "fail_fast_rank_spearman_min": float(args.fail_fast_rank_spearman_min),
        },
        "top1_agreement_rate": top1_agreement_rate,
        "rank_spearman_mean": spearman_mean,
        "top1_consensus_method": top_counts.index[0] if not top_counts.empty else None,
        "n_requested_runs": len(requested_runs),
        "n_completed_runs": n_completed,
        "status_counts": status_counts,
        "use_existing_only": bool(args.use_existing_only),
        "execute_only": bool(args.execute_only),
        "aggregate_only": bool(args.aggregate_only),
        "require_full_runs": bool(args.require_full_runs),
        "split_repeats": int(args.split_repeats),
        "steps": list(steps_to_run),
        "rerun_status": sorted(rerun_status_set),
        "seed_report_in": str(Path(args.seed_report_in).resolve()) if args.seed_report_in else "",
        "seeds_requested": [int(s) for s in args.seeds],
        "seeds_completed": [int(r["seed"]) for r in completed_runs],
        "completed_seed_list": completed_seed_list,
        "insufficient_detail": insufficient_detail,
        "rank_spearman_pairs": pair_rows,
        "gate_decisions": _gate_decisions(
            n_completed=n_completed,
            top1_agreement_rate=top1_agreement_rate,
            rank_spearman_mean=spearman_mean,
            min_required=min_required,
            recommended=recommended,
        ),
        "shared_artifacts": {
            "enabled": bool(reuse_shared),
            "contract_file": str(shared_contract_path),
            "hashes_file": str(shared_hashes_path),
            "overall_pass": bool(shared_contract.get("overall_pass", True)),
        },
        "runs": runs,
        "evidence_paths": {
            "runs_csv": str(runs_path),
            "shared_artifact_contract": str(shared_contract_path),
            "shared_artifact_hashes": str(shared_hashes_path),
        },
    }
    to_json(report, report_path)

    summary_df = _build_metric_rows(
        experiment_id=args.output_stem,
        report_path=report_path,
        top1_agreement_rate=top1_agreement_rate,
        top1_threshold=th_top1,
        rank_spearman_mean=spearman_mean,
        rank_threshold=th_spr,
        completed_runs=n_completed,
        min_required=min_required,
    )
    write_csv(
        summary_df,
        summary_path,
        columns=["experiment_id", "condition_id", "metric", "value", "threshold", "pass", "source_file"],
    )

    # Backward compatibility aliases.
    if gate_snapshot == 20 and args.output_stem == "seed_sensitivity":
        write_csv(
            runs_df,
            analysis_dir / "seed_sensitivity_summary.csv",
            columns=[
                "seed",
                "repeat_idx",
                "effective_seed",
                "config_path",
                "output_root",
                "started_at_utc",
                "ended_at_utc",
                "status",
                "run_source",
                "top_method",
                "spc_ranking",
                "loso_n10_mean",
                "network_spearman_mean",
                "test_auroc",
                "shared_manifest_action",
                "shared_slice_manifest_action",
            ],
        )
        to_json(report, analysis_dir / "seed_sensitivity_report.json")

    if registry_path is not None:
        _update_seed_gate_registry(
            registry_path=registry_path,
            gate_snapshot=gate_snapshot,
            report_path=report_path,
            report_payload=report,
        )
        print(f"Saved: {registry_path}")

    print(f"Saved: {summary_path}")
    print(f"Saved: {report_path}")
    print(f"Saved: {runs_path}")
    print(f"Saved: {shared_contract_path}")
    print(f"Saved: {shared_hashes_path}")
    print(f"Seed sensitivity status: {status}")

    if args.require_full_runs:
        all_requested_completed = n_completed == len(requested_runs)
        no_errors = all(v == 0 for k, v in insufficient_detail.items() if k not in {"requested_runs", "completed_runs"})
        if not (all_requested_completed and no_errors and bool(pass_all)):
            print("[error] require-full-runs failed: incomplete or unstable seed sensitivity run set")
            return 1
        if reuse_shared and not bool(shared_contract.get("overall_pass", False)):
            print("[error] require-full-runs failed: shared artifact contract did not pass")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
