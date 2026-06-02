#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PatternSpec:
    condition_id: str
    fsl_bet_frac: float
    mask_erosion_iters: int
    intensity_normalization: str
    zscore_clip_std: float


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    preprocess_condition: str
    training_seed: int
    split_repeat_index: int
    split_repeat_seed: int
    design_cell: str
    config_path: Path
    output_root: Path


PATTERNS: list[PatternSpec] = [
    PatternSpec(
        condition_id="bet_040",
        fsl_bet_frac=0.40,
        mask_erosion_iters=0,
        intensity_normalization="percentile_1_99",
        zscore_clip_std=3.0,
    ),
    PatternSpec(
        condition_id="bet_045",
        fsl_bet_frac=0.45,
        mask_erosion_iters=0,
        intensity_normalization="percentile_1_99",
        zscore_clip_std=3.0,
    ),
    PatternSpec(
        condition_id="bet_050",
        fsl_bet_frac=0.50,
        mask_erosion_iters=0,
        intensity_normalization="percentile_1_99",
        zscore_clip_std=3.0,
    ),
    PatternSpec(
        condition_id="strict_brain_mask",
        fsl_bet_frac=0.55,
        mask_erosion_iters=1,
        intensity_normalization="zscore_clip",
        zscore_clip_std=3.0,
    ),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Generate and optionally execute aligned preprocessing benchmark: "
            "BET 0.40 / 0.45 / 0.50 / strict_brain_mask over seeds and split repeats"
        )
    )
    p.add_argument("--base-config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument(
        "--generated-config-dir",
        default=str(ROOT / "configs" / "generated" / "request_260407_preproc4"),
    )
    p.add_argument(
        "--output-root",
        default=str(ROOT / "runs" / "request_260407_preproc4"),
        help="Parent directory where each condition output_root will be created",
    )
    p.add_argument(
        "--mni-template-path",
        default="",
        help="Optional MNI template path for FSL+FLIRT; required for execution when preprocess.use_fsl=true",
    )
    p.add_argument("--python-bin", default=".venv/bin/python")
    p.add_argument("--execute", action="store_true", help="Execute generated configs sequentially")
    p.add_argument("--force", action="store_true", help="Pass --force to run_experiment")
    p.add_argument(
        "--steps",
        nargs="*",
        default=None,
        help="Optional subset of steps for run_experiment (default: config runtime.steps)",
    )
    p.add_argument(
        "--skip-export",
        action="store_true",
        help="Skip export_paper_metrics after each run",
    )
    p.add_argument(
        "--training-seeds",
        nargs="*",
        type=int,
        default=None,
        help="Training randomness seeds. Example: --training-seeds 42 43 44 45",
    )
    p.add_argument(
        "--split-repeat-seeds",
        nargs="*",
        type=int,
        default=None,
        help="Split repeat seeds for split_strategy. Example: --split-repeat-seeds 42 142 242",
    )
    p.add_argument(
        "--split-repeat-indices",
        nargs="*",
        type=int,
        default=None,
        help="Indices of split repeats to run (default: all generated repeats)",
    )
    p.add_argument(
        "--determinism",
        choices=["inherit", "confirmatory", "supplementary"],
        default="confirmatory",
        help=(
            "Runtime determinism policy. confirmatory=true/true/false for torch/cudnn_det/cudnn_benchmark, "
            "supplementary=false/inherit/inherit"
        ),
    )
    p.add_argument("--reference-condition", default="bet_045")
    p.add_argument("--selection-auroc-tol", type=float, default=0.01)
    p.add_argument("--selection-loso-n20-tol", type=float, default=0.03)
    p.add_argument("--selection-network-tol", type=float, default=0.03)
    p.add_argument("--run-external-validity", action="store_true")
    p.add_argument("--validity-config", default=str(ROOT / "configs" / "external_validity.yaml"))
    p.add_argument("--run-confound-calibration", action="store_true")
    p.add_argument("--confound-bootstrap", type=int, default=2000)
    return p.parse_args()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run(cmd: list[str], *, env: dict[str, str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)


def _resolve_mni_template(base_cfg: dict[str, Any], arg_value: str) -> str:
    if arg_value.strip():
        return str(Path(arg_value).expanduser().resolve())

    cfg_path = str((base_cfg.get("paths") or {}).get("mni_template_path") or "").strip()
    if cfg_path:
        return cfg_path

    fsldir = os.environ.get("FSLDIR", "").strip()
    if fsldir:
        cand = Path(fsldir) / "data" / "standard" / "MNI152_T1_1mm_brain.nii.gz"
        if cand.exists():
            return str(cand.resolve())

    for cand in [
        Path("/home/onken2026--ymaeda/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz"),
        Path("/usr/local/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz"),
        Path("/opt/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz"),
    ]:
        if cand.exists():
            return str(cand.resolve())
    return ""


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_get_float(v: Any) -> float | None:
    try:
        return float(v)
    except Exception:
        return None


def _set_determinism(runtime: dict[str, Any], mode: str) -> None:
    if mode == "inherit":
        return
    if mode == "confirmatory":
        runtime["torch_deterministic"] = True
        runtime["cudnn_deterministic"] = True
        runtime["cudnn_benchmark"] = False
        return
    if mode == "supplementary":
        runtime["torch_deterministic"] = False
        runtime.setdefault("cudnn_deterministic", None)
        runtime.setdefault("cudnn_benchmark", None)


def _build_pattern_config(
    *,
    base_cfg: dict[str, Any],
    pattern: PatternSpec,
    output_parent: Path,
    mni_template_path: str,
    training_seed: int,
    split_repeat_index: int,
    split_repeat_seed: int,
    split_repeat_seeds: list[int],
    determinism_mode: str,
) -> tuple[dict[str, Any], str, Path]:
    cfg = copy.deepcopy(base_cfg)
    run_id = f"{pattern.condition_id}_seed{training_seed}_split{split_repeat_index:02d}"
    cfg["experiment_name"] = f"{base_cfg.get('experiment_name', 'sal2510')}_{run_id}"
    cfg["seed"] = int(training_seed)

    cfg.setdefault("paths", {})
    cond_out = (
        output_parent
        / pattern.condition_id
        / f"seed_{training_seed}"
        / f"split_{split_repeat_index:02d}_seed_{split_repeat_seed}"
        / "image_pipeline"
    ).resolve()
    cfg["paths"]["output_root"] = str(cond_out)
    cfg["paths"]["cache_dir"] = str((cond_out / "cache").resolve())
    cfg["paths"]["mni_template_path"] = mni_template_path or cfg["paths"].get("mni_template_path")

    preprocess = cfg.setdefault("preprocess", {})
    preprocess["use_fsl"] = True
    preprocess["fsl_bet_frac"] = float(pattern.fsl_bet_frac)
    preprocess["mask_erosion_iters"] = int(pattern.mask_erosion_iters)
    preprocess["intensity_normalization"] = str(pattern.intensity_normalization)
    preprocess["zscore_clip_std"] = float(pattern.zscore_clip_std)

    training = cfg.setdefault("training", {})
    training["split_repeats"] = int(len(split_repeat_seeds))
    training["split_repeat_seeds"] = [int(x) for x in split_repeat_seeds]
    training["split_repeat_index"] = int(split_repeat_index)

    runtime = cfg.setdefault("runtime", {})
    _set_determinism(runtime, determinism_mode)

    return cfg, run_id, cond_out


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _load_condition_metrics(output_root: Path) -> dict[str, Any]:
    eval_json = output_root / "evaluation" / "test_metrics.json"
    paper_json = output_root / "analysis" / "paper_metrics.json"
    if not eval_json.exists() or not paper_json.exists():
        return {}
    test = _load_json(eval_json)
    paper = _load_json(paper_json)
    ranking = list(paper.get("spc_auc_ranking") or [])
    loso = dict(paper.get("loso_jaccard") or {})
    net = dict(paper.get("network_spearman") or {})
    return {
        "test_auroc": _safe_get_float(test.get("auroc")),
        "test_f1": _safe_get_float(test.get("f1")),
        "loso_n10_mean": _safe_get_float(((loso.get("10") or {}).get("mean"))),
        "loso_n20_mean": _safe_get_float(((loso.get("20") or {}).get("mean"))),
        "loso_n30_mean": _safe_get_float(((loso.get("30") or {}).get("mean"))),
        "network_spearman_mean": _safe_get_float(net.get("mean")),
        "spc_top_method": (str(ranking[0]) if ranking else ""),
    }


def _resolve_training_seeds(base_cfg: dict[str, Any], cli_seeds: list[int] | None) -> list[int]:
    if cli_seeds:
        return sorted({int(x) for x in cli_seeds})
    return [int(base_cfg.get("seed", 42))]


def _resolve_split_repeat_seeds(base_cfg: dict[str, Any], cli_split_seeds: list[int] | None) -> list[int]:
    if cli_split_seeds:
        return [int(x) for x in cli_split_seeds]
    training = dict(base_cfg.get("training") or {})
    existing = [int(x) for x in list(training.get("split_repeat_seeds") or [])]
    if existing:
        return existing
    return [int(base_cfg.get("seed", 42))]


def _resolve_split_repeat_indices(
    split_repeat_seeds: list[int],
    cli_indices: list[int] | None,
) -> list[int]:
    n = len(split_repeat_seeds)
    if n <= 0:
        return [0]
    if cli_indices:
        out = sorted({int(i) for i in cli_indices})
    else:
        out = list(range(n))
    bad = [i for i in out if i < 0 or i >= n]
    if bad:
        raise ValueError(f"split_repeat_index out of range: {bad} (n_repeats={n})")
    return out


def _compute_variance_shares(df: pd.DataFrame, metric: str) -> dict[str, Any]:
    work = df[[metric, "preprocess_condition", "training_seed", "split_repeat_index"]].copy()
    work = work.dropna(subset=[metric])
    if work.empty:
        return {
            "metric": metric,
            "n": 0,
            "total_variance": np.nan,
            "share_preprocess": np.nan,
            "share_training_seed": np.nan,
            "share_split_repeat": np.nan,
            "share_residual": np.nan,
        }

    y = work[metric].astype(float).values
    grand = float(np.mean(y))
    ss_total = float(np.sum((y - grand) ** 2))
    if ss_total <= 1e-12:
        return {
            "metric": metric,
            "n": int(len(work)),
            "total_variance": 0.0,
            "share_preprocess": 0.0,
            "share_training_seed": 0.0,
            "share_split_repeat": 0.0,
            "share_residual": 0.0,
        }

    def _ss_for_factor(factor: str) -> float:
        tmp = work.groupby(factor, dropna=False)[metric].agg(["mean", "count"]).reset_index(drop=True)
        return float(np.sum(tmp["count"].values * (tmp["mean"].values - grand) ** 2))

    ss_pre = _ss_for_factor("preprocess_condition")
    ss_seed = _ss_for_factor("training_seed")
    ss_split = _ss_for_factor("split_repeat_index")
    ss_res = max(0.0, ss_total - ss_pre - ss_seed - ss_split)

    return {
        "metric": metric,
        "n": int(len(work)),
        "total_variance": float(ss_total / max(len(work), 1)),
        "share_preprocess": float(ss_pre / ss_total),
        "share_training_seed": float(ss_seed / ss_total),
        "share_split_repeat": float(ss_split / ss_total),
        "share_residual": float(ss_res / ss_total),
    }


def _safe_mode(series: pd.Series) -> str:
    s = series.dropna().astype(str)
    if s.empty:
        return ""
    cnt = s.value_counts()
    return str(cnt.index[0])


def _build_condition_summary(df: pd.DataFrame) -> pd.DataFrame:
    complete = df[df["run_status"] == "completed"].copy()
    if complete.empty:
        return pd.DataFrame(
            columns=[
                "preprocess_condition",
                "n_runs",
                "test_auroc_mean",
                "test_auroc_std",
                "test_f1_mean",
                "test_f1_std",
                "loso_n20_mean",
                "network_spearman_mean",
                "spc_top_method_mode",
                "spc_top_method_consistency",
            ]
        )

    rows: list[dict[str, Any]] = []
    for cond, g in complete.groupby("preprocess_condition", dropna=False):
        mode_method = _safe_mode(g["spc_top_method"])
        consistency = np.nan
        if mode_method:
            consistency = float((g["spc_top_method"].astype(str) == mode_method).mean())
        rows.append(
            {
                "preprocess_condition": str(cond),
                "n_runs": int(len(g)),
                "test_auroc_mean": float(g["test_auroc"].astype(float).mean()),
                "test_auroc_std": float(g["test_auroc"].astype(float).std(ddof=0)),
                "test_f1_mean": float(g["test_f1"].astype(float).mean()),
                "test_f1_std": float(g["test_f1"].astype(float).std(ddof=0)),
                "loso_n20_mean": float(g["loso_n20_mean"].astype(float).mean()),
                "network_spearman_mean": float(g["network_spearman_mean"].astype(float).mean()),
                "spc_top_method_mode": mode_method,
                "spc_top_method_consistency": consistency,
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(["test_auroc_mean", "network_spearman_mean"], ascending=[False, False]).reset_index(drop=True)


def _build_paired_delta(df: pd.DataFrame, reference_condition: str) -> pd.DataFrame:
    complete = df[df["run_status"] == "completed"].copy()
    if complete.empty:
        return pd.DataFrame(columns=["design_cell", "preprocess_condition", "metric", "delta_vs_reference"])

    metrics = ["test_auroc", "test_f1", "loso_n10_mean", "loso_n20_mean", "loso_n30_mean", "network_spearman_mean"]
    rows: list[dict[str, Any]] = []

    for cell, g in complete.groupby("design_cell", dropna=False):
        ref = g[g["preprocess_condition"] == reference_condition]
        if ref.empty:
            continue
        ref_row = ref.iloc[0]
        for _, row in g.iterrows():
            cond = str(row["preprocess_condition"])
            if cond == reference_condition:
                continue
            for m in metrics:
                rv = _safe_get_float(ref_row.get(m))
                cv = _safe_get_float(row.get(m))
                if rv is None or cv is None:
                    continue
                rows.append(
                    {
                        "design_cell": str(cell),
                        "training_seed": int(row["training_seed"]),
                        "split_repeat_index": int(row["split_repeat_index"]),
                        "reference_condition": reference_condition,
                        "preprocess_condition": cond,
                        "metric": m,
                        "reference_value": float(rv),
                        "condition_value": float(cv),
                        "delta_vs_reference": float(cv - rv),
                    }
                )

    if not rows:
        return pd.DataFrame(columns=["design_cell", "preprocess_condition", "metric", "delta_vs_reference"])
    return pd.DataFrame(rows)


def _select_main_condition(
    condition_summary: pd.DataFrame,
    *,
    ref_condition: str,
    auroc_tol: float,
    loso_n20_tol: float,
    network_tol: float,
) -> dict[str, Any]:
    if condition_summary.empty:
        return {
            "status": "no_data",
            "selected_preprocess_condition": "",
            "reason": "No completed runs available.",
            "selection_rule_label": "pre_specified_tolerance_rule",
            "selection_rule_role": "heuristic_governance_rule_non_inferential",
            "interpretation_boundary": "selection_rule_is_not_inferential_superiority_testing",
        }

    best_auroc = float(condition_summary["test_auroc_mean"].max())
    best_loso = float(condition_summary["loso_n20_mean"].max())
    best_net = float(condition_summary["network_spearman_mean"].max())

    cand = condition_summary[
        (condition_summary["test_auroc_mean"] >= best_auroc - float(auroc_tol))
        & (condition_summary["loso_n20_mean"] >= best_loso - float(loso_n20_tol))
        & (condition_summary["network_spearman_mean"] >= best_net - float(network_tol))
    ].copy()

    if cand.empty:
        cand = condition_summary.copy()

    cand = cand.sort_values(
        [
            "test_auroc_mean",
            "network_spearman_mean",
            "loso_n20_mean",
            "spc_top_method_consistency",
            "test_auroc_std",
        ],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    selected = str(cand.iloc[0]["preprocess_condition"])

    return {
        "status": "ok",
        "selection_rule_label": "pre_specified_tolerance_rule",
        "selection_rule_role": "heuristic_governance_rule_non_inferential",
        "interpretation_boundary": "selection_rule_is_not_inferential_superiority_testing",
        "rule": {
            "auroc_tolerance_from_best": float(auroc_tol),
            "loso_n20_tolerance_from_best": float(loso_n20_tol),
            "network_spearman_tolerance_from_best": float(network_tol),
            "tie_break_order": [
                "test_auroc_mean(desc)",
                "network_spearman_mean(desc)",
                "loso_n20_mean(desc)",
                "spc_top_method_consistency(desc)",
                "test_auroc_std(asc)",
            ],
            "reference_condition": str(ref_condition),
        },
        "selected_preprocess_condition": selected,
        "n_candidates": int(len(cand)),
        "best_metrics": {
            "test_auroc_mean": best_auroc,
            "loso_n20_mean": best_loso,
            "network_spearman_mean": best_net,
        },
    }


def main() -> int:
    args = parse_args()
    base_cfg_path = Path(args.base_config).resolve()
    out_parent = Path(args.output_root).resolve()
    cfg_out_dir = Path(args.generated_config_dir).resolve()
    cfg_out_dir.mkdir(parents=True, exist_ok=True)
    out_parent.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8")) or {}
    mni_template = _resolve_mni_template(base_cfg, args.mni_template_path)
    if not mni_template:
        print(
            "[warn] MNI template path could not be resolved automatically. "
            "Generated configs will keep empty/null path and execution will fail preflight.\n"
            "       Set --mni-template-path explicitly when executing."
        )
    if args.execute and not mni_template:
        print("[error] --execute requires a valid MNI template path for FSL preprocessing.")
        print("        Example: --mni-template-path /home/onken2026--ymaeda/fsl/data/standard/MNI152_T1_1mm_brain.nii.gz")
        return 1
    if args.execute and mni_template and (not Path(mni_template).exists()):
        print(f"[error] MNI template does not exist: {mni_template}")
        return 1

    training_seeds = _resolve_training_seeds(base_cfg, args.training_seeds)
    split_repeat_seeds = _resolve_split_repeat_seeds(base_cfg, args.split_repeat_seeds)
    split_repeat_indices = _resolve_split_repeat_indices(split_repeat_seeds, args.split_repeat_indices)

    env = os.environ.copy()
    env.setdefault("KMP_USE_SHM", "0")

    run_specs: list[RunSpec] = []
    for pattern in PATTERNS:
        for training_seed in training_seeds:
            for split_idx in split_repeat_indices:
                split_seed = int(split_repeat_seeds[int(split_idx)])
                cfg, run_id, cond_out = _build_pattern_config(
                    base_cfg=base_cfg,
                    pattern=pattern,
                    output_parent=out_parent,
                    mni_template_path=mni_template,
                    training_seed=int(training_seed),
                    split_repeat_index=int(split_idx),
                    split_repeat_seed=int(split_seed),
                    split_repeat_seeds=split_repeat_seeds,
                    determinism_mode=str(args.determinism),
                )
                cfg_path = cfg_out_dir / f"experiment_preproc_{run_id}.yaml"
                _write_yaml(cfg_path, cfg)
                run_specs.append(
                    RunSpec(
                        run_id=run_id,
                        preprocess_condition=pattern.condition_id,
                        training_seed=int(training_seed),
                        split_repeat_index=int(split_idx),
                        split_repeat_seed=int(split_seed),
                        design_cell=f"seed{training_seed}_split{int(split_idx):02d}",
                        config_path=cfg_path,
                        output_root=cond_out,
                    )
                )
                print(f"[ok] generated: {cfg_path}")

    matrix_yaml = {
        "experiment_id": "preproc_bet_040_045_050_strict_multifactor",
        "generated_at_utc": _utc_now(),
        "base_config": str(base_cfg_path),
        "resolved_mni_template_path": str(mni_template),
        "determinism": str(args.determinism),
        "training_seeds": [int(x) for x in training_seeds],
        "split_repeat_seeds": [int(x) for x in split_repeat_seeds],
        "split_repeat_indices": [int(x) for x in split_repeat_indices],
        "conditions": [
            {
                "condition_id": s.run_id,
                "preprocess_condition": s.preprocess_condition,
                "training_seed": int(s.training_seed),
                "split_repeat_index": int(s.split_repeat_index),
                "split_repeat_seed": int(s.split_repeat_seed),
                "design_cell": s.design_cell,
                "config_path": str(s.config_path),
                "output_root": str(s.output_root),
                "skip_run": False,
            }
            for s in run_specs
        ],
    }
    matrix_path = cfg_out_dir / "preproc_four_patterns_matrix.yaml"
    _write_yaml(matrix_path, matrix_yaml)
    print(f"[ok] generated: {matrix_path}")

    rows: list[dict[str, Any]] = []
    for s in run_specs:
        status = "generated"
        error = ""
        started = _utc_now()
        ended = started

        if args.execute:
            try:
                _run([args.python_bin, "scripts/preflight_check.py", "--config", str(s.config_path), "--strict"], env=env)
                cmd = [args.python_bin, "run_experiment.py", "--config", str(s.config_path)]
                if args.steps:
                    cmd.extend(["--steps", *args.steps])
                if args.force:
                    cmd.append("--force")
                _run(cmd, env=env)
                _run(
                    [
                        args.python_bin,
                        "scripts/validate_outputs.py",
                        "--config",
                        str(s.config_path),
                        "--profile",
                        "full_strict",
                        "--require-nonempty",
                    ],
                    env=env,
                )
                if not args.skip_export:
                    _run([args.python_bin, "scripts/export_paper_metrics.py", "--config", str(s.config_path)], env=env)
                    _run(
                        [
                            args.python_bin,
                            "scripts/export_paper_metrics.py",
                            "--config",
                            str(s.config_path),
                            "--strict",
                            "--latex",
                        ],
                        env=env,
                    )
                if args.run_external_validity:
                    _run(
                        [
                            args.python_bin,
                            "scripts/run_external_validity.py",
                            "--config",
                            str(s.config_path),
                            "--validity-config",
                            str(Path(args.validity_config).resolve()),
                        ],
                        env=env,
                    )
            except subprocess.CalledProcessError as exc:
                status = "failed"
                error = f"command failed: {' '.join(exc.cmd)} (exit={exc.returncode})"
            except Exception as exc:  # noqa: BLE001
                status = "failed"
                error = str(exc)
            else:
                status = "completed"
            finally:
                ended = _utc_now()

        metrics = _load_condition_metrics(s.output_root) if status in {"completed", "generated"} else {}
        rows.append(
            {
                "run_id": s.run_id,
                "preprocess_condition": s.preprocess_condition,
                "training_seed": int(s.training_seed),
                "split_repeat_index": int(s.split_repeat_index),
                "split_repeat_seed": int(s.split_repeat_seed),
                "design_cell": s.design_cell,
                "config_path": str(s.config_path),
                "output_root": str(s.output_root),
                "run_status": status,
                "error": error,
                "started_at_utc": started,
                "ended_at_utc": ended,
                **metrics,
            }
        )

    summary_dir = out_parent / "analysis"
    summary_dir.mkdir(parents=True, exist_ok=True)

    run_summary_df = pd.DataFrame(rows)
    run_summary_cols = [
        "run_id",
        "preprocess_condition",
        "training_seed",
        "split_repeat_index",
        "split_repeat_seed",
        "design_cell",
        "config_path",
        "output_root",
        "run_status",
        "error",
        "started_at_utc",
        "ended_at_utc",
        "test_auroc",
        "test_f1",
        "loso_n10_mean",
        "loso_n20_mean",
        "loso_n30_mean",
        "network_spearman_mean",
        "spc_top_method",
    ]
    for c in run_summary_cols:
        if c not in run_summary_df.columns:
            run_summary_df[c] = np.nan
    run_summary_df = run_summary_df[run_summary_cols]

    # Backward-compatible path names.
    run_summary_csv = summary_dir / "preproc_four_patterns_summary.csv"
    run_summary_df.to_csv(run_summary_csv, index=False)
    run_summary_csv_v2 = summary_dir / "preproc_four_patterns_run_summary.csv"
    run_summary_df.to_csv(run_summary_csv_v2, index=False)

    condition_summary_df = _build_condition_summary(run_summary_df)
    condition_summary_csv = summary_dir / "preproc_four_patterns_condition_summary.csv"
    condition_summary_df.to_csv(condition_summary_csv, index=False)

    paired_df = _build_paired_delta(run_summary_df, reference_condition=str(args.reference_condition))
    paired_csv = summary_dir / "preproc_four_patterns_paired_deltas.csv"
    paired_df.to_csv(paired_csv, index=False)

    complete = run_summary_df[run_summary_df["run_status"] == "completed"].copy()
    variance_rows = [
        _compute_variance_shares(complete, "test_auroc"),
        _compute_variance_shares(complete, "test_f1"),
        _compute_variance_shares(complete, "loso_n20_mean"),
        _compute_variance_shares(complete, "network_spearman_mean"),
    ]
    variance_df = pd.DataFrame(variance_rows)
    variance_csv = summary_dir / "preproc_four_patterns_variance_decomposition.csv"
    variance_df.to_csv(variance_csv, index=False)

    selection = _select_main_condition(
        condition_summary_df,
        ref_condition=str(args.reference_condition),
        auroc_tol=float(args.selection_auroc_tol),
        loso_n20_tol=float(args.selection_loso_n20_tol),
        network_tol=float(args.selection_network_tol),
    )
    selection["generated_at_utc"] = _utc_now()
    selection["source"] = {
        "run_summary_csv": str(run_summary_csv),
        "condition_summary_csv": str(condition_summary_csv),
        "variance_csv": str(variance_csv),
        "paired_delta_csv": str(paired_csv),
    }
    selection_json = summary_dir / "preproc_four_patterns_selection_rule.json"
    selection_json.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    report = {
        "generated_at_utc": _utc_now(),
        "base_config": str(base_cfg_path),
        "resolved_mni_template_path": str(mni_template),
        "output_parent": str(out_parent),
        "generated_config_dir": str(cfg_out_dir),
        "matrix_config": str(matrix_path),
        "execute": bool(args.execute),
        "force": bool(args.force),
        "steps": list(args.steps) if args.steps else None,
        "determinism": str(args.determinism),
        "training_seeds": [int(x) for x in training_seeds],
        "split_repeat_seeds": [int(x) for x in split_repeat_seeds],
        "split_repeat_indices": [int(x) for x in split_repeat_indices],
        "reference_condition": str(args.reference_condition),
        "n_total": int(len(run_summary_df)),
        "n_completed": int((run_summary_df["run_status"] == "completed").sum()),
        "n_failed": int((run_summary_df["run_status"] == "failed").sum()),
        "selection_governance": {
            "selection_rule_label": str(selection.get("selection_rule_label", "pre_specified_tolerance_rule")),
            "selection_rule_role": str(selection.get("selection_rule_role", "heuristic_governance_rule_non_inferential")),
            "interpretation_boundary": str(
                selection.get("interpretation_boundary", "selection_rule_is_not_inferential_superiority_testing")
            ),
        },
        "artifacts": {
            "run_summary_csv": str(run_summary_csv),
            "run_summary_csv_v2": str(run_summary_csv_v2),
            "condition_summary_csv": str(condition_summary_csv),
            "paired_delta_csv": str(paired_csv),
            "variance_decomposition_csv": str(variance_csv),
            "selection_rule_json": str(selection_json),
        },
    }

    if args.run_confound_calibration:
        try:
            _run(
                [
                    args.python_bin,
                    "scripts/run_confound_calibration_by_condition.py",
                    "--matrix-config",
                    str(matrix_path),
                    "--output-dir",
                    str(summary_dir),
                    "--reference-condition",
                    str(args.reference_condition),
                    "--n-bootstrap",
                    str(int(args.confound_bootstrap)),
                ],
                env=env,
            )
            report["confound_calibration"] = {
                "status": "completed",
                "summary_csv": str((summary_dir / "preproc_confound_calibration_summary.csv").resolve()),
                "paired_delta_csv": str((summary_dir / "preproc_confound_calibration_paired_delta.csv").resolve()),
            }
        except Exception as exc:  # noqa: BLE001
            report["confound_calibration"] = {
                "status": "failed",
                "reason": str(exc),
            }

    summary_json = summary_dir / "preproc_four_patterns_report.json"
    summary_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"[ok] summary csv: {run_summary_csv}")
    print(f"[ok] summary csv(v2): {run_summary_csv_v2}")
    print(f"[ok] condition summary: {condition_summary_csv}")
    print(f"[ok] paired delta: {paired_csv}")
    print(f"[ok] variance decomposition: {variance_csv}")
    print(f"[ok] selection rule: {selection_json}")
    print(f"[ok] report json: {summary_json}")
    print(f"[done] n_total={report['n_total']} n_completed={report['n_completed']} n_failed={report['n_failed']}")
    return 0 if report["n_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
