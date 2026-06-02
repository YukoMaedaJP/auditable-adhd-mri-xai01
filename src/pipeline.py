from __future__ import annotations

from pathlib import Path
from typing import Iterable

from config import ExperimentConfig, load_config
from utils import set_runtime_env, set_seed, setup_logging


def _resolve_steps(cfg: ExperimentConfig, steps: list[str] | None) -> list[str]:
    if steps is None or len(steps) == 0:
        return cfg.runtime.steps
    return steps


def run_pipeline(config_path: str | Path, steps: list[str] | None = None, force: bool = False) -> None:
    set_runtime_env()
    cfg = load_config(config_path)
    set_runtime_env(cfg.runtime)
    set_seed(
        cfg.seed,
        deterministic=bool(cfg.runtime.torch_deterministic),
        cudnn_deterministic=cfg.runtime.cudnn_deterministic,
        cudnn_benchmark=cfg.runtime.cudnn_benchmark,
    )

    logger = setup_logging(cfg.paths.output_root / "pipeline.log")
    logger.info("Experiment: %s", cfg.experiment_name)
    logger.info("Output root: %s", cfg.paths.output_root)

    steps_to_run = _resolve_steps(cfg, steps)
    logger.info("Steps: %s", steps_to_run)

    manifest_path = cfg.paths.output_root / "manifest" / "subjects_manifest.csv"
    slice_manifest_path = cfg.paths.output_root / "preprocessed" / "slice_manifest.csv"
    split_json = cfg.paths.output_root / "split" / "subject_split.json"
    model_dir = cfg.paths.output_root / "models" / "vit_adhd"
    eval_train_metrics_path = cfg.paths.output_root / "evaluation" / "train_metrics.json"
    eval_test_metrics_path = cfg.paths.output_root / "evaluation" / "test_metrics.json"
    saliency_index_path = cfg.paths.output_root / "saliency" / "saliency_index.csv"
    atlas_slices_path = cfg.paths.output_root / "atlas" / "atlas_slices.npz"
    roi_scores_path = cfg.paths.output_root / "roi" / "roi_scores_long.csv"
    analysis_meta_path = cfg.paths.output_root / "analysis" / f"roi_meta_{cfg.analysis.meta_method}.csv"
    analysis_loso_path = cfg.paths.output_root / "analysis" / f"loso_jaccard_{cfg.analysis.meta_method}.csv"
    analysis_net_path = cfg.paths.output_root / "analysis" / f"network_spearman_{cfg.analysis.meta_method}.csv"
    spc_summary_path = cfg.paths.output_root / "analysis" / "spc_auc_method_summary.csv"

    if "manifest" in steps_to_run:
        from manifest import build_manifest

        if force or not manifest_path.exists():
            manifest_path = build_manifest(cfg, logger)
        else:
            logger.info("Skip manifest (exists): %s", manifest_path)

    if "preprocess" in steps_to_run:
        from preprocess import run_preprocess

        if force or not slice_manifest_path.exists():
            slice_manifest_path = run_preprocess(cfg, manifest_path, logger)
        else:
            logger.info("Skip preprocess (exists): %s", slice_manifest_path)

    if "train" in steps_to_run:
        from modeling import create_subject_split, evaluate_train_test, train_vit

        if force or not split_json.exists():
            split_json = create_subject_split(cfg, manifest_path, logger)
        else:
            logger.info("Skip split creation (exists): %s", split_json)

        if force or not model_dir.exists() or not (model_dir / "config.json").exists():
            model_dir = train_vit(cfg, slice_manifest_path, split_json, logger)
        else:
            logger.info("Skip training (model exists): %s", model_dir)

        if force or not (eval_train_metrics_path.exists() and eval_test_metrics_path.exists()):
            evaluate_train_test(cfg, slice_manifest_path, split_json, model_dir, logger)
        else:
            logger.info("Skip evaluation (exists): %s, %s", eval_train_metrics_path, eval_test_metrics_path)

    if "saliency" in steps_to_run:
        from explain import run_saliency

        if force or not saliency_index_path.exists():
            saliency_index_path = run_saliency(cfg, slice_manifest_path, split_json, model_dir, logger)
        else:
            logger.info("Skip saliency (exists): %s", saliency_index_path)

    if "roi" in steps_to_run:
        from atlas_roi import build_atlas_slices, project_saliency_to_roi

        if force or not atlas_slices_path.exists():
            atlas_slices_path = build_atlas_slices(cfg, logger)
        else:
            logger.info("Skip atlas slices (exists): %s", atlas_slices_path)

        if force or not roi_scores_path.exists():
            roi_scores_path = project_saliency_to_roi(cfg, slice_manifest_path, saliency_index_path, atlas_slices_path, logger)
        else:
            logger.info("Skip ROI projection (exists): %s", roi_scores_path)

    if "analysis" in steps_to_run:
        from analysis import run_meta_and_stability

        if force or not (analysis_meta_path.exists() and analysis_loso_path.exists() and analysis_net_path.exists()):
            run_meta_and_stability(cfg, roi_scores_path, logger)
        else:
            logger.info(
                "Skip analysis (exists): %s, %s, %s",
                analysis_meta_path,
                analysis_loso_path,
                analysis_net_path,
            )

    if "spc" in steps_to_run:
        from analysis import run_spc_cf

        if force or not spc_summary_path.exists():
            run_spc_cf(
                cfg=cfg,
                slice_manifest_path=slice_manifest_path,
                split_json=split_json,
                model_dir=model_dir,
                roi_scores_path=roi_scores_path,
                atlas_slices_path=atlas_slices_path,
                logger=logger,
            )
        else:
            logger.info("Skip spc (exists): %s", spc_summary_path)

    logger.info("Pipeline completed")
