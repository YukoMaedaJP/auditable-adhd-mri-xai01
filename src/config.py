from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass
class DatasetConfig:
    filter_use_for_anat_analysis: bool
    site_collapse: dict[str, str]


@dataclass
class PathsConfig:
    workspace_root: Path
    images_dir: Path
    phenotypic_csv: Path
    output_root: Path
    cache_dir: Path
    atlas_nifti_path: Optional[Path]
    atlas_labels_path: Optional[Path]
    roi_network_map_csv: Optional[Path]
    mni_template_path: Optional[Path]


@dataclass
class PreprocessConfig:
    use_fsl: bool
    fsl_bet_cmd: str
    fsl_flirt_cmd: str
    fsl_bet_frac: float
    image_size: int
    slice_positions: dict[str, list[float]]
    intensity_normalization: str = "percentile_1_99"
    zscore_clip_std: float = 3.0
    smoothing_sigma: float = 0.0
    mask_erosion_iters: int = 0


@dataclass
class TrainingConfig:
    model_name: str
    learning_rate: float
    weight_decay: float
    epochs: int
    train_batch_size: int
    eval_batch_size: int
    test_adhd_n: int
    test_td_n: int
    num_workers: int
    target_label_index: int
    image_processor_use_fast: bool = False
    split_strategy: str = "label"
    split_repeats: int = 1
    split_repeat_index: int = 0
    split_stratify_columns: list[str] = field(default_factory=lambda: ["site_collapsed", "label"])
    split_repeat_seeds: list[int] = field(default_factory=list)


@dataclass
class SaliencyConfig:
    methods: list[str]
    ig_steps: int
    smoothgrad_samples: int
    smoothgrad_sigma: float
    gaussian_sigma: float
    clip_percentiles: list[float]
    target_label_index: int
    subject_scope: str
    batch_size: int = 11
    smoothgrad_seed_offset: Optional[int] = None


@dataclass
class AnalysisConfig:
    meta_method: str
    top_n_list: list[int]
    spc_k_list: list[int]
    spc_subject_scope: str
    min_site_k: int
    spc_delta_definition: str = "raw_mean_delta_logit"
    spc_rank_metric: str = "spc_auc_mean"
    spc_rank_order: str = "desc"
    spc_tie_break: str = "method_asc"
    spc_superiority_alpha: float = 0.05
    spc_superiority_bootstrap_n: int = 2000
    spc_superiority_effect_min: float = 0.0
    spc_superiority_target_method: str = ""
    spc_convergence_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "reaggregation_top1_agreement_min": 0.75,
            "seed_top1_agreement_min": 0.67,
            "seed_rank_spearman_mean_min": 0.80,
        }
    )


@dataclass
class RuntimeConfig:
    max_subjects: Optional[int]
    steps: list[str]
    log_heartbeat_seconds: int = 60
    omp_num_threads: Optional[int] = None
    mkl_num_threads: Optional[int] = None
    torch_num_threads: Optional[int] = None
    torch_deterministic: bool = False
    cudnn_deterministic: Optional[bool] = None
    cudnn_benchmark: Optional[bool] = None


@dataclass
class ExperimentConfig:
    experiment_name: str
    seed: int
    dataset: DatasetConfig
    paths: PathsConfig
    preprocess: PreprocessConfig
    training: TrainingConfig
    saliency: SaliencyConfig
    analysis: AnalysisConfig
    runtime: RuntimeConfig


def _to_path(v: Any) -> Optional[Path]:
    if v in (None, "", "null"):
        return None
    return Path(v)


def load_config(config_path: str | Path) -> ExperimentConfig:
    with Path(config_path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    analysis_raw = dict(raw["analysis"])
    analysis_raw.setdefault("spc_delta_definition", "raw_mean_delta_logit")
    analysis_raw.setdefault("spc_rank_metric", "spc_auc_mean")
    analysis_raw.setdefault("spc_rank_order", "desc")
    analysis_raw.setdefault("spc_tie_break", "method_asc")
    analysis_raw.setdefault("spc_superiority_alpha", 0.05)
    analysis_raw.setdefault("spc_superiority_bootstrap_n", 2000)
    analysis_raw.setdefault("spc_superiority_effect_min", 0.0)
    analysis_raw.setdefault("spc_superiority_target_method", "")
    th_defaults = {
        "reaggregation_top1_agreement_min": 0.75,
        "seed_top1_agreement_min": 0.67,
        "seed_rank_spearman_mean_min": 0.80,
    }
    th_raw = dict(analysis_raw.get("spc_convergence_thresholds") or {})
    th_defaults.update(th_raw)
    analysis_raw["spc_convergence_thresholds"] = {k: float(v) for k, v in th_defaults.items()}
    analysis_raw["spc_superiority_alpha"] = float(analysis_raw.get("spc_superiority_alpha", 0.05))
    analysis_raw["spc_superiority_bootstrap_n"] = int(analysis_raw.get("spc_superiority_bootstrap_n", 2000))
    analysis_raw["spc_superiority_effect_min"] = float(analysis_raw.get("spc_superiority_effect_min", 0.0))
    analysis_raw["spc_superiority_target_method"] = str(analysis_raw.get("spc_superiority_target_method", ""))

    training_raw = dict(raw["training"])
    training_raw.setdefault("split_strategy", "label")
    training_raw.setdefault("split_repeats", 1)
    training_raw.setdefault("split_repeat_index", 0)
    training_raw.setdefault("split_stratify_columns", ["site_collapsed", "label"])
    training_raw.setdefault("split_repeat_seeds", [])
    training_raw["split_stratify_columns"] = [str(x) for x in list(training_raw.get("split_stratify_columns") or [])]
    training_raw["split_repeat_seeds"] = [int(x) for x in list(training_raw.get("split_repeat_seeds") or [])]

    runtime_raw = dict(raw["runtime"])
    runtime_raw.setdefault("torch_deterministic", False)
    runtime_raw.setdefault("cudnn_deterministic", None)
    runtime_raw.setdefault("cudnn_benchmark", None)

    cfg = ExperimentConfig(
        experiment_name=raw["experiment_name"],
        seed=int(raw["seed"]),
        dataset=DatasetConfig(**raw["dataset"]),
        paths=PathsConfig(
            workspace_root=Path(raw["paths"]["workspace_root"]),
            images_dir=Path(raw["paths"]["images_dir"]),
            phenotypic_csv=Path(raw["paths"]["phenotypic_csv"]),
            output_root=Path(raw["paths"]["output_root"]),
            cache_dir=Path(raw["paths"]["cache_dir"]),
            atlas_nifti_path=_to_path(raw["paths"].get("atlas_nifti_path")),
            atlas_labels_path=_to_path(raw["paths"].get("atlas_labels_path")),
            roi_network_map_csv=_to_path(raw["paths"].get("roi_network_map_csv")),
            mni_template_path=_to_path(raw["paths"].get("mni_template_path")),
        ),
        preprocess=PreprocessConfig(**raw["preprocess"]),
        training=TrainingConfig(**training_raw),
        saliency=SaliencyConfig(**raw["saliency"]),
        analysis=AnalysisConfig(**analysis_raw),
        runtime=RuntimeConfig(**runtime_raw),
    )

    cfg.paths.output_root.mkdir(parents=True, exist_ok=True)
    cfg.paths.cache_dir.mkdir(parents=True, exist_ok=True)
    return cfg
