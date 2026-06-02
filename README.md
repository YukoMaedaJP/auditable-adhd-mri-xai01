# Auditable MRI-XAI Framework for Multi-Site Structural MRI Classification of ADHD

This repository provides the reproducibility code snapshot for our study on **auditable evaluation of explanation methods in multi-site structural MRI classification of ADHD**. The code supports preprocessing comparison, Vision Transformer training, multi-method saliency computation, ROI projection, site-aware stability analysis, and follow-up robustness checks.

This public repository is intended to support **transparent and bounded reporting** of explanation-related findings. It includes code and derived analysis utilities, but it does **not** redistribute restricted source data or environment-specific private files.

## Scope of this public release

Included in this repository:

- core analysis code
- experiment runners and orchestration scripts
- metric export utilities
- audit and validation utilities
- dependency specification

Not included in this repository:

- raw MRI data
- phenotypic source data
- private or environment-specific paths
- local configuration files
- generated outputs and run artifacts
- unpublished auxiliary files not required for understanding the public code structure

## Repository structure

```text
.
├── run_experiment.py
├── requirements.txt
├── scripts/
└── src/
```

- `run_experiment.py` — main pipeline entry point
- `src/` — preprocessing, model training, saliency, ROI projection, and analysis modules
- `scripts/` — orchestration, aggregation, robustness, validation, and reporting utilities

## Quick start

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run commands from the repository root.

```bash
python run_experiment.py --config configs/experiment_full_strict.yaml
```

## Configuration

This public snapshot does not include local YAML configuration files. To run the pipeline, prepare your own configuration files specifying:

- dataset paths
- output paths
- model settings
- preprocessing settings
- runtime options

If FSL-based preprocessing is enabled, local access to FSL BET, FLIRT, and an MNI template path is required.

## Core analysis scripts

The following scripts are the main entry points for reproducing the study workflow and main reported metrics.

| Script | Role |
| --- | --- |
| `scripts/run_research_unified.py` | Unified workflow runner for preprocessing comparison, robustness checks, SPC follow-up, and metric export |
| `scripts/run_preproc_four_patterns.py` | Runs the four preprocessing conditions used in the study |
| `scripts/export_paper_metrics_unified.py` | Exports aggregate study metrics from unified preprocessing runs |
| `scripts/run_seed_sensitivity.py` | Evaluates ranking and metric stability across random seeds |
| `scripts/run_confound_calibration_by_condition.py` | Runs contextual confound and calibration analyses by preprocessing condition |
| `scripts/reaggregate_spc.py` | Recomputes SPC rankings under alternative aggregation rules |
| `scripts/run_statistical_robustness.py` | Runs additional statistical robustness checks |
| `scripts/export_paper_metrics.py` | Exports summary metrics for a canonical single-run analysis |

Example commands:

```bash
python scripts/run_research_unified.py --preset q2_compute --execute --force
python scripts/run_preproc_four_patterns.py --base-config configs/experiment_full_strict.yaml --execute
python scripts/export_paper_metrics_unified.py --output-root runs/request_260407_preproc4 --latex
python scripts/run_seed_sensitivity.py --config configs/experiment_full_strict.yaml --seeds 42 43 44
```

## Audit and reporting utilities

Several scripts are included to support validation, claim checking, and submission-stage audit.

| Script | Role |
| --- | --- |
| `scripts/validate_outputs.py` | Validates required output files and schema expectations |
| `scripts/audit_imrad_compliance.py` | Checks whether canonical outputs support manuscript reporting requirements |
| `scripts/build_claim_gap_report.py` | Summarizes observed-versus-claimed gaps for manuscript review |
| `scripts/evaluate_submission_gate.py` | Aggregates submission-gate status and pass/fail decisions |
| `scripts/run_final_gate_checks.py` | Runs final audit commands and stores status outputs |

## Data access and redistribution

The analyses in this study were conducted on the ADHD-200 dataset under its original access conditions. In accordance with the data-use terms of the source dataset, raw MRI data and source phenotypic data are not redistributed in this repository.

If you wish to reproduce the full analysis, please obtain the source data directly through the original dataset access route and prepare compatible local configuration files.

## Reproducibility note

This repository reflects the public reproducibility layer of the study. Some workflows may depend on local helper scripts or environment-specific components that were intentionally excluded from this release. If a selected preset requires omitted components, either restore the corresponding local utilities or disable that step in your execution plan.

## Citation

If you use this repository, please cite the associated manuscript:

Yuko Maeda and Tad Gonsalves.
An auditable framework for evaluating explanation methods in multi-site structural MRI classification of ADHD: ROI-level and site-aware analyses with a vision transformer.
