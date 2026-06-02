from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Avoid OpenMP shared-memory errors on restricted macOS/sandbox environments.
os.environ.setdefault("KMP_USE_SHM", "0")

import torch
from PIL import Image
from scipy.stats import norm, spearmanr, ttest_rel, wilcoxon
from tqdm import tqdm

from config import ExperimentConfig
from utils import ProgressHeartbeat, to_json, write_csv


def _load_image_classifier_for_spc(model_ref: str | Path):
    from transformers import AutoModelForImageClassification

    try:
        return AutoModelForImageClassification.from_pretrained(
            model_ref,
            attn_implementation="eager",
            local_files_only=True,
        )
    except (TypeError, ValueError, OSError):
        try:
            return AutoModelForImageClassification.from_pretrained(model_ref, attn_implementation="eager")
        except (TypeError, ValueError):
            return AutoModelForImageClassification.from_pretrained(model_ref)


def hedges_g(x_adhd: np.ndarray, x_td: np.ndarray) -> tuple[float, float, int, int]:
    x_adhd = np.asarray(x_adhd, dtype=np.float64)
    x_td = np.asarray(x_td, dtype=np.float64)
    x_adhd = x_adhd[~np.isnan(x_adhd)]
    x_td = x_td[~np.isnan(x_td)]

    n1 = len(x_adhd)
    n0 = len(x_td)
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan, n1, n0

    m1, m0 = x_adhd.mean(), x_td.mean()
    s1 = x_adhd.std(ddof=1)
    s0 = x_td.std(ddof=1)

    denom_df = n1 + n0 - 2
    if denom_df <= 0:
        return np.nan, np.nan, n1, n0

    sp_num = (n1 - 1) * (s1**2) + (n0 - 1) * (s0**2)
    sp = np.sqrt(sp_num / denom_df) if sp_num > 0 else 0.0
    if sp <= 1e-12:
        return np.nan, np.nan, n1, n0

    d = (m1 - m0) / sp
    j = 1.0 - (3.0 / (4.0 * (n1 + n0) - 9.0))
    g = j * d

    var_d = (n1 + n0) / (n1 * n0) + (d**2) / (2.0 * denom_df)
    var_g = (j**2) * var_d
    return float(g), float(var_g), n1, n0


def random_effects_meta(g: np.ndarray, var_g: np.ndarray) -> dict[str, float]:
    g = np.asarray(g, dtype=np.float64)
    var_g = np.asarray(var_g, dtype=np.float64)

    valid = (~np.isnan(g)) & (~np.isnan(var_g)) & (var_g > 0)
    g = g[valid]
    var_g = var_g[valid]

    k = len(g)
    if k == 0:
        return {
            "k_site": 0,
            "g_re": np.nan,
            "se": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "tau2": np.nan,
            "Q": np.nan,
            "I2": np.nan,
            "p_value": np.nan,
        }

    w = 1.0 / var_g
    g_fixed = np.sum(w * g) / np.sum(w)
    q = np.sum(w * (g - g_fixed) ** 2)
    df = max(0, k - 1)

    c = np.sum(w) - (np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0

    w_star = 1.0 / (var_g + tau2)
    g_re = np.sum(w_star * g) / np.sum(w_star)
    se = np.sqrt(1.0 / np.sum(w_star))
    ci_low = g_re - 1.96 * se
    ci_high = g_re + 1.96 * se

    z = g_re / se if se > 0 else np.nan
    p = 2.0 * (1.0 - norm.cdf(abs(z))) if np.isfinite(z) else np.nan

    i2 = max(0.0, (q - df) / q) * 100.0 if q > 0 else 0.0

    return {
        "k_site": int(k),
        "g_re": float(g_re),
        "se": float(se),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "tau2": float(tau2),
        "Q": float(q),
        "I2": float(i2),
        "p_value": float(p),
    }


def _compute_site_effects(roi_df: pd.DataFrame, method: str) -> pd.DataFrame:
    sub = roi_df[roi_df["method"] == method].copy()
    rows = []

    for (site, roi_id, roi_label), gdf in sub.groupby(["site", "roi_id", "roi_label"], dropna=False):
        adhd = gdf[gdf["label"] == 1]["roi_score"].values
        td = gdf[gdf["label"] == 0]["roi_score"].values
        g, var_g, n1, n0 = hedges_g(adhd, td)
        rows.append(
            {
                "method": method,
                "site": site,
                "roi_id": int(roi_id),
                "roi_label": roi_label,
                "n_adhd": int(n1),
                "n_td": int(n0),
                "g": g,
                "var_g": var_g,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["method", "site", "roi_id", "roi_label", "n_adhd", "n_td", "g", "var_g"],
    )


def _compute_roi_meta(site_effects: pd.DataFrame, min_site_k: int) -> pd.DataFrame:
    rows = []
    for (roi_id, roi_label), gdf in site_effects.groupby(["roi_id", "roi_label"], dropna=False):
        stats = random_effects_meta(gdf["g"].values, gdf["var_g"].values)
        if stats["k_site"] < min_site_k:
            continue
        rows.append(
            {
                "roi_id": int(roi_id),
                "roi_label": roi_label,
                **stats,
            }
        )
    out = pd.DataFrame(
        rows,
        columns=[
            "roi_id",
            "roi_label",
            "k_site",
            "g_re",
            "se",
            "ci_low",
            "ci_high",
            "tau2",
            "Q",
            "I2",
            "p_value",
        ],
    )
    if not out.empty:
        out = out.sort_values("g_re", ascending=False).reset_index(drop=True)
    return out


def _top_n_jaccard(a: pd.Series, b: pd.Series, n: int) -> float:
    top_a = set(a.sort_values(ascending=False).head(n).index.tolist())
    top_b = set(b.sort_values(ascending=False).head(n).index.tolist())
    if not top_a and not top_b:
        return 1.0
    inter = len(top_a & top_b)
    union = len(top_a | top_b)
    return inter / union if union > 0 else np.nan


def _infer_network(label: str) -> str:
    s = str(label).lower()
    if any(k in s for k in ["occipital", "calcarine", "cuneal", "lingual", "supracalcarine"]):
        return "Visual"
    if any(k in s for k in ["precentral", "postcentral", "central", "motor"]):
        return "Somatomotor"
    if any(k in s for k in ["parietal", "angular", "supramarginal", "precune", "intracalcarine"]):
        return "DorsalAttention"
    if any(k in s for k in ["operculum", "insular", "insula"]):
        return "VentralAttention"
    if any(k in s for k in ["parahippocampal", "hippocamp", "amygdala", "subcallosal", "temporal pole"]):
        return "Limbic"
    if any(k in s for k in ["frontal", "orbitofrontal", "middle frontal", "superior frontal"]):
        return "Frontoparietal"
    if any(k in s for k in ["cingulate", "paracingulate", "precuneous", "posterior cingulate"]):
        return "DefaultMode"
    if any(k in s for k in ["thalam", "caudate", "putamen", "pallid", "brainstem"]):
        return "Subcortical"
    return "Other"


def _network_score(meta_df: pd.DataFrame, roi_network_map: dict[int, str] | None = None) -> pd.Series:
    tmp = meta_df.copy()
    if roi_network_map is None:
        tmp["network"] = tmp["roi_label"].map(_infer_network)
    else:
        tmp["network"] = tmp["roi_id"].map(roi_network_map).fillna("Other")
    score = tmp.groupby("network")["g_re"].apply(lambda x: float(np.mean(np.abs(x.values))))
    return score.sort_values(ascending=False)


def _load_roi_network_map(path: Path | None) -> dict[int, str] | None:
    if path is None:
        return None
    df = pd.read_csv(path)
    if not {"roi_id", "network"}.issubset(df.columns):
        raise ValueError(f"roi_network_map_csv must contain roi_id, network columns: {path}")
    return {int(r["roi_id"]): str(r["network"]) for _, r in df.iterrows()}


def run_meta_and_stability(cfg: ExperimentConfig, roi_scores_path: Path, logger) -> dict[str, Path]:
    roi_df = pd.read_csv(roi_scores_path)
    if "subject_id" in roi_df.columns:
        roi_df["subject_id"] = roi_df["subject_id"].astype(str)
    method = cfg.analysis.meta_method

    out_dir = cfg.paths.output_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    site_effects = _compute_site_effects(roi_df, method=method)
    site_effects_path = out_dir / f"site_effects_{method}.csv"
    write_csv(
        site_effects,
        site_effects_path,
        columns=["method", "site", "roi_id", "roi_label", "n_adhd", "n_td", "g", "var_g"],
    )

    meta_all = _compute_roi_meta(site_effects, min_site_k=cfg.analysis.min_site_k)
    if meta_all.empty:
        logger.warning("No ROI passed min_site_k=%d; meta table will be empty", cfg.analysis.min_site_k)
        meta_all = pd.DataFrame(
            columns=[
                "roi_id",
                "roi_label",
                "k_site",
                "g_re",
                "se",
                "ci_low",
                "ci_high",
                "tau2",
                "Q",
                "I2",
                "p_value",
                "abs_g_re",
            ]
        )
    else:
        meta_all["abs_g_re"] = meta_all["g_re"].abs()
        meta_all = meta_all.sort_values("abs_g_re", ascending=False).reset_index(drop=True)
    meta_path = out_dir / f"roi_meta_{method}.csv"
    write_csv(
        meta_all,
        meta_path,
        columns=[
            "roi_id",
            "roi_label",
            "k_site",
            "g_re",
            "se",
            "ci_low",
            "ci_high",
            "tau2",
            "Q",
            "I2",
            "p_value",
            "abs_g_re",
        ],
    )

    # LOSO Jaccard and network rank stability.
    baseline = (
        meta_all.set_index("roi_id")["abs_g_re"]
        if not meta_all.empty
        else pd.Series(dtype=float)
    )
    roi_network_map = _load_roi_network_map(cfg.paths.roi_network_map_csv)
    baseline_net = _network_score(meta_all, roi_network_map)

    loso_rows = []
    net_rows = []

    sites = sorted(site_effects["site"].dropna().unique().tolist())
    for leave_site in sites:
        sub = site_effects[site_effects["site"] != leave_site].copy()
        meta_sub = _compute_roi_meta(sub, min_site_k=cfg.analysis.min_site_k)
        if meta_sub.empty:
            continue
        meta_sub["abs_g_re"] = meta_sub["g_re"].abs()
        s = meta_sub.set_index("roi_id")["abs_g_re"]

        for n in cfg.analysis.top_n_list:
            loso_rows.append(
                {
                    "leave_out_site": leave_site,
                    "top_n": int(n),
                    "jaccard": float(_top_n_jaccard(baseline, s, n)),
                }
            )

        net = _network_score(meta_sub, roi_network_map)
        common = baseline_net.index.intersection(net.index)
        if len(common) >= 3:
            r, p = spearmanr(baseline_net.loc[common].values, net.loc[common].values)
        else:
            r, p = np.nan, np.nan

        net_rows.append(
            {
                "leave_out_site": leave_site,
                "spearman_r": float(r) if np.isfinite(r) else np.nan,
                "p_value": float(p) if np.isfinite(p) else np.nan,
                "n_networks": int(len(common)),
            }
        )

    loso_df = pd.DataFrame(loso_rows)
    if loso_df.empty:
        loso_df = pd.DataFrame(columns=["leave_out_site", "top_n", "jaccard"])
    loso_path = out_dir / f"loso_jaccard_{method}.csv"
    write_csv(loso_df, loso_path, columns=["leave_out_site", "top_n", "jaccard"])

    net_df = pd.DataFrame(net_rows)
    if net_df.empty:
        net_df = pd.DataFrame(columns=["leave_out_site", "spearman_r", "p_value", "n_networks"])
    net_path = out_dir / f"network_spearman_{method}.csv"
    write_csv(net_df, net_path, columns=["leave_out_site", "spearman_r", "p_value", "n_networks"])

    logger.info("Meta-analysis saved: %s", meta_path)
    logger.info("LOSO Jaccard saved: %s", loso_path)
    logger.info("Network stability saved: %s", net_path)

    return {
        "site_effects": site_effects_path,
        "roi_meta": meta_path,
        "loso_jaccard": loso_path,
        "network_spearman": net_path,
    }


def _subject_logit(
    model,
    processor,
    images_gray_01: list[np.ndarray],
    target_label: int,
    device: torch.device,
    *,
    processor_cache: dict[str, torch.Tensor] | None = None,
    cache_key: str | None = None,
) -> float:
    tensor: torch.Tensor
    if processor_cache is not None and cache_key is not None and cache_key in processor_cache:
        tensor = processor_cache[cache_key]
    else:
        pil = []
        for arr in images_gray_01:
            u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            pil.append(Image.fromarray(u8).convert("RGB"))
        enc = processor(images=pil, return_tensors="pt")
        tensor = enc["pixel_values"]
        if processor_cache is not None and cache_key is not None:
            processor_cache[cache_key] = tensor
    with torch.no_grad():
        logits = model(pixel_values=tensor.to(device)).logits
    return float(logits[:, target_label].mean().item())


def _load_split_subjects(split_json: Path) -> dict[str, list[str]]:
    with split_json.open("r", encoding="utf-8") as f:
        d = json.load(f)
    return {"train": d["train_subjects"], "test": d["test_subjects"]}


def _sort_spc_method_summary(method_summary: pd.DataFrame, cfg: ExperimentConfig) -> pd.DataFrame:
    rank_metric = str(cfg.analysis.spc_rank_metric)
    rank_order = str(cfg.analysis.spc_rank_order).lower()
    tie_break = str(cfg.analysis.spc_tie_break).lower()

    if rank_metric not in method_summary.columns:
        raise ValueError(
            f"analysis.spc_rank_metric={rank_metric} is not a column in spc_auc_method_summary.csv"
        )
    if rank_order not in {"asc", "desc"}:
        raise ValueError(f"analysis.spc_rank_order must be asc|desc, got: {cfg.analysis.spc_rank_order}")

    sort_cols = [rank_metric]
    ascending = [rank_order == "asc"]
    if tie_break == "method_asc":
        sort_cols.append("method")
        ascending.append(True)
    elif tie_break == "method_desc":
        sort_cols.append("method")
        ascending.append(False)
    elif tie_break == "spc_auc_std_asc":
        if "spc_auc_std" not in method_summary.columns:
            raise ValueError("analysis.spc_tie_break=spc_auc_std_asc requires spc_auc_std column")
        sort_cols.extend(["spc_auc_std", "method"])
        ascending.extend([True, True])
    else:
        raise ValueError(
            f"analysis.spc_tie_break must be method_asc|method_desc|spc_auc_std_asc, got: {cfg.analysis.spc_tie_break}"
        )

    return method_summary.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def _spc_definition_audit(
    cfg: ExperimentConfig,
    detail_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    method_summary: pd.DataFrame,
) -> dict[str, object]:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spc_delta_definition": cfg.analysis.spc_delta_definition,
        "spc_k_list": [int(k) for k in cfg.analysis.spc_k_list],
        "spc_subject_scope": cfg.analysis.spc_subject_scope,
        "spc_rank_metric": cfg.analysis.spc_rank_metric,
        "spc_rank_order": cfg.analysis.spc_rank_order,
        "spc_tie_break": cfg.analysis.spc_tie_break,
        "n_subjects": int(summary_df["subject_id"].nunique()) if not summary_df.empty else 0,
        "n_methods": int(method_summary["method"].nunique()) if not method_summary.empty else 0,
        "methods": method_summary["method"].astype(str).tolist() if not method_summary.empty else [],
        "n_detail_rows": int(len(detail_df)),
        "n_subject_rows": int(len(summary_df)),
    }


def _spc_ranking_rule(cfg: ExperimentConfig, method_summary: pd.DataFrame) -> dict[str, object]:
    metric = str(cfg.analysis.spc_rank_metric)
    ranking = []
    for rank, row in enumerate(method_summary.itertuples(index=False), start=1):
        ranking.append(
            {
                "rank": int(rank),
                "method": str(getattr(row, "method")),
                "metric_name": metric,
                "metric_value": float(getattr(row, metric)),
                "spc_auc_mean": float(getattr(row, "spc_auc_mean")),
            }
        )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spc_rank_metric": cfg.analysis.spc_rank_metric,
        "spc_rank_order": cfg.analysis.spc_rank_order,
        "spc_tie_break": cfg.analysis.spc_tie_break,
        "ranking": ranking,
    }


def _initial_spc_convergence_decision(cfg: ExperimentConfig, method_summary: pd.DataFrame) -> dict[str, object]:
    top_method = None
    if not method_summary.empty:
        top_method = str(method_summary.iloc[0]["method"])
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pending_followup",
        "reason": "Awaiting reaggregate_spc, seed_sensitivity, and preprocess_equiv follow-up runs.",
        "current_top_method": top_method,
        "thresholds": cfg.analysis.spc_convergence_thresholds,
        "evidence": {
            "reaggregation": None,
            "seed_sensitivity": None,
            "preprocess_equiv": None,
        },
    }


def run_spc_cf(
    cfg: ExperimentConfig,
    slice_manifest_path: Path,
    split_json: Path,
    model_dir: Path,
    roi_scores_path: Path,
    atlas_slices_path: Path,
    logger,
) -> dict[str, Path]:
    from transformers import AutoImageProcessor

    slice_df = pd.read_csv(slice_manifest_path)
    roi_df = pd.read_csv(roi_scores_path)
    if "subject_id" in slice_df.columns:
        slice_df["subject_id"] = slice_df["subject_id"].astype(str)
    if "subject_id" in roi_df.columns:
        roi_df["subject_id"] = roi_df["subject_id"].astype(str)

    atlas = np.load(atlas_slices_path)
    atlas_slices = atlas["atlas_slices"]

    split = _load_split_subjects(split_json)
    if cfg.analysis.spc_subject_scope == "test":
        subjects = set(split["test"])
    elif cfg.analysis.spc_subject_scope == "train":
        subjects = set(split["train"])
    else:
        subjects = set(slice_df["subject_id"].astype(str).unique().tolist())

    work_slice = slice_df[slice_df["subject_id"].astype(str).isin(subjects)].copy()
    work_slice = work_slice.sort_values(["subject_id", "slice_order"]).reset_index(drop=True)

    try:
        processor = AutoImageProcessor.from_pretrained(
            model_dir,
            use_fast=bool(cfg.training.image_processor_use_fast),
        )
    except TypeError:
        processor = AutoImageProcessor.from_pretrained(model_dir)
    model = _load_image_classifier_for_spc(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    out_dir = cfg.paths.output_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_rows = []
    summary_rows = []

    total_subjects = int(work_slice["subject_id"].nunique())
    grouped = work_slice.groupby("subject_id", sort=True)
    hb = ProgressHeartbeat(
        logger=logger,
        stage="spc-cf",
        total=max(total_subjects, 1),
        interval_seconds=cfg.runtime.log_heartbeat_seconds,
    )
    methods = sorted(roi_df["method"].dropna().unique().tolist())

    for subject_idx, (subject_id, sdf) in enumerate(tqdm(grouped, total=total_subjects, desc="SPC-CF"), start=1):
        images_gray = [
            (np.array(Image.open(p).convert("L"), dtype=np.float32) / 255.0)
            for p in sdf["png_path"].tolist()
        ]
        processor_cache: dict[str, torch.Tensor] = {}
        base_logit = _subject_logit(
            model=model,
            processor=processor,
            images_gray_01=images_gray,
            target_label=cfg.saliency.target_label_index,
            device=device,
            processor_cache=processor_cache,
            cache_key="base",
        )

        for method in methods:
            sub_roi = roi_df[(roi_df["subject_id"].astype(str) == str(subject_id)) & (roi_df["method"] == method)].copy()
            sub_roi = sub_roi.dropna(subset=["roi_score"]).sort_values("roi_score", ascending=False)
            if sub_roi.empty:
                continue

            roi_rank = sub_roi["roi_id"].astype(int).tolist()

            deltas = []
            for k in cfg.analysis.spc_k_list:
                n_sel = max(1, int(np.ceil(len(roi_rank) * (k / 100.0))))
                selected = set(roi_rank[:n_sel])
                masked = []
                for slice_idx, img in enumerate(images_gray):
                    roi_mask = np.isin(atlas_slices[slice_idx], list(selected))
                    brain_mask = img > 0
                    median_val = float(np.median(img[brain_mask])) if np.any(brain_mask) else 0.0
                    out_img = img.copy()
                    out_img[roi_mask] = median_val
                    masked.append(out_img)

                cache_key = f"{method}|k={int(k)}|selected={','.join(str(x) for x in sorted(selected))}"
                masked_logit = _subject_logit(
                    model=model,
                    processor=processor,
                    images_gray_01=masked,
                    target_label=cfg.saliency.target_label_index,
                    device=device,
                    processor_cache=processor_cache,
                    cache_key=cache_key,
                )
                delta = float(base_logit - masked_logit)
                deltas.append(delta)

                detail_rows.append(
                    {
                        "subject_id": str(subject_id),
                        "method": method,
                        "k_percent": int(k),
                        "base_logit": float(base_logit),
                        "masked_logit": float(masked_logit),
                        "delta_logit": delta,
                        "label": int(sdf["label"].iloc[0]),
                    }
                )

            spc_auc = float(np.mean(deltas)) if deltas else np.nan
            summary_rows.append(
                {
                    "subject_id": str(subject_id),
                    "method": method,
                    "spc_auc": spc_auc,
                    "label": int(sdf["label"].iloc[0]),
                }
            )
        hb.maybe(subject_idx)

    detail_df = pd.DataFrame(
        detail_rows,
        columns=["subject_id", "method", "k_percent", "base_logit", "masked_logit", "delta_logit", "label"],
    )
    summary_df = pd.DataFrame(
        summary_rows,
        columns=["subject_id", "method", "spc_auc", "label"],
    )

    detail_path = out_dir / "spc_cf_detail.csv"
    summary_path = out_dir / "spc_auc_subject.csv"
    write_csv(
        detail_df,
        detail_path,
        columns=["subject_id", "method", "k_percent", "base_logit", "masked_logit", "delta_logit", "label"],
    )
    write_csv(
        summary_df,
        summary_path,
        columns=["subject_id", "method", "spc_auc", "label"],
    )

    if summary_df.empty:
        method_summary = pd.DataFrame(
            columns=[
                "method",
                "spc_auc_mean",
                "spc_auc_std",
                "n",
                "spc_auc_se",
                "spc_auc_ci_low",
                "spc_auc_ci_high",
            ]
        )
    else:
        method_summary = (
            summary_df.groupby("method")["spc_auc"]
            .agg(["mean", "std", "count"])
            .reset_index()
            .rename(columns={"mean": "spc_auc_mean", "std": "spc_auc_std", "count": "n"})
        )
        method_summary["spc_auc_se"] = method_summary["spc_auc_std"] / np.sqrt(method_summary["n"].clip(lower=1))
        method_summary["spc_auc_ci_low"] = method_summary["spc_auc_mean"] - 1.96 * method_summary["spc_auc_se"]
        method_summary["spc_auc_ci_high"] = method_summary["spc_auc_mean"] + 1.96 * method_summary["spc_auc_se"]
        method_summary = _sort_spc_method_summary(method_summary, cfg)
    method_summary_path = out_dir / "spc_auc_method_summary.csv"
    write_csv(
        method_summary,
        method_summary_path,
        columns=[
            "method",
            "spc_auc_mean",
            "spc_auc_std",
            "n",
            "spc_auc_se",
            "spc_auc_ci_low",
            "spc_auc_ci_high",
        ],
    )

    # Pairwise stats (A - B) for all method pairs.
    pair_rows = []
    methods_sorted = sorted(summary_df["method"].unique().tolist())
    for i, ma in enumerate(methods_sorted):
        for mb in methods_sorted[i + 1 :]:
            a = summary_df[summary_df["method"] == ma][["subject_id", "spc_auc"]].rename(columns={"spc_auc": "a"})
            b = summary_df[summary_df["method"] == mb][["subject_id", "spc_auc"]].rename(columns={"spc_auc": "b"})
            m = a.merge(b, on="subject_id", how="inner")
            if len(m) < 5:
                continue
            diff = m["a"].values - m["b"].values
            try:
                t_stat, t_p = ttest_rel(m["a"].values, m["b"].values)
            except Exception:
                t_stat, t_p = np.nan, np.nan
            try:
                w_stat, w_p = wilcoxon(m["a"].values, m["b"].values)
            except Exception:
                w_stat, w_p = np.nan, np.nan
            dz = float(np.mean(diff) / (np.std(diff, ddof=1) + 1e-12))
            pair_rows.append(
                {
                    "method_A": ma,
                    "method_B": mb,
                    "n": int(len(m)),
                    "mean_diff_A_minus_B": float(np.mean(diff)),
                    "t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
                    "t_p": float(t_p) if np.isfinite(t_p) else np.nan,
                    "wilcoxon_stat": float(w_stat) if np.isfinite(w_stat) else np.nan,
                    "wilcoxon_p": float(w_p) if np.isfinite(w_p) else np.nan,
                    "dz": dz,
                }
            )

    pair_df = pd.DataFrame(
        pair_rows,
        columns=[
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
    )
    pair_path = out_dir / "spc_auc_pairwise.csv"
    write_csv(
        pair_df,
        pair_path,
        columns=[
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
    )

    logger.info("SPC detail saved: %s", detail_path)
    logger.info("SPC summary saved: %s", method_summary_path)

    definition_audit_path = out_dir / "spc_definition_audit.json"
    ranking_rule_path = out_dir / "spc_ranking_rule.json"
    convergence_path = out_dir / "spc_convergence_decision.json"
    to_json(_spc_definition_audit(cfg, detail_df=detail_df, summary_df=summary_df, method_summary=method_summary), definition_audit_path)
    to_json(_spc_ranking_rule(cfg, method_summary=method_summary), ranking_rule_path)
    to_json(_initial_spc_convergence_decision(cfg, method_summary=method_summary), convergence_path)
    logger.info("SPC definition audit saved: %s", definition_audit_path)
    logger.info("SPC ranking rule saved: %s", ranking_rule_path)
    logger.info("SPC convergence decision saved: %s", convergence_path)

    return {
        "spc_detail": detail_path,
        "spc_subject": summary_path,
        "spc_method_summary": method_summary_path,
        "spc_pairwise": pair_path,
        "spc_definition_audit": definition_audit_path,
        "spc_ranking_rule": ranking_rule_path,
        "spc_convergence_decision": convergence_path,
    }
