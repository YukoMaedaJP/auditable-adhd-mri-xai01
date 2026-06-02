from __future__ import annotations

import os
import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Avoid OpenMP shared-memory errors on restricted macOS/sandbox environments.
os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from config import ExperimentConfig
from utils import ProgressHeartbeat, to_json, write_csv


def _load_image_processor(model_ref: str | Path, *, use_fast: bool = False):
    from transformers import AutoImageProcessor, ViTImageProcessor

    def _load(local_files_only: bool):
        kwargs: dict[str, object] = {"local_files_only": local_files_only, "use_fast": bool(use_fast)}
        try:
            return AutoImageProcessor.from_pretrained(model_ref, **kwargs)
        except TypeError:
            # Compatibility path for older Transformers that do not support use_fast kwarg.
            kwargs.pop("use_fast", None)
            return AutoImageProcessor.from_pretrained(model_ref, **kwargs)

    # Prefer fully offline loading when cache is available.
    try:
        return _load(local_files_only=True)
    except Exception as local_exc:
        try:
            return _load(local_files_only=False)
        except Exception as remote_exc:
            # Fallback for ViT base when processor metadata is unavailable offline.
            if str(model_ref) == "google/vit-base-patch16-224-in21k":
                return ViTImageProcessor(
                    do_resize=True,
                    size={"height": 224, "width": 224},
                    resample=2,
                    do_rescale=True,
                    rescale_factor=1.0 / 255.0,
                    do_normalize=True,
                    image_mean=[0.5, 0.5, 0.5],
                    image_std=[0.5, 0.5, 0.5],
                )
            raise RuntimeError(
                "Failed to load image processor. Run `python scripts/preflight_check.py --config ...` "
                "and ensure HuggingFace cache/network is available."
            ) from remote_exc


def _load_hf_image_classifier(model_ref: str | Path, **kwargs):
    from transformers import AutoModelForImageClassification

    # Prefer fully offline loading when cache is available.
    try:
        return AutoModelForImageClassification.from_pretrained(
            model_ref,
            attn_implementation="eager",
            local_files_only=True,
            **kwargs,
        )
    except (TypeError, ValueError, OSError):
        try:
            return AutoModelForImageClassification.from_pretrained(
                model_ref,
                attn_implementation="eager",
                **kwargs,
            )
        except (TypeError, ValueError):
            # Older Transformers may not support attn_implementation.
            return AutoModelForImageClassification.from_pretrained(model_ref, **kwargs)


def _load_vit_for_classification(model_ref: str | Path):
    # Load a fine-tuned/local checkpoint with the same compatibility path used for base models.
    return _load_hf_image_classifier(model_ref)


@dataclass
class SubjectSplit:
    train_subjects: list[str]
    test_subjects: list[str]


class SliceDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        image = Image.open(row["png_path"]).convert("RGB")
        return {
            "image": image,
            "label": int(row["label"]),
            "subject_id": str(row["subject_id"]),
            "slice_id": str(row["slice_id"]),
        }


def _repeat_seed(cfg: ExperimentConfig, repeat_idx: int) -> int:
    repeat_seeds = list(getattr(cfg.training, "split_repeat_seeds", []) or [])
    if 0 <= int(repeat_idx) < len(repeat_seeds):
        return int(repeat_seeds[int(repeat_idx)])
    return int(cfg.seed + 1000 * repeat_idx)


def _resolve_site_column(df: pd.DataFrame, cfg: ExperimentConfig) -> str | None:
    strat_cols = [str(c) for c in list(getattr(cfg.training, "split_stratify_columns", []) or []) if str(c).strip()]
    preferred = [c for c in strat_cols if c not in {"label", "subject_id"}]
    if "site_collapsed" in preferred and "site_collapsed" in df.columns:
        return "site_collapsed"
    if "site" in preferred and "site" in df.columns:
        return "site"
    if "site_collapsed" in df.columns:
        return "site_collapsed"
    if "site" in df.columns:
        return "site"
    return None


def _sample_site_label(
    *,
    label_df: pd.DataFrame,
    test_n: int,
    rng: np.random.Generator,
    site_col: str,
) -> list[str]:
    if len(label_df) < test_n:
        raise ValueError(f"Not enough subjects for requested split. available={len(label_df)}, required={test_n}")
    if test_n <= 0:
        return []

    grouped = label_df.groupby(site_col, sort=True)
    site_sizes = {str(site): int(len(gdf)) for site, gdf in grouped}
    total = max(sum(site_sizes.values()), 1)

    raw_alloc = {site: (size / total) * test_n for site, size in site_sizes.items()}
    alloc = {site: int(np.floor(v)) for site, v in raw_alloc.items()}
    remaining = int(test_n - sum(alloc.values()))
    frac_order = sorted(
        site_sizes.keys(),
        key=lambda s: (raw_alloc[s] - alloc[s], site_sizes[s]),
        reverse=True,
    )
    for site in frac_order:
        if remaining <= 0:
            break
        if alloc[site] < site_sizes[site]:
            alloc[site] += 1
            remaining -= 1

    if remaining > 0:
        # Fill from sites with remaining capacity.
        for site in sorted(site_sizes.keys(), key=lambda s: site_sizes[s] - alloc[s], reverse=True):
            while remaining > 0 and alloc[site] < site_sizes[site]:
                alloc[site] += 1
                remaining -= 1
            if remaining <= 0:
                break

    selected: list[str] = []
    for site, n_site in alloc.items():
        if n_site <= 0:
            continue
        candidates = label_df[label_df[site_col].astype(str) == str(site)]["subject_id"].astype(str).tolist()
        picked = rng.choice(candidates, size=n_site, replace=False).tolist()
        selected.extend([str(x) for x in picked])
    return sorted(set(selected))


def _make_split(subject_manifest: pd.DataFrame, cfg: ExperimentConfig, *, repeat_idx: int = 0) -> SubjectSplit:
    rng = np.random.default_rng(_repeat_seed(cfg, repeat_idx))
    df = subject_manifest.copy()
    df["subject_id"] = df["subject_id"].astype(str)
    strategy = str(cfg.training.split_strategy).strip().lower()

    adhd_df = df[df["label"] == 1].copy()
    td_df = df[df["label"] == 0].copy()
    if len(adhd_df) < cfg.training.test_adhd_n or len(td_df) < cfg.training.test_td_n:
        raise ValueError(
            f"Not enough subjects for requested test split: ADHD={len(adhd_df)}, TD={len(td_df)}"
        )

    if strategy in {"site_label", "site_label_stratified"}:
        site_col = _resolve_site_column(df, cfg)
        if site_col is None:
            raise ValueError("split_strategy=site_label requires site_collapsed or site column in manifest")
        test_adhd = _sample_site_label(label_df=adhd_df, test_n=cfg.training.test_adhd_n, rng=rng, site_col=site_col)
        test_td = _sample_site_label(label_df=td_df, test_n=cfg.training.test_td_n, rng=rng, site_col=site_col)
    else:
        adhd = adhd_df["subject_id"].astype(str).tolist()
        td = td_df["subject_id"].astype(str).tolist()
        test_adhd = rng.choice(adhd, size=cfg.training.test_adhd_n, replace=False).tolist()
        test_td = rng.choice(td, size=cfg.training.test_td_n, replace=False).tolist()

    test_subjects = sorted([str(x) for x in (test_adhd + test_td)])
    test_set = set(test_subjects)
    train_subjects = sorted([sid for sid in df["subject_id"].astype(str).tolist() if sid not in test_set])
    return SubjectSplit(train_subjects=train_subjects, test_subjects=test_subjects)


def create_subject_split(cfg: ExperimentConfig, subject_manifest_path: Path, logger) -> Path:
    subjects = pd.read_csv(subject_manifest_path)
    repeats = max(1, int(cfg.training.split_repeats))
    split_entries: list[dict[str, object]] = []
    for repeat_idx in range(repeats):
        split_rep = _make_split(subjects, cfg, repeat_idx=repeat_idx)
        split_entries.append(
            {
                "repeat_idx": int(repeat_idx),
                "seed": int(_repeat_seed(cfg, repeat_idx)),
                "train_subjects": split_rep.train_subjects,
                "test_subjects": split_rep.test_subjects,
                "train_n": int(len(split_rep.train_subjects)),
                "test_n": int(len(split_rep.test_subjects)),
            }
        )

    chosen_idx = int(min(max(cfg.training.split_repeat_index, 0), repeats - 1))
    split = SubjectSplit(
        train_subjects=list(split_entries[chosen_idx]["train_subjects"]),  # type: ignore[arg-type]
        test_subjects=list(split_entries[chosen_idx]["test_subjects"]),  # type: ignore[arg-type]
    )

    out_dir = cfg.paths.output_root / "split"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "subject_split.json"
    payload = {
        "seed": int(cfg.seed),
        "split_strategy": str(cfg.training.split_strategy),
        "split_repeats": int(repeats),
        "split_repeat_index": int(chosen_idx),
        "split_repeat_seeds": [int(x) for x in list(getattr(cfg.training, "split_repeat_seeds", []) or [])],
        "split_stratify_columns": [str(x) for x in list(getattr(cfg.training, "split_stratify_columns", []) or [])],
        "train_subjects": split.train_subjects,
        "test_subjects": split.test_subjects,
        "train_n": len(split.train_subjects),
        "test_n": len(split.test_subjects),
        "test_adhd_n": cfg.training.test_adhd_n,
        "test_td_n": cfg.training.test_td_n,
        "repeats": split_entries,
    }
    to_json(payload, out_json)

    audit_rows = []
    site_col = "site_collapsed" if "site_collapsed" in subjects.columns else ("site" if "site" in subjects.columns else None)
    for entry in split_entries:
        test_set = set(str(x) for x in entry["test_subjects"])  # type: ignore[index]
        rep_df = subjects[subjects["subject_id"].astype(str).isin(test_set)].copy()
        if site_col is None:
            counts = (
                rep_df.groupby("label", dropna=False)
                .size()
                .reset_index(name="n")
                .assign(site="NA")
            )
        else:
            counts = rep_df.groupby([site_col, "label"], dropna=False).size().reset_index(name="n")
            counts = counts.rename(columns={site_col: "site"})
        for _, row in counts.iterrows():
            audit_rows.append(
                {
                    "repeat_idx": int(entry["repeat_idx"]),
                    "seed": int(entry["seed"]),
                    "site": str(row["site"]),
                    "label": int(row["label"]),
                    "n": int(row["n"]),
                }
            )
    write_csv(
        pd.DataFrame(audit_rows),
        out_dir / "split_audit.csv",
        columns=["repeat_idx", "seed", "site", "label", "n"],
    )
    to_json(
        {
            "generated_at_utc": pd.Timestamp.utcnow().isoformat(),
            "split_strategy": str(cfg.training.split_strategy),
            "split_repeats": int(repeats),
            "split_repeat_index": int(chosen_idx),
            "split_repeat_seeds": [int(x) for x in list(getattr(cfg.training, "split_repeat_seeds", []) or [])],
            "split_stratify_columns": [str(x) for x in list(getattr(cfg.training, "split_stratify_columns", []) or [])],
            "audit_csv": str((out_dir / "split_audit.csv").resolve()),
            "subject_split_json": str(out_json.resolve()),
        },
        out_dir / "split_audit.json",
    )
    logger.info("Split saved: %s", out_json)
    return out_json


def _load_split(split_json: Path, *, repeat_index: int = 0) -> SubjectSplit:
    import json

    with split_json.open("r", encoding="utf-8") as f:
        d = json.load(f)
    reps = d.get("repeats")
    if isinstance(reps, list) and len(reps) > 0:
        idx = int(min(max(repeat_index, 0), len(reps) - 1))
        chosen = reps[idx]
        return SubjectSplit(
            train_subjects=[str(x) for x in chosen["train_subjects"]],
            test_subjects=[str(x) for x in chosen["test_subjects"]],
        )
    return SubjectSplit(train_subjects=d["train_subjects"], test_subjects=d["test_subjects"])


def _collate_fn(processor):
    def _inner(batch):
        images = [b["image"] for b in batch]
        labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        enc = processor(images=images, return_tensors="pt")
        enc["labels"] = labels
        enc["subject_id"] = [b["subject_id"] for b in batch]
        enc["slice_id"] = [b["slice_id"] for b in batch]
        return enc

    return _inner


def _resolve_num_workers(requested: int) -> int:
    if requested <= 0:
        return 0
    try:
        start_method = mp.get_start_method(allow_none=False)
    except RuntimeError:
        start_method = None
    if start_method in {"spawn", "forkserver"}:
        return 0
    return requested


def train_vit(cfg: ExperimentConfig, slice_manifest_path: Path, split_json: Path, logger) -> Path:
    slice_df = pd.read_csv(slice_manifest_path)
    split = _load_split(split_json, repeat_index=cfg.training.split_repeat_index)

    train_df = slice_df[slice_df["subject_id"].astype(str).isin(split.train_subjects)].copy()
    test_df = slice_df[slice_df["subject_id"].astype(str).isin(split.test_subjects)].copy()

    processor = _load_image_processor(
        cfg.training.model_name,
        use_fast=bool(cfg.training.image_processor_use_fast),
    )
    model = _load_hf_image_classifier(
        cfg.training.model_name,
        num_labels=2,
        ignore_mismatched_sizes=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    effective_workers = _resolve_num_workers(cfg.training.num_workers)
    if effective_workers != cfg.training.num_workers:
        logger.warning(
            "num_workers=%d is incompatible with multiprocessing start method; using num_workers=0",
            cfg.training.num_workers,
        )

    train_loader = DataLoader(
        SliceDataset(train_df),
        batch_size=cfg.training.train_batch_size,
        shuffle=True,
        num_workers=effective_workers,
        collate_fn=_collate_fn(processor),
        pin_memory=torch.cuda.is_available(),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )

    amp_enabled = torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    train_logs = []

    model_dir = cfg.paths.output_root / "models" / "vit_adhd"
    model_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    best_epoch = 0

    for epoch in range(cfg.training.epochs):
        model.train()
        running_loss = 0.0
        n_items = 0

        epoch_total_steps = len(train_loader)
        hb = ProgressHeartbeat(
            logger=logger,
            stage=f"train epoch {epoch + 1}/{cfg.training.epochs}",
            total=max(epoch_total_steps, 1),
            interval_seconds=cfg.runtime.log_heartbeat_seconds,
        )

        pbar = tqdm(train_loader, desc=f"Train epoch {epoch + 1}/{cfg.training.epochs}")
        for step, batch in enumerate(pbar, start=1):
            labels = batch.pop("labels").to(device)
            batch.pop("subject_id")
            batch.pop("slice_id")
            pixel_values = batch["pixel_values"].to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=amp_enabled):
                out = model(pixel_values=pixel_values, labels=labels)
                loss = out.loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = labels.shape[0]
            running_loss += float(loss.item()) * bs
            n_items += bs
            pbar.set_postfix(loss=float(loss.item()))
            hb.maybe(step, extra=f"last_loss={float(loss.item()):.4f}")

        epoch_loss = running_loss / max(1, n_items)
        train_logs.append({"epoch": epoch + 1, "train_loss": epoch_loss})
        logger.info("Epoch %d train_loss=%.6f", epoch + 1, epoch_loss)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_epoch = epoch + 1
            model.save_pretrained(model_dir)
            processor.save_pretrained(model_dir)

    pd.DataFrame(train_logs).to_csv(model_dir / "train_log.csv", index=False)
    to_json({"best_epoch": best_epoch, "best_train_loss": best_loss}, model_dir / "train_summary.json")

    # Evaluate once with best checkpoint.
    metrics, _, _ = evaluate_subject_level(
        cfg=cfg,
        model_dir=model_dir,
        slice_manifest_df=test_df,
        output_prefix="test",
    )
    to_json(metrics, model_dir / "test_metrics.json")
    logger.info("Saved trained model: %s", model_dir)
    return model_dir


def _predict_slice_logits(
    model,
    processor,
    df: pd.DataFrame,
    batch_size: int,
    num_workers: int,
) -> pd.DataFrame:
    ds = SliceDataset(df)
    effective_workers = _resolve_num_workers(num_workers)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=effective_workers,
        collate_fn=_collate_fn(processor),
        pin_memory=torch.cuda.is_available(),
    )

    device = next(model.parameters()).device
    rows: list[dict[str, object]] = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predict"):
            labels = batch.pop("labels")
            subject_ids = batch.pop("subject_id")
            slice_ids = batch.pop("slice_id")
            pixel_values = batch["pixel_values"].to(device)
            logits = model(pixel_values=pixel_values).logits.detach().cpu().numpy()
            probs = F.softmax(torch.from_numpy(logits), dim=-1).numpy()

            for i in range(len(subject_ids)):
                rows.append(
                    {
                        "subject_id": str(subject_ids[i]),
                        "slice_id": str(slice_ids[i]),
                        "label": int(labels[i].item()),
                        "logit_0": float(logits[i, 0]),
                        "logit_1": float(logits[i, 1]),
                        "prob_0": float(probs[i, 0]),
                        "prob_1": float(probs[i, 1]),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "subject_id",
            "slice_id",
            "label",
            "logit_0",
            "logit_1",
            "prob_0",
            "prob_1",
        ],
    )


def evaluate_subject_level(
    cfg: ExperimentConfig,
    model_dir: Path,
    slice_manifest_df: pd.DataFrame,
    output_prefix: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    processor = _load_image_processor(
        model_dir,
        use_fast=bool(cfg.training.image_processor_use_fast),
    )
    model = _load_vit_for_classification(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    slice_pred = _predict_slice_logits(
        model=model,
        processor=processor,
        df=slice_manifest_df,
        batch_size=cfg.training.eval_batch_size,
        num_workers=cfg.training.num_workers,
    )

    if slice_pred.empty:
        subj = pd.DataFrame(
            columns=["subject_id", "label", "logit_0", "logit_1", "prob_0", "prob_1", "pred"]
        )
        metrics = {
            "n_subjects": 0,
            "accuracy": np.nan,
            "f1": np.nan,
            "auroc": np.nan,
        }
    else:
        subj = (
            slice_pred.groupby("subject_id", as_index=False)
            .agg(
                label=("label", "first"),
                logit_0=("logit_0", "mean"),
                logit_1=("logit_1", "mean"),
                prob_0=("prob_0", "mean"),
                prob_1=("prob_1", "mean"),
            )
            .reset_index(drop=True)
        )
        subj["pred"] = (subj["logit_1"] > subj["logit_0"]).astype(int)

        y_true = subj["label"].values
        y_pred = subj["pred"].values
        y_score = subj["prob_1"].values

        metrics = {
            "n_subjects": int(len(subj)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred)),
            "auroc": np.nan,
        }
        if len(np.unique(y_true)) > 1:
            metrics["auroc"] = float(roc_auc_score(y_true, y_score))

    eval_dir = cfg.paths.output_root / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        slice_pred,
        eval_dir / f"{output_prefix}_slice_predictions.csv",
        columns=["subject_id", "slice_id", "label", "logit_0", "logit_1", "prob_0", "prob_1"],
    )
    write_csv(
        subj,
        eval_dir / f"{output_prefix}_subject_predictions.csv",
        columns=["subject_id", "label", "logit_0", "logit_1", "prob_0", "prob_1", "pred"],
    )
    to_json(metrics, eval_dir / f"{output_prefix}_metrics.json")

    return metrics, slice_pred, subj


def evaluate_train_test(cfg: ExperimentConfig, slice_manifest_path: Path, split_json: Path, model_dir: Path, logger) -> None:
    slice_df = pd.read_csv(slice_manifest_path)
    split = _load_split(split_json, repeat_index=cfg.training.split_repeat_index)

    train_df = slice_df[slice_df["subject_id"].astype(str).isin(split.train_subjects)].copy()
    test_df = slice_df[slice_df["subject_id"].astype(str).isin(split.test_subjects)].copy()

    train_metrics, _, _ = evaluate_subject_level(
        cfg=cfg,
        model_dir=model_dir,
        slice_manifest_df=train_df,
        output_prefix="train",
    )
    test_metrics, _, _ = evaluate_subject_level(
        cfg=cfg,
        model_dir=model_dir,
        slice_manifest_df=test_df,
        output_prefix="test",
    )

    logger.info("Train metrics: %s", train_metrics)
    logger.info("Test metrics: %s", test_metrics)
