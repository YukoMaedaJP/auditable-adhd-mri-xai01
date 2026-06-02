from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# Avoid OpenMP shared-memory errors on restricted macOS/sandbox environments.
os.environ.setdefault("KMP_USE_SHM", "0")

import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from config import ExperimentConfig
from utils import ProgressHeartbeat, write_csv


def _load_image_classifier_for_saliency(model_ref: str | Path):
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


def _load_split_subjects(split_json: Path) -> dict[str, list[str]]:
    with split_json.open("r", encoding="utf-8") as f:
        d = json.load(f)
    return {"train": d["train_subjects"], "test": d["test_subjects"]}


def _normalize_map(arr: np.ndarray, mask: np.ndarray, sigma: float, pct_low: float, pct_high: float) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = gaussian_filter(arr, sigma=sigma)
    vals = arr[mask > 0]
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo = np.percentile(vals, pct_low)
    hi = np.percentile(vals, pct_high)
    arr = np.clip(arr, lo, hi)
    denom = (arr.max() - arr.min())
    if denom <= 1e-8:
        out = np.zeros_like(arr, dtype=np.float32)
    else:
        out = (arr - arr.min()) / denom
    return (out * mask).astype(np.float32)


def _rollout_from_attentions(
    attentions: Iterable[torch.Tensor],
    layer_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    attn_list = [a for a in attentions if a is not None]
    if len(attn_list) == 0:
        raise RuntimeError(
            "No attention tensors were returned by ViT. "
            "Load the model with attn_implementation='eager'."
        )
    batch_size = attn_list[0].shape[0]
    n_tokens = attn_list[0].shape[-1]
    device = attn_list[0].device
    eye = torch.eye(n_tokens, device=device).unsqueeze(0).expand(batch_size, -1, -1)
    joint = eye

    if layer_weights is None:
        layer_weights = torch.ones((batch_size, len(attn_list)), device=device)

    for layer_idx, attn in enumerate(attn_list):
        a = attn.mean(dim=1)  # [B, tokens, tokens]
        a = (a + eye) / 2.0
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        w = layer_weights[:, layer_idx].view(batch_size, 1, 1).to(device)
        a = w * a + (1.0 - w) * eye
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        joint = torch.bmm(a, joint)

    cls_to_patch = joint[:, 0, 1:]
    n_patch = int(np.sqrt(cls_to_patch.shape[-1]))
    map_2d = cls_to_patch.reshape(batch_size, 1, n_patch, n_patch)
    up = F.interpolate(map_2d, size=(224, 224), mode="bilinear", align_corners=False)
    return up[:, 0]


def _target_logit_batch(model, pixel_values: torch.Tensor, target_idx: int) -> torch.Tensor:
    out = model(pixel_values=pixel_values)
    return out.logits[:, target_idx]


def _vanilla_and_gradxinput(
    model, pixel_values: torch.Tensor, target_idx: int
) -> tuple[torch.Tensor, torch.Tensor]:
    x = pixel_values.clone().detach().requires_grad_(True)
    logit = _target_logit_batch(model, x, target_idx)
    grad = torch.autograd.grad(logit.sum(), x, retain_graph=False, create_graph=False)[0]
    vanilla = grad.abs().mean(dim=1)
    gradxinput = (grad * x).abs().mean(dim=1)
    return vanilla, gradxinput


def _integrated_gradients_batch(model, pixel_values: torch.Tensor, target_idx: int, steps: int) -> torch.Tensor:
    baseline = torch.zeros_like(pixel_values)
    grad_acc = torch.zeros_like(pixel_values)
    for alpha in torch.linspace(0.0, 1.0, steps + 1, device=pixel_values.device)[1:]:
        x = (baseline + alpha * (pixel_values - baseline)).detach().requires_grad_(True)
        logit = _target_logit_batch(model, x, target_idx)
        grad = torch.autograd.grad(logit.sum(), x, retain_graph=False, create_graph=False)[0]
        grad_acc = grad_acc + grad
    avg_grad = grad_acc / max(int(steps), 1)
    ig = (pixel_values - baseline) * avg_grad
    return ig.abs().mean(dim=1)


def _smoothgrad_batch(
    model,
    pixel_values: torch.Tensor,
    target_idx: int,
    samples: int,
    sigma: float,
    noise_generator: torch.Generator | None = None,
) -> torch.Tensor:
    grad_acc = torch.zeros_like(pixel_values)
    std = sigma * (pixel_values.detach().std().item() + 1e-6)
    for _ in range(samples):
        if noise_generator is None:
            noise = torch.randn_like(pixel_values) * std
        else:
            noise = torch.randn(
                pixel_values.shape,
                generator=noise_generator,
                device=pixel_values.device,
                dtype=pixel_values.dtype,
            ) * std
        x = (pixel_values + noise).detach().requires_grad_(True)
        logit = _target_logit_batch(model, x, target_idx)
        grad = torch.autograd.grad(logit.sum(), x, retain_graph=False, create_graph=False)[0]
        grad_acc = grad_acc + grad
    g = grad_acc / max(int(samples), 1)
    return g.abs().mean(dim=1)


def _attention_and_lwar_batch(
    model,
    pixel_values: torch.Tensor,
    target_idx: int,
    methods: list[str],
) -> dict[str, torch.Tensor]:
    outputs = model(pixel_values=pixel_values, output_attentions=True)
    if not outputs.attentions:
        raise RuntimeError("Attention tensors are unavailable. Load ViT with attn_implementation='eager'.")

    attn_list = [a for a in outputs.attentions if a is not None]
    if len(attn_list) == 0:
        raise RuntimeError("Attention tensors are unavailable. Load ViT with attn_implementation='eager'.")

    out: dict[str, torch.Tensor] = {}
    if "attention_rollout" in methods:
        out["attention_rollout"] = _rollout_from_attentions([a.detach() for a in attn_list]).detach()

    if "lwar" in methods:
        batch_size = pixel_values.shape[0]
        logit = outputs.logits[:, target_idx]
        grads = torch.autograd.grad(logit.sum(), tuple(attn_list), retain_graph=False, allow_unused=True)

        per_layer_weights: list[torch.Tensor] = []
        for g in grads:
            if g is None:
                per_layer_weights.append(torch.zeros(batch_size, device=pixel_values.device))
            else:
                per_layer_weights.append(torch.relu(g).mean(dim=(1, 2, 3)))

        layer_weights = torch.stack(per_layer_weights, dim=1)
        max_w = layer_weights.max(dim=1, keepdim=True).values
        normalized = torch.where(
            max_w > 0,
            layer_weights / max_w.clamp_min(1e-8),
            torch.ones_like(layer_weights),
        )
        out["lwar"] = _rollout_from_attentions(attn_list, layer_weights=normalized)

    return out


def _method_maps_batch(
    methods: list[str],
    model,
    pixel_values: torch.Tensor,
    cfg: ExperimentConfig,
    smoothgrad_seed: int | None = None,
) -> dict[str, torch.Tensor]:
    t = cfg.saliency.target_label_index
    out: dict[str, torch.Tensor] = {}

    if any(m in methods for m in ("vanilla", "gradxinput")):
        vanilla, gradxinput = _vanilla_and_gradxinput(model, pixel_values, t)
        if "vanilla" in methods:
            out["vanilla"] = vanilla
        if "gradxinput" in methods:
            out["gradxinput"] = gradxinput

    if "ig" in methods:
        out["ig"] = _integrated_gradients_batch(model, pixel_values, t, cfg.saliency.ig_steps)

    if "smoothgrad" in methods:
        generator = None
        if smoothgrad_seed is not None:
            generator = torch.Generator(device=pixel_values.device)
            generator.manual_seed(int(smoothgrad_seed))
        out["smoothgrad"] = _smoothgrad_batch(
            model,
            pixel_values,
            t,
            cfg.saliency.smoothgrad_samples,
            cfg.saliency.smoothgrad_sigma,
            noise_generator=generator,
        )

    if any(m in methods for m in ("attention_rollout", "lwar")):
        out.update(_attention_and_lwar_batch(model, pixel_values, t, methods))

    missing = [m for m in methods if m not in out]
    if missing:
        raise ValueError(f"Unknown or unsupported methods requested: {missing}")
    return out


def _is_valid_saliency_npz(path: Path, expected_n_slices: int, expected_slice_ids: list[str] | None = None) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path) as z:
            maps = z["maps"]
            if maps.ndim != 3:
                return False
            if int(maps.shape[0]) != int(expected_n_slices):
                return False
            if maps.shape[1] <= 0 or maps.shape[2] <= 0:
                return False
            finite_ratio = float(np.isfinite(maps).mean()) if maps.size > 0 else 0.0
            if finite_ratio < 0.999:
                return False
            if "slice_ids" not in z:
                return False
            slice_ids = z["slice_ids"]
            if int(len(slice_ids)) != int(expected_n_slices):
                return False
            if expected_slice_ids is not None:
                got = [str(x) for x in slice_ids.tolist()]
                if got != [str(x) for x in expected_slice_ids]:
                    return False
            return True
    except Exception:
        return False


def run_saliency(
    cfg: ExperimentConfig,
    slice_manifest_path: Path,
    split_json: Path,
    model_dir: Path,
    logger,
) -> Path:
    from transformers import AutoImageProcessor

    slice_df = pd.read_csv(slice_manifest_path)
    slice_df["subject_id"] = slice_df["subject_id"].astype(str)

    split = _load_split_subjects(split_json)
    if cfg.saliency.subject_scope == "test":
        subjects = set(split["test"])
    elif cfg.saliency.subject_scope == "train":
        subjects = set(split["train"])
    else:
        subjects = set(slice_df["subject_id"].astype(str).unique().tolist())

    work_df = slice_df[slice_df["subject_id"].astype(str).isin(subjects)].copy()
    work_df = work_df.sort_values(["subject_id", "slice_order"]).reset_index(drop=True)

    try:
        processor = AutoImageProcessor.from_pretrained(
            model_dir,
            use_fast=bool(cfg.training.image_processor_use_fast),
        )
    except TypeError:
        processor = AutoImageProcessor.from_pretrained(model_dir)
    model = _load_image_classifier_for_saliency(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    sal_dir = cfg.paths.output_root / "saliency"
    sal_dir.mkdir(parents=True, exist_ok=True)

    low, high = cfg.saliency.clip_percentiles
    batch_size = max(1, int(cfg.saliency.batch_size))
    index_rows: list[dict[str, object]] = []

    total_subjects = int(work_df["subject_id"].nunique())
    hb = ProgressHeartbeat(
        logger=logger,
        stage="saliency",
        total=max(total_subjects, 1),
        interval_seconds=cfg.runtime.log_heartbeat_seconds,
    )

    methods = list(cfg.saliency.methods)
    grouped = work_df.groupby("subject_id", sort=True)
    for subject_idx, (subject_id, sdf) in enumerate(tqdm(grouped, total=total_subjects, desc="Saliency"), start=1):
        slice_paths = sdf["png_path"].tolist()
        slice_ids = sdf["slice_id"].tolist()
        expected_n_slices = len(slice_paths)

        # Resume support (method-level): validate each method artifact and only
        # recompute missing/invalid methods for this subject.
        method_paths = {
            method: (sal_dir / method / f"{subject_id}.npz")
            for method in methods
        }
        valid_methods = {
            method
            for method, path in method_paths.items()
            if _is_valid_saliency_npz(path, expected_n_slices, expected_slice_ids=[str(x) for x in slice_ids])
        }
        pending_methods = [m for m in methods if m not in valid_methods]
        if len(pending_methods) == 0:
            for method, out_path in method_paths.items():
                index_rows.append(
                    {
                        "subject_id": str(subject_id),
                        "method": method,
                        "saliency_npz": str(out_path.resolve()),
                        "n_slices": expected_n_slices,
                    }
                )
            hb.maybe(subject_idx, extra="resume=skip")
            continue

        pil_images = [Image.open(p).convert("RGB") for p in slice_paths]
        gray_masks = [
            (np.array(Image.open(p).convert("L"), dtype=np.float32) > 0).astype(np.float32)
            for p in slice_paths
        ]

        enc = processor(images=pil_images, return_tensors="pt")
        per_method_maps: dict[str, list[np.ndarray]] = {m: [] for m in pending_methods}

        all_pv = enc["pixel_values"]
        for batch_start in range(0, all_pv.shape[0], batch_size):
            pv = all_pv[batch_start : batch_start + batch_size].to(device)
            masks = gray_masks[batch_start : batch_start + batch_size]

            smoothgrad_seed = None
            if cfg.saliency.smoothgrad_seed_offset is not None:
                smoothgrad_seed = int(cfg.seed + cfg.saliency.smoothgrad_seed_offset + subject_idx * 1000 + batch_start)
            batch_maps = _method_maps_batch(
                pending_methods,
                model,
                pv,
                cfg,
                smoothgrad_seed=smoothgrad_seed,
            )
            for method in pending_methods:
                sal_batch = batch_maps[method].detach().cpu().numpy()
                for j in range(sal_batch.shape[0]):
                    sal_np = _normalize_map(
                        sal_batch[j],
                        masks[j],
                        sigma=cfg.saliency.gaussian_sigma,
                        pct_low=float(low),
                        pct_high=float(high),
                    )
                    per_method_maps[method].append(sal_np)

        for method in pending_methods:
            maps = per_method_maps[method]
            method_dir = sal_dir / method
            method_dir.mkdir(parents=True, exist_ok=True)
            out_path = method_dir / f"{subject_id}.npz"
            np.savez_compressed(
                out_path,
                maps=np.stack(maps, axis=0).astype(np.float32),
                slice_ids=np.array(slice_ids),
                subject_id=str(subject_id),
            )
            index_rows.append(
                {
                    "subject_id": str(subject_id),
                    "method": method,
                    "saliency_npz": str(out_path.resolve()),
                    "n_slices": len(maps),
                }
            )
        for method in valid_methods:
            out_path = method_paths[method]
            index_rows.append(
                {
                    "subject_id": str(subject_id),
                    "method": method,
                    "saliency_npz": str(out_path.resolve()),
                    "n_slices": expected_n_slices,
                }
            )
        hb.maybe(subject_idx)

    idx_path = sal_dir / "saliency_index.csv"
    write_csv(
        pd.DataFrame(index_rows),
        idx_path,
        columns=["subject_id", "method", "saliency_npz", "n_slices"],
    )
    logger.info("Saliency index saved: %s", idx_path)
    return idx_path
