from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets
from skimage.transform import resize
from tqdm import tqdm

from config import ExperimentConfig
from utils import ProgressHeartbeat, write_csv


def _find_bbox(mask_3d: np.ndarray) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    coords = np.argwhere(mask_3d > 0)
    if coords.size == 0:
        shape = mask_3d.shape
        return ((0, shape[0] - 1), (0, shape[1] - 1), (0, shape[2] - 1))
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    return ((int(mins[0]), int(maxs[0])), (int(mins[1]), int(maxs[1])), (int(mins[2]), int(maxs[2])))


def _relative_index(start: int, end: int, rel: float) -> int:
    rel = float(np.clip(rel, 0.0, 1.0))
    return int(round(start + rel * (end - start)))


def _extract_plane(arr: np.ndarray, axis: str, idx: int) -> np.ndarray:
    if axis == "x":
        return arr[idx, :, :]
    if axis == "y":
        return arr[:, idx, :]
    if axis == "z":
        return arr[:, :, idx]
    raise ValueError(f"Unknown axis: {axis}")


def _crop_plane_by_bbox(plane: np.ndarray, bbox: tuple[tuple[int, int], tuple[int, int], tuple[int, int]], axis: str) -> np.ndarray:
    (x0, x1), (y0, y1), (z0, z1) = bbox
    if axis == "x":
        return plane[y0 : y1 + 1, z0 : z1 + 1]
    if axis == "y":
        return plane[x0 : x1 + 1, z0 : z1 + 1]
    if axis == "z":
        return plane[x0 : x1 + 1, y0 : y1 + 1]
    raise ValueError(f"Unknown axis: {axis}")


def _resize_labels(plane: np.ndarray, image_size: int) -> np.ndarray:
    out = resize(
        plane,
        (image_size, image_size),
        order=0,
        mode="constant",
        cval=0,
        preserve_range=True,
        anti_aliasing=False,
    )
    return np.rint(out).astype(np.int32)


def _load_local_labels(path: Path) -> dict[int, str]:
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        if {"index", "label"}.issubset(df.columns):
            return {int(r["index"]): str(r["label"]) for _, r in df.iterrows()}
        if {"id", "label"}.issubset(df.columns):
            return {int(r["id"]): str(r["label"]) for _, r in df.iterrows()}
        raise ValueError(f"Unsupported labels CSV format: {path}")

    labels: dict[int, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            labels[i] = line.strip()
    return labels


def _load_atlas(cfg: ExperimentConfig, logger) -> tuple[np.ndarray, dict[int, str], str]:
    if cfg.paths.atlas_nifti_path is not None:
        atlas_img = nib.load(str(cfg.paths.atlas_nifti_path))
        atlas_data = atlas_img.get_fdata().astype(np.int32)
        if cfg.paths.atlas_labels_path is not None:
            labels = _load_local_labels(cfg.paths.atlas_labels_path)
        else:
            uniq = sorted(int(x) for x in np.unique(atlas_data) if int(x) > 0)
            labels = {i: f"ROI_{i}" for i in uniq}
        return atlas_data, labels, str(cfg.paths.atlas_nifti_path)

    atlas = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", symmetric_split=False)
    maps_obj = atlas.maps
    if isinstance(maps_obj, (str, os.PathLike, Path)):
        atlas_img = nib.load(str(maps_obj))
        atlas_source = str(Path(maps_obj))
    else:
        atlas_img = maps_obj
        atlas_source = "nilearn:harvard_oxford:cort-maxprob-thr25-1mm"
    atlas_data = np.asarray(atlas_img.get_fdata(), dtype=np.int32)
    labels = {i: str(lbl) for i, lbl in enumerate(atlas.labels)}
    return atlas_data, labels, atlas_source


def build_atlas_slices(cfg: ExperimentConfig, logger) -> Path:
    atlas_data, labels_map, atlas_source = _load_atlas(cfg, logger)

    if cfg.paths.mni_template_path is not None:
        ref_img = nib.load(str(cfg.paths.mni_template_path))
        ref_data = ref_img.get_fdata()
        ref_mask = ref_data > 0
    else:
        ref_mask = atlas_data > 0

    bbox = _find_bbox(ref_mask)

    slices: list[np.ndarray] = []
    slice_info_rows: list[dict[str, object]] = []

    for axis in ("x", "y", "z"):
        positions = cfg.preprocess.slice_positions[axis]
        axis_start, axis_end = ({"x": bbox[0], "y": bbox[1], "z": bbox[2]})[axis]
        for i, rel in enumerate(positions):
            idx = _relative_index(axis_start, axis_end, rel)
            plane = _extract_plane(atlas_data, axis, idx)
            crop = _crop_plane_by_bbox(plane, bbox, axis)
            rs = _resize_labels(crop, cfg.preprocess.image_size)
            slices.append(rs)
            slice_info_rows.append(
                {
                    "slice_id": f"{axis}_{i:02d}",
                    "axis": axis,
                    "slice_rank": i,
                    "rel_position": rel,
                    "voxel_index": idx,
                }
            )

    atlas_slices = np.stack(slices, axis=0).astype(np.int32)
    roi_ids = sorted(int(x) for x in np.unique(atlas_slices) if int(x) > 0)
    roi_labels = {rid: labels_map.get(rid, f"ROI_{rid}") for rid in roi_ids}

    out_dir = cfg.paths.output_root / "atlas"
    out_dir.mkdir(parents=True, exist_ok=True)

    out_npz = out_dir / "atlas_slices.npz"
    np.savez_compressed(
        out_npz,
        atlas_slices=atlas_slices,
        roi_ids=np.array(roi_ids, dtype=np.int32),
    )

    write_csv(
        pd.DataFrame(slice_info_rows),
        out_dir / "atlas_slice_info.csv",
        columns=["slice_id", "axis", "slice_rank", "rel_position", "voxel_index"],
    )
    write_csv(
        pd.DataFrame([{"roi_id": rid, "roi_label": roi_labels[rid]} for rid in roi_ids]),
        out_dir / "roi_labels.csv",
        columns=["roi_id", "roi_label"],
    )

    (out_dir / "atlas_source.txt").write_text(atlas_source + "\n", encoding="utf-8")

    logger.info("Atlas slices saved: %s (n_roi=%d)", out_npz, len(roi_ids))
    return out_npz


def project_saliency_to_roi(
    cfg: ExperimentConfig,
    slice_manifest_path: Path,
    saliency_index_path: Path,
    atlas_slices_path: Path,
    logger,
) -> Path:
    slice_df = pd.read_csv(slice_manifest_path)
    slice_df["subject_id"] = slice_df["subject_id"].astype(str)
    subj_info = (
        slice_df.groupby("subject_id", as_index=False)
        .agg(label=("label", "first"), site=("site", "first"))
        .reset_index(drop=True)
    )

    idx_df = pd.read_csv(saliency_index_path)
    idx_df["subject_id"] = idx_df["subject_id"].astype(str)
    atlas_npz = np.load(atlas_slices_path)
    atlas_slices = atlas_npz["atlas_slices"]
    roi_ids = [int(x) for x in atlas_npz["roi_ids"].tolist()]

    roi_labels_df = pd.read_csv(cfg.paths.output_root / "atlas" / "roi_labels.csv")
    roi_label_map = {int(r["roi_id"]): str(r["roi_label"]) for _, r in roi_labels_df.iterrows()}

    rows: list[dict[str, object]] = []
    total_items = len(idx_df)
    hb = ProgressHeartbeat(
        logger=logger,
        stage="roi-projection",
        total=max(total_items, 1),
        interval_seconds=cfg.runtime.log_heartbeat_seconds,
    )

    for i, (_, r) in enumerate(tqdm(idx_df.iterrows(), total=total_items, desc="ROI projection"), start=1):
        sid = str(r["subject_id"])
        method = str(r["method"])
        npz_path = Path(r["saliency_npz"])

        item = np.load(npz_path)
        maps = item["maps"]

        if maps.shape[0] != atlas_slices.shape[0]:
            raise ValueError(
                f"Slice count mismatch for {npz_path}: maps={maps.shape[0]} atlas={atlas_slices.shape[0]}"
            )

        for roi_id in roi_ids:
            vals = []
            for s in range(maps.shape[0]):
                m = atlas_slices[s] == roi_id
                if np.any(m):
                    vals.append(float(maps[s][m].mean()))
            score = float(np.mean(vals)) if vals else np.nan
            rows.append(
                {
                    "subject_id": sid,
                    "method": method,
                    "roi_id": int(roi_id),
                    "roi_label": roi_label_map.get(int(roi_id), f"ROI_{roi_id}"),
                    "roi_score": score,
                }
            )
        hb.maybe(i)

    roi_cols = ["subject_id", "method", "roi_id", "roi_label", "roi_score"]
    roi_df = pd.DataFrame(rows, columns=roi_cols)
    if roi_df.empty:
        roi_df["label"] = pd.Series(dtype="float64")
        roi_df["site"] = pd.Series(dtype="object")
    else:
        roi_df = roi_df.merge(subj_info, on="subject_id", how="left")

    out_dir = cfg.paths.output_root / "roi"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "roi_scores_long.csv"
    write_csv(
        roi_df,
        out_path,
        columns=["subject_id", "method", "roi_id", "roi_label", "roi_score", "label", "site"],
    )
    logger.info("ROI score table saved: %s (rows=%d)", out_path, len(roi_df))
    return out_path
