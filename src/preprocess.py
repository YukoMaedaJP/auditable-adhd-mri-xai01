from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_erosion, gaussian_filter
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


def _normalize_to_uint8(
    img: np.ndarray,
    *,
    mask: np.ndarray | None,
    mode: str,
    zscore_clip_std: float,
) -> np.ndarray:
    img = np.nan_to_num(img.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        valid = img[np.asarray(mask, dtype=bool)]
    else:
        valid = img[img > 0]
    nonzero = valid[valid > 0]
    if nonzero.size == 0:
        return np.zeros_like(img, dtype=np.uint8)

    mode_l = str(mode).lower().strip()
    if mode_l == "zscore_clip":
        mu = float(nonzero.mean())
        sigma = float(nonzero.std(ddof=0))
        sigma = max(sigma, 1e-6)
        z = (img - mu) / sigma
        c = max(float(zscore_clip_std), 1e-6)
        z = np.clip(z, -c, c)
        img = (z + c) / (2.0 * c)
    else:
        lo = np.percentile(nonzero, 1.0)
        hi = np.percentile(nonzero, 99.0)
        img = np.clip(img, lo, hi)
        denom = (img.max() - img.min())
        if denom <= 1e-8:
            return np.zeros_like(img, dtype=np.uint8)
        img = (img - img.min()) / denom

    img = np.clip(img, 0.0, 1.0)
    if mask is not None:
        img = img * np.asarray(mask, dtype=np.float32)
    return (img * 255.0).astype(np.uint8)


def _run_fsl_if_requested(in_nii: Path, cfg: ExperimentConfig, work_dir: Path) -> Path:
    if not cfg.preprocess.use_fsl:
        return in_nii

    if cfg.paths.mni_template_path is None:
        raise ValueError("preprocess.use_fsl=true requires paths.mni_template_path")

    bet_out = work_dir / "bet_brain"
    bet_cmd = [
        cfg.preprocess.fsl_bet_cmd,
        str(in_nii),
        str(bet_out),
        "-f",
        str(cfg.preprocess.fsl_bet_frac),
        "-R",
    ]
    subprocess.run(bet_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    in_brain = bet_out.with_suffix("")
    in_brain_nii = Path(str(in_brain) + ".nii.gz")
    if not in_brain_nii.exists():
        # Some BET versions keep exact output naming when extension provided.
        if bet_out.with_suffix(".nii.gz").exists():
            in_brain_nii = bet_out.with_suffix(".nii.gz")
        else:
            raise FileNotFoundError(f"BET output not found for {in_nii}")

    out_reg = work_dir / "registered.nii.gz"
    flirt_cmd = [
        cfg.preprocess.fsl_flirt_cmd,
        "-in",
        str(in_brain_nii),
        "-ref",
        str(cfg.paths.mni_template_path),
        "-out",
        str(out_reg),
        "-dof",
        "12",
    ]
    subprocess.run(flirt_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out_reg


def _load_volume(image_path: Path, cfg: ExperimentConfig) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="sal2510_pre_") as td:
        tmp_dir = Path(td)
        run_path = _run_fsl_if_requested(image_path, cfg, tmp_dir)
        img = nib.load(str(run_path))
        img = nib.as_closest_canonical(img)
        data = img.get_fdata(dtype=np.float32)
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    data[data < 0] = 0
    sigma = float(getattr(cfg.preprocess, "smoothing_sigma", 0.0))
    if sigma > 0:
        data = gaussian_filter(data, sigma=sigma)
    return data


def _resize_plane(plane: np.ndarray, image_size: int, order: int = 1) -> np.ndarray:
    return resize(
        plane,
        (image_size, image_size),
        order=order,
        mode="constant",
        cval=0,
        preserve_range=True,
        anti_aliasing=(order != 0),
    ).astype(np.float32)


def preprocess_subject(
    subject_row: pd.Series,
    cfg: ExperimentConfig,
    png_dir: Path,
    npz_dir: Path,
) -> list[dict[str, object]]:
    image_path = Path(subject_row["image_path"])
    subject_id = str(subject_row["subject_id"])
    label = int(subject_row["label"])
    site = str(subject_row["site_collapsed"])

    vol = _load_volume(image_path, cfg)
    mask = vol > 0
    erosion_iters = int(max(getattr(cfg.preprocess, "mask_erosion_iters", 0), 0))
    if erosion_iters > 0:
        eroded = binary_erosion(mask, iterations=erosion_iters)
        if np.any(eroded):
            mask = eroded
    bbox = _find_bbox(mask)

    subject_png_dir = png_dir / subject_id
    subject_png_dir.mkdir(parents=True, exist_ok=True)
    subject_npz_path = npz_dir / f"{subject_id}.npz"

    planes_u8: list[np.ndarray] = []
    planes_mask: list[np.ndarray] = []
    slice_records: list[dict[str, object]] = []

    for axis in ("x", "y", "z"):
        positions = cfg.preprocess.slice_positions[axis]
        axis_start, axis_end = ({"x": bbox[0], "y": bbox[1], "z": bbox[2]})[axis]
        for i, rel in enumerate(positions):
            idx = _relative_index(axis_start, axis_end, rel)
            plane = _extract_plane(vol, axis, idx)
            plane_m = _extract_plane(mask.astype(np.uint8), axis, idx)

            crop = _crop_plane_by_bbox(plane, bbox, axis)
            crop_m = _crop_plane_by_bbox(plane_m, bbox, axis)

            crop_rs = _resize_plane(crop, cfg.preprocess.image_size, order=1)
            mask_rs = _resize_plane(crop_m, cfg.preprocess.image_size, order=0) > 0.5
            u8 = _normalize_to_uint8(
                crop_rs,
                mask=mask_rs,
                mode=str(getattr(cfg.preprocess, "intensity_normalization", "percentile_1_99")),
                zscore_clip_std=float(getattr(cfg.preprocess, "zscore_clip_std", 3.0)),
            )

            slice_id = f"{axis}_{i:02d}"
            png_path = subject_png_dir / f"{slice_id}.png"
            Image.fromarray(u8).save(png_path)

            planes_u8.append(u8)
            planes_mask.append(mask_rs.astype(np.uint8))

            slice_records.append(
                {
                    "subject_id": subject_id,
                    "label": label,
                    "site": site,
                    "slice_id": slice_id,
                    "axis": axis,
                    "slice_rank": i,
                    "rel_position": float(rel),
                    "png_path": str(png_path.resolve()),
                    "npz_path": str(subject_npz_path.resolve()),
                }
            )

    np.savez_compressed(
        subject_npz_path,
        slices=np.stack(planes_u8, axis=0).astype(np.uint8),
        masks=np.stack(planes_mask, axis=0).astype(np.uint8),
        slice_ids=np.array([r["slice_id"] for r in slice_records]),
    )
    return slice_records


def run_preprocess(cfg: ExperimentConfig, manifest_path: Path, logger) -> Path:
    manifest = pd.read_csv(manifest_path)

    pre_dir = cfg.paths.output_root / "preprocessed"
    png_dir = pre_dir / "png"
    npz_dir = pre_dir / "npz"
    png_dir.mkdir(parents=True, exist_ok=True)
    npz_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    total_subjects = len(manifest)
    hb = ProgressHeartbeat(
        logger=logger,
        stage="preprocess",
        total=total_subjects,
        interval_seconds=cfg.runtime.log_heartbeat_seconds,
    )

    for i, (_, row) in enumerate(tqdm(manifest.iterrows(), total=total_subjects, desc="Preprocess"), start=1):
        rows.extend(preprocess_subject(row, cfg, png_dir=png_dir, npz_dir=npz_dir))
        hb.maybe(i)

    slice_cols = [
        "subject_id",
        "label",
        "site",
        "slice_id",
        "axis",
        "slice_rank",
        "rel_position",
        "png_path",
        "npz_path",
        "slice_order",
    ]

    slice_manifest = pd.DataFrame(rows)
    if slice_manifest.empty:
        slice_manifest = pd.DataFrame(columns=slice_cols)
    else:
        # Keep deterministic order for later per-subject aggregation.
        slice_manifest["slice_order"] = (
            slice_manifest["axis"].map({"x": 0, "y": 1, "z": 2}) * 100 + slice_manifest["slice_rank"]
        )
        slice_manifest = slice_manifest.sort_values(["subject_id", "slice_order"]).reset_index(drop=True)

    out_path = pre_dir / "slice_manifest.csv"
    write_csv(slice_manifest, out_path, columns=slice_cols)
    logger.info("Preprocessed slices saved: %s (rows=%d)", out_path, len(slice_manifest))
    return out_path
