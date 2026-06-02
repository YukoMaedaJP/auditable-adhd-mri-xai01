from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

from config import ExperimentConfig
from utils import write_csv


NII_PATTERN = re.compile(r"^(?P<site>.+?)_sub-(?P<key7>\d{7})_ses(?P<ses>\d{2})_anat\.nii\.gz$")


def _build_image_index(images_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for p in sorted(images_dir.glob("*.nii.gz")):
        m = NII_PATTERN.match(p.name)
        if not m:
            continue
        rows.append(
            {
                "key7": m.group("key7"),
                "image_site_prefix": m.group("site"),
                "session": m.group("ses"),
                "image_path": str(p.resolve()),
            }
        )
    return pd.DataFrame(rows, columns=["key7", "image_site_prefix", "session", "image_path"])


def _normalize_site(site_name: str, site_map: dict[str, str]) -> str:
    if site_name in site_map:
        return site_map[site_name]
    return site_name


def _apply_max_subjects(df: pd.DataFrame, max_subjects: Optional[int], seed: int) -> pd.DataFrame:
    if max_subjects is None or max_subjects <= 0 or len(df) <= max_subjects:
        return df

    sampled_parts = []
    for _, grp in df.groupby("label", sort=True):
        n = max(1, int(round(max_subjects * (len(grp) / len(df)))))
        n = min(n, len(grp))
        sampled_parts.append(grp.sample(n=n, random_state=seed, replace=False))

    sampled = pd.concat(sampled_parts, axis=0, ignore_index=True)
    if len(sampled) > max_subjects:
        sampled = sampled.sample(n=max_subjects, random_state=seed, replace=False)
    return sampled.sort_values("subject_key7").reset_index(drop=True)


def build_manifest(cfg: ExperimentConfig, logger) -> Path:
    phenotypic = pd.read_csv(cfg.paths.phenotypic_csv)
    image_index = _build_image_index(cfg.paths.images_dir)
    if image_index.empty:
        raise RuntimeError(f"No NIfTI files found in {cfg.paths.images_dir}")

    df = phenotypic.copy()
    df["subject_key7"] = df["key7"].astype(str).str.zfill(7)
    df = df[df["is_adhd"].notna()].copy()
    if cfg.dataset.filter_use_for_anat_analysis:
        df = df[df["use_for_anat_analysis"] == True].copy()  # noqa: E712

    df["label"] = df["is_adhd"].astype(bool).astype(int)
    df["site_collapsed"] = df["site_name"].map(lambda x: _normalize_site(x, cfg.dataset.site_collapse))
    df["subject_id"] = df["subject_key7"]

    image_index["key7"] = image_index["key7"].astype(str).str.zfill(7)
    merged = df.merge(image_index, left_on="subject_key7", right_on="key7", how="inner", validate="one_to_one")

    keep_cols = [
        "subject_id",
        "subject_key7",
        "participant_id",
        "label",
        "is_adhd",
        "dx_label",
        "dx_group",
        "site_name",
        "site_collapsed",
        "gender_label",
        "age",
        "image_site_prefix",
        "image_path",
    ]
    manifest = merged[keep_cols].copy()
    manifest = _apply_max_subjects(manifest, cfg.runtime.max_subjects, cfg.seed)

    out_dir = cfg.paths.output_root / "manifest"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "subjects_manifest.csv"
    write_csv(manifest, manifest_path, columns=keep_cols)

    summary_cols = ["site_collapsed", "label", "n"]
    if manifest.empty:
        summary = pd.DataFrame(columns=summary_cols)
    else:
        summary = (
            manifest.groupby(["site_collapsed", "label"])
            .size()
            .reset_index(name="n")
            .sort_values(["site_collapsed", "label"])
        )
    summary_path = out_dir / "subjects_manifest_summary.csv"
    write_csv(summary, summary_path, columns=summary_cols)

    logger.info("Manifest saved: %s (n=%d)", manifest_path, len(manifest))
    logger.info("Label counts: %s", manifest["label"].value_counts().to_dict())
    logger.info("Sites: %s", manifest["site_collapsed"].value_counts().to_dict())
    return manifest_path
