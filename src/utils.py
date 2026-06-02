from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Mitigate OpenMP SHM failures before importing torch.
os.environ.setdefault("KMP_USE_SHM", "0")

import torch


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_runtime_env(runtime_cfg: Any | None = None) -> None:
    # Mitigate OpenMP SHM failures seen on restricted macOS/sandbox environments.
    os.environ.setdefault("KMP_USE_SHM", "0")
    if runtime_cfg is None:
        return

    omp = getattr(runtime_cfg, "omp_num_threads", None)
    if omp is not None:
        os.environ["OMP_NUM_THREADS"] = str(int(omp))

    mkl = getattr(runtime_cfg, "mkl_num_threads", None)
    if mkl is not None:
        os.environ["MKL_NUM_THREADS"] = str(int(mkl))

    torch_threads = getattr(runtime_cfg, "torch_num_threads", None)
    if torch_threads is not None:
        torch.set_num_threads(max(1, int(torch_threads)))


def set_seed(
    seed: int,
    *,
    deterministic: bool = False,
    cudnn_deterministic: bool | None = None,
    cudnn_benchmark: bool | None = None,
) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        cudnn_deterministic = True if cudnn_deterministic is None else cudnn_deterministic
        cudnn_benchmark = False if cudnn_benchmark is None else cudnn_benchmark
    if cudnn_deterministic is not None:
        torch.backends.cudnn.deterministic = bool(cudnn_deterministic)
    if cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)


def to_json(data: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def setup_logging(log_file: Path) -> logging.Logger:
    ensure_dir(log_file.parent)
    logger = logging.getLogger("sal2510")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def cpu_count(default: int = 4) -> int:
    count = os.cpu_count()
    if count is None:
        return default
    return max(1, count)


def write_csv(df: pd.DataFrame, out_path: Path, columns: list[str] | None = None) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()

    if columns is not None:
        for col in columns:
            if col not in work.columns:
                work[col] = pd.Series(dtype="object")
        work = work.loc[:, columns]

    work.to_csv(out_path, index=False)


class ProgressHeartbeat:
    def __init__(self, logger, stage: str, total: int, interval_seconds: int = 60):
        self.logger = logger
        self.stage = stage
        self.total = max(int(total), 1)
        self.interval_seconds = max(int(interval_seconds), 1)
        self.start = time.monotonic()
        self.last = self.start

    def maybe(self, done: int, extra: str | None = None) -> None:
        now = time.monotonic()
        done = int(done)
        is_last = done >= self.total
        if (now - self.last) < self.interval_seconds and not is_last:
            return

        elapsed = max(now - self.start, 1e-9)
        rate = done / elapsed
        remaining = max(self.total - done, 0)
        eta = remaining / rate if rate > 0 else float("inf")
        pct = 100.0 * min(max(done / self.total, 0.0), 1.0)

        msg = (
            f"[heartbeat] {self.stage}: {done}/{self.total} "
            f"({pct:.1f}%), elapsed={elapsed/60.0:.1f}m, "
            f"eta={eta/60.0:.1f}m, rate={rate:.2f}/s"
        )
        if extra:
            msg = f"{msg}, {extra}"

        self.logger.info(msg)
        self.last = now
