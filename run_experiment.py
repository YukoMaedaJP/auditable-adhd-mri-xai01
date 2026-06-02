#!/usr/bin/env python
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

# OpenMP SHM guard for restricted runtime environments.
os.environ.setdefault("KMP_USE_SHM", "0")

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pipeline import run_pipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SAL2510 ADHD saliency benchmark pipeline")
    p.add_argument(
        "--config",
        type=str,
        default=str(ROOT / "configs" / "experiment.yaml"),
        help="Path to YAML config",
    )
    p.add_argument(
        "--steps",
        nargs="*",
        default=None,
        help="Subset of steps: manifest preprocess train saliency roi analysis spc",
    )
    p.add_argument("--force", action="store_true", help="Re-run steps even if outputs exist")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run_pipeline(config_path=args.config, steps=args.steps, force=args.force)
    except Exception as exc:
        traceback.print_exc()
        sys.stderr.write("\n[run_experiment] Pipeline failed.\n")
        sys.stderr.write(f"[run_experiment] Error: {exc}\n")
        sys.stderr.write(
            "[run_experiment] Suggested next steps:\n"
            "  1) python scripts/preflight_check.py --config "
            f"{args.config}\n"
            "  2) Re-run from the failed step with --steps, e.g.\n"
            "     python run_experiment.py --config "
            f"{args.config} --steps train saliency roi analysis spc\n"
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
