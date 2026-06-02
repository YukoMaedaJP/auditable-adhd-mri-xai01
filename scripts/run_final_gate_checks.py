#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run final gate commands and store exit-code status JSON")
    p.add_argument("--config", default=str(ROOT / "configs" / "experiment_full_strict.yaml"))
    p.add_argument("--guard", default=str(ROOT / "configs" / "imrad_guard.yaml"))
    p.add_argument("--output", default="")
    p.add_argument("--require-mode2-pack", action="store_true", help="Use validate_outputs with --require-mode2-pack")
    return p.parse_args()


def _run(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    started = datetime.now(timezone.utc).isoformat()
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True, capture_output=True, check=False)
    ended = datetime.now(timezone.utc).isoformat()
    return {
        "cmd": " ".join(cmd),
        "exit_code": int(proc.returncode),
        "started_at_utc": started,
        "ended_at_utc": ended,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
    }


def main() -> int:
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(cfg["paths"]["output_root"]).resolve()
    analysis = out_root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.output).resolve() if args.output else (analysis / "final_gate_command_status.json")

    env = os.environ.copy()
    env.setdefault("KMP_USE_SHM", "0")

    validate_cmd = [
        ".venv/bin/python",
        "scripts/validate_outputs.py",
        "--config",
        str(Path(args.config).resolve()),
        "--profile",
        "full_strict",
        "--require-nonempty",
        "--require-imrad",
    ]
    require_mode2_pack = bool(args.require_mode2_pack)
    if require_mode2_pack:
        validate_cmd.append("--require-mode2-pack")

    cmd_specs = [
        (
            "audit_imrad_compliance",
            [
                ".venv/bin/python",
                "scripts/audit_imrad_compliance.py",
                "--config",
                str(Path(args.config).resolve()),
                "--guard",
                str(Path(args.guard).resolve()),
                "--strict",
                "--skip-qcg003",
            ],
        ),
        (
            "evaluate_submission_gate",
            [
                ".venv/bin/python",
                "scripts/evaluate_submission_gate.py",
                "--config",
                str(Path(args.config).resolve()),
                "--guard",
                str(Path(args.guard).resolve()),
            ],
        ),
        (
            "validate_outputs",
            validate_cmd,
        ),
    ]

    command_rows = []
    for name, cmd in cmd_specs:
        print(f"[run] {name}")
        result = _run(cmd, env)
        result["name"] = name
        command_rows.append(result)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(Path(args.config).resolve()),
        "guard_path": str(Path(args.guard).resolve()),
        "canonical_output_root": str(out_root),
        "commands": command_rows,
        "all_exit_zero": all(int(r["exit_code"]) == 0 for r in command_rows),
        "require_mode2_pack": require_mode2_pack,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {out_path}")
    print(f"all_exit_zero={payload['all_exit_zero']}")
    return 0 if payload["all_exit_zero"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
