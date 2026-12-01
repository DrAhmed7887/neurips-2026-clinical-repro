"""Shared helpers for the four reproduction scripts.

Rule: fail loudly (exit 2, message on stderr) when a GPU, dataset, token or
unverified config value is missing. Never produce a result without measuring it.
Nothing here has been executed (21 Nov 2026).
"""
from __future__ import annotations

import datetime
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if os.environ.get("REPRO_RUN_DIR"):
    LOGS = pathlib.Path(os.environ["REPRO_RUN_DIR"]) / "logs"
    RESULTS = pathlib.Path(os.environ["REPRO_RUN_DIR"]) / "results"
else:
    LOGS = ROOT / "logs"
    RESULTS = ROOT / "results"
LOGS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(2)


def today() -> str:
    return datetime.date.today().isoformat()


def require_env(name: str, why: str) -> str:
    val = os.environ.get(name, "")
    if not val:
        die(f"environment variable {name} is not set ({why}).")
    return val


def require_cuda(min_gb: float) -> None:
    try:
        import torch
    except ImportError:
        die("torch is not installed; install the per-paper requirements file first.")
    if not torch.cuda.is_available():
        die("no CUDA GPU visible. This run needs Ahmed's approved GPU session (Colab L4).")
    gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if gb < min_gb:
        die(f"GPU has {gb:.1f} GB, this paper needs >= {min_gb} GB (PLAN minimum compute).")


def require_arg(value: object, flag: str, plan_note: str) -> None:
    if value is None:
        die(f"{flag} is required: {plan_note}")


def run(cmd: list[str], log_name: str, cwd: str | pathlib.Path | None = None,
        env: dict[str, str] | None = None) -> pathlib.Path:
    """Run a command (no shell), stream stdout+stderr to logs/<log_name>.log, die on failure.
    Failed runs keep their log (org card: failed runs are logged too)."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{log_name}.log"
    merged = {**os.environ, **(env or {})}
    merged.setdefault("PYTHONUNBUFFERED", "1")
    with open(log, "w", buffering=1) as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        rc = subprocess.run(cmd, cwd=cwd, env=merged, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        die(f"command failed (exit {rc}): {' '.join(cmd)} -- see {log}")
    return log


def freeze_versions(slug: str) -> None:
    run([sys.executable, "-m", "pip", "freeze"], f"{slug}_pip_freeze_{today()}")


def write_verdict(slug: str, paper_no: int, paper_id: str, paper_number: str,
                  our_number: str, verdict: str, scale_reduction: str,
                  command: str, notes: str = "") -> pathlib.Path:
    """Write logs/verdict-<slug>-<date>.md in the VERDICT_TEMPLATE.md layout."""
    if verdict not in {"verified", "falsified", "inconclusive"}:
        die(f"verdict must be verified/falsified/inconclusive, got {verdict!r}")
    LOGS.mkdir(parents=True, exist_ok=True)
    path = LOGS / f"verdict-{slug}-{today()}.md"
    path.write_text(
        f"# Verdict: paper {paper_no} ({paper_id})\n\n"
        f"- Paper number: {paper_number}\n"
        f"- Our number: {our_number}\n"
        f"- Verdict: {verdict}\n"
        f"- Scale reduction: {scale_reduction}\n"
        f"- Command: {command}\n"
        f"- Date: {today()}\n\n"
        f"## Notes\n{notes or '(none)'}\n"
    )
    print(f"verdict written: {path}")
    return path
