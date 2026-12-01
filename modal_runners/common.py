"""Shared helpers for the ephemeral Modal runners (papers 1-4).

Safety model (hard guardrails, 30 Nov 2026):
- ZERO accidental GPU spend: every runner defaults to plan-only dry-run mode and
  refuses to touch Modal unless --confirm-gpu is passed explicitly.
- Hard $15 Modal credit floor (MODAL_CREDIT_FLOOR_USD): when the env var
  MODAL_REMAINING_CREDITS_USD is set, a run whose estimated cost would take the
  balance below the floor is refused even with --confirm-gpu.
- Ephemeral apps only: runners build modal.App objects for one-shot execution;
  nothing here is ever served as a persistent endpoint.
- `modal` is imported lazily (load_modal) so CPU-only environments (tests,
  dry-run plans) work without modal installed or authenticated.

Nothing here has been executed on a GPU (30 Nov 2026).
"""
from __future__ import annotations

import datetime
import json
import os
import pathlib
import platform
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"

MODAL_CREDIT_FLOOR_USD = 15.0
ENV_REMAINING_CREDITS = "MODAL_REMAINING_CREDITS_USD"
HF_SECRET_NAME = "huggingface-secret"

EXIT_OK = 0
EXIT_FATAL = 2
EXIT_ALREADY_COMPLETED = 3  # remote refused: the run folder already holds a COMPLETED marker

# --- Modal 1.6.4 persistence layout (two named Volumes, created on first use) ---
HF_CACHE_VOLUME = "hf-model-cache"
ARTIFACTS_VOLUME = "repro-artifacts"
HF_CACHE_MOUNT = "/root/.cache/huggingface"
ARTIFACTS_MOUNT = "/artifacts"
COMPLETED_MARKER = "COMPLETED"
CHECKPOINT_INTERVAL_S = 300

# --- smoke run: fixed upfront cap, one retry ---
SMOKE_TIMEOUT_S = 900
SMOKE_RETRIES = 1

# Plan-only hourly rates (USD per GPU-hour) used for worst-case caps. These are
# planning figures copied from the per-runner estimates, NOT measured prices;
# unknown GPUs fall back to the most expensive entry so the cap errs high.
GPU_HOURLY_USD: Dict[str, float] = {
    "T4": 0.59, "L4": 0.80, "A10G": 1.10, "A100-40GB": 2.10, "A100": 2.10,
    "A100-80GB": 2.50, "L40S": 1.95, "H100": 3.95,
}
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(EXIT_FATAL)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def load_modal():
    """Lazy import of the modal SDK.

    CPU-only environments (tests, dry-run plans) never need modal installed or
    authenticated; only a real --confirm-gpu run reaches this.
    """
    try:
        import modal  # type: ignore
    except ImportError:
        die("the `modal` package is not installed here; only --dry-run plan mode is available. "
            "Install it (`pip install modal`) and authenticate (`modal token new`) for a real run, "
            "which additionally requires --confirm-gpu.")
    return modal


def load_requirements(path: "str | pathlib.Path") -> List[str]:
    """Parse a requirements-*.txt into pip-installable lines (comments and blank lines dropped)."""
    out: List[str] = []
    for raw in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def targeted_mounts(modal: Any, requirements_file: str) -> List[Any]:
    """Legacy `modal.Mount` helper, kept for backward compatibility.

    modal 1.6.4 removed `modal.Mount`, so this returns [] there (the runners then
    omit `mounts=` and rely on targeted_local_mounts, which uses image.add_local_*).
    On an old SDK that still has Mount it mounts ONLY scripts/ and the paper's
    requirements file; the repo root is NEVER mounted (.git/, .env, logs/).
    """
    mount_cls = getattr(modal, "Mount", None)
    if not mount_cls:
        return []
    return [
        mount_cls.from_local_dir(str(ROOT / "scripts"), remote_path="/repo/scripts"),
        mount_cls.from_local_file(str(ROOT / requirements_file),
                                  remote_path="/repo/" + requirements_file),
    ]


def targeted_local_mounts(image: Any, requirements_file: str) -> Any:
    """modal>=1.0 replacement for Mount: bake ONLY the needed local files into the image.

    scripts/ -> /repo/scripts, tests/ -> /repo/tests (Paper 4 runs
    `pytest tests/test_equivariance.py` in the container), the paper's
    requirements file -> /repo/<file>, plus the `modal_runners` package so the
    remote function can import this module. The repo root is never added.
    These layers are appended last (copy=False), so they never invalidate the
    pip/apt build layers.
    """
    ignore = ["**/__pycache__", "**/*.pyc"]
    return (image
            .add_local_dir(str(ROOT / "scripts"), remote_path="/repo/scripts", ignore=ignore)
            .add_local_dir(str(ROOT / "tests"), remote_path="/repo/tests", ignore=ignore)
            .add_local_file(str(ROOT / requirements_file), remote_path="/repo/" + requirements_file)
            .add_local_python_source("modal_runners"))


def gpu_hourly_rate(gpu: str) -> float:
    """Plan hourly rate for a Modal GPU spec such as 'L4', 'A100-40GB' or 'A10G:2'."""
    name, _, count = (gpu or "").partition(":")
    try:
        n = max(1, int(count)) if count else 1
    except ValueError:
        n = 1
    rate = GPU_HOURLY_USD.get(name.upper(), max(GPU_HOURLY_USD.values()))
    return rate * n


def worst_case_cap_usd(timeout_s: int, gpu: str, retries: int = 0) -> float:
    """Dollar ceiling if every attempt runs to its timeout: timeout x rate x (1 + retries)."""
    return round((timeout_s / 3600.0) * gpu_hourly_rate(gpu) * (1 + retries), 4)


def portfolio_headroom(balance_usd: float, active_caps_usd: float, worst_case_usd: float,
                       floor_usd: float = MODAL_CREDIT_FLOOR_USD) -> float:
    """(balance - floor) - (active caps + this run's cap); >= 0 means the run fits."""
    return round((balance_usd - floor_usd) - (active_caps_usd + worst_case_usd), 4)


def validate_run_id(run_id: str) -> str:
    """Run ids become folder names under /artifacts/runs/<slug>/: no separators, no dots-only."""
    if not _RUN_ID_RE.match(run_id or "") or run_id in (".", ".."):
        die(f"--run-id {run_id!r} must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}")
    return run_id


def new_run_id() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def add_common_run_args(ap: Any) -> None:
    """Flags shared by every runner (smoke, resumable run id, cache mode, portfolio cap)."""
    ap.add_argument("--smoke", action="store_true",
                    help=f"fixed {SMOKE_TIMEOUT_S}s (15 min) timeout with {SMOKE_RETRIES} retry; overrides --timeout")
    ap.add_argument("--run-id", default=None,
                    help="stable run id -> /artifacts/runs/<slug>/<run-id>/; reuse it to resume an unfinished run")
    ap.add_argument("--force-rerun", action="store_true",
                    help="allow re-running a run id that already has a COMPLETED marker")
    ap.add_argument("--warm-cache", action="store_true",
                    help="allow network model downloads and write the hf-model-cache volume "
                         "(default: HF_HUB_OFFLINE=1, cache read only)")
    ap.add_argument("--active-cards-usd", type=float, default=0.0,
                    help="sum of worst-case caps of other cards already running (portfolio check)")


def finalize_run_args(args: Any) -> Any:
    """Apply smoke caps, retries and a validated run id after parsing."""
    if getattr(args, "active_cards_usd", 0.0) < 0:
        die(f"--active-cards-usd must be >= 0 (got {args.active_cards_usd}).")
    if getattr(args, "smoke", False):
        args.timeout = SMOKE_TIMEOUT_S
        args.retries = SMOKE_RETRIES
    else:
        args.retries = 0
    args.run_id = validate_run_id(args.run_id) if args.run_id else new_run_id()
    return args


def run_budget(args: Any, est_cost_usd: float) -> Dict[str, Any]:
    """Cost and persistence fields for the plan: worst-case cap, smoke-adjusted estimate, volumes."""
    cap = worst_case_cap_usd(args.timeout, args.gpu, args.retries)
    return {
        "est_cost_usd": min(est_cost_usd, cap) if args.smoke else est_cost_usd,
        "worst_case_cap_usd": cap,
        "retries": args.retries,
        "smoke": bool(args.smoke),
        "active_cards_usd": args.active_cards_usd,
        "run_id": args.run_id,
        "warm_cache": bool(args.warm_cache),
        "volumes": {ARTIFACTS_VOLUME: ARTIFACTS_MOUNT, HF_CACHE_VOLUME: HF_CACHE_MOUNT},
    }


def container_python_version() -> str:
    """Python for the image. Runners use serialized=True functions, which need the same
    major.minor as the driver, so follow the local interpreter when Modal supports it."""
    local = f"{sys.version_info.major}.{sys.version_info.minor}"
    if local in ("3.9", "3.10", "3.11", "3.12", "3.13"):
        return local
    print(f"WARNING: local Python {local} is not a Modal image version; using 3.11 "
          "(serialized functions may fail to unpickle).", file=sys.stderr)
    return "3.11"


def record_remote_result(plan: Dict[str, Any], result: Dict[str, Any]) -> int:
    """Attach the structured remote_run return value to the plan (so it lands in the run
    artifact) and return its exit code. Container facts go under `remote_environment`."""
    plan["remote_result"] = {k: result.get(k) for k in
                             ("returncode", "status", "run_id", "artifact_dir", "commit_errors")}
    plan["remote_environment"] = result.get("environment")
    print(json.dumps(plan["remote_result"], indent=2, sort_keys=True, default=str))
    return int(result["returncode"])


def local_git_sha() -> Optional[str]:
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=10)
        return (proc.stdout.strip() or None) if proc.returncode == 0 else None
    except Exception:
        return None


def extract_seeds(script_args: Sequence[str]) -> Dict[str, str]:
    """Pull `--...seed... value` pairs out of the wrapped script's argv for the run record."""
    seeds: Dict[str, str] = {}
    args = list(script_args)
    for i, a in enumerate(args):
        if a.startswith("--") and "seed" in a:
            if "=" in a:
                k, v = a.split("=", 1)
                seeds[k] = v
            elif i + 1 < len(args) and not args[i + 1].startswith("--"):
                seeds[a] = args[i + 1]
    return seeds


# ---------------------------------------------------------------------------
# Remote-side helpers: these run INSIDE the Modal container (or in tests on tmp dirs)
# ---------------------------------------------------------------------------

class RunAlreadyCompleted(RuntimeError):
    """The run folder holds a COMPLETED marker and no --force-rerun / new --run-id was given."""


def run_dir_for(slug: str, run_id: str, root: "str | pathlib.Path" = ARTIFACTS_MOUNT) -> pathlib.Path:
    return pathlib.Path(root) / "runs" / slug / validate_run_id(run_id)


def is_completed(run_dir: "str | pathlib.Path") -> bool:
    return (pathlib.Path(run_dir) / COMPLETED_MARKER).exists()


def ensure_not_completed(run_dir: "str | pathlib.Path", force_rerun: bool = False) -> None:
    if is_completed(run_dir):
        if not force_rerun:
            raise RunAlreadyCompleted(
                f"{run_dir} already has a {COMPLETED_MARKER} marker; pass --force-rerun or a new --run-id")
        marker = pathlib.Path(run_dir) / COMPLETED_MARKER
        os.replace(marker, marker.with_name(COMPLETED_MARKER + ".prev"))


def write_completed_marker(run_dir: "str | pathlib.Path", returncode: int, run_id: str) -> pathlib.Path:
    """Written ONLY on a clean exit 0; atomic (tmp + rename) so a crash never leaves a half marker."""
    if returncode != 0:
        raise ValueError("COMPLETED marker may only be written for returncode 0")
    marker = pathlib.Path(run_dir) / COMPLETED_MARKER
    tmp = marker.with_name(COMPLETED_MARKER + ".tmp")
    tmp.write_text(json.dumps({"run_id": run_id, "returncode": 0, "completed_at": utc_now()}) + "\n",
                   encoding="utf-8")
    os.replace(tmp, marker)
    prev = marker.with_name(COMPLETED_MARKER + ".prev")
    if prev.exists():
        prev.unlink()
    return marker


def commit_volumes(volumes: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    """Commit every Volume (T5/T7 checkpoint). Errors are reported, never raised."""
    out: Dict[str, Optional[str]] = {}
    for name, vol in (volumes or {}).items():
        try:
            vol.commit()
            out[name] = None
        except Exception as exc:  # a failed commit must not kill the run it protects
            out[name] = f"{type(exc).__name__}: {exc}"
    return out


def _run_text(cmd: Sequence[str], timeout: int = 60) -> Optional[str]:
    try:
        proc = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
        return proc.stdout.strip() if proc.returncode == 0 else None
    except Exception:
        return None


def remote_environment_metadata(command: str, seeds: Optional[Dict[str, str]], started_at: str,
                                ended_at: Optional[str] = None, git_sha: Optional[str] = None,
                                repo_dir: str = "/repo", include_pip_freeze: bool = True) -> Dict[str, Any]:
    """Container-side record: GPU, driver, CUDA/torch/python, pip freeze, git SHA, command, seeds, UTC span.

    Call this inside remote_run, never on the driver Mac; the driver's own host
    info is recorded separately under the key `driver_metadata`.
    """
    gpus = _run_text(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                      "--format=csv,noheader"])
    gpu_rows = [r.strip() for r in (gpus or "").splitlines() if r.strip()]
    first = gpu_rows[0].split(",") if gpu_rows else []
    meta: Dict[str, Any] = {
        "role": "remote_container",
        "gpu_count": len(gpu_rows),
        "gpu_type": first[0].strip() if first else None,
        "nvidia_driver": first[1].strip() if len(first) > 1 else None,
        "gpu_memory": first[2].strip() if len(first) > 2 else None,
        "gpus": gpu_rows,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cuda_runtime": None,
        "torch": None,
        "git_sha": _run_text(["git", "-C", repo_dir, "rev-parse", "HEAD"]) or git_sha,
        "command": command,
        "seeds": seeds or {},
        "started_at": started_at,
        "ended_at": ended_at,
        "pip_freeze": None,
    }
    try:
        import torch  # type: ignore
        # Cast explicitly: torch.__version__ is a TorchVersion subclass that fails to
        # unpickle on local drivers without torch installed.
        meta["torch"] = str(torch.__version__)
        meta["cuda_runtime"] = str(torch.version.cuda) if torch.version.cuda is not None else None
    except Exception:
        pass
    if include_pip_freeze:
        meta["pip_freeze"] = _run_text([sys.executable, "-m", "pip", "freeze"], timeout=120)
    return meta


def remote_execute(slug: str, cmd: Sequence[str], *, run_id: str, force_rerun: bool = False,
                   warm_cache: bool = False, seeds: Optional[Dict[str, str]] = None,
                   git_sha: Optional[str] = None, artifacts_root: "str | pathlib.Path" = ARTIFACTS_MOUNT,
                   cwd: str = "/repo/scripts", volumes: Optional[Dict[str, Any]] = None,
                   checkpoint_interval_s: float = CHECKPOINT_INTERVAL_S,
                   extra_env: Optional[Dict[str, str]] = None,
                   include_pip_freeze: bool = True) -> Dict[str, Any]:
    """Run `cmd` inside the container with resumable, Volume-backed artifacts (T5/T6/T7).

    - outputs/logs go to <artifacts_root>/runs/<slug>/<run_id>/ (run.log, environment.json)
    - refuses (returncode 3, nothing executed) if COMPLETED exists unless force_rerun
    - COMPLETED is written only on a clean exit 0
    - volumes are committed at start, every checkpoint_interval_s, and on exit (even on a crash)
    - default HF_HUB_OFFLINE=1 (cache read only); warm_cache=True permits downloads
    Returns {returncode, status, run_id, artifact_dir, environment, commit_errors}.
    """
    run_dir = run_dir_for(slug, run_id, artifacts_root)
    result: Dict[str, Any] = {"returncode": EXIT_ALREADY_COMPLETED, "status": "refused-completed",
                              "run_id": run_id, "artifact_dir": str(run_dir),
                              "environment": None, "commit_errors": {}}
    try:
        ensure_not_completed(run_dir, force_rerun)
    except RunAlreadyCompleted as exc:
        result["message"] = str(exc)
        print(f"REFUSED: {exc}", file=sys.stderr)
        return result
    run_dir.mkdir(parents=True, exist_ok=True)
    command = " ".join(cmd)
    started_at = utc_now()
    env = dict(os.environ)
    env.update({"HF_HOME": HF_CACHE_MOUNT, "REPRO_RUN_ID": run_id, "REPRO_RUN_DIR": str(run_dir),
                "REPRO_ARTIFACTS_DIR": str(artifacts_root),
                "HF_HUB_OFFLINE": "0" if warm_cache else "1"})
    env.update(extra_env or {})
    env_path = run_dir / "environment.json"
    meta = remote_environment_metadata(command, seeds, started_at, None, git_sha,
                                       include_pip_freeze=include_pip_freeze)
    meta.update({"hf_hub_offline": env["HF_HUB_OFFLINE"], "run_id": run_id,
                 "resumed": (run_dir / "run.log").exists()})
    env_path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    commit_volumes(volumes)  # checkpoint 0: environment.json is durable before the work starts
    stop = threading.Event()

    def _checkpointer() -> None:
        while not stop.wait(checkpoint_interval_s):
            commit_volumes(volumes)

    thread = threading.Thread(target=_checkpointer, daemon=True)
    thread.start()
    returncode = 1
    try:
        with open(run_dir / "run.log", "a", encoding="utf-8") as log:
            log.write(f"$ {command}\n# started_at={started_at} run_id={run_id}\n")
            log.flush()
            proc = subprocess.Popen(list(cmd), cwd=cwd, env=env, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            returncode = proc.wait()
    finally:
        stop.set()
        thread.join(timeout=5)
        meta["ended_at"] = utc_now()
        meta["returncode"] = returncode
        env_path.write_text(json.dumps(meta, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
        if returncode == 0:
            write_completed_marker(run_dir, 0, run_id)
        result["commit_errors"] = commit_volumes(volumes)  # also runs on a crash: partial work is kept
    result.update({"returncode": returncode, "status": "completed" if returncode == 0 else "failed",
                   "environment": meta})
    return result


def environment_metadata(include_pip_freeze: bool = True) -> Dict[str, Any]:
    """Environment record for run artifacts: interpreter, platform, package versions, pip freeze."""
    meta: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "captured_at": utc_now(),
        "packages": {},
        "pip_freeze": None,
        "modal_version": None,
    }
    try:
        from importlib import metadata as importlib_metadata
        for dist in importlib_metadata.distributions():
            name = dist.metadata.get("Name")
            if name:
                meta["packages"][name] = dist.version
    except Exception:
        pass
    if include_pip_freeze:
        try:
            proc = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                  capture_output=True, text=True, timeout=120)
            if proc.returncode == 0:
                meta["pip_freeze"] = proc.stdout
        except Exception:
            pass
    try:
        import modal  # type: ignore
        meta["modal_version"] = getattr(modal, "__version__", "unknown")
    except ImportError:
        pass
    return meta


def require_gpu_confirmation(confirm_gpu: bool, paper_id: str, gpu: str, est_cost_usd: float,
                             timeout_s: int = 0,
                             extra: Optional[Dict[str, Any]] = None,
                             worst_case_cap_usd: Optional[float] = None,
                             active_cards_usd: float = 0.0) -> Dict[str, Any]:
    """Gate every remote GPU run behind an explicit confirmation.

    Without confirm_gpu=True this prints a dry-run JSON plan and exits cleanly
    (exit 0) WITHOUT any Modal call. With confirm_gpu=True it enforces the hard
    $15 Modal credit floor when MODAL_REMAINING_CREDITS_USD is set, prints the
    cost/safety plan, and returns it so the caller may proceed.

    Portfolio rule (when worst_case_cap_usd is given): the sum of the other
    cards' active caps plus this run's worst-case cap must fit inside
    (balance - floor): (active_cards_usd + worst_case_cap_usd) <= balance - $15.
    """
    plan: Dict[str, Any] = {
        "paper_id": paper_id,
        "gpu": gpu,
        "timeout_s": timeout_s,
        "est_cost_usd": est_cost_usd,
        "worst_case_cap_usd": worst_case_cap_usd,
        "active_cards_usd": active_cards_usd,
        "credit_floor_usd": MODAL_CREDIT_FLOOR_USD,
        "confirm_gpu": bool(confirm_gpu),
        "mode": "gpu-run" if confirm_gpu else "dry-run",
        "safety": ("ephemeral one-shot app only, never a persistent endpoint; "
                   "refuses to start without --confirm-gpu; "
                   f"refuses to start if the Modal balance would drop below ${MODAL_CREDIT_FLOOR_USD:.2f}"),
    }
    if extra:
        plan.update(extra)
    if not confirm_gpu:
        plan["note"] = ("plan-only dry-run: no Modal call was made, no GPU was touched. "
                        "Re-run with --confirm-gpu to execute remotely.")
        print(json.dumps(plan, indent=2, sort_keys=True))
        sys.exit(EXIT_OK)
    remaining = os.environ.get(ENV_REMAINING_CREDITS)
    if remaining:
        try:
            remaining_f = float(remaining)
        except ValueError:
            die(f"{ENV_REMAINING_CREDITS}={remaining!r} is not a number.")
        if remaining_f - est_cost_usd < MODAL_CREDIT_FLOOR_USD:
            print(f"FATAL: estimated cost ${est_cost_usd:.2f} would take the Modal balance "
                  f"${remaining_f:.2f} below the hard ${MODAL_CREDIT_FLOOR_USD:.2f} safety floor. "
                  "Refusing to start the GPU run.", file=sys.stderr)
            sys.exit(EXIT_FATAL)
        if worst_case_cap_usd is not None:
            headroom = portfolio_headroom(remaining_f, active_cards_usd, worst_case_cap_usd)
            if headroom < 0:
                print(f"FATAL: portfolio check failed: active caps ${active_cards_usd:.2f} + this run's "
                      f"worst-case cap ${worst_case_cap_usd:.2f} exceed balance ${remaining_f:.2f} minus "
                      f"the hard ${MODAL_CREDIT_FLOOR_USD:.2f} safety floor (short by ${-headroom:.2f}). "
                      "Refusing to start the GPU run.", file=sys.stderr)
                sys.exit(EXIT_FATAL)
            plan["portfolio_headroom_usd"] = headroom
        plan["remaining_credits_usd"] = remaining_f
    else:
        print(f"WARNING: {ENV_REMAINING_CREDITS} is not set; "
              f"${MODAL_CREDIT_FLOOR_USD:.2f} credit-floor and portfolio checks skipped.",
              file=sys.stderr)
    print(json.dumps(plan, indent=2, sort_keys=True))
    return plan


class _Tee:
    """Write to the original stream and the log file at once."""

    def __init__(self, stream: Any, fileh: Any) -> None:
        self._stream = stream
        self._fileh = fileh

    def write(self, data: str) -> None:
        self._stream.write(data)
        self._fileh.write(data)

    def flush(self) -> None:
        self._stream.flush()
        self._fileh.flush()


def capture_run_artifacts(paper_slug: str, run_label: str, command: str,
                          fn: Optional[Callable[[], int]] = None, real_run: bool = False,
                          logs_dir: "str | pathlib.Path" = LOGS,
                          results_dir: "str | pathlib.Path" = RESULTS,
                          extra: Optional[Dict[str, Any]] = None,
                          include_pip_freeze: bool = True) -> Dict[str, Any]:
    """Run fn while capturing stdout+stderr, and write the run record.

    Writes a full .log and a structured .json into logs/<paper_slug>/ (always,
    including failed runs, per the org card) and, only for real runs, a copy of
    the structured .json into results/<paper_slug>/. Records wall time, exit
    code and environment metadata (package versions / pip freeze).
    """
    logs_dir = pathlib.Path(logs_dir)
    results_dir = pathlib.Path(results_dir)
    log_dir = logs_dir / paper_slug
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{stamp}_{run_label}"
    log_path = log_dir / f"{base}.log"
    started_at = utc_now()
    t0 = time.time()
    exit_code = 0
    error: Optional[str] = None
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(f"$ {command}\n")
        fh.write(f"# started_at={started_at} mode={'real' if real_run else 'dry-run'}\n")
        fh.flush()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = _Tee(old_out, fh)  # type: ignore[assignment]
        sys.stderr = _Tee(old_err, fh)  # type: ignore[assignment]
        try:
            if fn is not None:
                rc = fn()
                exit_code = int(rc) if rc is not None else 0
            else:
                fh.write("(plan/dry-run record; no callable executed)\n")
        except SystemExit as exc:
            # SystemExit.code may be None, an int, or a non-int (printed by the
            # interpreter as a message with exit code 1) - coerce it safely.
            exit_code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            fh.write(f"\n[SystemExit code={exit_code}]\n")
        except BaseException as exc:  # failed runs are recorded, not hidden
            exit_code = 1
            error = f"{type(exc).__name__}: {exc}"
            fh.write(f"\n[{error}]\n")
            import traceback
            traceback.print_exc(file=fh)
        finally:
            sys.stdout, sys.stderr = old_out, old_err
    artifact: Dict[str, Any] = {
        "paper_slug": paper_slug,
        "run_label": run_label,
        "command": command,
        "mode": "real" if real_run else "dry-run",
        "exit_code": exit_code,
        "error": error,
        "wall_time_s": round(time.time() - t0, 3),
        "started_at": started_at,
        "finished_at": utc_now(),
        "log": str(log_path),
        "environment": environment_metadata(include_pip_freeze=include_pip_freeze),
    }
    # The block above describes the machine that ran THIS driver (the Mac), never the
    # GPU container; container facts come back from remote_run as `remote_environment`.
    artifact["driver_metadata"] = {
        "role": "driver (local host, not the GPU container)",
        "python": artifact["environment"]["python"],
        "platform": artifact["environment"]["platform"],
        "git_sha": local_git_sha(),
    }
    if extra:
        artifact.update(extra)
    text = json.dumps(artifact, indent=2, sort_keys=True, default=str)
    json_path = log_dir / f"{base}.json"
    json_path.write_text(text + "\n", encoding="utf-8")
    print(f"artifact: {json_path} (log: {log_path})")
    if real_run:
        res_dir = results_dir / paper_slug
        res_dir.mkdir(parents=True, exist_ok=True)
        res_path = res_dir / f"{base}.json"
        res_path.write_text(text + "\n", encoding="utf-8")
        print(f"result artifact: {res_path}")
    return artifact


def log_to_trackio_if_enabled(enabled: bool, project: str, run_name: str,
                              metrics: Optional[Dict[str, Any]] = None,
                              config: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Optional trackio logging; a clean no-op when disabled or not installed."""
    if not enabled:
        return None
    try:
        import trackio  # type: ignore
    except ImportError:
        print("trackio is not installed; skipping trackio logging (no-op).")
        return None
    try:
        trackio.init(project=project, name=run_name, config=config or {})
        if metrics:
            trackio.log(metrics)
        return {"project": project, "run": run_name, "metrics": metrics or {}}
    except Exception as exc:
        print(f"trackio logging failed; continuing without it: {exc}")
        return None
