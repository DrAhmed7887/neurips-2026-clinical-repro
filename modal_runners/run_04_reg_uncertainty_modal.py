"""Paper 4 (arXiv 2509.23355, registration uncertainty): ephemeral Modal runner wrapping scripts/run_04_reg_uncertainty.py.

HARD GUARD: Abdomen CT ONLY. assert_abdomen_ct_only() raises ValueError on any
Brain MRI / IXI / OASIS / ADNI / HCP / DUA-gated dataset string, both in the local
entrypoint (before anything else, even in dry-run) and as a runtime assertion inside
the remote function. Learn2Reg Abdomen CT-CT (CC BY 4.0) is the only in-scope dataset.

NOT RUN (30 Nov 2026). The local entrypoint defaults to --dry-run (plan only, zero
Modal calls, zero GPU) and refuses remote GPU execution unless --confirm-gpu is
passed; even then the hard $15 Modal credit floor in modal_runners/common.py applies.
The app is ephemeral (one-shot execution only, never served persistently).

Usage:
  python3 -m modal_runners.run_04_reg_uncertainty_modal                  # dry-run plan (default)
  python3 -m modal_runners.run_04_reg_uncertainty_modal --confirm-gpu    # real ephemeral GPU run
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modal_runners import common as c  # noqa: E402

PAPER_NO = 4
PAPER_ID = "2509.23355"
SLUG = "reg-uncertainty"
SCRIPT = "scripts/run_04_reg_uncertainty.py"
REQUIREMENTS_FILE = "requirements-reg-uncertainty.txt"
DEFAULT_GPU = "L4"          # PLAN: peak ~2.7 GB VRAM
GPU_TIMEOUT_S = 2 * 3600    # default container timeout (core claim ~0.4 h GPU; ANTs GT is CPU)
MAX_TIMEOUT_S = 12 * 3600   # hard cap
EST_COST_USD = 1.60         # plan estimate only (L4 ~ $0.80/h x 2 h); NOT a measured price
USE_HF_SECRET = False       # Learn2Reg Abdomen CT-CT and uniGradICON are public
DEFAULT_DATASET = "Learn2Reg AbdomenCTCT"

# Brain MRI / DUA-gated data is out of scope for this paper (PLAN-reg-uncertainty.md data table).
BANNED_DATASET_TERMS = ("brain", "mri", "oasis", "ixi", "adni", "hcp", "dua")


def assert_abdomen_ct_only(dataset_name: str) -> str:
    """Hard guard: Paper 4 (2509.23355) is Abdomen CT ONLY.

    Raises ValueError on any Brain MRI / IXI / OASIS / ADNI / HCP / DUA-gated
    dataset string. Returns the name unchanged when it is in scope.
    """
    name = dataset_name or ""
    hits = [t for t in BANNED_DATASET_TERMS if re.search(r"\b" + re.escape(t), name.lower())]
    if hits:
        raise ValueError(
            f"Paper 4 (arXiv 2509.23355) is Abdomen CT ONLY: dataset {dataset_name!r} matches banned "
            f"term(s) {hits} (Brain MRI, IXI, OASIS, ADNI, HCP and other DUA-gated datasets are out of "
            f"scope). Use {DEFAULT_DATASET!r}.")
    return dataset_name


def build_plan(args: argparse.Namespace, command: str) -> Dict[str, Any]:
    return {
        "paper_no": PAPER_NO,
        "paper_id": PAPER_ID,
        "slug": SLUG,
        "wrapped_script": SCRIPT,
        "command": command,
        "requirements_file": REQUIREMENTS_FILE,
        "image_packages": c.load_requirements(c.ROOT / REQUIREMENTS_FILE),
        "gpu": args.gpu,
        "timeout_s": args.timeout,
        **c.run_budget(args, EST_COST_USD),  # est_cost_usd, worst_case_cap_usd, retries, run_id, volumes...
        "hf_secret": c.HF_SECRET_NAME if args.with_hf_secret else None,
        "trackio": bool(args.trackio),
        "dataset": args.dataset,
        "data_dir": args.data_dir,
        "scale_reduction": args.scale_reduction,
    }


def build_app(args: argparse.Namespace):
    """Build the ephemeral modal.App (requires modal installed + authenticated)."""
    modal = c.load_modal()
    packages = c.load_requirements(c.ROOT / REQUIREMENTS_FILE)
    image = (modal.Image.debian_slim(python_version=c.container_python_version())
             .apt_install("git", "wget", "unzip")
             # torch/torchvision pinned first so uniGradICON/icon_registration never pull a newer CUDA build
             .pip_install("uv", "torch==2.6.0", "torchvision==0.21.0", *packages))
    # Targeted local files only (modal 1.6.4 has no modal.Mount): scripts/, tests/ (needed by
    # `pytest tests/test_equivariance.py`) and this paper's requirements file are added via
    # image.add_local_*. The repo root is never added, so .git/, .env and logs/ stay local.
    image = c.targeted_local_mounts(image, REQUIREMENTS_FILE)
    app = modal.App(f"hack-hf-neurips-repro-{SLUG}")
    secrets = [modal.Secret.from_name(c.HF_SECRET_NAME)] if args.with_hf_secret else []
    mounts = c.targeted_mounts(modal, REQUIREMENTS_FILE)  # [] on modal>=1.0: omit mounts=
    fn_kwargs: Dict[str, Any] = {"mounts": mounts} if mounts else {}
    hf_vol = modal.Volume.from_name(c.HF_CACHE_VOLUME, create_if_missing=True)
    repro_vol = modal.Volume.from_name(c.ARTIFACTS_VOLUME, create_if_missing=True)

    @app.function(image=image, gpu=args.gpu, timeout=args.timeout, retries=args.retries,
                  secrets=secrets, serialized=True,
                  volumes={c.ARTIFACTS_MOUNT: repro_vol, c.HF_CACHE_MOUNT: hf_vol}, **fn_kwargs)
    def remote_run(confirm_gpu: bool, script_args: List[str], run_id: str, force_rerun: bool,
                   warm_cache: bool, seeds: Dict[str, str], git_sha: Optional[str],
                   dataset: str) -> Dict[str, Any]:
        if not confirm_gpu:
            raise ValueError("remote GPU execution refused: pass --confirm-gpu (default is dry-run)")
        assert_abdomen_ct_only(dataset)  # runtime assertion: Abdomen CT only
        vols = {c.ARTIFACTS_VOLUME: repro_vol}
        if warm_cache:  # default is a read-only cache: never write hf-model-cache without --warm-cache
            vols[c.HF_CACHE_VOLUME] = hf_vol
        return c.remote_execute(SLUG, [sys.executable, "/repo/" + SCRIPT, *script_args],
                                run_id=run_id, force_rerun=force_rerun, warm_cache=warm_cache,
                                seeds=seeds, git_sha=git_sha, volumes=vols)

    return app, remote_run


def launch_remote(plan: Dict[str, Any], args: argparse.Namespace) -> int:
    """Execute the ephemeral app once (one-shot); the app object never persists."""
    app, remote_run = build_app(args)
    script_args = ["--data-dir", args.data_dir, "--scale-reduction", args.scale_reduction, *args.script_arg]
    with app.run():
        result = remote_run.remote(bool(args.confirm_gpu) and not args.dry_run, script_args,
                                   args.run_id, args.force_rerun, args.warm_cache,
                                   c.extract_seeds(script_args), c.local_git_sha(), args.dataset)
    return c.record_remote_result(plan, result)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=f"Paper {PAPER_NO} ({PAPER_ID}) ephemeral Modal runner; dry-run by default; Abdomen CT ONLY.")
    ap.add_argument("--dry-run", action="store_true",
                    help="plan-only mode (default when --confirm-gpu is absent)")
    ap.add_argument("--confirm-gpu", action="store_true",
                    help="explicit confirmation for a real GPU run (still subject to the $15 Modal credit floor)")
    ap.add_argument("--gpu", default=DEFAULT_GPU, help=f"Modal GPU spec (default {DEFAULT_GPU})")
    ap.add_argument("--timeout", type=int, default=GPU_TIMEOUT_S, help="container timeout in seconds")
    ap.add_argument("--dataset", default=DEFAULT_DATASET,
                    help=f"dataset name; only Abdomen CT is allowed (default {DEFAULT_DATASET!r})")
    ap.add_argument("--data-dir", default="/data/AbdomenCTCT",
                    help="unzipped Learn2Reg AbdomenCTCT folder (imagesTr/, labelsTr/) inside the container")
    ap.add_argument("--with-hf-secret", dest="with_hf_secret", action="store_true", default=USE_HF_SECRET,
                    help="wire the huggingface-secret Modal secret into the container")
    ap.add_argument("--no-hf-secret", dest="with_hf_secret", action="store_false")
    ap.add_argument("--trackio", action="store_true", help="also log metrics to trackio when installed")
    ap.add_argument("--scale-reduction", default="none", help="forwarded to the wrapped script")
    ap.add_argument("--script-arg", action="append", default=[],
                    help="extra arg for the wrapped script (repeatable), e.g. --script-arg=--max-pairs "
                         "--script-arg=10 --script-arg=--gt-types --script-arg=translation,affine")
    ap.add_argument("--logs-dir", default=str(c.LOGS))
    ap.add_argument("--results-dir", default=str(c.RESULTS))
    c.add_common_run_args(ap)
    return c.finalize_run_args(ap.parse_args(argv))


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    assert_abdomen_ct_only(args.dataset)  # hard guard runs first, even in dry-run
    if args.timeout > MAX_TIMEOUT_S:
        c.die(f"--timeout {args.timeout}s exceeds the hard cap {MAX_TIMEOUT_S}s")
    command = " ".join([sys.executable, SCRIPT, "--data-dir", args.data_dir,
                        "--scale-reduction", args.scale_reduction, *args.script_arg])
    plan = build_plan(args, command)
    confirm = bool(args.confirm_gpu) and not args.dry_run
    if not confirm:
        c.capture_run_artifacts(SLUG, "dry-run-plan", command, fn=None, real_run=False,
                                logs_dir=args.logs_dir, results_dir=args.results_dir,
                                extra={"plan": plan})
        c.require_gpu_confirmation(False, PAPER_ID, args.gpu, plan["est_cost_usd"],
                                   timeout_s=args.timeout, extra={"plan": plan},
                                   worst_case_cap_usd=plan["worst_case_cap_usd"],
                                   active_cards_usd=args.active_cards_usd)
        return 0  # unreachable: require_gpu_confirmation exits in dry-run mode
    plan = c.require_gpu_confirmation(True, PAPER_ID, args.gpu, plan["est_cost_usd"],
                                      timeout_s=args.timeout, extra={"plan": plan},
                                      worst_case_cap_usd=plan["worst_case_cap_usd"],
                                      active_cards_usd=args.active_cards_usd)

    def _launch() -> int:
        rc = launch_remote(plan, args)
        c.log_to_trackio_if_enabled(args.trackio, project="hack-hf-neurips-repro",
                                    run_name=SLUG,
                                    metrics={"est_cost_usd": plan["est_cost_usd"], "gpu": args.gpu})
        return rc

    artifact = c.capture_run_artifacts(SLUG, "gpu-run", command, fn=_launch, real_run=True,
                                       logs_dir=args.logs_dir, results_dir=args.results_dir,
                                       extra={"plan": plan})
    return artifact["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
