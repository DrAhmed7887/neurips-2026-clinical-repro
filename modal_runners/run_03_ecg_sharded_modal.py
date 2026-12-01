"""Paper 3 (arXiv 2603.14326): ephemeral sharded Modal runner using parallel `.map()`.

Splits PTB-XL cases deterministically across `--num-shards` parallel Modal GPUs
(e.g. 8-10x A10G/L40S/A100) so full 3,084-case runs finish in ~1.5h instead of 13h,
then merges all shard outputs and evaluates on a CPU-only container.

Safety model:
- Ephemeral one-shot App only (never served persistently).
- Defaults to --dry-run (zero Modal calls, zero GPU) unless --confirm-gpu is passed.
- Portfolio credit floor enforces `active_cards_usd + (num_shards * per_shard_cap) <= balance - $15.00`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Optional, Tuple

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modal_runners import common as c  # noqa: E402

PAPER_NO = 3
PAPER_ID = "2603.14326"
SLUG = "ecg-sharded"
SCRIPT = "scripts/run_03_ecg_reasoning.py"
REQUIREMENTS_FILE = "requirements-ecg-reasoning.txt"
DEFAULT_GPU = "A10G"
DEFAULT_NUM_SHARDS = 8
MAX_SHARDS = 32
DEFAULT_TIMEOUT_S = 5400    # 1.5h per shard
MAX_TIMEOUT_S = 4 * 3600    # 4h hard per-shard cap
CPU_MERGE_TIMEOUT_S = 1800
VALID_MODES = ("teacher-forced", "autonomous", "blank-ecg", "mismatched-ecg")


def split_indices(total: int, num_shards: int) -> List[Tuple[int, int]]:
    """Deterministically partition [0, total) across `num_shards` contiguous slices.

    Guarantees non-overlapping [start, end) slices with zero gaps or dropped items.
    If num_shards > total, trailing shards receive empty slices (k, k) at `total`.
    """
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    q, r = divmod(total, num_shards)
    slices: List[Tuple[int, int]] = []
    cur = 0
    for i in range(num_shards):
        width = q + (1 if i < r else 0)
        nxt = cur + width
        slices.append((cur, nxt))
        cur = nxt
    return slices


def sharded_budget(args: argparse.Namespace) -> Dict[str, Any]:
    """Compute per-shard and total portfolio worst-case caps."""
    per_shard_cap = c.worst_case_cap_usd(args.timeout, args.gpu, args.retries)
    total_cap = round(args.num_shards * per_shard_cap, 4)
    per_shard_est = round((args.timeout / 3600.0) * c.gpu_hourly_rate(args.gpu) * 0.6, 4)
    total_est = round(args.num_shards * per_shard_est, 4)
    return {
        "num_shards": args.num_shards,
        "per_shard_worst_case_cap_usd": per_shard_cap,
        "est_cost_usd": min(total_est, total_cap) if args.smoke else total_est,
        "worst_case_cap_usd": total_cap,
        "retries": args.retries,
        "smoke": bool(args.smoke),
        "active_cards_usd": args.active_cards_usd,
        "run_id": args.run_id,
        "warm_cache": bool(args.warm_cache),
        "hf_hub_offline": not bool(args.warm_cache),
        "volumes": {c.ARTIFACTS_VOLUME: c.ARTIFACTS_MOUNT, c.HF_CACHE_VOLUME: c.HF_CACHE_MOUNT},
    }


def build_plan(args: argparse.Namespace, command: str) -> Dict[str, Any]:
    return {
        "paper_no": PAPER_NO,
        "paper_id": PAPER_ID,
        "slug": SLUG,
        "mode_eval": args.mode,
        "model_name": args.model_name,
        "model_variant": args.model_variant,
        "max_samples": args.max_samples,
        "stage1_stratified_n": getattr(args, "stage1_stratified_n", None),
        "wrapped_script": SCRIPT,
        "command": command,
        "requirements_file": REQUIREMENTS_FILE,
        "image_packages": c.load_requirements(c.ROOT / REQUIREMENTS_FILE),
        "gpu": args.gpu,
        "timeout_s": args.timeout,
        "cpu_merge_timeout_s": CPU_MERGE_TIMEOUT_S,
        **sharded_budget(args),
        "hf_secret": c.HF_SECRET_NAME if args.with_hf_secret else None,
        "ptbxl_dir": args.ptbxl_dir,
        "scale_reduction": args.scale_reduction,
    }


def shard_slug(shard_idx: int) -> str:
    return f"{SLUG}-shard-{shard_idx:02d}"


def shard_script_args(
    shard_idx: int,
    num_shards: int,
    *,
    mode: str,
    model_name: str,
    model_variant: str,
    ptbxl_dir: str,
    max_samples: Optional[int],
    stage1_stratified_n: Optional[int] = None,
) -> List[str]:
    """argv for scripts/run_03_ecg_reasoning.py on one shard (the slice itself comes from ECG_SHARD_* env)."""
    is_stage1 = max_samples is not None or stage1_stratified_n is not None
    args = [
        "--stage", "1" if is_stage1 else "2",
        "--ptbxl-dir", ptbxl_dir,
        "--scale-reduction", f"shard {shard_idx + 1}/{num_shards} mode={mode}",
        "--model-name", model_name,
        "--model-variant", model_variant,
    ]
    if stage1_stratified_n is not None:
        args += ["--stage1-stratified-n", str(stage1_stratified_n)]
    if max_samples is not None:
        args += ["--smoke-n", str(max_samples)]
    if is_stage1:
        args += ["--stage1-args=--verbose"]
    return args


# ---------------------------------------------------------------------------
# Merge + evaluate (CPU). Pure helpers so tests can drive them on tmp dirs.
# ---------------------------------------------------------------------------

UPSTREAM_REPO = "https://github.com/Jwoo5/ecg-reasoning-benchmark.git"
UPSTREAM_SHA = "81ed55b79d"  # same pin as scripts/run_03_ecg_reasoning.py::SHA
EVAL_DATASET = "ptbxl"
EVALUATOR = "heuristic"
EXPECTED_DX_CSVS = 17  # PTB-XL target diagnoses in the benchmark
N_BOOT = 2000
BOOT_SEED = 42
UNPARSED_MARKER = "Unable to parse model response:"
# Table 1 p.7 for Qwen3-VL-8B-Instruct (copy of scripts/run_03_ecg_reasoning.py::PAPER; a test keeps them equal)
PAPER_REFERENCE = {"Completion_Hard": 5.80, "Depth": 1.52, "IDA": 53.70, "GT_RDA": 87.48}
PAPER_REFERENCE_FOLDER = "qwen3-vl-hf_8B-Instruct"
# paper metric -> (total.csv column, x100?) ; upstream rates are fractions in [0,1], depth is a raw 0-4 mean
METRIC_COLUMNS: Dict[str, Tuple[str, bool]] = {
    "Completion_Hard": ("completion_hard", True),
    "Depth": ("depth", False),
    "IDA": ("idq_accuracy", True),
    "GT_RDA": ("gt_reasoning_based_diagnosis_accuracy", True),
    "Self_RDA": ("self_reasoning_based_diagnosis_accuracy", True),
}


def model_folder_name(model_name: str, model_variant: str) -> str:
    """Folder upstream inference writes: f"{model}_{variant}" (inference.py::main @81ed55b)."""
    return f"{model_name}_{model_variant}" if model_variant else model_name


def to_paper_units(total_row: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for metric, (col, pct) in METRIC_COLUMNS.items():
        if col not in total_row or str(total_row[col]).strip() == "":
            raise KeyError(f"total.csv lacks column {col!r} (columns: {sorted(total_row)})")
        val = float(total_row[col])
        out[metric] = val * 100.0 if pct else val
    return out


def collect_shard_outputs(
    artifacts_root: "str | pathlib.Path",
    run_id: str,
    num_shards: int,
    folder: str,
) -> Dict[str, Any]:
    """Verify every shard is COMPLETED and gather its prediction JSONs.

    Returns {"errors": [...], "shards": [...], "files": [(shard_idx, dx, sample_id, path)], "expected": int}.
    A shard is accepted only with a COMPLETED marker, a slice_manifest.json, and one non-empty
    <out>/<folder>/ptbxl/<dx>/<id>.json per sample listed in its manifest.
    """
    errors: List[str] = []
    shards: List[Dict[str, Any]] = []
    files: List[Tuple[int, str, str, pathlib.Path]] = []
    seen: Dict[Tuple[str, str], int] = {}
    expected = 0
    for idx in range(num_shards):
        sdir = c.run_dir_for(shard_slug(idx), run_id, artifacts_root)
        rec: Dict[str, Any] = {"shard_idx": idx, "run_dir": str(sdir), "completed": c.is_completed(sdir)}
        shards.append(rec)
        if not rec["completed"]:
            errors.append(f"shard {idx}: no {c.COMPLETED_MARKER} marker in {sdir}")
            continue
        man_path = sdir / "results" / "slice_manifest.json"
        if not man_path.is_file():
            errors.append(f"shard {idx}: missing {man_path}")
            continue
        man = json.loads(man_path.read_text(encoding="utf-8"))
        out_dir = pathlib.Path(man.get("out_dir") or "work/out")
        out_dir = out_dir if out_dir.is_absolute() else sdir / out_dir
        if man.get("model_folder") not in (None, folder):
            errors.append(f"shard {idx}: manifest model_folder {man.get('model_folder')!r} != {folder!r}")
        slice_count = int(man.get("slice_count", -1))
        samples = man.get("samples") or []
        rec.update({"slice_count": slice_count, "start": man.get("start"), "end": man.get("end"),
                    "out_dir": str(out_dir)})
        if slice_count != len(samples):
            errors.append(f"shard {idx}: slice_count {slice_count} != {len(samples)} samples in manifest")
        expected += max(slice_count, 0)
        base = out_dir / folder / EVAL_DATASET
        if samples and not base.is_dir():
            found = sorted(p.parent.parent.relative_to(out_dir).as_posix()
                           for p in out_dir.rglob("*.json") if p.parent.parent.name == EVAL_DATASET)
            errors.append(f"shard {idx}: {base} missing; prediction folders found: {sorted(set(found))[:5]}")
            continue
        n_ok = 0
        for s in samples:
            dx, sid = str(s["target_dx"]), str(s["id"])
            p = base / dx / f"{sid}.json"
            if not (p.is_file() and p.stat().st_size > 0):
                errors.append(f"shard {idx}: missing or empty prediction {p}")
                continue
            if (dx, sid) in seen:
                errors.append(f"shard {idx}: sample {dx}/{sid} also produced by shard {seen[(dx, sid)]}")
                continue
            seen[(dx, sid)] = idx
            files.append((idx, dx, sid, p))
            n_ok += 1
        rec["outputs_found"] = n_ok
    if not errors and len(files) != expected:
        errors.append(f"merged prediction count {len(files)} != sum of shard slice_counts {expected}")
    return {"errors": errors, "shards": shards, "files": files, "expected": expected}


def copy_merged_outputs(files: List[Tuple[int, str, str, pathlib.Path]], merged_out: pathlib.Path,
                        folder: str) -> int:
    """Copy into the layout ecg-reasoning-benchmark-evaluate reads: <root>/<folder>/ptbxl/<dx>/<id>.json."""
    import shutil
    if merged_out.exists():
        shutil.rmtree(merged_out)
    for _idx, dx, sid, src in files:
        dst = merged_out / folder / EVAL_DATASET / dx / f"{sid}.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return len(files)


def _default_run_cmd(cmd: List[str], log_path: pathlib.Path, cwd: Optional[str] = None) -> int:
    import subprocess
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        return subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode


def ensure_upstream_installed(work: pathlib.Path, run_cmd=_default_run_cmd) -> Optional[str]:
    """Install ecg-reasoning-benchmark @ UPSTREAM_SHA with --no-deps when the evaluate CLI is absent.
    Its runtime deps (torch, numpy, wfdb, matplotlib, ecg-plot, pandas==2.2.3, tqdm) are in the image."""
    import shutil
    if shutil.which("ecg-reasoning-benchmark-evaluate"):
        return None
    repo = work / "ecg-reasoning-benchmark"
    logs = work / "install-logs"
    steps = []
    if not repo.exists():
        steps.append((["git", "clone", UPSTREAM_REPO, str(repo)], "clone", None))
    steps += [(["git", "checkout", UPSTREAM_SHA], "checkout", str(repo)),
              ([sys.executable, "-m", "pip", "install", "--no-deps", "-e", "."], "pip", str(repo))]
    for cmd, name, cwd in steps:
        rc = run_cmd(cmd, logs / f"ecg_upstream_{name}.log", cwd=cwd)
        if rc != 0:
            return f"{' '.join(cmd)} exited {rc}; see {logs / f'ecg_upstream_{name}.log'}"
    # this interpreter started before the editable install, so its new .pth is not active here:
    # put the checkout on sys.path for upstream_per_case_metrics (the CLI subprocess needs nothing)
    import importlib
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    importlib.invalidate_caches()
    return None


def _find_ptbxl_database(ptbxl_dir: Optional[str]) -> Optional[pathlib.Path]:
    if not ptbxl_dir:
        return None
    base = pathlib.Path(ptbxl_dir)
    for cand in [base / "ptbxl_database.csv", *sorted(base.glob("*/ptbxl_database.csv"))]:
        if cand.is_file():
            return cand
    return None


def load_patient_map(ptbxl_dir: Optional[str]) -> Dict[str, str]:
    """ecg_id -> patient_id from PTB-XL's ptbxl_database.csv (empty when unavailable)."""
    import csv
    db = _find_ptbxl_database(ptbxl_dir)
    if db is None:
        return {}
    out: Dict[str, str] = {}
    with open(db, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            eid, pid = row.get("ecg_id"), row.get("patient_id")
            if eid and pid:
                out[str(int(float(eid)))] = str(int(float(pid)))
    return out


def upstream_per_case_metrics(paths: List[pathlib.Path], folder: str) -> List[Dict[str, Any]]:
    """Per-case metrics from the upstream heuristic evaluator (one fresh accumulator per case).

    Each row carries the case value and its denominator for every paper metric, so the
    clustered bootstrap reproduces the ratio estimator total.csv uses (sum / count).
    """
    import contextlib
    import io
    from ecg_reasoning_benchmark.evaluators import get_evaluator_cls  # type: ignore

    cls = get_evaluator_cls(EVALUATOR)
    ev = cls(cls.parse_arguments([]))
    rows: List[Dict[str, Any]] = []
    for p in paths:
        result = json.loads(p.read_text(encoding="utf-8"))
        md = result.get("metadata") or {}
        ev.metrics = None
        ev.init_metrics("total", reset=True)
        if md.get("target_dx"):
            ev.init_metrics(str(md["target_dx"]), reset=True)
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate(result)
            row = ev.to_csv_row(ev.reduce_metrics("total"), folder)
        step1_correct = False
        n_step1 = 0
        if not md.get("error"):
            reasoning = (result.get("data") or {}).get("reasoning") or []
            if reasoning and isinstance(reasoning[0], dict) and "criterion_selection" in reasoning[0]:
                cs = reasoning[0]["criterion_selection"]
                n_step1 = 1
                with contextlib.redirect_stdout(io.StringIO()):
                    step1_correct = bool(ev._validate_step(
                        question=cs.get("question", ""),
                        gt=cs.get("answer", ""),
                        model_response=cs.get("model_response"),
                        question_type="criterion_selection",
                    ))
        tot = ev.metrics["total"]
        rows.append({
            "ecg_id": str(md.get("ecg_id")), "id": str(md.get("id")),
            "target_dx": md.get("target_dx"),
            "inference_mode": md.get("inference_mode"),
            "ecg_condition": md.get("ecg_condition"),
            "step1_correct": step1_correct,
            "n_Step1_Accuracy": n_step1,
            "Completion_Hard": float(row["completion_hard"]), "n_Completion_Hard": int(tot["reasoning"]["total"]),
            "IDA": float(row["idq_accuracy"]), "n_IDA": int(tot["initial_diagnostic_question"]["total"]),
            "GT_RDA": float(row["gt_reasoning_based_diagnosis_accuracy"]),
            "n_GT_RDA": int(tot["gt_reasoning_based_diagnosis"]["total"]),
            "Self_RDA": float(row["self_reasoning_based_diagnosis_accuracy"]),
            "n_Self_RDA": int(tot["self_reasoning_based_diagnosis"]["total"]),
            "Depth": float(row["depth"]), "n_Depth": int(tot["reasoning"]["per_loop"]["depth_total"]),
        })
    return rows


def _load_stats_module():
    import importlib
    for cand in ("/repo/scripts", str(c.ROOT / "scripts")):
        if pathlib.Path(cand, "ecg_stats_clustered.py").is_file() and cand not in sys.path:
            sys.path.insert(0, cand)
    return importlib.import_module("ecg_stats_clustered")


def clustered_cis(per_case: List[Dict[str, Any]], patient_map: Dict[str, str],
                  n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, Any]:
    """Cluster-bootstrap CIs (paper units) via scripts/ecg_stats_clustered.py::cluster_bootstrap_ci.

    Clusters are patients when every case's ecg_id maps to a PTB-XL patient_id; otherwise the
    fallback cluster is the ecg_id (labelled, NOT patient-clustered). A case contributes its
    denominator n_<metric> times with value <metric>, so sum/count equals the total.csv ratio.
    """
    stats = _load_stats_module()
    mapped = bool(patient_map) and all(r["ecg_id"] in patient_map for r in per_case)
    level = "patient_id" if mapped else "ecg_id (fallback: patient_id map unavailable or incomplete)"
    out: Dict[str, Any] = {"cluster_level": level, "n_boot": n_boot, "seed": seed, "metrics": {}}
    for metric, (_col, pct) in METRIC_COLUMNS.items():
        recs = []
        for r in per_case:
            cl = patient_map[r["ecg_id"]] if mapped else (r["ecg_id"] if r["ecg_id"] != "None" else r["id"])
            recs.extend({"patient_id": cl, "value": r[metric]} for _ in range(int(r[f"n_{metric}"])))
        if not recs:
            out["metrics"][metric] = {"error": "no cases with a denominator for this metric"}
            continue
        ci = stats.cluster_bootstrap_ci(recs, n_boot=n_boot, seed=seed)
        k = 100.0 if pct else 1.0
        out["metrics"][metric] = {"mean": ci["mean"] * k, "ci_low": ci["ci_low"] * k, "ci_high": ci["ci_high"] * k,
                                  "n_cases": ci["n_cases"], "n_clusters": ci["n_patients"]}
    step1_recs = []
    for r in per_case:
        if "step1_correct" not in r or r["step1_correct"] is None:
            continue
        n_s1 = int(r.get("n_Step1_Accuracy", 1))
        if n_s1 <= 0:
            continue
        cl = patient_map[r["ecg_id"]] if mapped else (r["ecg_id"] if r["ecg_id"] != "None" else r["id"])
        step1_recs.extend({"patient_id": cl, "value": float(r["step1_correct"])} for _ in range(n_s1))
    if step1_recs:
        ci = stats.cluster_bootstrap_ci(step1_recs, n_boot=n_boot, seed=seed)
        out["metrics"]["Step1_Accuracy"] = {
            "mean": ci["mean"] * 100.0, "ci_low": ci["ci_low"] * 100.0, "ci_high": ci["ci_high"] * 100.0,
            "n_cases": ci["n_cases"], "n_clusters": ci["n_patients"],
        }
    return out


def _json_safe(obj: Any) -> Any:
    """Plain JSON types only (no TorchVersion / Path / numpy scalars cross the Modal boundary)."""
    return json.loads(json.dumps(obj, default=str))


def _write_verdict_note(path: pathlib.Path, summary: Dict[str, Any]) -> None:
    m = summary.get("metrics") or {}
    cis = (summary.get("bootstrap") or {}).get("metrics") or {}
    lines = [
        f"# Paper 3 ({PAPER_ID}) sharded merge: {summary['model_folder']} mode={summary['mode']}",
        "",
        f"- Run id: {summary['run_id']} | shards: {summary['num_shards']} | merged predictions: "
        f"{summary['merged_predictions']} (expected {summary['expected_predictions']})",
        f"- Evaluator: {EVALUATOR} (deviation: the paper used a Gemini-3-Flash answer mapper)",
        f"- '{UNPARSED_MARKER}' lines: {summary.get('unable_to_parse_lines')}",
        f"- Bootstrap: n_boot={N_BOOT}, seed={BOOT_SEED}, clusters={(summary.get('bootstrap') or {}).get('cluster_level')}",
        "",
        "| Metric | Ours (paper units) | 95% CI | Paper Table 1 |",
        "|---|---|---|---|",
    ]
    ref = PAPER_REFERENCE if summary["model_folder"] == PAPER_REFERENCE_FOLDER else {}
    for k in list(METRIC_COLUMNS) + (["Step1_Accuracy"] if "Step1_Accuracy" in cis else []):
        ci = cis.get(k) or {}
        ci_txt = f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]" if "ci_low" in ci else "n/a"
        val_num = m.get(k, ci.get("mean"))
        val = f"{val_num:.2f}" if val_num is not None else "n/a"
        lines.append(f"| {k} | {val} | {ci_txt} | {ref.get(k, 'n/a')} |")
    lines += ["", "Verdict: not assigned by the merge step. It reports measurements only; the C3 verdict "
              "is set at the RESULTS_LEDGER gate.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def merge_and_evaluate_local(
    artifacts_root: "str | pathlib.Path",
    run_id: str,
    num_shards: int,
    mode: str,
    model_name: str,
    model_variant: str,
    git_sha: Optional[str],
    ptbxl_dir: Optional[str] = None,
    *,
    run_cmd=_default_run_cmd,
    ensure_installed=ensure_upstream_installed,
    per_case_fn=upstream_per_case_metrics,
) -> Dict[str, Any]:
    """Container-side merge: verify shards, merge JSONs, evaluate, summarise. Returns plain JSON types.

    rc=1 (and no COMPLETED marker) when any shard is missing/incomplete, the merged count differs
    from the sum of shard slice_counts, the evaluator fails, or total.csv is missing.
    """
    import csv
    import shutil

    folder = model_folder_name(model_name, model_variant)
    merged_dir = c.run_dir_for(SLUG, run_id, artifacts_root)
    merged_dir.mkdir(parents=True, exist_ok=True)
    logs_dir, results_dir = merged_dir / "logs", merged_dir / "results"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {
        "run_id": run_id, "mode": mode, "num_shards": num_shards, "model_name": model_name,
        "model_variant": model_variant, "model_folder": folder, "git_sha": git_sha,
        "upstream_sha": UPSTREAM_SHA, "merged_at": c.utc_now(), "errors": [],
    }

    def finish(rc: int, status: str) -> Dict[str, Any]:
        summary["returncode"], summary["status"] = rc, status
        safe = _json_safe(summary)
        (merged_dir / "merge_manifest.json").write_text(json.dumps(safe, indent=2, sort_keys=True) + "\n",
                                                        encoding="utf-8")
        if rc == 0:
            (results_dir / "summary_ecg_sharded.json").write_text(
                json.dumps(safe, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            c.write_completed_marker(merged_dir, 0, run_id)
        return {"returncode": rc, "status": status, "run_id": run_id, "artifact_dir": str(merged_dir),
                "commit_errors": {}, "environment": safe}

    got = collect_shard_outputs(artifacts_root, run_id, num_shards, folder)
    summary.update({"shards": got["shards"], "expected_predictions": got["expected"],
                    "merged_predictions": len(got["files"]),
                    "missing_shards": [s["shard_idx"] for s in got["shards"] if not s["completed"]]})
    if got["errors"]:
        summary["errors"] = got["errors"]
        print("MERGE FAILED:\n  " + "\n  ".join(got["errors"][:20]), file=sys.stderr)
        return finish(1, "missing-shards" if summary["missing_shards"] else "count-mismatch")

    merged_out = merged_dir / "merged_out"
    copy_merged_outputs(got["files"], merged_out, folder)
    err = ensure_installed(merged_dir / "upstream") if ensure_installed else None
    if err:
        summary["errors"].append(f"upstream install failed: {err}")
        return finish(1, "install-failed")
    eval_dir = merged_dir / "eval"
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    eval_log = logs_dir / "ecg_evaluate_merged.log"
    cmd = ["ecg-reasoning-benchmark-evaluate", str(merged_out), "--dataset", EVAL_DATASET,
           "--model", folder, "--evaluator", EVALUATOR, "--save-dir", str(eval_dir)]
    summary["evaluate_command"] = " ".join(cmd)
    rc = run_cmd(cmd, eval_log)
    if rc != 0:
        summary["errors"].append(f"evaluate exited {rc}; see {eval_log}")
        return finish(1, "evaluate-failed")
    csv_dir = eval_dir / EVALUATOR / EVAL_DATASET
    total_csv = csv_dir / "total.csv"
    if not total_csv.is_file():
        summary["errors"].append(f"no total.csv at {total_csv}")
        return finish(1, "evaluate-failed")
    copied = []
    for p in sorted(csv_dir.glob("*.csv")):
        shutil.copy2(p, results_dir / p.name)
        copied.append(p.name)
    dx_csvs = [n for n in copied if n != "total.csv"]
    summary.update({"result_csvs": copied, "dx_csv_count": len(dx_csvs),
                    "dx_csv_expected": EXPECTED_DX_CSVS, "dx_csv_complete": len(dx_csvs) == EXPECTED_DX_CSVS})
    with open(total_csv, newline="", encoding="utf-8") as fh:
        total_row = next(csv.DictReader(fh))
    try:
        summary["metrics"] = to_paper_units(total_row)
    except KeyError as exc:
        summary["errors"].append(str(exc))
        return finish(1, "evaluate-failed")
    summary["total_csv_raw"] = dict(total_row)
    summary["error_samples"] = total_row.get("error_samples")
    summary["unable_to_parse_lines"] = eval_log.read_text(errors="replace").count(UNPARSED_MARKER)
    if folder == PAPER_REFERENCE_FOLDER and mode == "teacher-forced":
        summary["paper_reference"] = dict(PAPER_REFERENCE)

    # Bootstrap CIs never block the merge: a failure is recorded, not raised.
    try:
        per_case = per_case_fn([p for *_r, p in got["files"]], folder)
        pmap = load_patient_map(ptbxl_dir)
        for r in per_case:
            r["patient_id"] = pmap.get(str(r.get("ecg_id")))
        (results_dir / "per_case_metrics.json").write_text(
            json.dumps(_json_safe(per_case), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary["patient_map_size"] = len(pmap)
        summary["bootstrap"] = clustered_cis(per_case, pmap)
        boot = summary["bootstrap"]["metrics"]
        if "Step1_Accuracy" in boot and "mean" in boot["Step1_Accuracy"]:
            summary["metrics"]["Step1_Accuracy"] = boot["Step1_Accuracy"]["mean"]
        summary["bootstrap_point_matches_total_csv"] = {
            k: abs(boot[k]["mean"] - summary["metrics"][k]) < 1e-6
            for k in METRIC_COLUMNS if "mean" in (boot.get(k) or {})}
    except Exception as exc:  # noqa: BLE001
        summary["bootstrap"] = {"error": f"{type(exc).__name__}: {exc}"}
    _write_verdict_note(logs_dir / "verdict-ecg-reasoning.md", summary)
    return finish(0, "completed")


def _execute_shard_work(
    shard_idx: int,
    num_shards: int,
    *,
    mode: str,
    model_name: str,
    model_variant: str,
    ptbxl_dir: str,
    max_samples: Optional[int],
    run_id: str,
    force_rerun: bool,
    warm_cache: bool,
    git_sha: Optional[str],
    volumes: Dict[str, Any],
    stage1_stratified_n: Optional[int] = None,
) -> Dict[str, Any]:
    """Container-side shard execution body (dispatches to sharded runner script)."""
    import json

    # remote_execute(slug=f"{SLUG}-shard-XX", run_id) writes here; merge_and_evaluate reads it back
    shard_dir = c.run_dir_for(shard_slug(shard_idx), run_id, c.ARTIFACTS_MOUNT)
    slice_cfg = json.dumps({
        "shard_idx": shard_idx,
        "num_shards": num_shards,
        "mode": mode,
        "model_name": model_name,
        "model_variant": model_variant,
        "ptbxl_dir": ptbxl_dir,
        "max_samples": max_samples,
        "stage1_stratified_n": stage1_stratified_n,
        "shard_dir": str(shard_dir),
    })
    script_args = shard_script_args(shard_idx, num_shards, mode=mode, model_name=model_name,
                                    model_variant=model_variant, ptbxl_dir=ptbxl_dir,
                                    max_samples=max_samples, stage1_stratified_n=stage1_stratified_n)
    extra_env = {
        "ECG_SHARD_CONFIG_JSON": slice_cfg,
        "ECG_SHARD_INDEX": str(shard_idx),
        "ECG_SHARD_TOTAL": str(num_shards),
        "ECG_SHARD_MODE": mode,
        "ECG_MODEL_NAME": model_name,
        "ECG_MODEL_VARIANT": model_variant,
    }
    return c.remote_execute(
        shard_slug(shard_idx),
        [sys.executable, "/repo/" + SCRIPT, *script_args],
        run_id=run_id,
        force_rerun=force_rerun,
        warm_cache=warm_cache,
        seeds={"shard_idx": str(shard_idx), "num_shards": str(num_shards), "mode": mode},
        git_sha=git_sha,
        volumes=volumes,
        extra_env=extra_env,
    )


def build_app(args: argparse.Namespace):
    """Build the ephemeral sharded Modal app (`run_shard.map` GPU + CPU `merge_and_evaluate`)."""
    modal = c.load_modal()
    packages = c.load_requirements(c.ROOT / REQUIREMENTS_FILE)
    image = (
        modal.Image.debian_slim(python_version=c.container_python_version())
        .apt_install("git", "wget", "unzip")
        .pip_install("uv", "torch==2.6.0", "torchvision==0.21.0", *packages)
    )
    image = c.targeted_local_mounts(image, REQUIREMENTS_FILE)
    app = modal.App(f"hack-hf-neurips-repro-{SLUG}")
    secrets = [modal.Secret.from_name(c.HF_SECRET_NAME)] if args.with_hf_secret else []
    hf_vol = modal.Volume.from_name(c.HF_CACHE_VOLUME, create_if_missing=True)
    repro_vol = modal.Volume.from_name(c.ARTIFACTS_VOLUME, create_if_missing=True)

    @app.function(
        image=image,
        gpu=args.gpu,
        timeout=args.timeout,
        retries=args.retries,
        secrets=secrets,
        serialized=True,
        volumes={c.ARTIFACTS_MOUNT: repro_vol, c.HF_CACHE_MOUNT: hf_vol},
    )
    def run_shard(
        shard_idx: int,
        confirm_gpu: bool,
        num_shards: int,
        mode: str,
        model_name: str,
        model_variant: str,
        ptbxl_dir: str,
        max_samples: Optional[int],
        run_id: str,
        force_rerun: bool,
        warm_cache: bool,
        git_sha: Optional[str],
        stage1_stratified_n: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not confirm_gpu:
            raise ValueError("remote GPU execution refused: pass --confirm-gpu (default is dry-run)")
        vols: Dict[str, Any] = {c.ARTIFACTS_VOLUME: repro_vol}
        if warm_cache:
            vols[c.HF_CACHE_VOLUME] = hf_vol
        return _execute_shard_work(
            shard_idx,
            num_shards,
            mode=mode,
            model_name=model_name,
            model_variant=model_variant,
            ptbxl_dir=ptbxl_dir,
            max_samples=max_samples,
            run_id=run_id,
            force_rerun=force_rerun,
            warm_cache=warm_cache,
            git_sha=git_sha,
            volumes=vols,
            stage1_stratified_n=stage1_stratified_n,
        )

    @app.function(
        image=image,
        timeout=CPU_MERGE_TIMEOUT_S,
        retries=0,
        serialized=True,
        volumes={c.ARTIFACTS_MOUNT: repro_vol},
    )
    def merge_and_evaluate(
        run_id: str,
        num_shards: int,
        mode: str,
        model_name: str,
        model_variant: str,
        git_sha: Optional[str],
        ptbxl_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        repro_vol.reload()  # see every shard's committed writes
        try:
            result = merge_and_evaluate_local(
                c.ARTIFACTS_MOUNT, run_id, num_shards, mode, model_name, model_variant, git_sha, ptbxl_dir)
        finally:
            commit_errors = c.commit_volumes({c.ARTIFACTS_VOLUME: repro_vol})
        result["commit_errors"] = commit_errors
        return _json_safe(result)

    return app, run_shard, merge_and_evaluate


def launch_remote(plan: Dict[str, Any], args: argparse.Namespace) -> int:
    """Execute sharded GPU map followed by CPU merge & evaluation (one-shot)."""
    app, run_shard, merge_and_evaluate = build_app(args)
    confirm = bool(args.confirm_gpu) and not args.dry_run
    git_sha = c.local_git_sha()
    with app.run():
        shard_results = list(
            run_shard.map(
                range(args.num_shards),
                kwargs={
                    "confirm_gpu": confirm,
                    "num_shards": args.num_shards,
                    "mode": args.mode,
                    "model_name": args.model_name,
                    "model_variant": args.model_variant,
                    "ptbxl_dir": args.ptbxl_dir,
                    "max_samples": args.max_samples,
                    "stage1_stratified_n": getattr(args, "stage1_stratified_n", None),
                    "run_id": args.run_id,
                    "force_rerun": args.force_rerun,
                    "warm_cache": args.warm_cache,
                    "git_sha": git_sha,
                },
            )
        )
        failed = [r for r in shard_results if r.get("returncode", 1) not in (0, c.EXIT_ALREADY_COMPLETED)]
        merge_res = merge_and_evaluate.remote(args.run_id, args.num_shards, args.mode, args.model_name,
                                              args.model_variant, git_sha, args.ptbxl_dir)
    plan["shard_results"] = shard_results
    rc = c.record_remote_result(plan, merge_res)
    return rc if not failed else 1


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=f"Paper {PAPER_NO} ({PAPER_ID}) ephemeral sharded Modal runner; dry-run by default."
    )
    ap.add_argument("--dry-run", action="store_true", help="plan-only mode (default when --confirm-gpu absent)")
    ap.add_argument("--confirm-gpu", action="store_true", help="explicit confirmation for real GPU execution")
    ap.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS, help=f"parallel shards 1..{MAX_SHARDS}")
    ap.add_argument("--gpu", default=DEFAULT_GPU, help=f"Modal GPU per shard (default {DEFAULT_GPU})")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S, help="per-shard timeout in seconds")
    ap.add_argument("--mode", choices=VALID_MODES, default="teacher-forced")
    ap.add_argument("--model-name", default="qwen3-vl-hf")
    ap.add_argument("--model-variant", default="8B-Instruct")
    ap.add_argument("--ptbxl-dir", default="/artifacts/datasets/ptb-xl-1.0.3")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--stage1-stratified-n", type=int, default=None)
    ap.add_argument("--with-hf-secret", dest="with_hf_secret", action="store_true", default=False)
    ap.add_argument("--no-hf-secret", dest="with_hf_secret", action="store_false")
    ap.add_argument("--scale-reduction", default="none")
    ap.add_argument("--logs-dir", default=str(c.LOGS))
    ap.add_argument("--results-dir", default=str(c.RESULTS))
    c.add_common_run_args(ap)
    args = c.finalize_run_args(ap.parse_args(argv))
    if not (1 <= args.num_shards <= MAX_SHARDS):
        c.die(f"--num-shards must be in 1..{MAX_SHARDS} (got {args.num_shards}).")
    if args.max_samples is not None and args.max_samples < 1:
        c.die(f"--max-samples must be >= 1 (got {args.max_samples}).")
    if args.stage1_stratified_n is not None and args.stage1_stratified_n < 1:
        c.die(f"--stage1-stratified-n must be >= 1 (got {args.stage1_stratified_n}).")
    return args


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.timeout > MAX_TIMEOUT_S:
        c.die(f"--timeout {args.timeout}s exceeds the hard cap {MAX_TIMEOUT_S}s")
    command = (
        f"modal_runners.run_03_ecg_sharded_modal --num-shards {args.num_shards} "
        f"--gpu {args.gpu} --mode {args.mode} --model-name {args.model_name}"
    )
    plan = build_plan(args, command)
    confirm = bool(args.confirm_gpu) and not args.dry_run
    if not confirm:
        c.capture_run_artifacts(
            SLUG, "dry-run-plan", command, fn=None, real_run=False,
            logs_dir=args.logs_dir, results_dir=args.results_dir, extra={"plan": plan},
        )
        c.require_gpu_confirmation(
            False, PAPER_ID, args.gpu, plan["est_cost_usd"], timeout_s=args.timeout,
            extra={"plan": plan}, worst_case_cap_usd=plan["worst_case_cap_usd"],
            active_cards_usd=args.active_cards_usd,
        )
        return 0
    plan = c.require_gpu_confirmation(
        True, PAPER_ID, args.gpu, plan["est_cost_usd"], timeout_s=args.timeout,
        extra={"plan": plan}, worst_case_cap_usd=plan["worst_case_cap_usd"],
        active_cards_usd=args.active_cards_usd,
    )
    artifact = c.capture_run_artifacts(
        SLUG, "gpu-run", command, fn=lambda: launch_remote(plan, args), real_run=True,
        logs_dir=args.logs_dir, results_dir=args.results_dir, extra={"plan": plan},
    )
    return artifact["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
