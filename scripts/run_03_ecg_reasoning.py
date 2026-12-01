"""Paper 3: ECG-Reasoning-Benchmark (arXiv 2603.14326), Qwen3-VL-8B-Instruct on PTB-XL.

NOT RUN. Source: 03-ecg-reasoning/PLAN-ecg-reasoning.md and the notebook skeleton.
Needs: CUDA GPU (L4 24 GB; A100 if OOM), git, the pins in requirements-ecg-reasoning.txt,
PTB-XL v1.0.3 unpacked locally (--ptbxl-dir). No HF token needed (model is ungated).

Unverified per the PLAN, therefore flags:
- PTB-XL zip URL (PLAN step 1: "verify the zip URL")   -> --download-url, optional; otherwise supply --ptbxl-dir
- Stage 1 subset flag of the inference CLI (PLAN risk)  -> --stage1-args
- total.csv column names (not seen yet)                 -> --metric-map JSON
- total.csv units: rates are fractions in [0,1], Depth is a raw 0-4 mean (verified at 81ed55b) -> --scale-percent
- 'within a few points' tolerance (PLAN success)        -> --tol-points (percent metrics), --tol-depth (Depth, 0-4)
- unmapped-answer rate gate (PLAN: inconclusive)        -> --unmapped-col, --unmapped-max
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import shlex
import sys

import _common as c

SHA = "81ed55b79d"  # PLAN: HEAD 81ed55b79d, release 1.0.0
REPO = "https://github.com/Jwoo5/ecg-reasoning-benchmark.git"
PAPER = {"Completion_Hard": 5.80, "Depth": 1.52, "IDA": 53.70, "GT_RDA": 87.48}  # Table 1 p.7
FALSIFY_COMPLETION = 10.0  # PLAN: "well above ~10%"
FALSIFY_DEPTH = 2.5  # PLAN: "at or above 2.5"
FALSIFY_GT_MINUS_IDA = 20.0  # PLAN: "20+ points" above IDA

# total.csv unit policy (verified upstream at 81ed55b, evaluator.py::reduce_metrics +
# to_csv_row): every accuracy/rate column is a fraction in [0,1] (correct/total),
# while "depth" is depth_avg = depth_sum/depth_total - a mean loop count on the
# paper's 0-4 scale, NOT a fraction. The paper's Table 1 reports the three rate
# metrics as percentages and Depth as a raw 0-4 value.
FRACTION_METRICS = frozenset({"Completion_Hard", "IDA", "GT_RDA"})  # x100 -> percent
RAW_SCALE_METRICS = frozenset({"Depth"})  # 0-4 scale, NEVER x100

DEFAULT_MODEL_NAME = "qwen3-vl-hf"
DEFAULT_MODEL_VARIANT = "8B-Instruct"
SHARD_MODES = ("teacher-forced", "autonomous", "blank-ecg")
QWEN_MODEL_ID_OLD = 'model_id = f"Qwen/Qwen3-VL-{model_variant}"'
QWEN_MODEL_ID_NEW = ('model_id = model_variant if "/" in model_variant '
                     'else f"Qwen/Qwen3-VL-{model_variant}"')
INFER_STEP_OLD = '        if step["question_type"] != "initial_diagnostic_question":'
INFER_STEP_NEW = ('        if step["question_type"] != "initial_diagnostic_question" '
                  'and os.environ.get("ECG_SHARD_MODE") != "autonomous":')
INFER_HDR_TARGET = (
    '    def inference(self, sample: Dict, ecg_base_dir: str, enable_condensed_chat: bool = False) -> Dict:\n'
    '        dx = sample["metadata"]["target_dx"].replace("_", " ")\n\n'
    '        sample_result = sample.copy()\n'
    '        sample_result["metadata"]["model"] = self.model_name\n'
)
INFER_AUTO_META = '        sample_result["metadata"]["inference_mode"] = os.environ.get("ECG_SHARD_MODE", "default")\n'
INFER_BLANK_META = (
    '        if os.environ.get("ECG_SHARD_MODE") == "blank-ecg":\n'
    '            sample_result["metadata"]["ecg_condition"] = "blank_ecg"\n'
)
INFER_VIS_OLD = (
    '        image = Image.open(buf).convert("RGB")\n'
    '        plt.close(fig)\n\n'
    '        return image\n'
)
INFER_VIS_NEW = (
    '        image = Image.open(buf).convert("RGB")\n'
    '        plt.close(fig)\n'
    '        if os.environ.get("ECG_SHARD_MODE") == "blank-ecg":\n'
    '            image = Image.new("RGB", image.size, (255, 255, 255))\n\n'
    '        return image\n'
)


def model_folder(a: argparse.Namespace) -> str:
    """Folder upstream inference writes under --output-dir: f"{model}_{variant}" (inference.py::main @81ed55b).
    A variant holding '/' (a full HF repo id) yields nested folders; the evaluator joins the same string."""
    name = getattr(a, "model_name", None) or DEFAULT_MODEL_NAME
    variant = getattr(a, "model_variant", None) or DEFAULT_MODEL_VARIANT
    return f"{name}_{variant}"


def _local_split_indices(total: int, num_shards: int) -> list[tuple[int, int]]:
    """Identical copy of modal_runners.run_03_ecg_sharded_modal.split_indices (fallback when not importable)."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be >= 1, got {num_shards}")
    if total < 0:
        raise ValueError(f"total must be >= 0, got {total}")
    q, r = divmod(total, num_shards)
    out: list[tuple[int, int]] = []
    cur = 0
    for i in range(num_shards):
        nxt = cur + q + (1 if i < r else 0)
        out.append((cur, nxt))
        cur = nxt
    return out


def split_indices(total: int, num_shards: int) -> list[tuple[int, int]]:
    """Deterministic contiguous shard slices; reuses the Modal runner's helper when importable."""
    try:
        from modal_runners.run_03_ecg_sharded_modal import split_indices as _split
    except Exception:  # noqa: BLE001 - modal_runners absent (e.g. a plain Colab checkout)
        _split = _local_split_indices
    return _split(total, num_shards)


def shard_env() -> tuple[int, int] | None:
    """(shard_idx, shard_total) when ECG_SHARD_INDEX and ECG_SHARD_TOTAL are both set, else None."""
    raw_idx, raw_tot = os.environ.get("ECG_SHARD_INDEX"), os.environ.get("ECG_SHARD_TOTAL")
    if raw_idx is None or raw_tot is None or raw_idx == "" or raw_tot == "":
        return None
    try:
        idx, tot = int(raw_idx), int(raw_tot)
    except ValueError:
        c.die(f"ECG_SHARD_INDEX={raw_idx!r} / ECG_SHARD_TOTAL={raw_tot!r} must be integers.")
    if tot < 1 or not (0 <= idx < tot):
        c.die(f"shard index {idx} out of range for ECG_SHARD_TOTAL={tot}.")
    return idx, tot


def paper_units(metric: str, value: float, mode: str = "auto") -> float:
    """Convert one total.csv value to the paper's Table 1 units.

    Upstream writes rate/accuracy columns as fractions in [0.0, 1.0]; the paper
    reports them as percentages. mode: "auto" (default) multiplies values in
    [0,1] by 100 and passes larger values through (a value > 1 cannot be a
    fraction); "always" multiplies unconditionally; "never" keeps the raw value.
    Depth lives on the 0-4 scale and is returned unchanged in EVERY mode - it is
    never multiplied by 100.
    """
    if metric in RAW_SCALE_METRICS:
        return value
    if metric not in FRACTION_METRICS:
        raise ValueError(f"unknown metric {metric!r}; expected one of {sorted(FRACTION_METRICS | RAW_SCALE_METRICS)}")
    if mode == "never":
        return value
    if mode == "always":
        return value * 100.0
    if mode == "auto":
        return value * 100.0 if 0.0 <= value <= 1.0 else value
    raise ValueError(f"unknown --scale-percent mode {mode!r}")


def find_ptbxl_root(base: pathlib.Path) -> pathlib.Path | None:
    """base itself, or its single nested dir (PhysioNet zip), holding records100/ and records500/."""
    def ok(p: pathlib.Path) -> bool:
        return (p / "records100").is_dir() and (p / "records500").is_dir()
    if ok(base):
        return base
    hits = [d for d in sorted(base.iterdir()) if d.is_dir() and ok(d)] if base.is_dir() else []
    return hits[0] if len(hits) == 1 else None


def decide_verdict(ours: dict[str, float], tol_points: float, tol_depth: float,
                   unmapped: float, unmapped_max: float) -> str:
    """Percent metrics use tol_points; Depth (0-4 scale) uses tol_depth. A high unmapped
    rate makes any result inconclusive (PLAN: 'heuristic evaluator maps too few answers')."""
    if unmapped > unmapped_max:
        return "inconclusive"
    falsified = (ours["Completion_Hard"] > FALSIFY_COMPLETION or ours["Depth"] >= FALSIFY_DEPTH
                 or ours["GT_RDA"] - ours["IDA"] < FALSIFY_GT_MINUS_IDA)
    if falsified:
        return "falsified"
    close = all(abs(ours[k] - PAPER[k]) <= (tol_depth if k == "Depth" else tol_points) for k in PAPER)
    return "verified" if close else "inconclusive"


def stage1_stratified_run(a: argparse.Namespace, repo: pathlib.Path, infer: list[str],
                          out: pathlib.Path, ev: pathlib.Path) -> None:
    """Stage 1 stratified gate: deterministic first N per sorted metadata.target_dx."""
    import collections
    import shutil
    data = repo / "data" / "ptbxl.jsonl"
    full = repo / "data" / "ptbxl.jsonl.full"
    if full.exists():
        full.replace(data)
    data.replace(full)
    try:
        by_dx: dict[str, list[str]] = collections.defaultdict(list)
        with open(full, encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                dx = str(rec["metadata"]["target_dx"])
                by_dx[dx].append(ln)
        sub: list[str] = []
        counts: dict[str, int] = {}
        for dx in sorted(by_dx):
            picked = by_dx[dx][:a.stage1_stratified_n]
            counts[dx] = len(picked)
            sub.extend(picked)
        print(f"stage1 stratified sample count={len(sub)} per_dx={counts}")
        data.write_text("".join(sub), encoding="utf-8")
        c.run(infer, "ecg_inference_stage1", cwd=repo)
        c.run(["ecg-reasoning-benchmark-evaluate", str(out), "--dataset", "ptbxl",
               "--model", model_folder(a), "--evaluator", "heuristic",
               "--save-dir", str(ev)], "ecg_evaluate_stage1", cwd=repo)
        c.RESULTS.mkdir(parents=True, exist_ok=True)
        for csv_path in sorted(ev.rglob("*.csv")):
            shutil.copy2(csv_path, c.RESULTS / f"stage1_{csv_path.name}")
        totals = sorted(ev.rglob("total.csv"))
        if not totals:
            c.die(f"no total.csv under {ev}; see logs/ecg_evaluate_stage1.log")
        import csv
        with open(totals[0], newline="", encoding="utf-8") as cf:
            row = next(csv.DictReader(cf))
        cmap = {"Completion_Hard": "completion_hard", "Depth": "depth",
                "IDA": "idq_accuracy", "GT_RDA": "gt_reasoning_based_diagnosis_accuracy"}
        metrics = {k: paper_units(k, float(row[col]), mode=a.scale_percent)
                   for k, col in cmap.items()}
        err_samples = int(float(row["error_samples"])) if "error_samples" in row else 0
        log = (c.LOGS / "ecg_evaluate_stage1.log").read_text(errors="replace")
        unparsed = log.count("Unable to parse model response:")
        (c.RESULTS / "summary_ecg_stage1.json").write_text(json.dumps({
            "n_cases": len(sub), "per_dx_counts": counts, "metrics": metrics,
            "error_samples": err_samples, "unable_to_parse_lines": unparsed,
        }, indent=2))
        print(f"stage1 metrics={metrics} error_samples={err_samples} unable_to_parse={unparsed}")
    finally:
        if full.exists():
            full.replace(data)
    print("stage 1 stratified gate finished; ptbxl.jsonl restored; no verdict.")


def smoke_run(a: argparse.Namespace, repo: pathlib.Path, infer: list[str],
              out: pathlib.Path, ev: pathlib.Path) -> None:
    """Stage 1 smoke: first --smoke-n records only; ptbxl.jsonl is always restored."""
    data = repo / "data" / "ptbxl.jsonl"
    full = repo / "data" / "ptbxl.jsonl.full"
    if full.exists():  # an earlier smoke run died before restoring: the .full copy is the truth
        full.replace(data)
    data.replace(full)
    try:
        with open(full, encoding="utf-8") as fh:
            lines = [ln for _, ln in zip(range(a.smoke_n), fh)]
        if not lines:
            c.die("ptbxl.jsonl is empty; nothing to smoke-test.")
        rec = json.loads(lines[0])  # structure only, no text dump
        print("first record keys/types:", {k: type(v).__name__ for k, v in sorted(rec.items())})
        for sub in ("metadata", "data"):
            if isinstance(rec.get(sub), dict):
                print(f"first record[{sub}] keys/types:",
                      {k: type(v).__name__ for k, v in sorted(rec[sub].items())})
        data.write_text("".join(lines), encoding="utf-8")
        c.run(infer, "ecg_inference_smoke", cwd=repo)
        c.run(["ecg-reasoning-benchmark-evaluate", str(out), "--dataset", "ptbxl",
               "--model", model_folder(a), "--evaluator", "heuristic",
               "--save-dir", str(ev)], "ecg_evaluate_smoke", cwd=repo)
        totals = sorted(ev.rglob("total.csv"))
        if not totals:
            c.die(f"no total.csv under {ev}; see logs/ecg_evaluate_smoke.log")
        import pandas as pd
        df = pd.read_csv(totals[0])
        print(f"total.csv columns: {list(df.columns)}")
        print(f"total.csv first row: {df.iloc[0].to_dict()}")
        log = (c.LOGS / "ecg_evaluate_smoke.log").read_text(errors="replace")
        print(f"'Unable to parse model response:' lines: {log.count('Unable to parse model response:')}")
    finally:
        if full.exists():
            full.replace(data)
    print("stage 1 smoke finished; ptbxl.jsonl restored; no verdict.")


def patch_flash_attn_if_missing(repo: pathlib.Path) -> bool:
    """Replace hardcoded flash_attention_2 with sdpa when flash_attn is not installed."""
    if importlib.util.find_spec("flash_attn") is not None:
        return False
    target = repo / "ecg_reasoning_benchmark" / "models" / "qwen3vl" / "qwen3_vl_hf.py"
    if not target.is_file():
        return False
    text = target.read_text(encoding="utf-8")
    old = 'attn_implementation="flash_attention_2"'
    new = 'attn_implementation="sdpa"'
    if new in text and old not in text:
        return False
    if old not in text:
        c.die(f"expected {old!r} in {target} (upstream layout changed)")
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"patched {target}: flash_attention_2 -> sdpa (flash_attn not installed)")
    return True


def patch_model_loader(repo: pathlib.Path, model_variant: str) -> dict[str, bool]:
    """Patch upstream qwen3_vl_hf.py in place (idempotent).

    1. flash_attention_2 -> sdpa when flash_attn is not installed (unchanged behaviour).
    2. When model_variant holds '/' (a full HF repo id such as 'PKUDigitalHealth/ECG-R1-8B-RL'),
       make model_id use the variant directly instead of f"Qwen/Qwen3-VL-{model_variant}".
       The patched line keeps the old f-string for plain variants, so '8B-Instruct' still
       resolves to 'Qwen/Qwen3-VL-8B-Instruct'.
    """
    done = {"sdpa": patch_flash_attn_if_missing(repo), "repo_id": False}
    if "/" not in (model_variant or ""):
        return done
    target = repo / "ecg_reasoning_benchmark" / "models" / "qwen3vl" / "qwen3_vl_hf.py"
    if not target.is_file():
        c.die(f"{target} missing; cannot load repo-id variant {model_variant!r} (upstream layout changed)")
    text = target.read_text(encoding="utf-8")
    if QWEN_MODEL_ID_NEW in text:
        return done
    if QWEN_MODEL_ID_OLD not in text:
        c.die(f"expected {QWEN_MODEL_ID_OLD!r} in {target} (upstream layout changed)")
    target.write_text(text.replace(QWEN_MODEL_ID_OLD, QWEN_MODEL_ID_NEW, 1), encoding="utf-8")
    print(f"patched {target}: model_id uses the repo-id variant directly ({model_variant})")
    done["repo_id"] = True
    return done


def patch_inference_mode(repo: pathlib.Path, mode: str) -> dict[str, bool]:
    """Patch upstream inference.py in place for autonomous or blank-ecg modes (idempotent, fail-closed)."""
    if mode not in SHARD_MODES:
        c.die(f"ECG_SHARD_MODE={mode!r} is not implemented in this script (supported: {SHARD_MODES}).")
    done = {"autonomous": False, "blank_ecg": False}
    if mode == "teacher-forced":
        return done
    target = repo / "ecg_reasoning_benchmark" / "inference.py"
    if not target.is_file():
        c.die(f"{target} missing; cannot patch inference mode {mode!r} (upstream layout changed)")
    text = target.read_text(encoding="utf-8")
    if mode == "autonomous":
        changed = False
        if INFER_STEP_NEW not in text:
            if INFER_STEP_OLD not in text:
                c.die(f"expected {INFER_STEP_OLD!r} in {target} (upstream layout changed)")
            text = text.replace(INFER_STEP_OLD, INFER_STEP_NEW, 1)
            changed = True
        if INFER_AUTO_META not in text:
            if INFER_HDR_TARGET not in text:
                c.die(f"expected inference() header in {target} (upstream layout changed)")
            text = text.replace(INFER_HDR_TARGET, INFER_HDR_TARGET + INFER_AUTO_META, 1)
            changed = True
        if changed:
            target.write_text(text, encoding="utf-8")
            print(f"patched {target}: autonomous rollout enabled (zero GT in history)")
            done["autonomous"] = True
    elif mode == "blank-ecg":
        changed = False
        if INFER_VIS_NEW not in text:
            if INFER_VIS_OLD not in text:
                c.die(f"expected visualize_ecg() return block in {target} (upstream layout changed)")
            text = text.replace(INFER_VIS_OLD, INFER_VIS_NEW, 1)
            changed = True
        if INFER_BLANK_META not in text:
            if INFER_HDR_TARGET not in text:
                c.die(f"expected inference() header in {target} (upstream layout changed)")
            text = text.replace(INFER_HDR_TARGET, INFER_HDR_TARGET + INFER_BLANK_META, 1)
            changed = True
        if changed:
            target.write_text(text, encoding="utf-8")
            print(f"patched {target}: blank-ecg visual control enabled")
            done["blank_ecg"] = True
    return done


def _nonempty(path: pathlib.Path) -> bool:
    """Upstream reserves a sample with a zero-byte file before writing it; empty = not done."""
    return path.is_file() and path.stat().st_size > 0


def _expected_output(out: pathlib.Path, folder: str, dx: str, sample_id: str) -> pathlib.Path:
    """Upstream save path: <out>/<model>_<variant>/ptbxl/<target_dx>/<id>.json (inference.py @81ed55b)."""
    return out / folder / "ptbxl" / dx / f"{sample_id}.json"


def shard_run(a: argparse.Namespace, repo: pathlib.Path, infer: list[str], out: pathlib.Path,
              shard_idx: int, shard_total: int, mode: str) -> dict:
    """Run one deterministic shard of data/ptbxl.jsonl; ptbxl.jsonl is always restored.

    Lines (optionally truncated to --smoke-n first) are split with split_indices(); this shard's
    slice is written to data/ptbxl.jsonl, inference writes into `out`, and a slice_manifest.json
    (shard_idx, num_shards, start, end, total_lines, slice_count, sample ids/keys) goes to
    c.RESULTS. No evaluation and no verdict here: merge_and_evaluate does both on the union.
    """
    data = repo / "data" / "ptbxl.jsonl"
    full = repo / "data" / "ptbxl.jsonl.full"
    if full.exists():  # an earlier run died before restoring: the .full copy is the truth
        full.replace(data)
    data.replace(full)
    folder = model_folder(a)
    try:
        with open(full, encoding="utf-8") as fh:
            lines = [ln if ln.endswith("\n") else ln + "\n" for ln in fh if ln.strip()]
        strat_n = getattr(a, "stage1_stratified_n", None)
        if strat_n is not None:
            import collections
            by_dx: dict[str, list[str]] = collections.defaultdict(list)
            for ln in lines:
                rec = json.loads(ln)
                dx = str(rec["metadata"]["target_dx"])
                by_dx[dx].append(ln)
            sub: list[str] = []
            for dx in sorted(by_dx):
                sub.extend(by_dx[dx][:strat_n])
            lines = sub
        if a.smoke_n is not None:
            lines = lines[:a.smoke_n]
        start, end = split_indices(len(lines), shard_total)[shard_idx]
        part = lines[start:end]
        keys: list[dict[str, str]] = []
        for ln in part:
            md = json.loads(ln).get("metadata") or {}
            keys.append({"id": str(md.get("id")), "target_dx": str(md.get("target_dx")),
                         "ecg_id": str(md.get("ecg_id"))})
        run_dir = os.environ.get("REPRO_RUN_DIR")
        out_rel = (os.path.relpath(out, run_dir) if run_dir and str(out).startswith(run_dir) else str(out))
        manifest = {
            "shard_idx": shard_idx, "num_shards": shard_total, "start": start, "end": end,
            "total_lines": len(lines), "slice_count": len(part), "smoke_n": a.smoke_n,
            "stage1_stratified_n": strat_n,
            "mode": mode, "model_folder": folder, "out_dir": out_rel,
            "sample_ids": [k["id"] for k in keys], "samples": keys,
        }
        c.RESULTS.mkdir(parents=True, exist_ok=True)
        man_path = c.RESULTS / "slice_manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        data.write_text("".join(part), encoding="utf-8")
        if part:
            c.run(infer, f"ecg_inference_shard{shard_idx:02d}", cwd=repo)
        missing = [k["id"] for k in keys
                   if not _nonempty(_expected_output(out, folder, k["target_dx"], k["id"]))]
        manifest.update({"outputs_found": len(keys) - len(missing), "outputs_missing": missing})
        man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"shard {shard_idx + 1}/{shard_total} summary: lines[{start}:{end}] of {len(lines)} -> "
              f"slice_count={len(part)} outputs_found={manifest['outputs_found']} "
              f"missing={len(missing)} folder={folder} manifest={man_path}")
        if missing:
            c.die(f"shard {shard_idx}: {len(missing)} expected prediction JSONs missing or empty "
                  f"under {out / folder / 'ptbxl'} (first: {missing[:5]})")
    finally:
        if full.exists():
            full.replace(data)
    print("shard finished; ptbxl.jsonl restored; no evaluation or verdict on a single shard.")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True,
                    help="1 = stratified 340-sample gate (no verdict); 2 = all 3,084 samples (resumes; CLI skips finished samples)")
    ap.add_argument("--workdir", default=str((pathlib.Path(os.environ["REPRO_RUN_DIR"]) / "work") if os.environ.get("REPRO_RUN_DIR") else (c.ROOT / "work" / "ecg")))
    ap.add_argument("--ptbxl-dir", required=True, help="dir holding records100/ and records500/ (PTB-XL v1.0.3)")
    ap.add_argument("--download-url", help="optional PTB-XL zip URL; used only if --ptbxl-dir is missing")
    ap.add_argument("--stage1-args", help="inference-CLI flags that select 340 samples; check --help (PLAN risk)")
    ap.add_argument("--metric-map", help='JSON mapping our metric -> total.csv column, keys: ' + ", ".join(PAPER))
    ap.add_argument("--tol-points", type=float, help="PLAN says 'within a few points'; tolerance for the percent metrics")
    ap.add_argument("--tol-depth", type=float, help="tolerance for Depth (0-4 scale, not percent)")
    ap.add_argument("--unmapped-col", help="total.csv column with the heuristic evaluator's unmapped-answer rate")
    ap.add_argument("--unmapped-max", type=float, help="above this unmapped rate (same units as the column) the verdict is inconclusive")
    ap.add_argument("--scale-percent", choices=["auto", "always", "never"], default="auto",
                    help="total.csv rates are fractions in [0,1] upstream (verified at 81ed55b); 'auto' (default) "
                         "multiplies values in [0,1] by 100 to reach the paper's percent units and passes larger "
                         "values through; 'always' multiplies unconditionally; 'never' uses raw values. "
                         "Depth (0-4 scale) is NEVER multiplied by 100 in any mode.")
    ap.add_argument("--smoke-n", type=int, default=None,
                    help="stage 1 only: truncate data/ptbxl.jsonl to the first N records, run inference + "
                         "heuristic evaluate, then restore the file")
    ap.add_argument("--stage1-stratified-n", type=int, default=None,
                    help="stage 1 only: stratified deterministic first N per metadata.target_dx (e.g. 20 -> 340 cases)")
    ap.add_argument("--scale-reduction", required=True)
    ap.add_argument("--model-name", default=os.environ.get("ECG_MODEL_NAME") or DEFAULT_MODEL_NAME,
                    help=f"upstream --model (env ECG_MODEL_NAME, default {DEFAULT_MODEL_NAME})")
    ap.add_argument("--model-variant", default=os.environ.get("ECG_MODEL_VARIANT") or DEFAULT_MODEL_VARIANT,
                    help=f"upstream --model-variant (env ECG_MODEL_VARIANT, default {DEFAULT_MODEL_VARIANT}); "
                         "a value with '/' is a full HF repo id, e.g. PKUDigitalHealth/ECG-R1-8B-RL")
    a = ap.parse_args()

    shard = shard_env()
    shard_mode = os.environ.get("ECG_SHARD_MODE") or "teacher-forced"
    if shard is not None and shard_mode not in SHARD_MODES:  # fail before the GPU check, not after
        c.die(f"ECG_SHARD_MODE={shard_mode!r} is not implemented in this script (supported: {SHARD_MODES}).")
    if a.stage == 2 and shard is None:  # fail before hours of inference, not after; shards never decide a verdict
        if a.tol_points is None or a.tol_depth is None or a.unmapped_col is None or a.unmapped_max is None:
            c.die("stage 2 needs --metric-map, --tol-points, --tol-depth, --unmapped-col and --unmapped-max.")
        try:
            pre = json.loads(a.metric_map or "")
        except ValueError:
            c.die("--metric-map is missing or not valid JSON.")
        if not isinstance(pre, dict) or [k for k in PAPER if k not in pre]:
            c.die(f"--metric-map must be a JSON object with keys {list(PAPER)}.")
    c.require_cuda(22)
    work = pathlib.Path(a.workdir)
    repo = (pathlib.Path("/tmp/work/ecg/ecg-reasoning-benchmark")
            if os.environ.get("REPRO_RUN_DIR") else (work / "ecg-reasoning-benchmark"))
    repo.parent.mkdir(parents=True, exist_ok=True)
    out, ev = work / "out", work / "eval"
    work.mkdir(parents=True, exist_ok=True)
    ptb = pathlib.Path(a.ptbxl_dir)
    if not (ptb / "records100").is_dir() or not (ptb / "records500").is_dir():
        if not a.download_url:
            c.die(f"{ptb} lacks records100/ and records500/. Download PTB-XL v1.0.3 (CC BY 4.0) or pass --download-url.")
        ptb.mkdir(parents=True, exist_ok=True)
        c.run(["wget", "-q", "-c", a.download_url, "-O", str(work / "ptbxl.zip")], "ecg_ptbxl_download")
        c.run(["unzip", "-q", "-o", str(work / "ptbxl.zip"), "-d", str(ptb)], "ecg_ptbxl_unzip")
        root = find_ptbxl_root(ptb)
        if root is None:
            c.die(f"after unzip, no records100/ + records500/ under {ptb} (directly or in one nested folder).")
        ptb = root
    if a.stage == 1 and shard is None:
        c.require_arg(a.stage1_args, "--stage1-args", "PLAN-ECG: sample-subset flag not confirmed, read `ecg-reasoning-benchmark-inference --help`")

    if not repo.exists():
        c.run(["git", "clone", REPO, str(repo)], "ecg_clone")
    c.run(["git", "checkout", SHA], "ecg_checkout", cwd=repo)
    patch_model_loader(repo, a.model_variant)
    patch_inference_mode(repo, shard_mode)
    c.run([sys.executable, "-m", "pip", "install", "-r", str(c.ROOT / "requirements-ecg-reasoning.txt")], "ecg_pip_install")
    c.run([sys.executable, "-m", "pip", "install", "-e", "."], "ecg_pip_install_repo", cwd=repo)
    c.freeze_versions("ecg")

    infer = ["ecg-reasoning-benchmark-inference", "data/", "--dataset", "ptbxl", "--model", a.model_name,
             "--model-variant", a.model_variant, "--ecg-base-dir", str(ptb), "--output-dir", str(out),
             "--enable-condensed-chat"]
    if a.stage == 1 and a.stage1_args:
        infer += shlex.split(a.stage1_args)
    if shard is not None:
        # each shard is the only writer of its out/ dir, so a zero-byte file means an interrupted
        # sample from an earlier attempt of this run id: redo it instead of skipping it
        infer.append("--do-not-skip-empty-output")
        shard_run(a, repo, infer, out, shard[0], shard[1], shard_mode)
        return
    if a.stage == 1 and a.smoke_n is not None:
        smoke_run(a, repo, infer, out, ev)
        return
    if a.stage == 1 and a.stage1_stratified_n is not None:
        stage1_stratified_run(a, repo, infer, out, ev)
        return
    c.run(infer, f"ecg_inference_stage{a.stage}", cwd=repo)
    if a.stage == 1:
        print("stage 1 finished (pipeline and throughput check); no verdict for the gate run.")
        return

    c.run(["ecg-reasoning-benchmark-evaluate", str(out), "--dataset", "ptbxl", "--model", model_folder(a),
           "--evaluator", "heuristic", "--save-dir", str(ev)], "ecg_evaluate", cwd=repo)
    totals = sorted(ev.rglob("total.csv"))
    if not totals:
        c.die(f"no total.csv under {ev}; see logs/ecg_evaluate.log")
    import pandas as pd
    df = pd.read_csv(totals[0])
    cmap = json.loads(a.metric_map)
    bad = [k for k in PAPER if cmap[k] not in df.columns]
    if bad:
        c.die(f"--metric-map invalid for {bad}. total.csv columns: {list(df.columns)}")
    if a.unmapped_col not in df.columns:
        c.die(f"--unmapped-col {a.unmapped_col!r} not in total.csv columns: {list(df.columns)}")
    # assumes one aggregate row; check total.csv shape on first run
    ours_raw = {k: float(df[cmap[k]].iloc[0]) for k in PAPER}
    ours = {k: paper_units(k, ours_raw[k], mode=a.scale_percent) for k in PAPER}
    for k in PAPER:
        raw = ours_raw[k]
        if k in RAW_SCALE_METRICS:
            note = "Depth on its 0-4 scale, never multiplied by 100"
        elif a.scale_percent == "never":
            note = "mode=never: raw total.csv value used"
        elif a.scale_percent == "always" or 0.0 <= raw <= 1.0:
            note = "fraction in [0,1] x100 -> paper percent units"
        else:
            note = "value > 1 cannot be a fraction: passed through unscaled (auto)"
        print(f"[units] {k} <- total.csv[{cmap[k]}] = {raw} -> {ours[k]} ({note})")
    unmapped = float(df[a.unmapped_col].iloc[0])  # gate column (e.g. error_samples count) stays in its native units

    verdict = decide_verdict(ours, a.tol_points, a.tol_depth, unmapped, a.unmapped_max)
    c.write_verdict("ecg-reasoning", 3, "2603.14326",
                    "; ".join(f"{k} {v}" for k, v in PAPER.items()) + " (Table 1 p.7)",
                    "; ".join(f"{k} {v:.2f}" for k, v in ours.items()), verdict, a.scale_reduction, " ".join(sys.argv),
                    "Deviation: heuristic evaluator instead of the paper's Gemini-3-Flash mapper. "
                    f"Unmapped-answer rate: {unmapped} (inconclusive above {a.unmapped_max}). "
                    f"Tolerance for 'verified': {a.tol_points} points (percent metrics), {a.tol_depth} (Depth).")


if __name__ == "__main__":
    main()
