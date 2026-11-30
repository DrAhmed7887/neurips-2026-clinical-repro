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
import json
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True,
                    help="1 = stratified 340-sample gate (no verdict); 2 = all 3,084 samples (resumes; CLI skips finished samples)")
    ap.add_argument("--workdir", default=str(c.ROOT / "work" / "ecg"))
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
    ap.add_argument("--scale-reduction", required=True)
    a = ap.parse_args()

    if a.stage == 2:  # fail before hours of inference, not after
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
    repo = work / "ecg-reasoning-benchmark"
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
    if a.stage == 1:
        c.require_arg(a.stage1_args, "--stage1-args", "PLAN-ECG: sample-subset flag not confirmed, read `ecg-reasoning-benchmark-inference --help`")

    if not repo.exists():
        c.run(["git", "clone", REPO, str(repo)], "ecg_clone")
    c.run(["git", "checkout", SHA], "ecg_checkout", cwd=repo)
    c.run([sys.executable, "-m", "pip", "install", "-r", str(c.ROOT / "requirements-ecg-reasoning.txt")], "ecg_pip_install")
    c.run([sys.executable, "-m", "pip", "install", "-e", "."], "ecg_pip_install_repo", cwd=repo)
    c.freeze_versions("ecg")

    infer = ["ecg-reasoning-benchmark-inference", "data/", "--dataset", "ptbxl", "--model", "qwen3-vl-hf",
             "--model-variant", "8B-Instruct", "--ecg-base-dir", str(ptb), "--output-dir", str(out),
             "--enable-condensed-chat"]
    if a.stage == 1:
        infer += shlex.split(a.stage1_args)
    c.run(infer, f"ecg_inference_stage{a.stage}", cwd=repo)
    if a.stage == 1:
        print("stage 1 finished (pipeline and throughput check); no verdict for the gate run.")
        return

    c.run(["ecg-reasoning-benchmark-evaluate", str(out), "--dataset", "ptbxl", "--model", "qwen3-vl-hf_8B-Instruct",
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
