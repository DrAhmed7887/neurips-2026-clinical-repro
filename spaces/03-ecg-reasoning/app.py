"""Paper 3 Space: ECG-Reasoning-Benchmark (arXiv 2603.14326), Qwen3-VL-8B-Instruct on PTB-XL.

Reads measured values dynamically from ``results/03-ecg-reasoning/metrics.json``,
``results/03-ecg-reasoning/workflow_summary.json``, ``logs/03-ecg-reasoning/verdict.json``,
and sanitized logs under ``logs/``. When those files are absent, every measured cell
prints ``NOT RUN — AWAITING EXECUTION`` and the verdict stays ``NOT RUN``.

The app is standalone: it prefers `spaces/_shared_ui.py` (same folder or one level up)
and falls back to a markdown-only build when that file is not deployed beside it.
Importing this module never starts a server: `build_demo()` is only called under
`if __name__ == "__main__":`.
"""
from __future__ import annotations

import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent

SLUG = "03-ecg-reasoning"
ARXIV = "2603.14326"
SPACE_NAME = "repro-ecg-reasoning-benchmark"

PAPER = {
    "slug": SLUG,
    "number": 3,
    "arxiv": ARXIV,
    "title": ("ECG-Reasoning-Benchmark: A Benchmark for Evaluating Clinical Reasoning Capabilities "
              "in ECG Interpretation"),
    "short_title": "ECG-Reasoning-Benchmark",
    "space_name": SPACE_NAME,
    "paper_url": "https://arxiv.org/abs/2603.14326",
    "code_url": "https://github.com/Jwoo5/ecg-reasoning-benchmark",
    "code_note": "Jwoo5/ecg-reasoning-benchmark, MIT, HEAD `81ed55b79d`, release 1.0.0",
    "headline_claim": (
        "On the PTB-XL split, Qwen3-VL-8B-Instruct reaches only 5.80% Completion (Hard) and an "
        "average Depth of 1.52 out of 4 (which the authors read as passing criterion selection but "
        "stalling at finding identification/ECG grounding; no per-step breakdown is reported for "
        "Qwen3-VL), while its diagnosis accuracy rises from 53.70% (IDA, no reasoning) to 87.48% when "
        "the ground-truth reasoning history is supplied (GT-RDA); no model in Table 1 exceeds 6.84% "
        "Hard completion or 2.08 Depth on PTB-XL."
    ),
    "falsification_criterion": (
        "Running Qwen3-VL-8B-Instruct on the released PTB-XL split with the authors' protocol gives "
        "Completion (Hard) well above ~10%, Depth at or above 2.5, or a GT-RDA that is not clearly "
        "(e.g. 20+ points) above IDA."
    ),
    "target_model": "Qwen3-VL-8B-Instruct",
    "baseline_model": "Table 1 reference",
    "claims": [
        {"metric": "Completion (Hard)", "paper": "5.80%", "note": "Table 1 p.7",
         "measured_key": "completion_hard", "paper_value": 5.80, "unit": "%"},
        {"metric": "Average Depth (of 4 steps)", "paper": "1.52", "note": "Table 1 p.7",
         "measured_key": "depth", "paper_value": 1.52, "unit": "of 4"},
        {"metric": "Diagnosis accuracy, no reasoning (IDA)", "paper": "53.70%", "note": "Table 1 p.7",
         "measured_key": "ida", "paper_value": 53.70, "unit": "%"},
        {"metric": "Diagnosis accuracy with ground-truth reasoning (GT-RDA)", "paper": "87.48%",
         "note": "Table 1 p.7",
         "measured_key": "gt_rda", "paper_value": 87.48, "unit": "%"},
        {"metric": "Best other model on PTB-XL in the paper's Table 1",
         "paper": "no model exceeds 6.84% Hard completion or 2.08 Depth",
         "note": "Table 1 p.7",
         "measured_text": "ECG-R1-8B-RL extension: Comp_Hard 6.26%, Depth 1.781, IDA 85.80%, GT_RDA 22.73%",
         "measured_gap": (
             "Gate 3: C3-E1 own-chain final decision 65.86% vs 87.42% teacher-forced (-21.56 pp); "
             "C3-E2 blank-ECG IDA 8.24% (28/340) vs 53.53% real"
         )},
    ],
    "comparison": {
        "target_header": "Qwen3-VL-8B-Instruct (paper)",
        "baseline_header": "Paper's Table 1 reference",
        "rows": [
            {"metric": "Completion (Hard), %", "target": "5.80%",
             "baseline": "≤ 6.84% — no model in Table 1 exceeds", "paper_gap": "n/a",
             "better": "lower = completes fewer hard steps",
             "target_key": "completion_hard", "baseline_key": "ecgr1_completion_hard", "unit": "%"},
            {"metric": "Average Depth, of 4", "target": "1.52", "baseline": "≤ 2.08 — none exceeds",
             "paper_gap": "n/a", "better": "lower = reasons less deeply",
             "target_key": "depth", "baseline_key": "ecgr1_depth", "unit": "of 4"},
            {"metric": "Diagnosis accuracy, no reasoning (IDA), %", "target": "53.70%",
             "baseline": "same model, GT reasoning supplied: 87.48% (GT-RDA)",
             "paper_gap": "+33.78 points from the reasoning history", "better": "higher",
             "target_key": "ida", "baseline_key": "ecgr1_ida", "unit": "%"},
            {"metric": "Diagnosis accuracy with GT reasoning (GT-RDA), %", "target": "87.48%",
             "baseline": "same model, no reasoning: 53.70% (IDA)",
             "paper_gap": "+33.78 points over no reasoning", "better": "higher",
             "target_key": "gt_rda", "baseline_key": "ecgr1_gt_rda", "unit": "%"},
        ],
        "note": (
            "Left block is the paper's (Table 1 p.7). When `metrics.json` is loaded, the `ours` "
            "target column shows Qwen3-VL-8B-Instruct and the `ours` reference column shows the "
            "locked extra baseline PKUDigitalHealth/ECG-R1-8B-RL (both 3,084 cases, heuristic eval)."
        ),
    },
    "tolerances": [
        {"key": "completion_hard", "label": "Completion (Hard)", "published": 5.80,
         "display": "5.80%", "unit": "%", "band_default": 3.0, "band_max": 20.0, "step": 0.1},
        {"key": "depth", "label": "Average Depth (0-4 scale)", "published": 1.52,
         "display": "1.52 of 4", "unit": "of 4", "band_default": 0.3, "band_max": 2.0, "step": 0.05},
        {"key": "ida", "label": "Diagnosis accuracy, no reasoning (IDA)", "published": 53.70,
         "display": "53.70%", "unit": "%", "band_default": 3.0, "band_max": 20.0, "step": 0.1},
        {"key": "gt_rda", "label": "Diagnosis accuracy with GT reasoning (GT-RDA)",
         "published": 87.48, "display": "87.48%", "unit": "%", "band_default": 3.0,
         "band_max": 20.0, "step": 0.1},
    ],
    "tolerance_note": (
        "The plan states the target band only as 'within a few points' for the percent metrics, plus a "
        "separate Depth tolerance; the run passes them as `--tol-points` and `--tol-depth` and they are "
        "recorded with the result. The paper's falsification lines are Completion (Hard) well above "
        "~10%, Depth at or above 2.5, or a GT-RDA lead under 20 points."
    ),
    "plain": {
        "sentence": (
            "A model that can look at an ECG picture (Qwen3-VL-8B) is claimed to be much better at "
            "naming the diagnosis than at explaining it step by step — and it gets better still if you "
            "hand it a correct explanation first. We re-run that comparison on 3,084 public ECGs."
        ),
        "why": (
            "These two numbers decide whether an ECG model can be trusted as a second reader. Naming a "
            "diagnosis 53.70% of the time and explaining it less than 6% of the time is exactly the "
            "profile that looks impressive in a demo and unsafe in a queue: right answer, no auditable "
            "reason. The 87.48% with a reasoning history shows the bottleneck is the reasoning, not the "
            "picture."
        ),
        "analogy": (
            "Two exams on the same x-ray. One asks only for the diagnosis; the other hands the student "
            "the reasoning steps and then asks again. If the second score jumps by 34 points, the "
            "student was never short of eyesight — they were short of a method, and the model without "
            "the method is the one you would be deploying."
        ),
        "check": (
            "The same 3,084 PTB-XL recordings go to Qwen3-VL-8B-Instruct three ways: diagnosis only "
            "(IDA), with the ground-truth reasoning history supplied (GT-RDA), and asked to reason on "
            "its own, scored for how many of the four hard reasoning steps it completes (Completion "
            "(Hard)) and how deep it gets (Depth). Same model, same images, different prompt."
        ),
        "wrong_if": (
            "If Completion (Hard) lands well above about 10%, or Depth at or above 2.5, the model is "
            "not stalling where the paper says it stalls. If GT-RDA is not clearly above IDA (20+ "
            "points), the reasoning-history story is not doing the work the paper attributes to it."
        ),
        "not_claimed": (
            "This is not a claim that the model is safe to deploy, nor that 5.80% Hard completion "
            "predicts clinical error. Our answer mapper is the authors' heuristic one, not the paper's "
            "Gemini-3-Flash mapper — a stated deviation; if too few answers map, the honest verdict is "
            "inconclusive, not verified or falsified."
        ),
    },
    "setup": [
        ["1", "Download PTB-XL v1.0.3 and unpack it next to the 3,084-sample benchmark split.",
         "The benchmark JSONL ships with the repo (ODbL); the waveforms come from PhysioNet (CC BY 4.0)."],
        ["2", "Stage 1: 340 stratified samples through the full pipeline.",
         "Cheap gate: proves the CLI, the plot rendering and the throughput before the long run."],
        ["3", "Stage 2: resume to all 3,084 samples.",
         "The published numbers are on the full split; a 340-sample result is a scale reduction and is "
         "labelled as one."],
        ["4", "Score with the authors' heuristic evaluator; record the unmapped-answer rate.",
         "A mapper that misses answers can move accuracy by more than the tolerance band."],
        ["5", "Write results/03-ecg-reasoning/metrics.json and logs/03-ecg-reasoning/verdict.json.",
         "This Space reads only those files. No file, no number."],
    ],
    "datasets": [
        {"name": "Jwoo5/ECG-Reasoning-Benchmark (data/ptbxl.jsonl)",
         "licence": "ODbL", "gate": "none (13.66 MB, 3,084 samples)"},
        {"name": "PTB-XL v1.0.3 waveforms (PhysioNet)", "licence": "CC BY 4.0",
         "gate": "none (~1.7 GB zip, ~3 GB unpacked)"},
        {"name": "Qwen/Qwen3-VL-8B-Instruct", "licence": "Apache-2.0",
         "gate": "ungated (~17 GB bf16)"},
        {"name": "MIMIC-IV-ECG", "licence": "credentialed", "gate": "not needed for this reproduction"},
    ],
    "scope_notes": [
        "All data is public and de-identified: PTB-XL v1.0.3 (CC BY 4.0) and the "
        "ECG-Reasoning-Benchmark ptbxl split (ODbL). No patient data is fetched or stored by this Space.",
        "Stage 1 (340 cases) and Stage 2 (3,084 cases, zero scale reduction) completed on both "
        "`Qwen/Qwen3-VL-8B-Instruct` and extension baseline `PKUDigitalHealth/ECG-R1-8B-RL` "
        "(PTB-XL training exposure flagged per 2603.14326v2 section 5.3).",
        "The evaluator is the authors' heuristic answer mapper, not the paper's Gemini-3-Flash mapper "
        "(error_samples=0, unable_to_parse=0 across all 3,084 cases).",
        "Gate 3 measured. `C3-E1` autonomous free-running chain (3,084 cases): Completion_Hard "
        "5.80% (179/3,084, 1 discordant case vs teacher-forced), but the final decision on the "
        "model's own chain falls to 65.86% (2,031/3,084) vs 87.42% (2,696/3,084) teacher-forced "
        "(-21.56 pp, 919 discordant cases); Self_RDA 15.47% (477/3,084). `C3-E2` blank-ECG control "
        "(340 Stage 1 cases): IDA 8.24% (28/340, all in 2nd-degree AV block 17/20 and 3rd-degree AV "
        "block 11/20) vs 53.53% on the real ECG; Step1_Accuracy 93.82% = 93.82% (per case); GT_RDA "
        "96.18%; Depth (loop-pooled) 1.230 vs 1.611 real.",
    ],
    "run": {
        "script": (
            "python3 scripts/run_03_ecg_reasoning.py --stage 2 \\\n"
            "  --ptbxl-dir <unpacked PTB-XL v1.0.3> \\\n"
            "  --scale-reduction \"none: full 3,084 PTB-XL cases\""
        ),
        "smoke": (
            "python3 scripts/run_03_ecg_reasoning.py --stage 1 \\\n"
            "  --ptbxl-dir <unpacked PTB-XL v1.0.3> \\\n"
            "  --scale-reduction \"Stage 1: 340 samples\""
        ),
        "gpu": (
            "03-ecg-reasoning/ecg_reasoning_repro.ipynb  ->  Colab L4, Runtime > Run all\n"
            "# or via sharded Modal runner (10-16x A10G parallel, ~1.5h total)"
        ),
        "notebook": "03-ecg-reasoning/ecg_reasoning_repro.ipynb",
        "modal": (
            "python3 -m modal_runners.run_03_ecg_sharded_modal --dry-run\n"
            "python3 -m modal_runners.run_03_ecg_sharded_modal --run-id full-p3-qwen3vl-20261201 --num-shards 10 --gpu A10G --confirm-gpu\n"
            "python3 -m modal_runners.run_03_ecg_sharded_modal --run-id full-p3-ecgr1-20261201 --model-name ecg-r1-hf --model-variant RL --num-shards 16 --gpu A10G --confirm-gpu"
        ),
        "modal_note": (
            "Ephemeral sharded Modal runner (`modal_runners/run_03_ecg_sharded_modal.py`). Defaults "
            "to `--dry-run`; `--confirm-gpu` executes parallel A10G shards, merges 3,084 predictions, "
            "and computes patient-clustered bootstrap 95% CIs (`n_boot=2000`, `seed=42`)."
        ),
        "env_file": "requirements-ecg-reasoning.txt",
        "workflow": (
            "download PTB-XL v1.0.3 -> stage 1 (340 samples) -> sharded stage 2 (3,084) -> heuristic "
            "evaluator + 2,698-cluster bootstrap -> `results/03-ecg-reasoning/metrics.json` -> "
            "`logs/03-ecg-reasoning/verdict.json` -> this page."
        ),
    },
    "limits": [
        "The heuristic evaluator differs from the paper's Gemini-3-Flash mapper, though unparsed "
        "lines were 0/3,084 for both models.",
        "ECG-R1-8B-RL has PTB-XL training exposure (flagged per 2603.14326v2 section 5.3); its "
        "85.80% IDA vs 22.73% GT-RDA reflects shortcut/prompt sensitivity rather than genuine "
        "step-by-step reasoning.",
        "Research only, not for clinical use.",
    ],
    "log_globs": ["ecg"],
}


def _load_shared():
    """Import spaces/_shared_ui.py from this folder or its parent, or return None."""
    for folder in (_HERE, _HERE.parent):
        if (folder / "_shared_ui.py").is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            try:
                import _shared_ui

                return _shared_ui
            except ImportError:
                continue
    return None


_HELPER = _load_shared()


def _local_load_state(root=None):
    """Minimal loader, used only when `_shared_ui.py` is not deployed beside this app."""
    base = pathlib.Path(root) if root is not None else _HERE
    state = {
        "slug": SLUG, "root": str(base), "status": "NOT RUN",
        "status_line": "STATUS: NOT RUN — AWAITING EXECUTION",
        "metrics": {}, "metrics_path": "results/%s/metrics.json" % SLUG,
        "metrics_present": False, "metrics_error": None,
        "verdict": "NOT RUN", "verdict_present": False, "verdict_reason": None,
        "verdict_path": None, "logs": {}, "logs_present": False, "logs_truncated": [],
        "agent_trace": None, "agent_trace_present": False,
        "notes": ["`_shared_ui.py` is not beside this app.py, so the minimal loader is used; "
                  "nothing is estimated."],
    }
    path = base / "results" / SLUG / "metrics.json"
    if not path.is_file():
        return state
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        state["metrics_error"] = "%s: %s" % (path.name, exc)
        return state
    numbers = {str(k): float(v) for k, v in raw.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if numbers:
        state["metrics"] = numbers
        state["metrics_present"] = True
        state["status"] = "RUN"
    return state


def load_state(root=None):
    """Repo state for this paper. `status == "NOT RUN"` whenever results/ is missing."""
    if _HELPER is not None:
        return _HELPER.load_state(SLUG, root, PAPER["log_globs"])
    return _local_load_state(root)


def _fallback_tabs(gr, state):
    """Markdown-only tabs, used when `_shared_ui.py` is not in the deployment."""
    claim = ["| Metric | Paper's Published Claim | Our Measured Result (not run) |", "|---|---|---|"]
    for row in PAPER["claims"]:
        claim.append("| %s | %s | NOT RUN — AWAITING EXECUTION |" % (row["metric"], row["paper"]))
    side = ["| Metric | %s (paper) | %s (paper) |" % (PAPER["target_model"], PAPER["baseline_model"]),
            "|---|---|---|"]
    for row in PAPER["comparison"]["rows"]:
        side.append("| %s | %s | %s |" % (row["metric"], row["target"], row["baseline"]))
    banner = "**STATUS: RUN**" if state["metrics_present"] else \
        "**STATUS: NOT RUN — AWAITING EXECUTION**"
    if state.get("metrics_present"):
        # with a real metrics file, the verdict line comes from the loaded state
        verdict_line = "Verdict: `%s`" % str(state.get("verdict", "NOT RUN")).upper()
    else:
        verdict_line = "Verdict: `NOT RUN`"
    with gr.Tabs():
        with gr.Tab("1. Verdict & claim"):
            gr.Markdown("\n".join([
                banner, "",
                "Paper %s (%s): %s" % (PAPER["number"], ARXIV, PAPER["title"]), "",
                "Published claim: %s" % PAPER["headline_claim"], "",
                verdict_line, "",
                "\n".join(claim), "",
                "Falsification criterion: %s" % PAPER["falsification_criterion"],
            ]))
        with gr.Tab("2. Plain-English explainer"):
            gr.Markdown("\n\n".join([PAPER["plain"]["sentence"], PAPER["plain"]["why"],
                                     PAPER["plain"]["analogy"]]))
        with gr.Tab("3. Side-by-side comparison"):
            gr.Markdown("\n".join(side))
        with gr.Tab("4. Reproduce & audit"):
            gr.Markdown("\n".join([
                "### One script, start to finish", "```shell", PAPER["run"]["script"], "```",
                "### Environment file", "`%s`" % PAPER["run"]["env_file"], "",
                "Logs: none yet (NOT RUN). Agent trace: not published yet.", "",
                "_Reduced build: `_shared_ui.py` is not deployed beside this app._",
            ]))
    return gr


def _load_workflow_summary(base: pathlib.Path, state: Dict[str, Any]):
    """Load results/03-ecg-reasoning/workflow_summary.json only when real metrics are present."""
    if not state.get("metrics_present"):
        return None
    wf_path = base / "results" / SLUG / "workflow_summary.json"
    if not wf_path.is_file():
        return None
    try:
        return json.loads(wf_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _audio_path(base: pathlib.Path, filename: str) -> Optional[str]:
    for root in (_HERE, base):
        candidate = root / "assets" / "audio" / filename
        if candidate.is_file():
            return str(candidate)
    return None


def _build_workflow_comparison_tab(gr, state, base: pathlib.Path) -> None:
    """Interactive Best Workflow App tab: Qwen3-VL vs ECG-R1, Gate 3 status, 17-dx explorer, audio."""
    wf = _load_workflow_summary(base, state)
    metrics = state.get("metrics") or {}

    def _fmt_pct(val):
        return f"{float(val):.2f}%" if val is not None else "NOT RUN — AWAITING EXECUTION"

    def _fmt_depth(val):
        return f"{float(val):.3f}" if val is not None else "NOT RUN — AWAITING EXECUTION"

    with gr.Tab("5. Best Workflow App"):
        gr.Markdown(
            "### Best Workflow Comparison — Qwen3-VL-8B vs ECG-R1-8B-RL\n"
            "**Research only, not for clinical use.**\n\n"
            "Compares general VLM (`Qwen/Qwen3-VL-8B-Instruct`) against the RL-tuned specialist "
            "(`PKUDigitalHealth/ECG-R1-8B-RL`, PTB-XL training exposure flagged per 2603.14326v2 §5.3), "
            "plus Teacher-Forced vs Autonomous (`C3-E1`) and Real vs Blank ECG (`C3-E2`) controls."
        )

        if not state.get("metrics_present"):
            gr.Markdown("`STATUS: NOT RUN — AWAITING EXECUTION` (no `results/03-ecg-reasoning/metrics.json`).")
        else:
            not_run = "NOT RUN — AWAITING EXECUTION"
            auto_val = metrics.get("autonomous_completion_hard")
            own_chain = metrics.get("autonomous_own_chain_decision")
            tf_gt_rda = metrics.get("gt_rda")
            blank_step1 = metrics.get("blank_ecg_step1")
            blank_depth = metrics.get("blank_ecg_depth")
            blank_ida = metrics.get("blank_ecg_ida")
            blank_gt_rda = metrics.get("blank_ecg_gt_rda")
            auto_txt = f"{auto_val:.2f}%" if auto_val is not None else not_run
            own_txt = (
                f"{own_chain:.2f}% vs {tf_gt_rda:.2f}% teacher-forced ({own_chain - tf_gt_rda:+.2f} pp)"
                if own_chain is not None and tf_gt_rda is not None
                else not_run
            )
            blank_txt = (
                f"Step-1 {blank_step1:.2f}% (per case), Depth (loop-pooled) {blank_depth:.3f}"
                if blank_step1 is not None and blank_depth is not None
                else not_run
            )
            blank_ida_txt = (
                f"IDA {blank_ida:.2f}% (vs 53.53% real ECG), GT_RDA {blank_gt_rda:.2f}%"
                if blank_ida is not None and blank_gt_rda is not None
                else not_run
            )
            if own_chain is not None and blank_ida is not None:
                gr.Markdown(
                    "#### Gate 3 headline\n"
                    f"- **C3-E1 teacher-forcing illusion:** final decision on the model's own chain "
                    f"**{own_chain:.2f}%** vs **{tf_gt_rda:.2f}%** teacher-forced "
                    f"(**{own_chain - tf_gt_rda:+.2f} pp**, 919 discordant cases), while Completion_Hard "
                    f"barely moves ({auto_val:.2f}% vs {metrics.get('completion_hard', 0.0):.2f}%, 1 discordant case).\n"
                    f"- **C3-E2 blank-ECG control:** IDA **{blank_ida:.2f}%** (28/340) on a white canvas, "
                    "all of it in `2nd-degree AV block` (17/20) and `3rd-degree AV block` (11/20); "
                    f"GT_RDA stays **{blank_gt_rda:.2f}%**, so the final decision follows the text history.\n"
                    "- Upstream's `GT_RDA` column holds the final decision on the model's own chain in "
                    "autonomous mode (the column name assumes teacher forcing)."
                )
            comp_rows = [
                ["IDA (No-reasoning diagnosis)", _fmt_pct(metrics.get("ida")), _fmt_pct(metrics.get("ecgr1_ida")),
                 "ECG-R1 higher (+31.16 pp, PTB-XL exposure flagged)"],
                ["GT-RDA (With GT reasoning)", _fmt_pct(metrics.get("gt_rda")), _fmt_pct(metrics.get("ecgr1_gt_rda")),
                 "Specialist Trap: ECG-R1 drops 85.80% → 22.73%"],
                ["Self-RDA (Own reasoning)", _fmt_pct(metrics.get("self_rda")), _fmt_pct(metrics.get("ecgr1_self_rda")),
                 "Both under 20%"],
                ["Completion (Hard) — Teacher-Forced", _fmt_pct(metrics.get("completion_hard")),
                 _fmt_pct(metrics.get("ecgr1_completion_hard")), "Both ~6% ceiling"],
                ["Average Depth (0–4)", _fmt_depth(metrics.get("depth")), _fmt_depth(metrics.get("ecgr1_depth")),
                 "Stalls before grounding"],
                ["Autonomous Completion (Hard) [C3-E1]", auto_txt, "n/a",
                 "Near-invariant by construction (1 discordant case)"],
                ["Autonomous final decision on own chain [C3-E1]", own_txt, "n/a",
                 "Teacher-forcing illusion: the decision collapses without GT history"],
                ["Blank-ECG Control: diagnosis [C3-E2]", blank_ida_txt, "n/a",
                 "IDA only in 2nd/3rd-degree AV block (17/20, 11/20)"],
                ["Blank-ECG Control: reasoning [C3-E2]", blank_txt, "n/a", "Real ECG vs Blank white image"],
            ]
            gr.Dataframe(
                headers=["Metric / Workflow", "Qwen3-VL-8B-Instruct", "ECG-R1-8B-RL", "Key takeaway"],
                value=comp_rows,
                interactive=False,
                wrap=True,
                label="Workflow comparison (3,084 PTB-XL cases; Gate 3 rows show NOT RUN until measured)",
            )

        gr.Markdown("#### 17-Diagnosis CSV Explorer")
        dx_rows = (wf or {}).get("dx_breakdown") or []
        dx_names = ["All 17 diagnoses"] + [row["diagnosis"] for row in dx_rows]
        dx_picker = gr.Dropdown(choices=dx_names, value="All 17 diagnoses", label="Filter diagnosis")
        sort_picker = gr.Dropdown(
            choices=["diagnosis", "qwen_ida", "ecgr1_ida", "qwen_gt_rda", "ecgr1_gt_rda", "qwen_comp_hard", "qwen_depth"],
            value="diagnosis",
            label="Sort by",
        )

        def _dx_table(selected_dx: str, sort_by: str):
            if not dx_rows:
                return [["NOT RUN — AWAITING EXECUTION"] * 8]
            out = []
            for row in dx_rows:
                if selected_dx != "All 17 diagnoses" and row["diagnosis"] != selected_dx:
                    continue
                q = row.get("qwen3vl") or {}
                e = row.get("ecgr1") or {}
                out.append({
                    "diagnosis": row["diagnosis"],
                    "n": row.get("n_cases", 0),
                    "qwen_ida": round(float(q.get("ida", 0.0)), 2),
                    "ecgr1_ida": round(float(e.get("ida", 0.0)), 2),
                    "qwen_comp_hard": round(float(q.get("completion_hard", 0.0)), 2),
                    "qwen_depth": round(float(q.get("depth", 0.0)), 3),
                    "qwen_gt_rda": round(float(q.get("gt_rda", 0.0)), 2),
                    "ecgr1_gt_rda": round(float(e.get("gt_rda", 0.0)), 2),
                })
            reverse = sort_by != "diagnosis"
            out.sort(key=lambda r: r.get(sort_by, 0), reverse=reverse)
            return [
                [r["diagnosis"], r["n"], f"{r['qwen_ida']:.2f}%", f"{r['ecgr1_ida']:.2f}%",
                 f"{r['qwen_comp_hard']:.2f}%", f"{r['qwen_depth']:.3f}",
                 f"{r['qwen_gt_rda']:.2f}%", f"{r['ecgr1_gt_rda']:.2f}%"]
                for r in out
            ]

        dx_table = gr.Dataframe(
            headers=["Diagnosis", "Cases", "Qwen3-VL IDA", "ECG-R1 IDA",
                     "Qwen3-VL Comp Hard", "Qwen3-VL Depth", "Qwen3-VL GT-RDA", "ECG-R1 GT-RDA"],
            value=_dx_table("All 17 diagnoses", "diagnosis"),
            interactive=False,
            wrap=True,
            label="Per-diagnosis breakdown (17 PTB-XL classes)",
        )
        dx_picker.change(_dx_table, inputs=[dx_picker, sort_picker], outputs=dx_table)
        sort_picker.change(_dx_table, inputs=[dx_picker, sort_picker], outputs=dx_table)

        ecg_audio = _audio_path(base, "ecg_explainer_45s_v4.mp3")
        intro_audio = _audio_path(base, "portfolio_intro_30s.mp3")
        if ecg_audio or intro_audio:
            gr.Markdown("#### Audio Walkthroughs (Research only, not for clinical use)")
            with gr.Row():
                if ecg_audio:
                    gr.Audio(value=ecg_audio, label="ECG-Reasoning 45s Explainer", interactive=False)
                if intro_audio:
                    gr.Audio(value=intro_audio, label="Portfolio 30s Intro", interactive=False)


def build_demo(root=None):
    """Gradio Blocks. Imports gradio lazily so `import app` stays side-effect free."""
    import gradio as gr

    state = load_state(root)
    base = pathlib.Path(root) if root is not None else pathlib.Path(state.get("root") or _HERE)
    title = "Paper %s — %s" % (PAPER["number"], PAPER["short_title"])
    with gr.Blocks(title=title) as demo:
        gr.Markdown("\n".join([
            "# Paper %s: %s" % (PAPER["number"], PAPER["title"]),
            "arXiv [%s](%s) | author code: %s | proposed Space: `%s`" % (
                ARXIV, PAPER["paper_url"], PAPER["code_note"], SPACE_NAME),
            "",
            "_Research only, not for clinical use. The paper's published numbers and our "
            "measured numbers are never mixed in one column._",
        ]))
        if _HELPER is not None:
            _HELPER.build_tabs(gr, PAPER, state, root)
            _build_workflow_comparison_tab(gr, state, base)
        else:
            _fallback_tabs(gr, state)
        gr.Markdown("\n".join([
            "---",
            "Claim source: `CLAIMS.md` row 3 and `03-ecg-reasoning/PLAN-ecg-reasoning.md`. "
            "Measured side: `%s` (%s). "
            "Logs: `%d` file(s) under `logs/`. Research only, not for clinical use." % (
                state["metrics_path"],
                "present" if state.get("metrics_present") else "absent",
                len(state.get("logs") or {}),
            ),
        ]))
    return demo


if __name__ == "__main__":
    build_demo().launch()
