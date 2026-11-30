"""Paper 3 Space: ECG-Reasoning-Benchmark (arXiv 2603.14326), Qwen3-VL-8B-Instruct on PTB-XL.

NOT RUN. Everything on the measured side of this app reads from
`results/03-ecg-reasoning/metrics.json`, which does not exist yet. Until it does, every
measured cell prints `NOT RUN — AWAITING EXECUTION` and the verdict is `NOT RUN`.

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
        {"metric": "Completion (Hard)", "paper": "5.80%", "note": "Table 1 p.7"},
        {"metric": "Average Depth (of 4 steps)", "paper": "1.52", "note": "Table 1 p.7"},
        {"metric": "Diagnosis accuracy, no reasoning (IDA)", "paper": "53.70%", "note": "Table 1 p.7"},
        {"metric": "Diagnosis accuracy with ground-truth reasoning (GT-RDA)", "paper": "87.48%",
         "note": "Table 1 p.7"},
        {"metric": "Best other model on PTB-XL in the paper's Table 1",
         "paper": "no model exceeds 6.84% Hard completion or 2.08 Depth",
         "note": "Table 1 p.7"},
    ],
    "comparison": {
        "target_header": "Qwen3-VL-8B-Instruct (paper)",
        "baseline_header": "Paper's Table 1 reference",
        "rows": [
            {"metric": "Completion (Hard), %", "target": "5.80%",
             "baseline": "≤ 6.84% — no model in Table 1 exceeds", "paper_gap": "n/a",
             "better": "lower = completes fewer hard steps"},
            {"metric": "Average Depth, of 4", "target": "1.52", "baseline": "≤ 2.08 — none exceeds",
             "paper_gap": "n/a", "better": "lower = reasons less deeply"},
            {"metric": "Diagnosis accuracy, no reasoning (IDA), %", "target": "53.70%",
             "baseline": "same model, GT reasoning supplied: 87.48% (GT-RDA)",
             "paper_gap": "+33.78 points from the reasoning history", "better": "higher"},
            {"metric": "Diagnosis accuracy with GT reasoning (GT-RDA), %", "target": "87.48%",
             "baseline": "same model, no reasoning: 53.70% (IDA)",
             "paper_gap": "+33.78 points over no reasoning", "better": "higher"},
        ],
        "note": (
            "Every number here is the paper's (Table 1 p.7). The two accuracy rows are the same model "
            "on the same images with a different prompt, which is the paper's central point: the model "
            "reads the diagnosis far better than it can justify it. The hardening-ceiling numbers are "
            "the paper's own statement about its table, not a value we measured."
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
        "Stage 1 is 340 samples and Stage 2 is the full 3,084 (plan figures). Whichever stage the run "
        "reaches is written into `logs/verdict-*.md` as the scale reduction.",
        "The evaluator is the authors' heuristic answer mapper, not the paper's Gemini-3-Flash mapper. "
        "That deviation is printed next to the numbers.",
        "Colab ships its own CUDA torch, so the repo's torch 2.6.0 note is not what runs; the frozen "
        "version is logged.",
        "No result exists yet: every measured field on this page is NOT RUN on purpose.",
    ],
    "run": {
        "script": (
            "python3 scripts/run_03_ecg_reasoning.py --stage 1 \\\n"
            "  --ptbxl-dir <unpacked PTB-XL v1.0.3> \\\n"
            "  --stage1-args \"<inference flags selecting 340 samples>\" \\\n"
            "  --metric-map '{\"Completion_Hard\": \"<col>\", \"Depth\": \"<col>\", \"IDA\": \"<col>\", "
            "\"GT_RDA\": \"<col>\"}' \\\n"
            "  --tol-points <points> --tol-depth <depth> \\\n"
            "  --unmapped-col <col> --unmapped-max <rate> \\\n"
            "  --scale-reduction \"Stage 1: 340 of 3,084 samples\""
        ),
        "smoke": (
            "python3 scripts/run_03_ecg_reasoning.py --stage 1 \\\n"
            "  --ptbxl-dir <unpacked PTB-XL v1.0.3> --stage1-args \"<340-sample selection>\" \\\n"
            "  --scale-reduction \"Stage 1: 340 samples, no verdict\""
        ),
        "gpu": (
            "03-ecg-reasoning/ecg_reasoning_repro.ipynb  ->  Colab L4, Runtime > Run all\n"
            "# CLIs: ecg-reasoning-benchmark-inference / -evaluate, model flag\n"
            "#       qwen3-vl-hf --model-variant 8B-Instruct"
        ),
        "notebook": "03-ecg-reasoning/ecg_reasoning_repro.ipynb",
        "modal": (
            "python3 modal_runners/run_03_ecg_reasoning_modal.py --dry-run\n"
            "# python3 modal_runners/run_03_ecg_reasoning_modal.py --confirm-gpu --smoke --warm-cache"
        ),
        "modal_note": (
            "Ephemeral Modal A10G runner (`--dry-run` default, $15 credit-floor guard, "
            "`HF_HUB_OFFLINE=1` cache default; pass `--confirm-gpu --smoke --warm-cache` to run)."
        ),
        "env_file": "requirements-ecg-reasoning.txt",
        "workflow": (
            "download PTB-XL v1.0.3 -> stage 1 (340 samples) -> stage 2 (3,084) -> heuristic "
            "evaluator + unmapped-answer rate -> `results/03-ecg-reasoning/metrics.json` -> "
            "`logs/03-ecg-reasoning/verdict.json` -> this page."
        ),
    },
    "limits": [
        "The heuristic evaluator differs from the paper's Gemini-3-Flash mapper; a low mapped-answer "
        "rate forces an inconclusive verdict instead of a comparison.",
        "Stage 1's sample-selection flag is unconfirmed until `--help` is read on the real CLI.",
        "total.csv column names are unverified, so they are passed as a `--metric-map` and the run "
        "stops with the real columns if they are wrong.",
        "Sequential inference can exceed one Colab session; the CLI resumes, so output must go to "
        "Drive or a bucket or the run is lost.",
        "No result exists yet: every measured field on this page is NOT RUN on purpose.",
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


def build_demo(root=None):
    """Gradio Blocks. Imports gradio lazily so `import app` stays side-effect free."""
    import gradio as gr

    state = load_state(root)
    title = "Paper %s — %s" % (PAPER["number"], PAPER["short_title"])
    with gr.Blocks(title=title) as demo:
        gr.Markdown("\n".join([
            "# Paper %s: %s" % (PAPER["number"], PAPER["title"]),
            "arXiv [%s](%s) | author code: %s | proposed Space: `%s`" % (
                ARXIV, PAPER["paper_url"], PAPER["code_note"], SPACE_NAME),
            "",
            "_A reproducibility record, not a clinical tool. The paper's published numbers and our "
            "measured numbers are never mixed in one column._",
        ]))
        if _HELPER is not None:
            _HELPER.build_tabs(gr, PAPER, state, root)
        else:
            _fallback_tabs(gr, state)
        gr.Markdown("\n".join([
            "---",
            "Claim source: `CLAIMS.md` row 3 and `03-ecg-reasoning/PLAN-ecg-reasoning.md`. "
            "Measured side: `results/03-ecg-reasoning/metrics.json` (absent). "
            "Logs: `logs/` (including failed runs).",
        ]))
    return demo


if __name__ == "__main__":
    build_demo().launch()
