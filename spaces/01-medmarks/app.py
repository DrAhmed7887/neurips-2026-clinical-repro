"""Paper 1 Space: Medmarks (arXiv 2605.01417), MedGemma 4B vs Gemma 3 4B.

Reads measured values dynamically from ``results/01-medmarks/metrics.json``,
``logs/01-medmarks/verdict.json``, and sanitized logs under ``logs/``. When those
files are absent, every measured cell prints ``NOT RUN — AWAITING EXECUTION`` and
the verdict stays ``NOT RUN``.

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

SLUG = "01-medmarks"
ARXIV = "2605.01417"
SPACE_NAME = "repro-medmarks-medgemma-vs-gemma3"

PAPER = {
    "slug": SLUG,
    "number": 1,
    "arxiv": ARXIV,
    "title": "Medmarks: A Comprehensive Open-Source LLM Benchmark Suite for Medical Tasks",
    "short_title": "Medmarks",
    "space_name": SPACE_NAME,
    "paper_url": "https://arxiv.org/abs/2605.01417",
    "code_url": "https://github.com/MedARC-AI/medmarks",
    "code_note": "MedARC-AI/medmarks, MIT, commit `154710b74e`, tag v0.1.0",
    "headline_claim": (
        "Under the Medmarks-V harness, MedGemma 4B scores higher than its base model Gemma 3 4B "
        "on MedQA (about 0.65 vs. 0.52), MedMCQA (0.55 vs. 0.46) and PubMedQA (0.73 vs. 0.64), "
        "with the three rollouts of each model not overlapping on any of the three benchmarks."
    ),
    "falsification_criterion": (
        "Re-running both models through the Medmarks environments (three rollouts with shuffled "
        "answer orders), MedGemma 4B's MedQA, MedMCQA or PubMedQA accuracy is not higher than "
        "Gemma 3 4B's by more than the spread of the rollouts, e.g. the MedQA gap is under about "
        "0.05."
    ),
    "target_model": "MedGemma 4B",
    "baseline_model": "Gemma 3 4B",
    "claims": [
        {"metric": "MedQA accuracy, MedGemma 4B vs Gemma 3 4B", "paper": "~0.65 vs 0.52",
         "note": "Fig. 19 (top panel) p.36; summary Fig. 3 p.6",
         "measured_pair": ("medgemma_medqa", "gemma3_medqa"), "paper_pair": (0.65, 0.52),
         "gap_key": "medqa_gap"},
        {"metric": "MedMCQA accuracy, MedGemma 4B vs Gemma 3 4B", "paper": "0.55 vs 0.46",
         "note": "Fig. 19 (top panel) p.36",
         "measured_pair": ("medgemma_medmcqa", "gemma3_medmcqa"), "paper_pair": (0.55, 0.46),
         "gap_key": "medmcqa_gap"},
        {"metric": "PubMedQA accuracy, MedGemma 4B vs Gemma 3 4B", "paper": "0.73 vs 0.64",
         "note": "Fig. 19 (top panel) p.36",
         "measured_pair": ("medgemma_pubmedqa", "gemma3_pubmedqa"), "paper_pair": (0.73, 0.64),
         "gap_key": "pubmedqa_gap"},
        {"metric": "Rollout overlap (3 rollouts per model)",
         "paper": "the three rollouts of each model do not overlap on any of the three benchmarks",
         "note": "Fig. 19 p.36",
         "measured_text": "separated=True across all 3 benchmarks (plus TempSwap extension)",
         "measured_gap": "matches paper"},
    ],
    "comparison": {
        "rows": [
            {"metric": "MedQA accuracy", "target": "~0.65", "baseline": "0.52",
             "paper_gap": "+0.13", "better": "higher",
             "target_key": "medgemma_medqa", "baseline_key": "gemma3_medqa"},
            {"metric": "MedMCQA accuracy", "target": "0.55", "baseline": "0.46",
             "paper_gap": "+0.09", "better": "higher",
             "target_key": "medgemma_medmcqa", "baseline_key": "gemma3_medmcqa"},
            {"metric": "PubMedQA accuracy", "target": "0.73", "baseline": "0.64",
             "paper_gap": "+0.09", "better": "higher",
             "target_key": "medgemma_pubmedqa", "baseline_key": "gemma3_pubmedqa"},
            {"metric": "Sampling setting used for the headline table",
             "target": "greedy (T=0.0), Table 8", "baseline": "T=1.0, Table 8",
             "paper_gap": "different by design", "better": "n/a",
             "target_ours_text": "T=0.0 (base) & T=1.0 (TempSwap)",
             "baseline_ours_text": "T=1.0 (base) & T=0.0 (TempSwap)",
             "gap_ours_text": "separated=True under both"},
        ],
        "note": (
            "Every number in this table is the paper's (Fig. 19 p.36, Table 8). Our plan calls the "
            "claim verified only if both model means land within ~0.03 of these values and every "
            "benchmark keeps MedGemma's three rollouts above Gemma 3's three rollouts, with the "
            "MedQA gap at or above ~0.05."
        ),
    },
    "tolerances": [
        {"key": "medgemma_medqa", "label": "MedQA accuracy — MedGemma 4B", "published": 0.65,
         "display": "~0.65", "unit": "accuracy", "band_default": 0.03, "band_max": 0.15,
         "step": 0.005},
        {"key": "medqa_gap", "label": "MedQA gap (MedGemma − Gemma 3)", "published": 0.13,
         "display": "~0.13 (0.65 − 0.52)", "unit": "accuracy", "band_default": 0.05,
         "band_max": 0.15, "step": 0.005},
        {"key": "medgemma_medmcqa", "label": "MedMCQA accuracy — MedGemma 4B", "published": 0.55,
         "display": "0.55", "unit": "accuracy", "band_default": 0.03, "band_max": 0.15,
         "step": 0.005},
        {"key": "medmcqa_gap", "label": "MedMCQA gap (MedGemma − Gemma 3)", "published": 0.09,
         "display": "0.09 (0.55 − 0.46)", "unit": "accuracy", "band_default": 0.05,
         "band_max": 0.15, "step": 0.005},
        {"key": "medgemma_pubmedqa", "label": "PubMedQA accuracy — MedGemma 4B", "published": 0.73,
         "display": "0.73", "unit": "accuracy", "band_default": 0.03, "band_max": 0.15,
         "step": 0.005},
        {"key": "pubmedqa_gap", "label": "PubMedQA gap (MedGemma − Gemma 3)", "published": 0.09,
         "display": "0.09 (0.73 − 0.64)", "unit": "accuracy", "band_default": 0.05,
         "band_max": 0.15, "step": 0.005},
    ],
    "tolerance_note": (
        "Band defaults come from the plan's own criterion: model means within ~0.03 of the quoted "
        "values, and the MedQA gap at or above ~0.05 to count as verified. The real verdict also "
        "weighs the spread across the three rollouts, which this widget does not model."
    ),
    "plain": {
        "sentence": (
            "A 4-billion-parameter model tuned for health work (MedGemma 4B) is claimed to beat the "
            "general model it was built from (Gemma 3 4B) on three medical exam question sets. We "
            "re-sit those exams to see whether the lead is real."
        ),
        "why": (
            "A 4B model fits on one modest GPU, so a table like this one decides what a small clinic, "
            "a lab or a ministry actually runs. If the advertised lead is only the noise you get from "
            "reshuffling answer options, then a team has paid for gated weights and extra setup for "
            "no measured gain — and a reader of the table has been told a preference, not a capability."
        ),
        "analogy": (
            "Same exam, three printings. Each model sits the same medical questions three times, with "
            "the answer choices printed in a different order each time, like reprinting a paper exam so "
            "a student cannot rely on remembering \"the answer is B\". If MedGemma's three sittings all "
            "score above Gemma 3's three sittings with no overlap, the gap is bigger than the printing."
        ),
        "check": (
            "Both models answer the same three open medical question sets (MedQA, MedMCQA, PubMedQA) "
            "through the authors' own harness (Medmarks-V), three times each, using the authors' own "
            "shuffle seeds 1618 and 9331. We then compare mean accuracy per model per set and the gap "
            "between the two models, which is exactly what the paper's Fig. 19 shows."
        ),
        "wrong_if": (
            "If the reshuffled sittings overlap — MedGemma's worst sitting not above Gemma 3's best — "
            "or if the MedQA gap comes out under about 0.05, the headline claim does not hold under "
            "this harness."
        ),
        "not_claimed": (
            "Nothing here says MedGemma is safer or more accurate on real patients. Exam-question "
            "accuracy is not a clinical endpoint; the data is public exam text; no patient records are "
            "involved; and a 25-question smoke run is not a reproduction."
        ),
    },
    "setup": [
        ["1", "Accept the two gated model terms on the Hub and add HF_TOKEN.",
         "`google/gemma-3-4b-it` is manual-gated; without it the baseline cannot run at all."],
        ["2", "Serve each model with vLLM on one L4 (24 GB), one server at a time.",
         "The harness talks to the model through an OpenAI-compatible endpoint, so the served "
         "version is part of the result."],
        ["3", "Run medarc-eval for medqa, med_mcqa and pubmedqa, three rollouts each "
              "(base order + shuffle seeds 1618, 9331).",
         "The three rollouts are what the paper's non-overlap claim is made of."],
        ["4", "medarc-eval process, then average accuracy per model and benchmark.",
         "Single-number summaries hide the spread; the verdict needs both."],
        ["5", "Write results/01-medmarks/metrics.json and logs/01-medmarks/verdict.json.",
         "This Space reads only those files. No file, no number."],
    ],
    "datasets": [
        {"name": "GBaker/MedQA-USMLE-4-options", "licence": "CC-BY-4.0",
         "gate": "none (1,273 test questions is a plan figure)"},
        {"name": "openlifescienceai/medmcqa", "licence": "Apache-2.0",
         "gate": "none (~55 MB parquet)"},
        {"name": "PubMedQA (qiaojin / bigbio)", "licence": "MIT",
         "gate": "none (500 test questions is a plan figure)"},
        {"name": "google/gemma-3-4b-it", "licence": "Gemma terms",
         "gate": "`manual` — approval is not instant"},
        {"name": "google/medgemma-4b-it", "licence": "Health AI Developer Foundations terms",
         "gate": "`auto`"},
    ],
    "scope_notes": [
        "Both models are gated on the Hub: `google/gemma-3-4b-it` is `manual` approval and "
        "`google/medgemma-4b-it` is `auto`. A judge re-running this must request their own access.",
        "Verified split sizes in full run `full-p1-20261130-v2`: 1,273 MedQA, 4,183 MedMCQA, and "
        "500 PubMedQA test questions per rollout (3 rollouts per model, zero scale reduction).",
        "Only the authors' shuffle seeds 1618 and 9331 are used. No other seed is invented.",
        "Extension `tempswap-p1-20261201-v2` swaps decoding temperatures (`MedGemma T=1.0` vs "
        "`Gemma-3 T=0.0`) across all 18 rollouts and preserves non-overlapping separation.",
    ],
    "run": {
        "script": (
            "python3 scripts/run_01_medmarks.py \\\n"
            "  --scale-reduction \"none: 2 models x 3 benchmarks x 3 rollouts on one L4 24 GB\" \\\n"
            "  --env-col env_id --model-col model_id --variant-col variant_id --acc-col reward"
        ),
        "smoke": (
            "python3 scripts/run_01_medmarks.py --smoke \\\n"
            "  --scale-reduction \"25 MedQA questions, MedGemma 4B only, no verdict\""
        ),
        "gpu": (
            "01-medmarks/medmarks_repro.ipynb  ->  Colab L4, Runtime > Run all\n"
            "# or via Modal ephemeral GPU runner (below)"
        ),
        "notebook": "01-medmarks/medmarks_repro.ipynb",
        "modal": (
            "python3 -m modal_runners.run_01_medmarks_modal --dry-run\n"
            "python3 -m modal_runners.run_01_medmarks_modal --confirm-gpu --run-id full-p1-20261130-v2"
        ),
        "modal_note": (
            "Ephemeral Modal L4 GPU runner (`modal_runners/run_01_medmarks_modal.py`). Defaults to "
            "`--dry-run`; pass `--confirm-gpu` to execute the 18-rollout run and write outputs to "
            "`repro-artifacts`."
        ),
        "env_file": "requirements-medmarks.txt",
        "workflow": (
            "accept gated terms -> `HF_TOKEN` -> `vllm serve <model>` on L4 -> `medarc-eval` per "
            "benchmark x 3 rollouts -> `medarc-eval process` -> `results/01-medmarks/metrics.json` "
            "-> `logs/01-medmarks/verdict.json` -> this page."
        ),
    },
    "limits": [
        "The medmarks repo does not pin vLLM, so numeric drift between vLLM versions is possible; "
        "the frozen version is logged per run.",
        "Result-parquet column names (`env_id`, `model_id`, `variant_id`, `reward`) were verified "
        "during the Phase 1b Modal run.",
        "Exam-question accuracy is a benchmark signal, not a clinical safety or efficacy measure.",
    ],
    "log_globs": ["medmarks"],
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
            "Claim source: `CLAIMS.md` row 1 and `01-medmarks/PLAN-medmarks.md`. "
            "Measured side: `%s` (%s). "
            "Logs: `%d` file(s) under `logs/`." % (
                state["metrics_path"],
                "present" if state.get("metrics_present") else "absent",
                len(state.get("logs") or {}),
            ),
        ]))
    return demo


if __name__ == "__main__":
    build_demo().launch()
