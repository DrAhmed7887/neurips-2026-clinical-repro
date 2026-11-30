"""Paper 4 Space: registration uncertainty via transformation equivariance (arXiv 2509.23355).

SCOPE: **Abdomen CT ONLY.** The paper's Brain MRI cells are excluded from this
reproduction because their data use agreement (DUA) does not permit it, so at most half
of the paper's 32-setting statement can be tested here.

NOT RUN. Everything on the measured side of this app reads from
`results/04-reg-uncertainty/metrics.json`, which does not exist yet. Until it does, every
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

SLUG = "04-reg-uncertainty"
ARXIV = "2509.23355"
SPACE_NAME = "repro-registration-uncertainty-equivariance"

PAPER = {
    "slug": SLUG,
    "number": 4,
    "arxiv": ARXIV,
    "title": ("Uncertainty Estimation for Pretrained Medical Image Registration Models via "
              "Transformation Equivariance"),
    "short_title": "Registration uncertainty (Abdomen CT only)",
    "space_name": SPACE_NAME,
    "paper_url": "https://arxiv.org/abs/2509.23355",
    "code_url": "https://github.com/uncbiag/uniGradICON",
    "code_note": ("no official code for the method; backbone only: uncbiag/uniGradICON, commit "
                  "`7678cebe39`, v1.0.6"),
    "headline_claim": (
        "With pretrained uniGradICON on Learn2Reg Abdomen CT, the translation-perturbation "
        "uncertainty map has dataset-mean Pearson correlation with true voxel-wise registration "
        "error of about 0.70 (translation GT), 0.71 (affine GT), 0.64 (ANTs-derived real GT) and "
        "0.39 (B-spline deformation GT); correlation is positive in all 32 GT x perturbation x "
        "dataset settings, and AURC is below mean error in every setting."
    ),
    "falsification_criterion": (
        "On Learn2Reg Abdomen CT with uniGradICON, the translation-perturbation uncertainty map gives "
        "dataset-mean Pearson r clearly below ~0.5 under translation or affine ground truth (e.g. "
        "r < 0.4), or non-positive correlation in any setting, or AURC not below the mean error."
    ),
    "target_model": "uniGradICON (translation perturbation)",
    "baseline_model": "paper's own falsification line / scope",
    "claims": [
        {"metric": "Pearson r, translation ground truth", "paper": "about 0.70",
         "note": "Fig. 5 p.7 (Abdomen CT cells)"},
        {"metric": "Pearson r, affine ground truth", "paper": "about 0.71",
         "note": "Fig. 5 p.7"},
        {"metric": "Pearson r, ANTs-derived real ground truth", "paper": "about 0.64",
         "note": "Fig. 5 p.7"},
        {"metric": "Pearson r, B-spline deformation ground truth", "paper": "about 0.39",
         "note": "Fig. 5 p.7"},
        {"metric": "Positive correlation in all 32 settings",
         "paper": "positive in all 32 GT x perturbation x dataset settings, AURC below mean error "
                  "everywhere",
         "note": "at most half testable here: Brain MRI excluded (DUA)"},
    ],
    "comparison": {
        "target_header": "uniGradICON + translation-perturbation uncertainty (paper)",
        "baseline_header": "Paper's falsification line / our scope",
        "rows": [
            {"metric": "Pearson r, translation GT (Abdomen CT)", "target": "about 0.70",
             "baseline": "below ~0.5, e.g. r < 0.4, would falsify", "paper_gap": "n/a",
             "better": "higher"},
            {"metric": "Pearson r, affine GT (Abdomen CT)", "target": "about 0.71",
             "baseline": "below ~0.5, e.g. r < 0.4, would falsify", "paper_gap": "n/a",
             "better": "higher"},
            {"metric": "Pearson r, ANTs real GT (Abdomen CT)", "target": "about 0.64",
             "baseline": "non-positive correlation would falsify", "paper_gap": "n/a",
             "better": "higher"},
            {"metric": "Pearson r, B-spline GT (Abdomen CT)", "target": "about 0.39",
             "baseline": "non-positive correlation would falsify", "paper_gap": "n/a",
             "better": "higher"},
            {"metric": "Brain MRI cells (11 repositories, ADNI/OASIS3/HCP)",
             "target": "included in the paper",
             "baseline": "EXCLUDED here: data use agreement (DUA)", "paper_gap": "not testable",
             "better": "n/a"},
        ],
        "note": (
            "Every number in this table is the paper's (Fig. 5 p.7). Pearson r here is the "
            "dataset-mean correlation between the uncertainty map and the true voxel-wise registration "
            "error, per ground-truth type, on Abdomen CT. Brain MRI is out of scope under its DUA, so "
            "the paper's 'all 32 settings' statement can only be half tested — that limitation is "
            "ours, not the paper's."
        ),
    },
    "tolerances": [
        {"key": "r_translation_gt", "label": "Pearson r — translation GT", "published": 0.70,
         "display": "about 0.70", "unit": "Pearson r", "band_default": 0.10, "band_max": 0.40,
         "step": 0.01},
        {"key": "r_affine_gt", "label": "Pearson r — affine GT", "published": 0.71,
         "display": "about 0.71", "unit": "Pearson r", "band_default": 0.10, "band_max": 0.40,
         "step": 0.01},
        {"key": "r_ants_real_gt", "label": "Pearson r — ANTs-derived real GT", "published": 0.64,
         "display": "about 0.64", "unit": "Pearson r", "band_default": 0.10, "band_max": 0.40,
         "step": 0.01},
        {"key": "r_bspline_gt", "label": "Pearson r — B-spline deformation GT", "published": 0.39,
         "display": "about 0.39", "unit": "Pearson r", "band_default": 0.10, "band_max": 0.30,
         "step": 0.01},
    ],
    "tolerance_note": (
        "The plan's band is within ~0.1 of the published r values on the Abdomen cells, and the verdict "
        "only counts once our synthetic equivariance unit test (`tests/test_equivariance.py`) passes "
        "first — otherwise a mismatch is our bug, not a falsification of the paper."
    ),
    "plain": {
        "sentence": (
            "When software lines up two medical scans, the paper claims you can measure how wrong the "
            "alignment is voxel by voxel, just by nudging the image and watching how the model's answer "
            "changes. We test that on public abdominal CT."
        ),
        "why": (
            "Registration errors are silent. An overlay can look convincing while being a centimetre off "
            "where it matters, and nobody in the room sees a number for that. A confidence map that "
            "genuinely tracks error is the difference between a radiologist using the overlay and "
            "ignoring it — and the paper claims that map comes free from a model already in use."
        ),
        "analogy": (
            "Stand on a bathroom scale and lean left, then right. If the reading never moves, the scale "
            "is not measuring you, it is stuck. The paper says a working registration model answers "
            "differently when you nudge the image, and how much it moves tells you how unsure it is. "
            "Nudge, read the spread, compare with the real error: if the two do not move together, the "
            "claim fails."
        ),
        "check": (
            "Run pretrained uniGradICON on Learn2Reg Abdomen CT pairs. Nudge the moving image 50 ways in "
            "translation and take the spread of the predicted deformation at each voxel as the "
            "uncertainty score. Then correlate that score with the actual voxel-wise registration "
            "error, using four kinds of ground truth: translation, affine, ANTs real and B-spline. A "
            "Pearson r near 0.70 means the uncertainty tracks the error."
        ),
        "wrong_if": (
            "If the correlation is clearly below about 0.5 under translation or affine ground truth "
            "(e.g. r < 0.4), or is non-positive in any setting, or the AURC is not below the mean "
            "error, the trick does not work as described."
        ),
        "not_claimed": (
            "This does not claim the uncertainty map is calibrated for clinical use or that it replaces "
            "expert review. The paper's Brain MRI half is not reproduced at all — the DUA forbids it — "
            "so the 'positive in all 32 settings' statement cannot be settled here, and a mismatch on "
            "the Abdomen cells is our bug until our own unit test passes."
        ),
    },
    "setup": [
        ["1", "Pass the synthetic equivariance unit test on CPU first "
              "(`tests/test_equivariance.py`).",
         "It checks our composition and uncertainty code on a toy case. Until it passes, a mismatch is "
         "our bug, not the paper's error."],
        ["2", "Download Learn2Reg Abdomen CT-CT (CC BY 4.0, 1.12 GB, no login).",
         "30 training volumes; Brain MRI is never downloaded (DUA)."],
        ["3", "Build the four ground-truth types: translation, affine, B-spline, ANTs SyN.",
         "Each cell of the paper's figure is one ground-truth type; the ANTs step is CPU-heavy."],
        ["4", "Core run: 120 pairs, N=50 translation perturbations, seed 42, both ROI definitions.",
         "The plan's minimum honest version of the claim; the full 16-cell grid is a stretch."],
        ["5", "Write results/04-reg-uncertainty/metrics.json and the verdict file.",
         "This Space reads only those files. No file, no number."],
    ],
    "datasets": [
        {"name": "Learn2Reg Abdomen CT-CT (30 train volumes)", "licence": "CC BY 4.0",
         "gate": "none (1.12 GB zip, Luebeck Nextcloud link)"},
        {"name": "Brain MRI composite (11 repos incl. ADNI, OASIS3, HCP)", "licence": "DUA",
         "gate": "EXCLUDED — data use agreement forbids it; never downloaded"},
        {"name": "uniGradICON pretrained weights", "licence": "Apache-2.0 per GitHub "
                                                             "(setup.cfg says MIT — noted ambiguity)",
         "gate": "ships with the package"},
    ],
    "scope_notes": [
        "**Abdomen CT only.** The paper's Brain MRI cells (11 repositories including ADNI, OASIS3 "
        "and HCP) are excluded from this reproduction: their data use agreement (DUA) does not permit "
        "it. Brain MRI is never downloaded, so at most half of the paper's 32-setting statement can be "
        "tested here.",
        "No official code exists for the method. We implement it ourselves from the paper; ROI "
        "definition, B-spline parametrisation, ANTs flags and coordinate frames are our choices until "
        "the plan's definitions are signed off, and the per-pair loop stops with a clear message rather "
        "than inventing them.",
        "Core run plan: 120 pairs, N=50 translation perturbations, seed 42, both ROI definitions "
        "(organ union and body mask). Further reduction is stated in `logs/verdict-*.md`.",
        "The backbone licence is ambiguous (GitHub says Apache-2.0, `setup.cfg` classifier says MIT); "
        "this is recorded, not resolved.",
        "No result exists yet: every measured field on this page is NOT RUN on purpose.",
    ],
    "run": {
        "script": (
            "python3 -m pytest -q tests/test_equivariance.py        # must pass first (CPU, free)\n"
            "python3 scripts/run_04_reg_uncertainty.py \\\n"
            "  --data-dir <unpacked AbdomenCTCT with imagesTr/ and labelsTr/> \\\n"
            "  --scale-reduction \"core cells: Abdomen CT only, 120 pairs, N=50 translations, seed 42\""
        ),
        "smoke": (
            "python3 -m pytest -q tests/test_equivariance.py\n"
            "# CPU toy check of our composition/uncertainty code, not of uniGradICON"
        ),
        "gpu": (
            "04-reg-uncertainty/reg_uncertainty_repro.ipynb  ->  Colab T4 or L4, Runtime > Run all\n"
            "# the script stops at the gates until the core definitions are signed off"
        ),
        "notebook": "04-reg-uncertainty/reg_uncertainty_repro.ipynb",
        "modal": (
            "python3 modal_runners/run_04_reg_uncertainty_modal.py --dry-run\n"
            "# python3 modal_runners/run_04_reg_uncertainty_modal.py --confirm-gpu --smoke"
        ),
        "modal_note": (
            "Ephemeral Modal L4 runner (`--dry-run` default, $15 credit-floor guard, "
            "Abdomen CT-only enforcement; pass `--confirm-gpu --smoke` to run)."
        ),
        "env_file": "requirements-reg-uncertainty.txt",
        "workflow": (
            "unit test passes -> download AbdomenCTCT (never Brain MRI) -> build 4 GT types -> 120 "
            "pairs x 50 translation perturbations, seed 42 -> Pearson r per GT type in both ROIs -> "
            "`results/04-reg-uncertainty/metrics.json` -> `logs/04-reg-uncertainty/verdict.json` -> "
            "this page."
        ),
    },
    "limits": [
        "Brain MRI is excluded under its data use agreement, so the paper's 32-setting claim is only "
        "half testable by us — an inconclusive verdict on the full statement is the honest outcome.",
        "There is no released code for the method: we implement it, so a mismatch is first treated as "
        "our bug. The unit test must pass before any falsified verdict is allowed.",
        "The core per-pair loop is not implemented yet. The plan leaves the ROI, B-spline "
        "parametrisation, ANTs flags and coordinate frames open, and the script stops there rather "
        "than inventing them.",
        "The backbone licence is ambiguous (Apache-2.0 on GitHub, MIT per `setup.cfg`).",
        "No result exists yet: every measured field on this page is NOT RUN on purpose.",
    ],
    "log_globs": ["reg_uncertainty", "reg-uncertainty"],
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
                                     PAPER["plain"]["analogy"], "",
                                     "**Scope: Abdomen CT only. Brain MRI excluded (DUA).**"]))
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
            "**Scope: Abdomen CT ONLY. The paper's Brain MRI cells are excluded — their data use "
            "agreement (DUA) does not permit it — so at most half of the paper's 32-setting claim can "
            "be tested here.**",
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
            "Claim source: `CLAIMS.md` row 4 and `04-reg-uncertainty/PLAN-reg-uncertainty.md`. "
            "Measured side: `results/04-reg-uncertainty/metrics.json` (absent). "
            "Logs: `logs/` (including failed runs).",
        ]))
    return demo


if __name__ == "__main__":
    build_demo().launch()
