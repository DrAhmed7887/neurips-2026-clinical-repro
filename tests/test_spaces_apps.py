"""Honesty and structure checks on the four reproduction Spaces. No network, no GPU.

The Spaces must never show a number we did not measure. These tests pin that down:
absent `results/`, every app reports `status == "NOT RUN"` with an empty metrics dict and
prints `NOT RUN — AWAITING EXECUTION` in the measured column.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPACES = ROOT / "spaces"
SLUGS = ["01-medmarks", "02-mindguard", "03-ecg-reasoning", "04-reg-uncertainty"]
NOT_RUN_CELL = "NOT RUN — AWAITING EXECUTION"
README_SPACE_NAMES = {
    "01-medmarks": "repro-medmarks-medgemma-vs-gemma3",
    "02-mindguard": "repro-mindguard-8b-safety-classifier",
    "03-ecg-reasoning": "repro-ecg-reasoning-benchmark",
    "04-reg-uncertainty": "repro-registration-uncertainty-equivariance",
}
ARXIV_IDS = {
    "01-medmarks": "2605.01417",
    "02-mindguard": "2602.00950",
    "03-ecg-reasoning": "2603.14326",
    "04-reg-uncertainty": "2509.23355",
}
PUBLISHED_IN_README = {  # README.md claim column, verbatim fragments
    "01-medmarks": ["~0.65 vs 0.52", "0.55 vs 0.46", "0.73 vs 0.64"],
    "02-mindguard": ["0.031", "0.982"],
    "03-ecg-reasoning": ["5.80%", "1.52", "53.70%", "87.48%"],
    "04-reg-uncertainty": ["0.70", "0.71", "0.64", "0.39"],
}


def app_path(slug):
    return SPACES / slug / "app.py"


def load_app(slug):
    """Import spaces/<slug>/app.py under a unique module name."""
    name = "space_app_%s" % slug.replace("-", "_")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, app_path(slug))
    assert spec and spec.loader, "cannot load %s" % app_path(slug)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def shared():
    if str(SPACES) not in sys.path:
        sys.path.insert(0, str(SPACES))
    import _shared_ui

    return _shared_ui


# --------------------------------------------------------------------- structure


@pytest.mark.parametrize("slug", SLUGS)
def test_app_parses_and_imports_without_launching(slug):
    source = app_path(slug).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path(slug)))

    launches = [node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "launch"]
    assert len(launches) == 1, "exactly one launch() call, guarded by __main__"
    guarded = [node for node in ast.walk(tree) if isinstance(node, ast.If)]
    assert any(isinstance(node.test, ast.Compare) and "__name__" in ast.dump(node.test)
               for node in guarded), "launch() must sit under `if __name__ == \"__main__\"`"

    module = load_app(slug)
    assert callable(module.load_state)
    assert callable(module.build_demo)
    assert module.SLUG == slug
    assert module.ARXIV == ARXIV_IDS[slug]
    assert module.SPACE_NAME == README_SPACE_NAMES[slug]


@pytest.mark.parametrize("slug", SLUGS)
def test_space_metadata_matches_the_repo(slug):
    module = load_app(slug)
    readme = (SPACES / slug / "README.md").read_text(encoding="utf-8")
    repo_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    run_md = (ROOT / "RUN.md").read_text(encoding="utf-8")
    claims = (ROOT / "CLAIMS.md").read_text(encoding="utf-8")

    assert module.SPACE_NAME in readme, "the app must use the Space name the README proposes"
    assert module.ARXIV in readme
    assert module.ARXIV in repo_readme
    assert module.ARXIV in run_md
    assert "README.md, row %d" % module.PAPER["number"] in claims

    published = "\n".join("%s | %s" % (row["metric"], row["paper"]) for row in module.PAPER["claims"])
    for fragment in PUBLISHED_IN_README[slug]:
        assert fragment in published or fragment in module.PAPER["headline_claim"], (
            "%s: published fragment %r is not carried verbatim" % (slug, fragment))
        assert fragment in repo_readme or fragment in claims, (
            "%s: %r does not appear in README.md/CLAIMS.md" % (slug, fragment))


@pytest.mark.parametrize("slug", SLUGS)
def test_requirements_list_gradio(slug):
    path = SPACES / slug / "requirements.txt"
    assert path.is_file(), "missing %s" % path
    lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    deps = [line for line in lines if line and not line.startswith("#")]
    assert any(line.lower().startswith("gradio") for line in deps), "gradio must be listed"


# ------------------------------------------------------------- no invented numbers


@pytest.mark.parametrize("slug", SLUGS)
def test_status_is_not_run_when_results_are_missing(slug, tmp_path):
    module = load_app(slug)
    state = module.load_state(tmp_path)  # an empty folder: no results/, no logs/

    assert state["status"] == "NOT RUN"
    assert state["status_line"] == "STATUS: NOT RUN — AWAITING EXECUTION"
    assert state["metrics"] == {}, "no measured number may exist before a run"
    assert state["metrics_present"] is False
    assert state["verdict"] == "NOT RUN"
    assert state["verdict_present"] is False
    assert state["logs_present"] is False

    # Every numeric claim in the paper data is on the paper's side, never the measured side.
    measured = json.dumps(state["metrics"]) + json.dumps(state.get("verdict_reason"))
    for row in module.PAPER["claims"]:
        for token in row["paper"].replace("%", " ").replace("~", " ").split():
            number = token.strip(",;()")
            try:
                float(number)
            except ValueError:
                continue
            assert number not in measured, "fabricated measurement %r in state" % number


@pytest.mark.parametrize("slug", SLUGS)
def test_tables_keep_the_papers_numbers_separate(slug, shared, tmp_path):
    module = load_app(slug)
    state = module.load_state(tmp_path)

    headers, rows = shared.claim_table(module.PAPER, state)
    assert headers[1] == "Paper's Published Claim"
    assert headers[2] == "Our Measured Result (not run)"
    assert rows, "the claim table must list the paper's claims"
    for row in rows:
        assert row[2] == NOT_RUN_CELL
        assert row[3] == NOT_RUN_CELL

    comp_headers, comp_rows = shared.comparison_table(module.PAPER, state)
    assert comp_rows
    for row in comp_rows:
        assert row[5] == NOT_RUN_CELL and row[6] == NOT_RUN_CELL and row[7] == NOT_RUN_CELL

    banner = shared.status_banner(module.PAPER, state)
    assert "STATUS: NOT RUN — AWAITING EXECUTION" in banner
    assert "Paper's Published Claim" in banner

    tol_headers, tol_rows = shared.tolerance_table(module.PAPER, state, 0.01)
    assert tol_rows
    assert tol_headers[4] == "Our Measured Result (not run)"
    for row in tol_rows:
        assert row[4] == NOT_RUN_CELL, "measured column must stay NOT RUN"


@pytest.mark.parametrize("slug", SLUGS)
def test_real_metrics_file_is_loaded_and_never_extrapolated(slug, shared, tmp_path):
    """A present results file is read as-is: strings are dropped, nothing is inferred."""
    module = load_app(slug)
    first = module.PAPER["tolerances"][0]["key"]
    results = tmp_path / "results" / slug
    results.mkdir(parents=True)
    (results / "metrics.json").write_text(
        json.dumps({first: 0.1234, "placeholder": "NOT RUN", "flag": True}), encoding="utf-8")
    (tmp_path / "logs" / slug).mkdir(parents=True)
    (tmp_path / "logs" / slug / "run.log").write_text("$ run\nboom\n", encoding="utf-8")
    (tmp_path / "logs" / slug / "verdict.json").write_text(
        json.dumps({"verdict": "inconclusive", "reason": "unit test fixture"}), encoding="utf-8")

    state = module.load_state(tmp_path)
    assert state["status"] == "RUN"
    assert state["metrics"] == {first: 0.1234}, "non-numeric and boolean entries are dropped"
    assert state["verdict"] == "inconclusive"
    assert state["logs_present"] is True
    assert any(name.endswith("run.log") for name in state["logs"])

    stats = shared.sandbox_verdict(module.PAPER, {first: 0.1234}, 0.01)
    assert stats["overall"] in {"verified", "falsified", "inconclusive"}


GRADIO_INSTALLED = importlib.util.find_spec("gradio") is not None


@pytest.mark.parametrize("slug", SLUGS)
def test_build_demo_smoke(slug):
    """Build the Blocks object when gradio is installed; without it, fail only at build time."""
    module = load_app(slug)
    if GRADIO_INSTALLED:
        demo = module.build_demo()
        assert demo is not None
        assert len(demo.blocks) > 10, "the four tabs must actually be built"
    else:
        # Importing the app must not need gradio; only build_demo() may, and it must say so.
        with pytest.raises(ImportError):
            module.build_demo()


# ------------------------------------------------------------ tolerance explorer


def test_tolerance_rule_flips_verdict(shared):
    """The widget's arithmetic: published numbers plus a band, no data of ours."""
    paper = load_app("01-medmarks").PAPER
    key = "medgemma_medqa"  # published ~0.65

    inside = shared.sandbox_verdict(paper, {key: 0.66}, 0.02)
    assert dict(inside["rows"])[key] == "within ±0.02"

    outside = shared.sandbox_verdict(paper, {key: 0.68}, 0.02)
    assert dict(outside["rows"])[key] == "outside ±0.02"
    assert outside["overall"] == "falsified"

    wider = shared.sandbox_verdict(paper, {key: 0.68}, 0.05)
    assert dict(wider["rows"])[key] == "within ±0.05"

    untouched = shared.sandbox_verdict(paper, {}, 0.02)
    assert untouched["overall"] == "NOT RUN"


def test_tolerance_window_is_derived_only_from_published_numbers(shared):
    paper = load_app("04-reg-uncertainty").PAPER
    metric = paper["tolerances"][0]
    assert metric["published"] == 0.70
    low, high = shared.accept_window(metric, 0.10)
    assert (round(low, 4), round(high, 4)) == (0.60, 0.80)


def test_loader_ignores_absent_files_but_reports_them(shared, tmp_path):
    state = shared.load_state("01-medmarks", tmp_path, ())
    assert state["status"] == "NOT RUN"
    assert any("not found" in note for note in state["notes"])
    assert any("verdict" in note for note in state["notes"])
    assert any("No agent_trace.json" in note for note in state["notes"])


# ------------------------------------------------------------------- paper 4 scope


def test_paper4_documents_abdomen_ct_only(tmp_path):
    module = load_app("04-reg-uncertainty")
    scope = "\n".join(module.PAPER["scope_notes"])
    assert "Abdomen CT only" in scope or "Abdomen CT ONLY" in scope
    assert "Brain MRI" in scope
    assert "DUA" in scope
    assert "exclud" in scope.lower()

    whole = json.dumps(module.PAPER, ensure_ascii=False)
    assert "Abdomen CT" in whole
    assert "Brain MRI" in whole
    assert "excluded" in whole.lower()

    empty_state = module.load_state(tmp_path)
    banner = module.PAPER["headline_claim"] + whole
    assert "2509.23355" in module.ARXIV
    assert empty_state["status"] == "NOT RUN"
    assert "never downloaded" in whole.lower() or "never download" in banner.lower()

    live_state = module.load_state()
    assert live_state["status"] in {"NOT RUN", "RUN"}
    if live_state["metrics_present"]:
        assert live_state["verdict"] == "falsified"


def test_paper4_is_the_only_abdomen_ct_paper():
    others = [load_app(slug) for slug in SLUGS if slug != "04-reg-uncertainty"]
    for module in others:
        assert "Brain MRI" not in json.dumps(module.PAPER, ensure_ascii=False)


# ------------------------------------------------------------- fallback robustness


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Comp:
    def change(self, *args, **kwargs):
        return None


class FakeGr:
    """Minimal gradio stand-in: captures Markdown text, no-ops everything else."""

    def __init__(self):
        self.markdowns = []

    def Tabs(self):
        return _Ctx()

    def Tab(self, *args, **kwargs):
        return _Ctx()

    def Row(self):
        return _Ctx()

    def Markdown(self, text=""):
        self.markdowns.append(text)
        return _Comp()

    def __getattr__(self, name):
        return lambda *args, **kwargs: _Comp()


@pytest.mark.parametrize("slug", SLUGS)
def test_fallback_tabs_derive_verdict_line_from_state(slug, tmp_path):
    module = load_app(slug)
    state = module.load_state(tmp_path)
    assert state["metrics_present"] is False

    gr = FakeGr()
    module._fallback_tabs(gr, state)
    text = "\n".join(gr.markdowns)
    assert "Verdict: `NOT RUN`" in text  # nothing measured: stays NOT RUN

    # with metrics present, the verdict line must come from state["verdict"]
    run_state = dict(state)
    run_state["metrics_present"] = True
    run_state["verdict"] = "verified"
    gr2 = FakeGr()
    module._fallback_tabs(gr2, run_state)
    text2 = "\n".join(gr2.markdowns)
    assert "Verdict: `VERIFIED`" in text2
    assert "Verdict: `NOT RUN`" not in text2


@pytest.mark.parametrize("slug", SLUGS)
def test_shared_ui_build_tabs_tolerates_missing_optional_run_keys(slug, shared, tmp_path):
    """workflow/modal_note/notebook/modal/env_file are optional: .get() with a fallback."""
    module = load_app(slug)
    paper = dict(module.PAPER)
    run = dict(paper["run"])
    for key in ("workflow", "modal_note", "notebook", "modal", "env_file"):
        run.pop(key, None)
    paper["run"] = run
    state = module.load_state(tmp_path)
    gr = FakeGr()
    shared.build_tabs(gr, paper, state, tmp_path)  # must not raise KeyError
    assert any("n/a" in m for m in gr.markdowns)


# ---------------------------------------------- sync & publish unit tests


def _write_sync_fixtures(base: pathlib.Path, include_gate3: bool = False) -> None:
    p1 = base / "results/phase1b/medmarks/full-p1-20261130-v2/results/summary_medmarks.json"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text(json.dumps({
        "verdict": "verified",
        "envs": {
            "medqa": {"medgemma_mean": 0.6457, "gemma3_mean": 0.5048, "gap": 0.1409},
            "med_mcqa": {"medgemma_mean": 0.5516, "gemma3_mean": 0.4651, "gap": 0.0865},
            "pubmedqa": {"medgemma_mean": 0.7273, "gemma3_mean": 0.6307, "gap": 0.0967},
        },
    }), encoding="utf-8")

    p2 = base / "results/phase1b/mindguard/full-p2-20261130-v2/results/summary_mindguard.json"
    p2.parent.mkdir(parents=True, exist_ok=True)
    p2.write_text(json.dumps({
        "MindGuard-8B": {"auroc": 0.9823, "fpr90": 0.0321},
        "Qwen3Guard-8B": {"auroc": 0.9129, "fpr90": 0.2381},
        "MindGuard-4B": {"auroc": 0.9811, "fpr90": 0.0412},
        "Qwen3Guard-4B": {"auroc": 0.8878, "fpr90": 0.4038},
    }), encoding="utf-8")

    qwen = base / "results/gate2/ecg-full/results/summary_ecg_sharded.json"
    qwen.parent.mkdir(parents=True, exist_ok=True)
    qwen.write_text(json.dumps({
        "run_id": "full-p3-qwen3vl-20261201",
        "merged_predictions": 3084,
        "error_samples": "0",
        "unable_to_parse_lines": 0,
        "metrics": {"Completion_Hard": 5.84, "Depth": 1.537, "IDA": 54.64, "GT_RDA": 87.42, "Self_RDA": 15.56},
    }), encoding="utf-8")

    ecgr1 = base / "results/gate2/ecg-r1/results/summary_ecg_sharded.json"
    ecgr1.parent.mkdir(parents=True, exist_ok=True)
    ecgr1.write_text(json.dumps({
        "run_id": "full-p3-ecgr1-20261201",
        "merged_predictions": 3084,
        "error_samples": "0",
        "unable_to_parse_lines": 0,
        "metrics": {"Completion_Hard": 6.26, "Depth": 1.781, "IDA": 85.80, "GT_RDA": 22.73, "Self_RDA": 19.62},
    }), encoding="utf-8")

    dx_header = (
        "model,idq_accuracy,completion_hard,completion_soft,depth,"
        "gt_reasoning_based_diagnosis_accuracy,self_reasoning_based_diagnosis_accuracy,"
        "criterion_selection_accuracy_w_gt,finding_identification_accuracy_w_gt,"
        "lead_grounding_accuracy_w_gt,wave_grounding_accuracy_w_gt,"
        "measurement_grounding_accuracy_w_gt,diagnostic_decision_accuracy_w_gt,reasoning_total\n"
    )
    (qwen.parent / "anterior_ischemia.csv").write_text(
        dx_header + "qwen,0.51,0.015,0.015,1.39,1.0,0.015,0.88,0.39,0.52,0.28,0.0,0.56,200\n",
        encoding="utf-8",
    )
    (ecgr1.parent / "anterior_ischemia.csv").write_text(
        dx_header + "ecgr1,0.85,0.020,0.020,1.60,0.25,0.120,0.85,0.70,0.55,0.25,0.1,0.30,200\n",
        encoding="utf-8",
    )

    p4 = base / "results/gate2/reg-uncertainty/full-p4-20261201/results/summary_reg_uncertainty.json"
    p4.parent.mkdir(parents=True, exist_ok=True)
    p4.write_text(json.dumps({
        "dataset": "Learn2Reg AbdomenCTCT",
        "n_pairs": 40,
        "primary_roi": "organ_union",
        "verdict": "falsified",
        "falsification_reasons": ["translation/organ_union: mean r 0.366 < 0.4"],
        "convention_check": {"cosine": 0.99952},
        "paper_reference": {"translation_GT": 0.7, "affine_GT": 0.71, "ANTs_real_GT": 0.64, "bspline_GT": 0.39},
        "per_gt": {
            gt: {
                "organ_union": {"pearson_r": {"mean": ou, "ci_low": ou - 0.05, "ci_high": ou + 0.05}, "mean_aurc": 0.4, "mean_error": 0.5},
                "body_hu": {"pearson_r": {"mean": bh, "ci_low": bh - 0.04, "ci_high": bh + 0.04}, "mean_aurc": 0.4, "mean_error": 0.7},
            }
            for gt, ou, bh in [("translation", 0.3656, 0.7307), ("affine", 0.3282, 0.6978), ("ants", 0.4824, 0.6916), ("bspline", 0.2769, 0.4788)]
        },
    }), encoding="utf-8")

    # Logs containing paths + deny terms to verify redaction
    fake_tok = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWx"
    deny_sample = ("rw" + "th") + " " + ("aac" + "hen")
    for rel in (
        "logs/medmarks/20261130T234811Z_gpu-run.log",
        "logs/mindguard/20261130T215337Z_gpu-run.log",
        "logs/ecg-sharded/20261201T063315Z_gpu-run.log",
        "results/gate2/reg-uncertainty/full-p4-20261201/run.log",
    ):
        lp = base / rel
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(f"run at /Users/alice/work {fake_tok} {deny_sample} ok\n", encoding="utf-8")

    if include_gate3:
        auto = base / "results/gate3/ecg-autonomous-full/summary_ecg_sharded.json"
        auto.parent.mkdir(parents=True, exist_ok=True)
        auto.write_text(json.dumps({
            "run_id": "g3-auto", "merged_predictions": 3084,
            "metrics": {"Completion_Hard": 3.25, "Depth": 1.40, "Self_RDA": 12.50, "GT_RDA": 61.0},
        }), encoding="utf-8")
        blank = base / "results/gate3/ecg-blank-stage1/summary_ecg_sharded.json"
        blank.parent.mkdir(parents=True, exist_ok=True)
        blank.write_text(json.dumps({
            "run_id": "g3-blank", "merged_predictions": 340,
            "metrics": {"Depth": 0.85, "IDA": 7.5, "GT_RDA": 95.0},
            "total_csv_raw": {"criterion_selection_accuracy_w_gt": "0.312"},
        }), encoding="utf-8")
        (blank.parent / "second_degree_av_block.csv").write_text(
            "idq_correct,idq_total\n17,20\n", encoding="utf-8")
        (blank.parent / "anterior_ischemia.csv").write_text(
            "idq_correct,idq_total\n0,20\n", encoding="utf-8")


def test_sync_spaces_from_ledger_populates_metrics_and_handles_gate3(tmp_path):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import sync_spaces_from_ledger as sync_mod

    src = tmp_path / "src"
    dst = tmp_path / "dst"
    (dst / "spaces" / "03-ecg-explainer-static").mkdir(parents=True)
    _write_sync_fixtures(src, include_gate3=False)

    report = sync_mod.sync_all(dst, src)
    assert report["dx_count"] == 1
    assert report["gate3_status"] == {"c3_e1_autonomous": "PENDING GATE 3", "c3_e2_blank_ecg": "PENDING GATE 3"}

    # Every tolerance key in every app is satisfied
    for slug in SLUGS:
        app_mod = load_app(slug)
        state = app_mod.load_state(dst)
        assert state["status"] == "RUN"
        assert state["metrics_present"] is True
        for tol in app_mod.PAPER["tolerances"]:
            assert tol["key"] in state["metrics"], (slug, tol["key"])
        log_txt = (dst / "logs" / slug / "run.log").read_text(encoding="utf-8")
        assert "/Users/" not in log_txt
        assert ("rw" + "th") not in log_txt.lower()
        assert ("aac" + "hen") not in log_txt.lower()
        assert "hf_" not in log_txt

    assert json.loads((dst / "logs/04-reg-uncertainty/verdict.json").read_text())["verdict"] == "falsified"
    static_data = json.loads((dst / "spaces/03-ecg-explainer-static/data.json").read_text())
    assert static_data["paper3"]["gate3"]["c3_e1_autonomous"]["status"] == "PENDING GATE 3"

    # Re-sync once Gate 3 files land
    _write_sync_fixtures(src, include_gate3=True)
    report2 = sync_mod.sync_all(dst, src)
    assert report2["gate3_status"] == {"c3_e1_autonomous": "measured", "c3_e2_blank_ecg": "measured"}
    m3 = json.loads((dst / "results/03-ecg-reasoning/metrics.json").read_text())
    assert m3["autonomous_completion_hard"] == pytest.approx(3.25)
    assert m3["blank_ecg_step1"] == pytest.approx(31.2)
    assert m3["blank_ecg_depth"] == pytest.approx(0.85)
    assert m3["autonomous_own_chain_decision"] == pytest.approx(61.0)
    assert m3["blank_ecg_ida"] == pytest.approx(7.5)
    assert m3["blank_ecg_gt_rda"] == pytest.approx(95.0)
    wf = json.loads((dst / "results/03-ecg-reasoning/workflow_summary.json").read_text())
    g3 = wf["gate3"]
    assert g3["c3_e1_autonomous"]["own_chain_decision"] == pytest.approx(61.0)
    assert "own chain" in g3["c3_e1_autonomous"]["own_chain_decision_note"]
    assert g3["c3_e2_blank_ecg"]["ida_localization"]["diagnoses_with_hits"] == {
        "second_degree_av_block": {"correct": 17, "total": 20}}
    assert g3["headline"]["status"] == "measured"
    static2 = json.loads((dst / "spaces/03-ecg-explainer-static/data.json").read_text())
    assert static2["paper3"]["gate3"]["c3_e2_blank_ecg"]["ida"] == pytest.approx(7.5)
    v2 = json.loads((dst / "logs/02-mindguard/verdict.json").read_text())["reason"]
    assert "91 reconstructed conversation chains" in v2 and "67 conversations" not in v2
    v3 = json.loads((dst / "logs/03-ecg-reasoning/verdict.json").read_text())["reason"]
    assert "final decision on own chain 61.00%" in v3
    v4 = json.loads((dst / "logs/04-reg-uncertainty/verdict.json").read_text())
    assert v4["verdict"] == "falsified"
    assert v4["scope"].startswith("falsified on locked primary ROI organ_union (trans r=0.366")
    assert "reproduced on body_hu sensitivity ROI (r=0.731/0.698/0.479/0.692)" in v4["scope"]


_REAL_P3_METRICS = ROOT / "results" / "03-ecg-reasoning" / "metrics.json"


@pytest.mark.skipif(not _REAL_P3_METRICS.is_file(), reason="synced Paper 3 metrics not on disk")
def test_real_paper3_metrics_emit_gate3_headline_fields():
    m = json.loads(_REAL_P3_METRICS.read_text(encoding="utf-8"))
    assert m["autonomous_own_chain_decision"] == pytest.approx(65.856, abs=0.01)
    assert m["blank_ecg_ida"] == pytest.approx(8.235, abs=0.01)
    assert m["blank_ecg_gt_rda"] == pytest.approx(96.176, abs=0.01)
    assert m["autonomous_own_chain_decision"] - m["gt_rda"] == pytest.approx(-21.56, abs=0.01)
    static = json.loads((ROOT / "spaces/03-ecg-explainer-static/data.json").read_text(encoding="utf-8"))
    head = static["paper3"]["gate3"]["headline"]
    assert head["c3_e1"]["discordant_cases"] == 919
    assert head["c3_e2"]["ida_localized_to"] == {
        "second_degree_av_block": {"correct": 17, "total": 20},
        "third_degree_av_block": {"correct": 11, "total": 20},
    }


def test_publish_hf_spaces_stages_safe_zero_dollar_bundles(tmp_path):
    if str(ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts"))
    import publish_hf_spaces_and_buckets as pub_mod

    assert all(s["slug"] != "05-er-reason" for s in pub_mod.PUBLIC_SPACES)
    assert all(s["hardware"] in {"cpu-basic", "static"} for s in pub_mod.PUBLIC_SPACES)

    def _frontmatter(bdir):
        text = (bdir / "README.md").read_text(encoding="utf-8")
        return text.split("---\n")[1]

    # ---- default: static mode
    staging = tmp_path / "staging"
    report = pub_mod.run_publish(ROOT, staging, namespace="example", deploy=False)
    assert report["mode"] == "dry-run"
    assert report["sdk_mode"] == "static"
    assert report["hardware_policy"] == "$0 static ONLY"
    assert len(report["bundles"]) == 6
    for b in report["bundles"]:
        bdir = pathlib.Path(b["bundle_dir"])
        assert b["sdk"] == "static" and b["hardware"] == "static"
        fm = _frontmatter(bdir)
        assert "sdk: static" in fm
        assert "app_file" not in fm and "app_port" not in fm
        assert "sdk: gradio" not in fm and "sdk: docker" not in fm
        assert (bdir / "index.html").is_file()
        live = (bdir / "index.html").read_text(encoding="utf-8")
        assert "Research only, not for clinical use" in live
        if b["slug"] == "ecg-stepenv-openenv":
            for name in ("Dockerfile", "env.py", "baselines.py", "server.py", "openenv.yaml",
                         "requirements.txt", "data_fixture.json", "__init__.py"):
                assert (bdir / name).is_file(), name
            assert "Play an Episode in Browser" in live
            assert "0.5575" in live and "0.5043" in live and "0.2946" in live
        elif b["slug"] == "03-ecg-explainer-static":
            assert (bdir / "data.json").is_file()
        else:
            assert (bdir / "space_state.json").is_file()
            assert "space_state.json" in b["files"] and "index.html" in b["files"]
            for name in ("app.py", "_shared_ui.py", "requirements.txt"):
                assert (bdir / name).is_file(), name
            assert (bdir / "results" / b["slug"] / "metrics.json").is_file()
            assert (bdir / "logs" / b["slug"] / "verdict.json").is_file()
            assert "license: apache-2.0" in fm
            assert "Tolerance" in live and "Reproducibility" in live
            assert "--dry-run" in live
            if b["slug"] == "03-ecg-reasoning":
                assert "<audio" in live and "Blank-ECG" in live
        staged_names = [p.name for p in bdir.rglob("*")]
        assert not any(n.startswith("SEALED_") or n == "clean_traces.jsonl" for n in staged_names)

    # ---- native mode keeps gradio / docker / static
    native = pub_mod.run_publish(ROOT, tmp_path / "native", namespace="example", deploy=False,
                                 sdk_mode="native")
    assert native["hardware_policy"] == "$0 cpu-basic / static ONLY"
    assert len(native["bundles"]) == 6
    assert sorted(b["sdk"] for b in native["bundles"]) == ["docker", "gradio", "gradio", "gradio",
                                                            "gradio", "static"]
    for b in native["bundles"]:
        bdir = pathlib.Path(b["bundle_dir"])
        fm = _frontmatter(bdir)
        assert f"sdk: {b['sdk']}" in fm
        if b["sdk"] == "static":
            assert (bdir / "index.html").is_file() and (bdir / "data.json").is_file()
        elif b["sdk"] == "docker":
            assert (bdir / "Dockerfile").is_file() and (bdir / "server.py").is_file()
            assert "app_port" in fm
        else:
            assert "app_file" in fm
            assert (bdir / "_shared_ui.py").is_file() and (bdir / "app.py").is_file()
            assert not (bdir / "space_state.json").exists()

    # Fail-closed test: injecting a forbidden term aborts staging
    bad_dir = tmp_path / "bad_bundle"
    bad_dir.mkdir()
    (bad_dir / "leak.txt").write_text("secret /Users/alice/token", encoding="utf-8")
    with pytest.raises(RuntimeError):
        pub_mod._scan_staged_bundle(bad_dir)


def test_workflow_comparison_tab_builds_with_fake_gr(tmp_path):
    module = load_app("03-ecg-reasoning")
    state = module.load_state(tmp_path)
    gr = FakeGr()
    module._build_workflow_comparison_tab(gr, state, tmp_path)
    joined = "\n".join(gr.markdowns)
    assert "Research only, not for clinical use" in joined
    assert "NOT RUN" in joined
