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


def test_paper4_documents_abdomen_ct_only():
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

    state = module.load_state()
    banner = module.PAPER["headline_claim"] + whole
    assert "2509.23355" in module.ARXIV
    assert state["status"] == "NOT RUN"
    assert "never downloaded" in whole.lower() or "never download" in banner.lower()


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
