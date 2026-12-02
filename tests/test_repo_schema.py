"""Light schema, seed and honesty checks on the repo files. No network, no GPU."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CORE_PAPER_DIRS = ["01-medmarks", "02-mindguard", "03-ecg-reasoning", "04-reg-uncertainty"]
STATIC_SPACE_DIR = "03-ecg-explainer-static"
OPTIONAL_SCAFFOLD_DIR = "05-er-reason"  # optional 5th slot: scaffold only, may be absent
NOTEBOOKS = {
    1: ROOT / "01-medmarks" / "medmarks_repro.ipynb",
    2: ROOT / "02-mindguard" / "mindguard_repro.ipynb",
    3: ROOT / "03-ecg-reasoning" / "ecg_reasoning_repro.ipynb",
    4: ROOT / "04-reg-uncertainty" / "reg_uncertainty_repro.ipynb",
}
PLANS = sorted(ROOT.glob("0*/PLAN-*.md"))


def notebook_text(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    return "\n".join("".join(c.get("source", [])) for c in nb["cells"])


def claim_rows():
    rows = []
    for line in (ROOT / "CLAIMS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| README.md, row"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


@pytest.mark.parametrize("n", sorted(NOTEBOOKS))
def test_notebook_is_valid_and_unexecuted(n):
    nb = json.loads(NOTEBOOKS[n].read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["cells"], "notebook has no cells"
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell.get("outputs", []) == [], "skeleton must carry no outputs"


def test_core_plans_exist_and_optional_fifth_is_scaffold_only():
    # 4 core papers must each have exactly one PLAN; at most one extra plan may
    # exist and it must be the optional 05-er-reason scaffold.
    for d in CORE_PAPER_DIRS:
        plans = sorted((ROOT / d).glob("PLAN-*.md"))
        assert len(plans) == 1, (d, plans)
    extra = [p for p in PLANS if p.parent.name not in CORE_PAPER_DIRS]
    assert len(extra) <= 1, f"unexpected extra paper dirs: {[p.parent.name for p in extra]}"
    for p in extra:
        assert p.parent.name == OPTIONAL_SCAFFOLD_DIR, p


def test_medmarks_seeds_match_data_card():
    text = notebook_text(NOTEBOOKS[1])
    card = (ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    for seed in ("1618", "9331"):
        assert seed in text
        assert seed in card


def test_paper4_seed_is_recorded():
    assert "Seed 42" in notebook_text(NOTEBOOKS[4])


def test_claims_cover_core_papers_and_match_ledger():
    rows = claim_rows()
    assert len(rows) >= 4, "the 4 core papers must each have a claim row"
    for row in rows:
        assert len(row) == 6, row
        assert row[4].strip() and row[4].lower() not in {"not run", "n/a"}, (
            f"measured cell must carry verified ledger output: {row[0]}"
        )
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[5]), f"invalid verified date: {row[5]}"
    srcs = {row[2] for row in rows}
    for n, nb in NOTEBOOKS.items():
        assert nb.relative_to(ROOT).as_posix() in srcs, f"paper {n} missing from CLAIMS.md"
    for public_doc in (ROOT / "CLAIMS.md", ROOT / "README.md"):
        assert "05-er-reason" not in public_doc.read_text(encoding="utf-8")


def test_claims_source_files_exist_and_commands_are_real():
    for row in claim_rows():
        assert (ROOT / row[2]).is_file(), row[2]
        assert "see RUN.md" not in row[3], "reproduce cell must be a real command"
        assert row[3].strip(), "empty reproduce command"


def test_run_md_lists_core_papers():
    run = (ROOT / "RUN.md").read_text(encoding="utf-8")
    for arxiv in ("2605.01417", "2602.00950", "2603.14326", "2509.23355"):
        assert arxiv in run


def test_space_readmes_have_required_sections_and_frontmatter():
    stubs = sorted((ROOT / "spaces").glob("*/README.md"))
    core = [s for s in stubs if s.parent.name in CORE_PAPER_DIRS]
    assert len(core) == 4, "the 4 core Spaces must each have a README"
    allowed_extra = {STATIC_SPACE_DIR, OPTIONAL_SCAFFOLD_DIR}
    extra = [s for s in stubs if s.parent.name not in CORE_PAPER_DIRS]
    assert all(s.parent.name in allowed_extra for s in extra), (
        f"unexpected extra Space READMEs: {[s.parent.name for s in extra]}"
    )

    for stub in core:
        text = stub.read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"{stub} missing YAML frontmatter"
        assert "license: apache-2.0" in text, stub
        assert "sdk: gradio" in text, stub
        assert re.search(r"arXiv \d{4}\.\d{5}", text), stub
        assert "Our number:" in text and "Our number: NOT RUN" not in text, stub
        assert "Scale reduction" in text, stub

    static_readme = ROOT / "spaces" / STATIC_SPACE_DIR / "README.md"
    assert static_readme.is_file(), "static explainer Space README must exist"
    static_text = static_readme.read_text(encoding="utf-8")
    assert static_text.startswith("---\n")
    assert "sdk: static" in static_text
    assert "license: apache-2.0" in static_text
    assert "2603.14326" in static_text
    assert "Research only, not for clinical use" in static_text
    assert (ROOT / "spaces" / STATIC_SPACE_DIR / "index.html").is_file()
    assert (ROOT / "spaces" / STATIC_SPACE_DIR / "data.json").is_file()


def test_optional_fifth_slot_scaffold_is_honest():
    d = ROOT / OPTIONAL_SCAFFOLD_DIR
    if not d.is_dir():
        pytest.skip("optional 5th-slot scaffold not present")
    assert len(list(d.glob("PLAN-*.md"))) == 1, "scaffold carries exactly one PLAN"
    stub = ROOT / "spaces" / OPTIONAL_SCAFFOLD_DIR / "README.md"
    assert stub.is_file(), "optional 5th-slot Space stub must exist alongside the scaffold"
    text = stub.read_text(encoding="utf-8")
    assert re.search(r"arXiv \d{4}\.\d{5}", text), stub
    assert "Our number: NOT RUN" in text, stub
    assert "Verdict: NOT RUN" in text, stub
    for nb in d.glob("*.ipynb"):  # if a notebook ever lands here it must be unexecuted
        nbf = json.loads(nb.read_text(encoding="utf-8"))
        for cell in nbf["cells"]:
            if cell["cell_type"] == "code":
                assert cell.get("outputs", []) == [], "skeleton must carry no outputs"


def test_space_verdicts_match_ledger_and_fifth_slot_stays_not_run():
    expected = {
        "01-medmarks": "verified",
        "02-mindguard": "verified",
        "03-ecg-reasoning": "verified",
        "04-reg-uncertainty": "falsified",
    }
    for slug, word in expected.items():
        text = (ROOT / "spaces" / slug / "README.md").read_text(encoding="utf-8")
        match = re.search(r"\*\*Verdict:\*\*\s+(\w+)|Verdict:\s*(\w+)", text)
        assert match, f"{slug} README missing Verdict"
        got = (match.group(1) or match.group(2)).lower()
        assert got == word, f"{slug} verdict {got!r} != {word!r}"

    fifth = ROOT / "spaces" / OPTIONAL_SCAFFOLD_DIR / "README.md"
    if fifth.is_file():
        text = fifth.read_text(encoding="utf-8")
        verdict = re.search(r"Verdict: (.*)", text).group(1)
        assert verdict.startswith("NOT RUN"), fifth


def test_zero_rwth_or_aachen_in_public_surfaces():
    targets = [
        ROOT / "CLAIMS.md",
        ROOT / "README.md",
        ROOT / "spaces" / "_shared_ui.py",
        ROOT / "scripts" / "sync_spaces_from_ledger.py",
        ROOT / "scripts" / "publish_hf_spaces_and_buckets.py",
    ]
    for folder in (*CORE_PAPER_DIRS, STATIC_SPACE_DIR):
        targets.extend(sorted((ROOT / "spaces" / folder).glob("*")))
    for path in targets:
        if not path.is_file():
            continue
        low = path.read_text(encoding="utf-8", errors="replace").lower()
        assert ("rw" + "th") not in low, f"forbidden term in {path}"
        assert ("aac" + "hen") not in low, f"forbidden term in {path}"


def test_zero_stale_pending_gate3_on_public_docs():
    targets = [
        ROOT / "README.md",
        ROOT / "CLAIMS.md",
        ROOT / "environments" / "ecg_stepenv" / "README.md",
        ROOT / "spaces" / "03-ecg-explainer-static" / "index.html",
        *sorted((ROOT / "spaces").glob("03-*/README.md")),
    ]
    for path in targets:
        assert path.is_file(), path
        assert "PENDING GATE 3" not in path.read_text(encoding="utf-8"), f"stale Gate 3 marker in {path}"


def test_zero_67_conversations_for_mindguard():
    targets = [
        ROOT / "CLAIMS.md",
        ROOT / "spaces" / "02-mindguard" / "README.md",
        ROOT / "spaces" / "02-mindguard" / "app.py",
        ROOT / "scripts" / "sync_spaces_from_ledger.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "67 conversations" not in text, f"stale cluster count in {path}"
    assert "91 reconstructed conversation chains" in (ROOT / "CLAIMS.md").read_text(encoding="utf-8")


def test_paper4_verdict_wording_is_scoped_to_primary_roi():
    scope = "falsified on locked primary ROI organ_union (trans r=0.366 [0.303, 0.431], affine r=0.328; 40 pairs)"
    for path in (ROOT / "README.md", ROOT / "CLAIMS.md", ROOT / "RESULTS_LEDGER.md",
                 ROOT / "spaces" / "04-reg-uncertainty" / "README.md"):
        text = path.read_text(encoding="utf-8")
        assert scope in text, path
        assert "reproduced on body_hu sensitivity ROI (trans 0.731 / affine 0.698 / ANTs 0.692 / bspline 0.479)" in text, path


def test_ledger_labels_both_depth_aggregations():
    text = (ROOT / "RESULTS_LEDGER.md").read_text(encoding="utf-8")
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| C3-")}
    for row_id in ("C3-Stage1", "C3-E1", "C3-E2"):
        assert "Depth (loop-pooled)" in rows[row_id], row_id
        assert "Depth (case-mean)" in rows[row_id], row_id


LINKED_PUBLIC_DOCS = ("README.md", "CLAIMS.md", "JUDGES.md", "RUN.md", "DATA_CARD.md")
PRIVATE_DOCS = ("CLAIM_PACKET.md", "SPEND_LEDGER.md")
_MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


@pytest.mark.parametrize("doc", LINKED_PUBLIC_DOCS)
def test_public_doc_relative_links_exist_and_skip_private_docs(doc):
    path = ROOT / doc
    assert path.is_file(), path
    for target in _MD_LINK_RE.findall(path.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        rel = target.split("#", 1)[0]
        if not rel:
            continue
        assert Path(rel).name not in PRIVATE_DOCS, f"{doc} links to private {rel}"
        assert (path.parent / rel).exists(), f"{doc}: broken relative link {target}"


def test_judges_contract_table_has_no_stale_not_run_status():
    text = (ROOT / "JUDGES.md").read_text(encoding="utf-8")
    assert "open (all `NOT RUN`)" not in text


def test_static_ecg_space_states_dataset_licenses():
    text = (ROOT / "spaces" / STATIC_SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert "ODbL" in text
    assert "CC-BY-4.0" in text
