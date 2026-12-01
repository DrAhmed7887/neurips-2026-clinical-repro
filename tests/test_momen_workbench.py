"""Offline tests for momen_workbench/ CSV export, blinding/PHI validation, and Cohen's kappa scoring."""
from __future__ import annotations

import csv
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "momen_workbench"))

import export_momen_csvs as exp  # noqa: E402
import score_blinded_audit as sba  # noqa: E402

DIAGNOSES_17 = [f"DX_{i:02d}" for i in range(1, 18)]


def _write_step_fixture(path: pathlib.Path) -> pathlib.Path:
    rows = []
    idx = 0
    for dx_idx, dx in enumerate(DIAGNOSES_17):
        for j in range(12):
            idx += 1
            model = "Qwen3-VL-8B" if j % 2 == 0 else "ECG-R1-8B-RL"
            # Mix of correct, incorrect, and unparsed across diagnoses
            if j < 4:
                verdict = "correct"
            elif j < 10:
                verdict = "incorrect"
            else:
                verdict = "unparsed"
            rows.append({
                "case_id": f"c_{idx:04d}",
                "ecg_id": str(5000 + idx),
                "patient_id": f"P_{dx_idx}_{j}",  # must NEVER enter public CSVs
                "diagnosis": dx,
                "model": model,
                "step_type": "criterion_selection" if j % 2 == 0 else "lead_grounding",
                "question": f"Select finding for {dx}",
                "ground_truth": "Option A",
                "model_response": "Option A" if verdict == "correct" else "Option B",
                "heuristic_verdict": verdict,
            })
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_export_creates_blinded_audit_sealed_key_and_stratified_taxonomy(tmp_path: pathlib.Path):
    src = _write_step_fixture(tmp_path / "steps.jsonl")
    out_dir = tmp_path / "momen_out"
    summary = exp.export_momen_workbench([src], out_dir, sample_size=100, seed=42)

    assert summary["n_audit"] == 100
    assert summary["n_taxonomy"] == 100
    assert summary["n_taxonomy_diagnoses"] == 17

    audit_csv = out_dir / "blinded_grader_audit_n100.csv"
    sealed_json = out_dir / "SEALED_grader_audit_key_n100.json"
    tax_csv = out_dir / "physician_error_taxonomy_n100.csv"
    assert audit_csv.is_file() and sealed_json.is_file() and tax_csv.is_file()

    with audit_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        assert cols.isdisjoint(exp.BLINDED_FORBIDDEN_COLUMNS)
        assert "model" not in cols and "heuristic_verdict" not in cols and "patient_id" not in cols
        audit_rows = list(reader)
    assert len(audit_rows) == 100

    with tax_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        tcols = set(reader.fieldnames or [])
        assert tcols.isdisjoint(exp.PHI_FORBIDDEN_COLUMNS)
        assert "patient_id" not in tcols
        tax_rows = list(reader)
    assert len(tax_rows) == 100
    assert len({r["diagnosis"] for r in tax_rows}) == 17


def test_fail_closed_when_model_heuristic_or_patient_id_leaks(tmp_path: pathlib.Path):
    src = _write_step_fixture(tmp_path / "steps.jsonl")
    out_dir = tmp_path / "momen_out"
    exp.export_momen_workbench([src], out_dir, sample_size=20, seed=42)

    audit_csv = out_dir / "blinded_grader_audit_n20.csv"
    leaked_audit = tmp_path / "leaked_audit.csv"
    with audit_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys())
    with leaked_audit.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*fields, "heuristic_verdict"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "heuristic_verdict": "correct"})

    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        exp.validate_blinded_audit_csv(leaked_audit)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "momen_workbench" / "export_momen_csvs.py"),
         "--validate-only", "--audit-csv", str(leaked_audit)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert proc.returncode == 4

    tax_csv = out_dir / "physician_error_taxonomy_n20.csv"
    leaked_tax = tmp_path / "leaked_tax.csv"
    with tax_csv.open("r", encoding="utf-8", newline="") as fh:
        trows = list(csv.DictReader(fh))
        tfields = list(trows[0].keys())
    with leaked_tax.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*tfields, "patient_id"])
        writer.writeheader()
        for r in trows:
            writer.writerow({**r, "patient_id": "P-999"})

    with pytest.raises(ValueError, match="FAIL-CLOSED"):
        exp.validate_taxonomy_csv(leaked_tax)


def test_cohens_kappa_math_and_post_review_scoring(tmp_path: pathlib.Path):
    # Hand-verified example:
    # pairs: 3 (c,c), 1 (c,i), 1 (i,c), 5 (i,i) -> N=10
    # p_o = 8/10 = 0.80
    # p_h_pos = 4/10 = 0.4, p_a_pos = 4/10 = 0.4 -> p_e = 0.16 + 0.36 = 0.52
    # kappa = (0.80 - 0.52) / (1 - 0.52) = 0.28 / 0.48 = 7/12 = 0.5833333...
    pairs = [("correct", "correct")] * 3 + [("correct", "incorrect")] + [("incorrect", "correct")] + [("incorrect", "incorrect")] * 5
    res = sba.compute_agreement_and_kappa(pairs)
    assert res["percent_agreement"] == pytest.approx(80.0)
    assert res["cohens_kappa"] == pytest.approx(0.28 / 0.48)

    src = _write_step_fixture(tmp_path / "steps.jsonl")
    out_dir = tmp_path / "momen_out"
    exp.export_momen_workbench([src], out_dir, sample_size=30, seed=42)

    audit_csv = out_dir / "blinded_grader_audit_n30.csv"
    sealed_json = out_dir / "SEALED_grader_audit_key_n30.json"
    tax_csv = out_dir / "physician_error_taxonomy_n30.csv"
    sealed = json.loads(sealed_json.read_text(encoding="utf-8"))["items"]

    # Fill human_verdict matching heuristic on all except 2 rows
    with audit_csv.open("r", encoding="utf-8", newline="") as fh:
        arows = list(csv.DictReader(fh))
        afields = list(arows[0].keys())
    reviewed_csv = tmp_path / "reviewed_audit.csv"
    with reviewed_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=afields)
        writer.writeheader()
        for i, r in enumerate(arows):
            hv = "correct" if sealed[r["audit_id"]]["heuristic_verdict"] == "correct" else "incorrect"
            if i < 2:
                hv = "incorrect" if hv == "correct" else "correct"
            r["human_verdict"] = hv
            writer.writerow(r)

    # Fill error_category on taxonomy CSV
    with tax_csv.open("r", encoding="utf-8", newline="") as fh:
        trows = list(csv.DictReader(fh))
        tfields = list(trows[0].keys())
    reviewed_tax = tmp_path / "reviewed_tax.csv"
    with reviewed_tax.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=tfields)
        writer.writeheader()
        for i, r in enumerate(trows):
            r["error_category"] = exp.CODEBOOK_CATEGORIES[i % len(exp.CODEBOOK_CATEGORIES)]
            writer.writerow(r)

    scored = sba.score_blinded_audit(reviewed_csv, sealed_json, taxonomy_csv=reviewed_tax)
    assert scored["overall"]["n_scored"] == 30
    assert scored["overall"]["percent_agreement"] == pytest.approx((28 / 30) * 100.0)
    assert scored["overall"]["cohens_kappa"] > 0.7
    assert set(scored["per_model"]) == {"Qwen3-VL-8B", "ECG-R1-8B-RL"}
    assert scored["taxonomy_summary"]["n_rows"] == 30


def test_schema_doc_has_tables_and_codebook_and_no_forbidden_terms():
    text = (ROOT / "momen_workbench" / "SCHEMA_AND_SETUP.md").read_text(encoding="utf-8")
    assert "blinded_grader_audit" in text
    assert "physician_error_taxonomy" in text
    for cat in exp.CODEBOOK_CATEGORIES:
        assert cat in text
    low = text.lower()
    assert "rwth" not in low and "aachen" not in low and "exam" not in low
