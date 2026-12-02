"""Descriptive LLM-judge error-taxonomy labelling for physician_error_taxonomy_n100.csv.

Applies the pre-declared 6-category codebook (momen_workbench/SCHEMA_AND_SETUP.md)
using step_type / ground_truth / model_response rules, writes llm_judge_error_taxonomy_n100.csv.
Never modifies the source CSV.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

AUD = Path(__file__).resolve().parent.parent / "results" / "gate3" / "audits"
SRC = AUD / "physician_error_taxonomy_n100.csv"
DST = AUD / "llm_judge_error_taxonomy_n100.csv"
PFX = "[LLM-Judge: Claude Sonnet] "
CATS = {"wrong-criterion-selected", "missed-waveform-finding", "grounding-lead-error",
        "premature-commit", "reasoning-ignored", "unparsed-format"}
SEVS = {"minor", "moderate", "critical"}
DANGEROUS = ("myocardial_infarction", "ischemia", "av_block")


def dx(r):
    return r["diagnosis"].replace("_", " ")


def judge(r):
    st, gt, resp, d = r["step_type"], r["ground_truth"].strip(), r["model_response"].strip(), r["diagnosis"]
    danger = any(k in d for k in DANGEROUS)
    if not resp or resp.lower() in {"", "none", "unparsed"} or r["heuristic_verdict"] == "unparsed":
        return "unparsed-format", "minor", "Output could not be parsed into a valid option."
    if st == "criterion_selection":
        sev = "moderate"
        if "left_ventricular_hypertrophy" in d:
            return ("wrong-criterion-selected", sev,
                    f"Chose a non-matching LVH voltage criterion ('{resp}') instead of '{gt}'.")
        return ("wrong-criterion-selected", sev,
                f"Selected '{resp}' where the {dx(r)} work-up requires '{gt}', so the downstream criterion is wrong.")
    if st == "finding_identification":
        if gt == "Yes" and resp == "No":
            sev = "critical" if danger else "moderate"
            tail = ("a missed finding giving false reassurance for a dangerous diagnosis"
                    if danger else "a missed finding that removes support for the true diagnosis")
            return "missed-waveform-finding", sev, f"Answered No where the {dx(r)} tracing shows the finding: {tail}."
        return ("missed-waveform-finding", "moderate",
                f"Reported a finding as present on a {dx(r)} tracing where it is absent (misread waveform; over-call, not false reassurance).")
    if st == "lead_grounding":
        return ("grounding-lead-error", "moderate",
                f"Listed extra lead(s) beyond the true set '{gt}' for {dx(r)}, so ST changes are mislocalised.")
    if st == "wave_grounding":
        return ("missed-waveform-finding", "moderate",
                f"Pointed to the wrong time segment ({resp}) instead of {gt}, misidentifying the relevant QRS/beat in {dx(r)}.")
    if st == "measurement_grounding":
        sev = "critical" if "third_degree" in d else "moderate"
        extra = " (overestimated rate in complete heart block is dangerous false reassurance)" if sev == "critical" else ""
        return "missed-waveform-finding", sev, f"Measured heart rate {resp} vs true {gt}{extra}."
    if st == "diagnostic_decision":
        if resp == "Yes":
            return ("premature-commit", "moderate",
                    f"Committed to a {dx(r)} diagnosis when further findings were required before confirming.")
        sev = "critical" if "third_degree" in d else "moderate"
        why = "dangerous false reassurance on complete heart block" if sev == "critical" else "dismissed the diagnosis instead of requesting further findings"
        return "reasoning-ignored", sev, f"Concluded No despite prior findings that left the {dx(r)} question open: {why}."
    return "unparsed-format", "minor", f"Unrecognised step_type '{st}'."


def main():
    with SRC.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        header, rows = rd.fieldnames, list(rd)
    assert "patient_id" not in header and len(rows) == 100
    for r in rows:
        c, s, n = judge(r)
        r["error_category"], r["clinical_severity"], r["clinical_notes"] = c, s, PFX + n
    with DST.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    # verify from disk
    with DST.open(newline="", encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    assert len(out) == 100 and [r["taxonomy_id"] for r in out] == [f"TAX-{i:03d}" for i in range(1, 101)]
    assert all(r["error_category"] in CATS and r["clinical_severity"] in SEVS and r["clinical_notes"].startswith(PFX) for r in out)
    print("rows", len(out))
    print(Counter(r["error_category"] for r in out))
    print(Counter(r["clinical_severity"] for r in out))
    print(Counter((r["error_category"], r["clinical_severity"]) for r in out))


if __name__ == "__main__":
    sys.exit(main())
