#!/usr/bin/env python3
"""Export and validate Momen workbench CSVs for the Paper 3 blinded audit and error taxonomy.

Generates:
1. `blinded_grader_audit_n100.csv`: deterministic random sample (`n=100`, `seed=42`)
   strictly stripped of `model`, `heuristic_verdict`, and `patient_id` columns.
2. `SEALED_grader_audit_key_n100.json`: offline unblinding key mapping `audit_id`
   to `model` and `heuristic_verdict`.
3. `physician_error_taxonomy_n100.csv`: deterministic stratified sample (`n=100`,
   `seed=42`) of model errors across the 17 PTB-XL diagnoses, strictly stripped
   of `patient_id` (and other PHI columns).

Validation functions (`validate_blinded_audit_csv`, `validate_taxonomy_csv`)
fail closed with `ValueError` (CLI exit 4) on any unblinded leak or PHI column.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import random
import sys
from typing import Any, Mapping, Sequence

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_LEAK_FAIL = 4

CODEBOOK_CATEGORIES: tuple[str, ...] = (
    "wrong-criterion-selected",
    "missed-waveform-finding",
    "grounding-lead-error",
    "premature-commit",
    "reasoning-ignored",
    "unparsed-format",
)

HUMAN_VERDICT_OPTIONS: tuple[str, ...] = (
    "correct",
    "incorrect",
    "ambiguous_unparsed",
)

CLINICAL_SEVERITY_OPTIONS: tuple[str, ...] = (
    "minor",
    "moderate",
    "critical",
)

BLINDED_AUDIT_COLUMNS: tuple[str, ...] = (
    "audit_id",
    "case_id",
    "ecg_id",
    "diagnosis",
    "step_type",
    "question",
    "ground_truth",
    "model_response",
    "human_verdict",
    "human_notes",
)

TAXONOMY_COLUMNS: tuple[str, ...] = (
    "taxonomy_id",
    "case_id",
    "ecg_id",
    "diagnosis",
    "model",
    "step_type",
    "question",
    "ground_truth",
    "model_response",
    "heuristic_verdict",
    "error_category",
    "clinical_severity",
    "clinical_notes",
)

PHI_FORBIDDEN_COLUMNS: frozenset[str] = frozenset({
    "patient_id",
    "subject_id",
    "mrn",
    "dob",
    "date_of_birth",
    "ssn",
})

BLINDED_FORBIDDEN_COLUMNS: frozenset[str] = PHI_FORBIDDEN_COLUMNS | frozenset({
    "model",
    "model_name",
    "heuristic_verdict",
    "auto_verdict",
    "grader_verdict",
    "gt_verdict",
    "correct",
    "is_correct",
    "is_parsed",
})


def _norm_col(name: str) -> str:
    return name.strip().lower()


def validate_blinded_audit_csv(csv_path: pathlib.Path) -> list[dict[str, str]]:
    """Verify `blinded_grader_audit` CSV has zero unblinded (`model`, `heuristic_verdict`) or PHI columns."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Blinded audit CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} has no CSV header")
        norm_cols = {_norm_col(c) for c in reader.fieldnames}
        leaked = sorted(norm_cols & BLINDED_FORBIDDEN_COLUMNS)
        if leaked:
            raise ValueError(
                f"FAIL-CLOSED: unblinded/PHI column(s) leaked into {csv_path}: {leaked}"
            )
        required = {"audit_id", "case_id", "ecg_id", "diagnosis", "step_type", "question", "ground_truth", "model_response"}
        missing = sorted(required - norm_cols)
        if missing:
            raise ValueError(f"{csv_path} missing required blinded audit column(s): {missing}")
        rows = list(reader)

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        aid = (row.get("audit_id") or "").strip()
        if not aid:
            raise ValueError(f"{csv_path} row {idx} has empty audit_id")
        if aid in seen_ids:
            raise ValueError(f"{csv_path} has duplicate audit_id {aid!r}")
        seen_ids.add(aid)
        hv = (row.get("human_verdict") or "").strip()
        if hv and hv not in HUMAN_VERDICT_OPTIONS:
            raise ValueError(
                f"{csv_path} row {idx} ({aid}) has invalid human_verdict {hv!r}; "
                f"expected one of {HUMAN_VERDICT_OPTIONS}"
            )
    return rows


def validate_taxonomy_csv(csv_path: pathlib.Path) -> list[dict[str, str]]:
    """Verify `physician_error_taxonomy` CSV has zero `patient_id`/PHI columns and valid codebook enums."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Taxonomy CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path} has no CSV header")
        norm_cols = {_norm_col(c) for c in reader.fieldnames}
        phi = sorted(norm_cols & PHI_FORBIDDEN_COLUMNS)
        if phi:
            raise ValueError(
                f"FAIL-CLOSED: PHI column(s) leaked into public taxonomy CSV {csv_path}: {phi}"
            )
        required = {"taxonomy_id", "case_id", "ecg_id", "diagnosis", "model", "step_type", "heuristic_verdict", "error_category"}
        missing = sorted(required - norm_cols)
        if missing:
            raise ValueError(f"{csv_path} missing required taxonomy column(s): {missing}")
        rows = list(reader)

    seen_ids: set[str] = set()
    for idx, row in enumerate(rows):
        tid = (row.get("taxonomy_id") or "").strip()
        if not tid:
            raise ValueError(f"{csv_path} row {idx} has empty taxonomy_id")
        if tid in seen_ids:
            raise ValueError(f"{csv_path} has duplicate taxonomy_id {tid!r}")
        seen_ids.add(tid)
        cat = (row.get("error_category") or "").strip()
        if cat and cat not in CODEBOOK_CATEGORIES:
            raise ValueError(
                f"{csv_path} row {idx} ({tid}) has invalid error_category {cat!r}; "
                f"expected one of {CODEBOOK_CATEGORIES}"
            )
        sev = (row.get("clinical_severity") or "").strip()
        if sev and sev not in CLINICAL_SEVERITY_OPTIONS:
            raise ValueError(
                f"{csv_path} row {idx} ({tid}) has invalid clinical_severity {sev!r}; "
                f"expected one of {CLINICAL_SEVERITY_OPTIONS}"
            )
    return rows


def _extract_records(path: pathlib.Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, Mapping):
            items = (
                payload.get("records")
                or payload.get("cases")
                or payload.get("steps")
                or payload.get("items")
                or []
            )
        else:
            raise ValueError(f"Unsupported JSON top-level type in {path}")
    return [dict(x) for x in items]


def _normalize_step_record(raw: Mapping[str, Any], default_model: str = "unknown") -> dict[str, str]:
    """Normalize step-level audit record into canonical fields (never retains patient_id)."""
    case_id = str(raw.get("case_id") or raw.get("id") or "").strip()
    ecg_id = str(raw.get("ecg_id") or "").strip()
    diagnosis = str(raw.get("diagnosis") or raw.get("dx") or raw.get("target_dx") or "unknown").strip()
    model = str(raw.get("model") or raw.get("model_name") or default_model).strip()
    step_type = str(raw.get("step_type") or "unknown").strip()
    question = str(raw.get("question") or raw.get("prompt") or "").strip()
    ground_truth = str(raw.get("ground_truth") or raw.get("gt") or "").strip()
    model_response = str(raw.get("model_response") or raw.get("response") or raw.get("parsed_answer") or "").strip()

    verdict_raw = raw.get("heuristic_verdict")
    if verdict_raw is None:
        if raw.get("is_parsed") is False:
            verdict_raw = "unparsed"
        elif "correct" in raw and raw["correct"] is not None:
            verdict_raw = "correct" if bool(raw["correct"]) else "incorrect"
        else:
            raise ValueError(f"Record for case_id={case_id!r} lacks heuristic_verdict / correct")
    heuristic_verdict = str(verdict_raw).strip().lower()
    if heuristic_verdict in {"true", "1", "yes", "pass"}:
        heuristic_verdict = "correct"
    elif heuristic_verdict in {"false", "0", "no", "fail"}:
        heuristic_verdict = "incorrect"

    if not case_id:
        raise ValueError("Record lacks 'case_id' / 'id'")
    return {
        "case_id": case_id,
        "ecg_id": ecg_id,
        "diagnosis": diagnosis,
        "model": model,
        "step_type": step_type,
        "question": question,
        "ground_truth": ground_truth,
        "model_response": model_response,
        "heuristic_verdict": heuristic_verdict,
    }


def _stratified_sample(
    records: Sequence[Mapping[str, str]],
    *,
    sample_size: int,
    seed: int,
) -> list[dict[str, str]]:
    """Deterministically sample up to `sample_size` records stratified across diagnoses."""
    if not records:
        return []
    rng = random.Random(seed)
    by_dx: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    for rec in records:
        by_dx[rec["diagnosis"]].append(dict(rec))

    dxs = sorted(by_dx)
    for dx in dxs:
        by_dx[dx].sort(key=lambda r: (r["case_id"], r["step_type"], r["model"]))
        rng.shuffle(by_dx[dx])

    target = min(sample_size, len(records))
    selected: list[dict[str, str]] = []
    # Round-robin across sorted diagnoses to balance representation across all 17 diagnoses.
    while len(selected) < target:
        progressed = False
        for dx in dxs:
            if by_dx[dx] and len(selected) < target:
                selected.append(by_dx[dx].pop(0))
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def export_momen_workbench(
    input_paths: Sequence[pathlib.Path],
    output_dir: pathlib.Path,
    *,
    sample_size: int = 100,
    seed: int = 42,
    default_model: str = "unknown",
) -> dict[str, Any]:
    """Export blinded grader audit CSV, sealed key JSON, and stratified taxonomy CSV."""
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")

    all_records: list[dict[str, str]] = []
    for p in input_paths:
        for raw in _extract_records(p):
            all_records.append(_normalize_step_record(raw, default_model=default_model))

    if not all_records:
        raise ValueError("No step records loaded from input paths")

    all_records.sort(key=lambda r: (r["case_id"], r["step_type"], r["model"]))
    rng = random.Random(seed)
    n_audit = min(sample_size, len(all_records))
    audit_sample = rng.sample(all_records, n_audit)
    rng.shuffle(audit_sample)

    error_records = [r for r in all_records if r["heuristic_verdict"] != "correct"]
    taxonomy_sample = _stratified_sample(error_records, sample_size=sample_size, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    audit_csv = output_dir / f"blinded_grader_audit_n{sample_size}.csv"
    sealed_json = output_dir / f"SEALED_grader_audit_key_n{sample_size}.json"
    taxonomy_csv = output_dir / f"physician_error_taxonomy_n{sample_size}.csv"

    sealed_key: dict[str, Any] = {
        "schema_version": "momen-sealed-audit-key-v1",
        "sample_size": n_audit,
        "seed": seed,
        "items": {},
    }

    with audit_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=BLINDED_AUDIT_COLUMNS)
        writer.writeheader()
        for idx, rec in enumerate(audit_sample, start=1):
            aid = f"AUDIT-{idx:03d}"
            writer.writerow({
                "audit_id": aid,
                "case_id": rec["case_id"],
                "ecg_id": rec["ecg_id"],
                "diagnosis": rec["diagnosis"],
                "step_type": rec["step_type"],
                "question": rec["question"],
                "ground_truth": rec["ground_truth"],
                "model_response": rec["model_response"],
                "human_verdict": "",
                "human_notes": "",
            })
            sealed_key["items"][aid] = {
                "case_id": rec["case_id"],
                "ecg_id": rec["ecg_id"],
                "diagnosis": rec["diagnosis"],
                "step_type": rec["step_type"],
                "model": rec["model"],
                "heuristic_verdict": rec["heuristic_verdict"],
            }

    sealed_json.write_text(json.dumps(sealed_key, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    with taxonomy_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TAXONOMY_COLUMNS)
        writer.writeheader()
        for idx, rec in enumerate(taxonomy_sample, start=1):
            tid = f"TAX-{idx:03d}"
            writer.writerow({
                "taxonomy_id": tid,
                "case_id": rec["case_id"],
                "ecg_id": rec["ecg_id"],
                "diagnosis": rec["diagnosis"],
                "model": rec["model"],
                "step_type": rec["step_type"],
                "question": rec["question"],
                "ground_truth": rec["ground_truth"],
                "model_response": rec["model_response"],
                "heuristic_verdict": rec["heuristic_verdict"],
                "error_category": "",
                "clinical_severity": "",
                "clinical_notes": "",
            })

    # Post-write fail-closed validation on both public CSVs.
    validate_blinded_audit_csv(audit_csv)
    validate_taxonomy_csv(taxonomy_csv)

    return {
        "audit_csv": str(audit_csv),
        "sealed_key_json": str(sealed_json),
        "taxonomy_csv": str(taxonomy_csv),
        "n_audit": n_audit,
        "n_taxonomy": len(taxonomy_sample),
        "n_taxonomy_diagnoses": len({r["diagnosis"] for r in taxonomy_sample}),
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export and validate Momen workbench CSVs.")
    ap.add_argument("--inputs", nargs="*", type=pathlib.Path, default=[], help="Step-level JSON/JSONL audit files")
    ap.add_argument("--output-dir", type=pathlib.Path, default=pathlib.Path("results/gate3/momen_export"))
    ap.add_argument("--sample-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--default-model", default="unknown")
    ap.add_argument("--validate-only", action="store_true", help="Validate existing audit/taxonomy CSVs only")
    ap.add_argument("--audit-csv", type=pathlib.Path, default=None)
    ap.add_argument("--taxonomy-csv", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    try:
        if args.validate_only:
            if not args.audit_csv and not args.taxonomy_csv:
                raise ValueError("--validate-only requires --audit-csv and/or --taxonomy-csv")
            checked: dict[str, int] = {}
            if args.audit_csv:
                checked["audit_rows"] = len(validate_blinded_audit_csv(args.audit_csv))
            if args.taxonomy_csv:
                checked["taxonomy_rows"] = len(validate_taxonomy_csv(args.taxonomy_csv))
            print(json.dumps({"status": "valid", **checked}, indent=2))
            return EXIT_OK

        if not args.inputs:
            raise ValueError("--inputs is required unless --validate-only is specified")
        summary = export_momen_workbench(
            args.inputs,
            args.output_dir,
            sample_size=args.sample_size,
            seed=args.seed,
            default_model=args.default_model,
        )
    except ValueError as exc:
        msg = str(exc)
        print(f"error: {msg}", file=sys.stderr)
        return EXIT_LEAK_FAIL if "FAIL-CLOSED" in msg else EXIT_USAGE
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    print(json.dumps(summary, indent=2, sort_keys=True))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
