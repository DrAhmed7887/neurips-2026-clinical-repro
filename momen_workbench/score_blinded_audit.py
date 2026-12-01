#!/usr/bin/env python3
"""Score the Momen-reviewed blinded grader audit against the sealed audit key.

Validates that:
1. The reviewed audit CSV still contains zero leaked `model`, `heuristic_verdict`,
   or `patient_id` columns (`export_momen_csvs.validate_blinded_audit_csv`).
2. Every `audit_id` joins cleanly against `SEALED_grader_audit_key_n100.json`.
3. Computes percent agreement and Cohen's kappa overall and per-model.
4. Optionally validates a reviewed `physician_error_taxonomy` CSV (zero `patient_id`
   column + valid codebook categories) and summarizes descriptive error counts.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from typing import Any, Mapping, Sequence

_WORKBENCH_DIR = pathlib.Path(__file__).resolve().parent
if str(_WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKBENCH_DIR))

import export_momen_csvs as exp  # noqa: E402


def _norm_verdict(raw: str) -> str:
    val = raw.strip().lower()
    if val in {"correct", "1", "true", "yes", "pass"}:
        return "correct"
    if val in {"incorrect", "0", "false", "no", "fail", "unparsed"}:
        return "incorrect"
    if val in {"ambiguous_unparsed", "ambiguous"}:
        return "ambiguous_unparsed"
    raise ValueError(f"Unrecognized verdict {raw!r}")


def compute_agreement_and_kappa(
    pairs: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Compute percent agreement and unweighted Cohen's kappa over `(human, heuristic)` pairs."""
    n = len(pairs)
    if n == 0:
        return {
            "n_scored": 0,
            "percent_agreement": None,
            "cohens_kappa": None,
            "confusion_matrix": {
                "human_correct_heur_correct": 0,
                "human_correct_heur_incorrect": 0,
                "human_incorrect_heur_correct": 0,
                "human_incorrect_heur_incorrect": 0,
            },
        }

    tp = sum(1 for h, a in pairs if h == "correct" and a == "correct")
    fp = sum(1 for h, a in pairs if h == "incorrect" and a == "correct")
    fn = sum(1 for h, a in pairs if h == "correct" and a == "incorrect")
    tn = sum(1 for h, a in pairs if h == "incorrect" and a == "incorrect")

    p_o = (tp + tn) / n
    p_h_pos = (tp + fn) / n
    p_a_pos = (tp + fp) / n
    p_h_neg = (fp + tn) / n
    p_a_neg = (fn + tn) / n
    p_e = (p_h_pos * p_a_pos) + (p_h_neg * p_a_neg)

    if abs(1.0 - p_e) < 1e-12:
        kappa: float | None = 1.0 if abs(1.0 - p_o) < 1e-12 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    return {
        "n_scored": n,
        "percent_agreement": p_o * 100.0,
        "cohens_kappa": kappa,
        "expected_agreement": p_e * 100.0,
        "confusion_matrix": {
            "human_correct_heur_correct": tp,
            "human_correct_heur_incorrect": fn,
            "human_incorrect_heur_correct": fp,
            "human_incorrect_heur_incorrect": tn,
        },
    }


def score_blinded_audit(
    reviewed_csv: pathlib.Path,
    sealed_key_json: pathlib.Path,
    *,
    taxonomy_csv: pathlib.Path | None = None,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
    """Validate reviewed audit CSV, unblind with sealed key, and compute agreement + kappa."""
    reviewed_rows = exp.validate_blinded_audit_csv(reviewed_csv)
    key_payload = json.loads(sealed_key_json.read_text(encoding="utf-8"))
    items = key_payload.get("items")
    if not isinstance(items, Mapping) or not items:
        raise ValueError(f"Sealed key {sealed_key_json} lacks non-empty 'items' mapping")

    missing_keys = [r["audit_id"] for r in reviewed_rows if r["audit_id"] not in items]
    if missing_keys:
        raise ValueError(f"Reviewed CSV audit_id(s) not found in sealed key: {missing_keys[:5]}")

    binary_pairs: list[tuple[str, str]] = []
    strict_pairs: list[tuple[str, str]] = []
    by_model_binary: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    by_model_strict: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)

    n_missing_verdict = 0
    n_ambiguous = 0

    for row in reviewed_rows:
        aid = row["audit_id"].strip()
        raw_hv = (row.get("human_verdict") or "").strip()
        if not raw_hv:
            n_missing_verdict += 1
            if not allow_incomplete:
                raise ValueError(f"Reviewed CSV row {aid} has blank human_verdict")
            continue

        hv = _norm_verdict(raw_hv)
        meta = items[aid]
        model = str(meta.get("model") or "unknown").strip()
        av = _norm_verdict(str(meta.get("heuristic_verdict") or ""))
        if av == "ambiguous_unparsed":
            av = "incorrect"

        if hv == "ambiguous_unparsed":
            n_ambiguous += 1
            strict_pairs.append(("incorrect", av))
            by_model_strict[model].append(("incorrect", av))
        else:
            binary_pairs.append((hv, av))
            strict_pairs.append((hv, av))
            by_model_binary[model].append((hv, av))
            by_model_strict[model].append((hv, av))

    overall = compute_agreement_and_kappa(binary_pairs)
    overall_ambig_as_incorrect = compute_agreement_and_kappa(strict_pairs)

    per_model: dict[str, Any] = {}
    for model in sorted(by_model_strict):
        per_model[model] = {
            "binary_definite": compute_agreement_and_kappa(by_model_binary.get(model, [])),
            "ambiguous_as_incorrect": compute_agreement_and_kappa(by_model_strict[model]),
        }

    result: dict[str, Any] = {
        "schema_version": "momen-blinded-audit-score-v1",
        "reviewed_csv": str(reviewed_csv),
        "sealed_key_json": str(sealed_key_json),
        "n_rows": len(reviewed_rows),
        "n_missing_verdict": n_missing_verdict,
        "n_ambiguous_unparsed": n_ambiguous,
        "overall": overall,
        "overall_ambiguous_as_incorrect": overall_ambig_as_incorrect,
        "per_model": per_model,
    }

    if taxonomy_csv is not None:
        tax_rows = exp.validate_taxonomy_csv(taxonomy_csv)
        cat_counts = collections.Counter(
            (r.get("error_category") or "").strip() or "unreviewed" for r in tax_rows
        )
        dx_counts = collections.Counter(r["diagnosis"] for r in tax_rows)
        result["taxonomy_summary"] = {
            "taxonomy_csv": str(taxonomy_csv),
            "n_rows": len(tax_rows),
            "descriptive_only": True,
            "category_counts": dict(sorted(cat_counts.items())),
            "diagnosis_counts": dict(sorted(dx_counts.items())),
        }

    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score Momen-reviewed blinded grader audit CSV.")
    ap.add_argument("--reviewed-csv", required=True, type=pathlib.Path)
    ap.add_argument("--sealed-key", required=True, type=pathlib.Path)
    ap.add_argument("--taxonomy-csv", type=pathlib.Path, default=None)
    ap.add_argument("--output-json", type=pathlib.Path, default=None)
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args(argv)

    try:
        report = score_blinded_audit(
            args.reviewed_csv,
            args.sealed_key,
            taxonomy_csv=args.taxonomy_csv,
            allow_incomplete=args.allow_incomplete,
        )
    except ValueError as exc:
        msg = str(exc)
        print(f"error: {msg}", file=sys.stderr)
        return exp.EXIT_LEAK_FAIL if "FAIL-CLOSED" in msg else exp.EXIT_USAGE
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exp.EXIT_USAGE

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text, encoding="utf-8")
    print(text, end="")
    return exp.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
