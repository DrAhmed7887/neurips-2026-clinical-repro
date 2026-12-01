#!/usr/bin/env python3
"""Gate 3 patient-clustered statistical reporting for Paper 3 (arXiv:2603.14326v2).

Reuses `scripts/ecg_stats_clustered.py` (`cluster_bootstrap_ci`,
`paired_patient_bootstrap_ci`, `patient_clustered_paired_permutation_test`,
`micro_macro_across_diagnoses`, `holm_bonferroni`) with locked defaults
(`n_boot=2000`, `seed=42`, `min_support=20`).

Computes:
1. Primary E1 (full 3,084 cases): Paired patient-clustered difference
   (`Autonomous - Teacher-Forced`) on `Completion_Hard` (pp),
   `Self_RDA / Final_RDA` (pp), `Depth` (0-4, case-mean), and
   `Final_Decision_OwnChain_vs_GT_RDA` (pp: the upstream `GT_RDA` column, which in
   autonomous mode holds the final decision scored on the model's OWN chain), with
   95% cluster-bootstrap CIs and paired cluster permutation p-value (NOT pooled
   into secondary Holm). `Completion_Hard` is structurally near-invariant between
   modes (per-step answers are scored against GT in both), so the own-chain final
   decision carries the E1 effect.
2. Primary E2 (340 Stage 1 paired cases): Paired patient-clustered difference
   (`Real ECG - Blank ECG`) on `Step1_Accuracy` (`criterion_selection`, pp),
   `Depth` (0-4), and `IDA` (pp), with 95% cluster-bootstrap CIs and paired
   cluster permutation p-value (NOT pooled into secondary Holm).
3. Secondary Family (`Qwen3-VL-8B` vs `ECG-R1-8B-RL`, Holm-corrected across
   all 17 diagnoses + overall comparison): per-diagnosis paired
   patient-clustered diffs with `small_support: n_cases < 20` flags, raw
   p-values, `holm_adjusted_p`, and `holm_significant_0_05`.

Depth is reported two ways (see `depth_aggregation` in the JSON):
- `Depth (loop-pooled)` = sum(Depth * n_Depth) / sum(n_Depth) over finding loops;
  matches upstream `total.csv` and the summary JSONs.
- `Depth (case-mean)` = unweighted mean of per-case Depth; this is what the
  patient-clustered paired tests resample.

Outputs:
- `results/gate3/stats/ecg_gate3_statistical_report.json`
- `results/gate3/stats/ecg_gate3_tables.md`
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys
from typing import Any, Mapping, Sequence

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import ecg_stats_clustered as esc  # noqa: E402

DEFAULT_QWEN3VL_FULL = pathlib.Path("results/gate3/audits/per_case_qwen3vl_full.json")
DEFAULT_ECGR1_FULL = pathlib.Path("results/gate3/audits/per_case_ecgr1_full.json")
DEFAULT_QWEN3VL_STAGE1 = pathlib.Path("results/gate3/audits/per_case_qwen3vl_stage1.json")
DEFAULT_BLANK_STAGE1 = pathlib.Path("results/gate3/ecg-blank-stage1/per_case_metrics.json")
DEFAULT_AUTONOMOUS_FULL = pathlib.Path("results/gate3/ecg-autonomous-full/per_case_metrics.json")
DEFAULT_BLANK_TOTAL_CSV = pathlib.Path("results/gate3/ecg-blank-stage1/total.csv")
DEFAULT_OUT_JSON = pathlib.Path("results/gate3/stats/ecg_gate3_statistical_report.json")
DEFAULT_OUT_MD = pathlib.Path("results/gate3/stats/ecg_gate3_tables.md")

PCT_METRICS = frozenset({"Completion_Hard", "Self_RDA", "GT_RDA", "IDA", "Step1_Accuracy"})

# E1 co-primary: the upstream evaluator's `GT_RDA` column assumes teacher forcing. In
# autonomous mode the history holds the model's own answers, so that same column is the
# final decision scored on the model's own chain. Reported under an explicit name.
OWN_CHAIN_METRIC = "Final_Decision_OwnChain_vs_GT_RDA"
OWN_CHAIN_SOURCE_COLUMN = "GT_RDA"

_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "Completion_Hard": ("Completion_Hard", "completion_hard"),
    "Self_RDA": (
        "Self_RDA",
        "self_rda",
        "Final_RDA",
        "final_rda",
        "final_decision_correct",
        "self_reasoning_based_diagnosis_accuracy",
    ),
    "GT_RDA": ("GT_RDA", "gt_rda", "gt_reasoning_based_diagnosis_accuracy"),
    "IDA": ("IDA", "ida", "ida_correct", "idq_accuracy"),
    "Depth": ("Depth", "depth"),
    "Step1_Accuracy": (
        "Step1_Accuracy",
        "step1_accuracy",
        "step1_correct",
        "criterion_selection",
        "criterion_selection_accuracy",
        "criterion_selection_accuracy_w_gt",
    ),
}


def paired_cluster_bootstrap_diff(
    records: Sequence[Mapping[str, Any]],
    *,
    a_key: str = "metric_a",
    b_key: str = "metric_b",
    patient_key: str = "patient_id",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Thin wrapper around `ecg_stats_clustered.paired_patient_bootstrap_ci`."""
    return esc.paired_patient_bootstrap_ci(
        records,
        a_key=a_key,
        b_key=b_key,
        patient_key=patient_key,
        n_boot=n_boot,
        seed=seed,
        alpha=alpha,
    )


def paired_cluster_permutation_pvalue(
    records: Sequence[Mapping[str, Any]],
    *,
    a_key: str = "metric_a",
    b_key: str = "metric_b",
    patient_key: str = "patient_id",
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Thin wrapper around `ecg_stats_clustered.patient_clustered_paired_permutation_test`."""
    return esc.patient_clustered_paired_permutation_test(
        records,
        a_key=a_key,
        b_key=b_key,
        patient_key=patient_key,
        n_perm=n_perm,
        seed=seed,
    )


def load_ptbxl_patient_map(ptbxl_db_path: pathlib.Path | None) -> dict[str, str]:
    """Load `ecg_id -> patient_id` mapping from PTB-XL metadata CSV if provided."""
    if ptbxl_db_path is None:
        return {}
    if not ptbxl_db_path.is_file():
        raise FileNotFoundError(f"PTB-XL database CSV not found: {ptbxl_db_path}")
    mapping: dict[str, str] = {}
    with ptbxl_db_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            eid = row.get("ecg_id")
            pid = row.get("patient_id")
            if eid is not None and pid is not None and str(eid).strip() and str(pid).strip():
                try:
                    norm_eid = str(int(float(eid)))
                except ValueError:
                    norm_eid = str(eid).strip()
                try:
                    norm_pid = str(int(float(pid)))
                except ValueError:
                    norm_pid = str(pid).strip()
                mapping[norm_eid] = norm_pid
    return mapping


def _extract_raw_records(payload: Any) -> list[Mapping[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("cases", "records", "per_case", "results"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    raise ValueError("Expected JSON list or mapping containing 'cases'/'records'/'per_case'/'results'")


def _resolve_metric(rec: Mapping[str, Any], canonical: str) -> float | None:
    for alias in _METRIC_ALIASES[canonical]:
        if alias in rec and rec[alias] is not None:
            val = rec[alias]
            if isinstance(val, bool):
                return 1.0 if val else 0.0
            return float(val)
    return None


def _resolve_case_key(rec: Mapping[str, Any], dx: str) -> str:
    for key in ("case_id", "id"):
        val = rec.get(key)
        if val is not None and str(val).strip() != "" and str(val) != "None":
            return str(val).strip()
    ecg_id = rec.get("ecg_id")
    if ecg_id is not None and str(ecg_id).strip() != "" and str(ecg_id) != "None":
        return f"{str(ecg_id).strip()}::{dx}"
    raise ValueError("Record lacks case identifier ('case_id', 'id', or 'ecg_id')")


def load_per_case_records(
    path: pathlib.Path,
    *,
    patient_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Load and normalize per-case records, enforcing `patient_id` presence and pp units."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_list = _extract_raw_records(payload)
    if not raw_list:
        raise ValueError(f"No case records found in {path}")

    pmap = patient_map or {}
    normalized: list[dict[str, Any]] = []
    seen_keys: dict[str, int] = collections.Counter()

    for idx, rec in enumerate(raw_list):
        dx = str(rec.get("diagnosis") or rec.get("dx") or rec.get("target_dx") or "unknown").strip()
        if not dx:
            dx = "unknown"

        pid_raw = rec.get("patient_id") or rec.get("subject_id")
        if (pid_raw is None or str(pid_raw).strip() == "") and rec.get("ecg_id") is not None:
            eid = str(rec.get("ecg_id")).strip()
            pid_raw = pmap.get(eid)
        if pid_raw is None or str(pid_raw).strip() == "" or str(pid_raw) == "None":
            raise ValueError(
                f"{path} record at index {idx} lacks 'patient_id'; patient clustering is mandatory"
            )
        pid = str(pid_raw).strip()

        base_key = _resolve_case_key(rec, dx)
        seen_keys[base_key] += 1
        case_key = base_key if seen_keys[base_key] == 1 else f"{base_key}#{seen_keys[base_key]}"

        entry: dict[str, Any] = {
            "case_key": case_key,
            "patient_id": pid,
            "ecg_id": str(rec.get("ecg_id") or ""),
            "diagnosis": dx,
        }
        for canonical in _METRIC_ALIASES:
            val = _resolve_metric(rec, canonical)
            if val is not None:
                entry[canonical] = val
        if "Depth" in entry:
            n_depth = rec.get("n_Depth")
            entry["n_Depth"] = int(n_depth) if n_depth is not None else 1
        normalized.append(entry)

    # Convert fractional [0, 1] accuracy metrics to percentage points [0, 100].
    for metric in PCT_METRICS:
        vals = [r[metric] for r in normalized if metric in r]
        if vals and max(vals) <= 1.0 + 1e-12 and min(vals) >= -1e-12:
            for r in normalized:
                if metric in r:
                    r[metric] = r[metric] * 100.0

    return normalized


def _pair_records(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    metric: str,
) -> tuple[list[dict[str, Any]], int, int]:
    """Pair records on `case_key`, preserving order of `records_a` and enforcing matching `patient_id`."""
    by_key_b = {r["case_key"]: r for r in records_b if metric in r}
    paired: list[dict[str, Any]] = []
    unmatched_a = 0
    matched_keys: set[str] = set()

    for ra in records_a:
        if metric not in ra:
            continue
        k = ra["case_key"]
        rb = by_key_b.get(k)
        if rb is None:
            unmatched_a += 1
            continue
        if ra["patient_id"] != rb["patient_id"]:
            raise ValueError(
                f"Paired case {k!r} has mismatched patient_id: {ra['patient_id']!r} vs {rb['patient_id']!r}"
            )
        matched_keys.add(k)
        paired.append(
            {
                "case_key": k,
                "patient_id": ra["patient_id"],
                "diagnosis": ra["diagnosis"],
                "metric_a": float(ra[metric]),
                "metric_b": float(rb[metric]),
            }
        )

    unmatched_b = sum(1 for r in records_b if metric in r and r["case_key"] not in matched_keys)
    if not paired:
        raise ValueError(f"Zero paired cases found for metric {metric!r}")
    return paired, unmatched_a, unmatched_b


def compute_paired_metric(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    arm_a_label: str,
    arm_b_label: str,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute arm CIs, paired cluster-bootstrap diff CI, and cluster permutation p-value."""
    paired, unmatched_a, unmatched_b = _pair_records(records_a, records_b, metric)
    ci_a = esc.cluster_bootstrap_ci(
        paired, value_key="metric_a", patient_key="patient_id", n_boot=n_boot, seed=seed
    )
    ci_b = esc.cluster_bootstrap_ci(
        paired, value_key="metric_b", patient_key="patient_id", n_boot=n_boot, seed=seed
    )
    diff_ci = paired_cluster_bootstrap_diff(
        paired, a_key="metric_a", b_key="metric_b", patient_key="patient_id", n_boot=n_boot, seed=seed
    )
    perm = paired_cluster_permutation_pvalue(
        paired, a_key="metric_a", b_key="metric_b", patient_key="patient_id", n_perm=n_perm, seed=seed
    )
    discordant = [r["case_key"] for r in paired if r["metric_a"] != r["metric_b"]]
    return {
        "metric": metric,
        "unit": "percentage_points" if metric in PCT_METRICS else "score_0_4",
        "contrast": f"{arm_a_label} - {arm_b_label}",
        "arm_a": {
            "label": arm_a_label,
            "mean": ci_a["mean"],
            "ci_low": ci_a["ci_low"],
            "ci_high": ci_a["ci_high"],
        },
        "arm_b": {
            "label": arm_b_label,
            "mean": ci_b["mean"],
            "ci_low": ci_b["ci_low"],
            "ci_high": ci_b["ci_high"],
        },
        "diff": diff_ci["diff"],
        "ci_low": diff_ci["ci_low"],
        "ci_high": diff_ci["ci_high"],
        "se_boot": diff_ci["se_boot"],
        "p_value": perm["p_value"],
        "discordant_patients": perm["discordant_patients"],
        "discordant_cases": len(discordant),
        "discordant_case_keys": discordant if len(discordant) <= 10 else None,
        "n_cases": diff_ci["n_cases"],
        "n_patients": diff_ci["n_patients"],
        "unmatched_a": unmatched_a,
        "unmatched_b": unmatched_b,
        "n_boot": n_boot,
        "n_perm": n_perm,
        "seed": seed,
    }


def compute_primary_e1(
    autonomous_records: Sequence[Mapping[str, Any]],
    teacher_forced_records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Primary E1: Autonomous - Teacher-Forced on Completion_Hard, Self_RDA/Final_RDA, Depth,
    and the own-chain final decision (`GT_RDA` column of each arm)."""
    metrics: dict[str, Any] = {}
    for out_name, metric in (
        ("Completion_Hard", "Completion_Hard"),
        ("Self_RDA", "Self_RDA"),
        ("Depth", "Depth"),
        (OWN_CHAIN_METRIC, OWN_CHAIN_SOURCE_COLUMN),
    ):
        has_a = any(metric in r for r in autonomous_records)
        has_b = any(metric in r for r in teacher_forced_records)
        if not (has_a and has_b):
            metrics[out_name] = {"status": "unavailable_in_input"}
            continue
        res = compute_paired_metric(
            autonomous_records,
            teacher_forced_records,
            metric,
            arm_a_label="Autonomous",
            arm_b_label="Teacher-Forced",
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )
        if metric == "Depth":
            res["aggregation"] = "case-mean"
        if out_name == OWN_CHAIN_METRIC:
            res["metric"] = OWN_CHAIN_METRIC
            res["source_column"] = OWN_CHAIN_SOURCE_COLUMN
            res["note"] = (
                "Upstream GT_RDA column. Teacher-forced: final decision after a GT-filled history. "
                "Autonomous: final decision after the model's OWN chain (column name assumes teacher forcing)."
            )
        metrics[out_name] = res

    ch = metrics.get("Completion_Hard", {})
    oc = metrics.get(OWN_CHAIN_METRIC, {})
    footnote = None
    if "diff" in ch and "diff" in oc:
        ch_keys = ch.get("discordant_case_keys") or []
        footnote = (
            "Completion_Hard is structurally near-invariant between modes: every step answer is scored "
            "against GT in both, and under deterministic decoding an autonomous completion implies a "
            f"teacher-forced completion ({ch['discordant_cases']} discordant case"
            f"{'' if ch['discordant_cases'] == 1 else 's'}"
            f"{', ' + ', '.join('id=' + str(k) for k in ch_keys) if ch_keys else ''}). "
            f"The final decision on the model's own chain moves {oc['diff']:+.2f} pp "
            f"({oc['arm_a']['mean']:.2f}% vs {oc['arm_b']['mean']:.2f}%; "
            f"{oc['discordant_cases']} discordant cases), so it carries the E1 effect."
        )
    return {
        "status": "completed",
        "endpoint": "Primary E1 (Autonomous vs Teacher-Forced)",
        "pooled_into_secondary_holm": False,
        "co_primary": OWN_CHAIN_METRIC,
        "footnote": footnote,
        "metrics": metrics,
    }


def compute_primary_e2(
    real_stage1_records: Sequence[Mapping[str, Any]],
    blank_stage1_records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Primary E2: Real ECG - Blank ECG (Stage 1 paired) on Step1_Accuracy, Depth, IDA."""
    metrics: dict[str, Any] = {}
    for metric in ("Step1_Accuracy", "Depth", "IDA"):
        has_a = any(metric in r for r in real_stage1_records)
        has_b = any(metric in r for r in blank_stage1_records)
        if not (has_a and has_b):
            metrics[metric] = {"status": "unavailable_in_input"}
            continue
        metrics[metric] = compute_paired_metric(
            real_stage1_records,
            blank_stage1_records,
            metric,
            arm_a_label="Real ECG",
            arm_b_label="Blank ECG",
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )
        if metric == "Depth":
            metrics[metric]["aggregation"] = "case-mean"
    return {
        "status": "completed",
        "endpoint": "Primary E2 (Real ECG vs Blank ECG, Stage 1 paired)",
        "pooled_into_secondary_holm": False,
        "metrics": metrics,
    }


def _compute_holm_family_for_metric(
    qwen_records: Sequence[Mapping[str, Any]],
    ecgr1_records: Sequence[Mapping[str, Any]],
    metric: str,
    *,
    min_support: int = 20,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    overall = compute_paired_metric(
        qwen_records,
        ecgr1_records,
        metric,
        arm_a_label="Qwen3-VL-8B",
        arm_b_label="ECG-R1-8B-RL",
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    by_dx_a: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    by_dx_b: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    for r in qwen_records:
        if metric in r:
            by_dx_a[r["diagnosis"]].append(r)
    for r in ecgr1_records:
        if metric in r:
            by_dx_b[r["diagnosis"]].append(r)

    common_dx = sorted(set(by_dx_a) & set(by_dx_b))
    per_dx: dict[str, dict[str, Any]] = {}
    p_map: dict[str, float] = {"overall": float(overall["p_value"])}

    for dx in common_dx:
        res = compute_paired_metric(
            by_dx_a[dx],
            by_dx_b[dx],
            metric,
            arm_a_label="Qwen3-VL-8B",
            arm_b_label="ECG-R1-8B-RL",
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )
        res["small_support"] = res["n_cases"] < min_support
        res["raw_p_value"] = res["p_value"]
        per_dx[dx] = res
        p_map[dx] = float(res["p_value"])

    holm = esc.holm_bonferroni(p_map, alpha=0.05)
    overall["raw_p_value"] = overall["p_value"]
    overall["holm_adjusted_p"] = holm["adjusted_p_values"]["overall"]
    overall["holm_significant_0_05"] = holm["rejected"]["overall"]

    for dx in common_dx:
        per_dx[dx]["holm_adjusted_p"] = holm["adjusted_p_values"][dx]
        per_dx[dx]["holm_significant_0_05"] = holm["rejected"][dx]

    # Micro & macro summary across diagnoses for each arm
    paired_all, _, _ = _pair_records(qwen_records, ecgr1_records, metric)
    mm_qwen = esc.micro_macro_across_diagnoses(
        paired_all,
        value_key="metric_a",
        dx_key="diagnosis",
        patient_key="patient_id",
        expected_n_diagnoses=17,
        min_support=min_support,
        compute_ci=False,
    )
    mm_ecgr1 = esc.micro_macro_across_diagnoses(
        paired_all,
        value_key="metric_b",
        dx_key="diagnosis",
        patient_key="patient_id",
        expected_n_diagnoses=17,
        min_support=min_support,
        compute_ci=False,
    )

    return {
        "metric": metric,
        "contrast": "Qwen3-VL-8B - ECG-R1-8B-RL",
        "small_support_threshold": min_support,
        "n_diagnoses": len(common_dx),
        "holm_family_size": holm["m"],
        "overall": overall,
        "per_diagnosis": per_dx,
        "holm": holm,
        "micro_macro": {
            "Qwen3-VL-8B": {
                "micro_average": mm_qwen["micro_average"],
                "macro_average": mm_qwen["macro_average"],
            },
            "ECG-R1-8B-RL": {
                "micro_average": mm_ecgr1["micro_average"],
                "macro_average": mm_ecgr1["macro_average"],
            },
        },
    }


def compute_secondary_family(
    qwen_records: Sequence[Mapping[str, Any]],
    ecgr1_records: Sequence[Mapping[str, Any]],
    *,
    min_support: int = 20,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Secondary Family: Holm-corrected Qwen3-VL-8B vs ECG-R1-8B-RL across 17 diagnoses + overall."""
    primary_sec_metric = "Completion_Hard"
    if not (
        any(primary_sec_metric in r for r in qwen_records)
        and any(primary_sec_metric in r for r in ecgr1_records)
    ):
        raise ValueError("Both Qwen3-VL-8B and ECG-R1-8B-RL inputs must contain 'Completion_Hard'")

    main_block = _compute_holm_family_for_metric(
        qwen_records,
        ecgr1_records,
        primary_sec_metric,
        min_support=min_support,
        n_boot=n_boot,
        n_perm=n_perm,
        seed=seed,
    )

    additional: dict[str, Any] = {}
    for extra in ("IDA", "GT_RDA", "Self_RDA", "Depth"):
        if any(extra in r for r in qwen_records) and any(extra in r for r in ecgr1_records):
            additional[extra] = _compute_holm_family_for_metric(
                qwen_records,
                ecgr1_records,
                extra,
                min_support=min_support,
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed,
            )

    return {
        "status": "completed",
        "endpoint": "Secondary Family (Qwen3-VL-8B vs ECG-R1-8B-RL, 17 diagnoses + overall, Holm-corrected)",
        **main_block,
        "additional_metrics": additional,
    }


def depth_aggregations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return loop-pooled and case-mean Depth for one arm.

    loop-pooled = sum(Depth * n_Depth) / sum(n_Depth) (matches upstream total.csv);
    case-mean = unweighted mean of per-case Depth (what the paired tests resample).
    """
    rows = [r for r in records if "Depth" in r]
    if not rows:
        return {"status": "unavailable_in_input"}
    n_loops = sum(int(r.get("n_Depth", 1)) for r in rows)
    pooled = sum(float(r["Depth"]) * int(r.get("n_Depth", 1)) for r in rows) / n_loops
    case_mean = sum(float(r["Depth"]) for r in rows) / len(rows)
    return {
        "loop_pooled": pooled,
        "case_mean": case_mean,
        "n_cases": len(rows),
        "n_loops": n_loops,
    }


def step1_per_case_vs_loop_level(
    blank_records: Sequence[Mapping[str, Any]] | None,
    blank_total_csv: pathlib.Path | None,
) -> dict[str, Any]:
    """Contrast per-case Step1_Accuracy with upstream loop-level criterion_selection accuracy."""
    out: dict[str, Any] = {
        "note": (
            "Step1_Accuracy is per case (first criterion-selection step of each case). "
            "total.csv criterion_selection_accuracy_w_gt is per finding loop (every criterion-selection "
            "step across all loops). They are different denominators, not a discrepancy."
        )
    }
    if blank_records:
        rows = [r for r in blank_records if "Step1_Accuracy" in r]
        correct = sum(1 for r in rows if float(r["Step1_Accuracy"]) > 0.0)
        out["blank_per_case"] = {
            "correct": correct,
            "total": len(rows),
            "pct": 100.0 * correct / len(rows) if rows else None,
        }
    if blank_total_csv is not None and blank_total_csv.is_file():
        with blank_total_csv.open("r", encoding="utf-8", newline="") as fh:
            row = next(csv.DictReader(fh), None)
        if row and row.get("criterion_selection_total_w_gt"):
            tot = int(float(row["criterion_selection_total_w_gt"]))
            cor = int(float(row["criterion_selection_correct_w_gt"]))
            out["blank_loop_level"] = {
                "correct": cor,
                "total": tot,
                "pct": 100.0 * cor / tot if tot else None,
                "source": str(blank_total_csv),
            }
    return out


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or isinstance(val, str):
        return "n/a"
    return f"{float(val):.{digits}f}"


def _fmt_p(val: Any) -> str:
    if val is None or isinstance(val, str):
        return "n/a"
    p = float(val)
    return f"{p:.4f}" if p >= 0.0001 else f"{p:.2e}"


def _row_label(metric: str, m: Mapping[str, Any]) -> str:
    if metric == "Depth":
        return "Depth (case-mean)"
    if metric == OWN_CHAIN_METRIC:
        return f"**{OWN_CHAIN_METRIC}**"
    return metric


def render_markdown_tables(report: Mapping[str, Any]) -> str:
    """Render concise Markdown tables for Primary E1, Primary E2, and Secondary Holm family."""
    cfg = report["config"]
    lines: list[str] = [
        "# Gate 3 ECG Statistical Report (Paper 3)",
        "",
        f"- Resampling unit: `patient_id` cluster (`n_boot={cfg['n_boot']}`, `n_perm={cfg['n_perm']}`, `seed={cfg['seed']}`)",
        f"- Multiple-comparison rule: Primary E1 and E2 reported separately (NOT pooled into secondary Holm family); Secondary 17-diagnosis + overall comparison Holm-Bonferroni corrected (`alpha=0.05`, `small_support: n_cases < {cfg['min_support']}`)",
        "",
        "## Primary E1: Autonomous vs Teacher-Forced (Full Set)",
        "",
    ]

    e1 = report["primary_e1"]
    if e1.get("status") != "completed":
        lines.append(f"_Skipped ({e1.get('status')}): missing {e1.get('missing_files', [])}_")
    else:
        lines.extend([
            "| Metric | Autonomous (95% CI) | Teacher-Forced (95% CI) | Diff (Auto - TF) [95% CI] | Cluster Perm p | n_cases (n_patients) |",
            "|---|---|---|---|---|---|",
        ])
        for metric, m in e1["metrics"].items():
            label = _row_label(metric, m)
            if "diff" not in m:
                lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a |")
                continue
            a = m["arm_a"]
            b = m["arm_b"]
            lines.append(
                f"| {label} | {_fmt_num(a['mean'])} [{_fmt_num(a['ci_low'])}, {_fmt_num(a['ci_high'])}] | "
                f"{_fmt_num(b['mean'])} [{_fmt_num(b['ci_low'])}, {_fmt_num(b['ci_high'])}] | "
                f"{_fmt_num(m['diff'])} [{_fmt_num(m['ci_low'])}, {_fmt_num(m['ci_high'])}] | "
                f"{_fmt_p(m['p_value'])} | {m['n_cases']} ({m['n_patients']}) |"
            )
        if e1.get("footnote"):
            lines.extend(["", f"Note (E1): {e1['footnote']}"])
        if OWN_CHAIN_METRIC in e1["metrics"]:
            lines.append(
                f"Note (`{OWN_CHAIN_METRIC}`): upstream `GT_RDA` column; in autonomous mode it holds the final "
                "decision on the model's own chain (the column name assumes teacher forcing)."
            )

    lines.extend(["", "## Primary E2: Real ECG vs Blank ECG (Stage 1 Paired)", ""])
    e2 = report["primary_e2"]
    if e2.get("status") != "completed":
        lines.append(f"_Skipped ({e2.get('status')}): missing {e2.get('missing_files', [])}_")
    else:
        lines.extend([
            "| Metric | Real ECG (95% CI) | Blank ECG (95% CI) | Diff (Real - Blank) [95% CI] | Cluster Perm p | n_cases (n_patients) |",
            "|---|---|---|---|---|---|",
        ])
        for metric, m in e2["metrics"].items():
            label = _row_label(metric, m)
            if "diff" not in m:
                lines.append(f"| {label} | n/a | n/a | n/a | n/a | n/a |")
                continue
            a = m["arm_a"]
            b = m["arm_b"]
            lines.append(
                f"| {label} | {_fmt_num(a['mean'])} [{_fmt_num(a['ci_low'])}, {_fmt_num(a['ci_high'])}] | "
                f"{_fmt_num(b['mean'])} [{_fmt_num(b['ci_low'])}, {_fmt_num(b['ci_high'])}] | "
                f"{_fmt_num(m['diff'])} [{_fmt_num(m['ci_low'])}, {_fmt_num(m['ci_high'])}] | "
                f"{_fmt_p(m['p_value'])} | {m['n_cases']} ({m['n_patients']}) |"
            )

        s1 = report.get("step1_accuracy_note") or {}
        pc = s1.get("blank_per_case")
        ll = s1.get("blank_loop_level")
        if pc:
            txt = f"Note (Step1_Accuracy): per case, blank {pc['correct']}/{pc['total']} = {_fmt_num(pc['pct'])}%"
            if ll:
                txt += (
                    f"; upstream loop-level `criterion_selection_accuracy_w_gt` is a different denominator "
                    f"(blank {ll['correct']}/{ll['total']} = {_fmt_num(ll['pct'])}%)"
                )
            lines.extend(["", txt + "."])

    da = report.get("depth_aggregation") or {}
    if any(isinstance(v, Mapping) and "loop_pooled" in v for v in da.values()):
        lines.extend([
            "",
            "## Depth: Loop-Pooled vs Case-Mean",
            "",
            "| Arm | Depth (loop-pooled) | Depth (case-mean) | n_cases | n_loops |",
            "|---|---|---|---|---|",
        ])
        for arm, v in da.items():
            if not isinstance(v, Mapping) or "loop_pooled" not in v:
                continue
            lines.append(
                f"| {arm} | {_fmt_num(v['loop_pooled'], 3)} | {_fmt_num(v['case_mean'], 3)} | "
                f"{v['n_cases']} | {v['n_loops']} |"
            )
        lines.extend([
            "",
            "Note (Depth): `Depth (loop-pooled)` = sum(Depth x n_Depth) / sum(n_Depth) over finding loops "
            "(matches upstream `total.csv` and summary JSONs). `Depth (case-mean)` = unweighted mean over cases; "
            "the paired E1/E2 tests above resample this one. The two can differ in either direction.",
        ])

    lines.extend(["", "## Secondary Family: Qwen3-VL-8B vs ECG-R1-8B-RL (Holm-Corrected)", ""])
    sec = report["secondary_family"]
    if sec.get("status") != "completed":
        lines.append(f"_Skipped ({sec.get('status')}): missing {sec.get('missing_files', [])}_")
    else:
        lines.append(
            f"- Metric: `{sec['metric']}` | Holm family size `m = {sec['holm_family_size']}` | "
            f"Macro avg Qwen3-VL-8B={_fmt_num(sec['micro_macro']['Qwen3-VL-8B']['macro_average'])}, "
            f"ECG-R1-8B-RL={_fmt_num(sec['micro_macro']['ECG-R1-8B-RL']['macro_average'])}"
        )
        lines.append("")
        lines.extend([
            "| Strata | n_cases (n_patients) | Small Support (<20) | Qwen3-VL-8B | ECG-R1-8B-RL | Diff [95% CI] | Raw p | Holm Adj p | Sig (0.05) |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        ov = sec["overall"]
        lines.append(
            f"| **Overall** | {ov['n_cases']} ({ov['n_patients']}) | False | "
            f"{_fmt_num(ov['arm_a']['mean'])} | {_fmt_num(ov['arm_b']['mean'])} | "
            f"{_fmt_num(ov['diff'])} [{_fmt_num(ov['ci_low'])}, {_fmt_num(ov['ci_high'])}] | "
            f"{_fmt_p(ov['raw_p_value'])} | {_fmt_p(ov['holm_adjusted_p'])} | {ov['holm_significant_0_05']} |"
        )
        for dx, row in sec["per_diagnosis"].items():
            lines.append(
                f"| {dx} | {row['n_cases']} ({row['n_patients']}) | {row['small_support']} | "
                f"{_fmt_num(row['arm_a']['mean'])} | {_fmt_num(row['arm_b']['mean'])} | "
                f"{_fmt_num(row['diff'])} [{_fmt_num(row['ci_low'])}, {_fmt_num(row['ci_high'])}] | "
                f"{_fmt_p(row['raw_p_value'])} | {_fmt_p(row['holm_adjusted_p'])} | {row['holm_significant_0_05']} |"
            )

    lines.append("")
    return "\n".join(lines)


def build_gate3_report(
    *,
    qwen3vl_full_path: pathlib.Path = DEFAULT_QWEN3VL_FULL,
    ecgr1_full_path: pathlib.Path = DEFAULT_ECGR1_FULL,
    qwen3vl_stage1_path: pathlib.Path = DEFAULT_QWEN3VL_STAGE1,
    blank_stage1_path: pathlib.Path = DEFAULT_BLANK_STAGE1,
    autonomous_full_path: pathlib.Path = DEFAULT_AUTONOMOUS_FULL,
    blank_total_csv_path: pathlib.Path | None = DEFAULT_BLANK_TOTAL_CSV,
    ptbxl_db_path: pathlib.Path | None = None,
    allow_partial: bool = False,
    n_boot: int = 2000,
    n_perm: int = 5000,
    seed: int = 42,
    min_support: int = 20,
) -> dict[str, Any]:
    """Load available Gate 3 files and compute Primary E1, Primary E2, and Secondary Holm stats."""
    paths = {
        "qwen3vl_full": qwen3vl_full_path,
        "ecgr1_full": ecgr1_full_path,
        "qwen3vl_stage1": qwen3vl_stage1_path,
        "blank_stage1": blank_stage1_path,
        "autonomous_full": autonomous_full_path,
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing and not allow_partial:
        raise FileNotFoundError(
            "Missing required Gate 3 input file(s) (pass --allow-partial to skip missing sections): "
            + ", ".join(missing)
        )

    pmap = load_ptbxl_patient_map(ptbxl_db_path)
    loaded: dict[str, list[dict[str, Any]]] = {}
    for name, p in paths.items():
        if p.is_file():
            loaded[name] = load_per_case_records(p, patient_map=pmap)

    if "autonomous_full" in loaded and "qwen3vl_full" in loaded:
        primary_e1 = compute_primary_e1(
            loaded["autonomous_full"], loaded["qwen3vl_full"], n_boot=n_boot, n_perm=n_perm, seed=seed
        )
    else:
        primary_e1 = {
            "status": "skipped_missing_inputs",
            "endpoint": "Primary E1 (Autonomous vs Teacher-Forced)",
            "pooled_into_secondary_holm": False,
            "missing_files": [
                str(paths[k]) for k in ("autonomous_full", "qwen3vl_full") if k not in loaded
            ],
        }

    if "qwen3vl_stage1" in loaded and "blank_stage1" in loaded:
        primary_e2 = compute_primary_e2(
            loaded["qwen3vl_stage1"], loaded["blank_stage1"], n_boot=n_boot, n_perm=n_perm, seed=seed
        )
    else:
        primary_e2 = {
            "status": "skipped_missing_inputs",
            "endpoint": "Primary E2 (Real ECG vs Blank ECG, Stage 1 paired)",
            "pooled_into_secondary_holm": False,
            "missing_files": [
                str(paths[k]) for k in ("qwen3vl_stage1", "blank_stage1") if k not in loaded
            ],
        }

    if "qwen3vl_full" in loaded and "ecgr1_full" in loaded:
        secondary_family = compute_secondary_family(
            loaded["qwen3vl_full"],
            loaded["ecgr1_full"],
            min_support=min_support,
            n_boot=n_boot,
            n_perm=n_perm,
            seed=seed,
        )
    else:
        secondary_family = {
            "status": "skipped_missing_inputs",
            "endpoint": "Secondary Family (Qwen3-VL-8B vs ECG-R1-8B-RL, 17 diagnoses + overall, Holm-corrected)",
            "missing_files": [
                str(paths[k]) for k in ("qwen3vl_full", "ecgr1_full") if k not in loaded
            ],
        }

    arm_names = {
        "autonomous_full": "Autonomous (full)",
        "qwen3vl_full": "Teacher-Forced (full)",
        "ecgr1_full": "ECG-R1-8B-RL (full)",
        "qwen3vl_stage1": "Real ECG (Stage 1)",
        "blank_stage1": "Blank ECG (Stage 1)",
    }
    depth_aggregation = {
        arm_names[k]: depth_aggregations(loaded[k]) for k in arm_names if k in loaded
    }
    step1_note = step1_per_case_vs_loop_level(loaded.get("blank_stage1"), blank_total_csv_path)

    return {
        "schema_version": "gate3-ecg-stats-v2",
        "config": {
            "cluster_unit": "patient_id",
            "n_boot": n_boot,
            "n_perm": n_perm,
            "seed": seed,
            "min_support": min_support,
            "allow_partial": allow_partial,
        },
        "inputs": {k: {"path": str(p), "present": k in loaded, "n_cases": len(loaded.get(k, []))} for k, p in paths.items()},
        "primary_e1": primary_e1,
        "primary_e2": primary_e2,
        "secondary_family": secondary_family,
        "depth_aggregation": depth_aggregation,
        "step1_accuracy_note": step1_note,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Compute Gate 3 patient-clustered ECG statistical report.")
    ap.add_argument("--qwen3vl-full", type=pathlib.Path, default=DEFAULT_QWEN3VL_FULL)
    ap.add_argument("--ecgr1-full", type=pathlib.Path, default=DEFAULT_ECGR1_FULL)
    ap.add_argument("--qwen3vl-stage1", type=pathlib.Path, default=DEFAULT_QWEN3VL_STAGE1)
    ap.add_argument("--blank-stage1", type=pathlib.Path, default=DEFAULT_BLANK_STAGE1)
    ap.add_argument("--autonomous-full", type=pathlib.Path, default=DEFAULT_AUTONOMOUS_FULL)
    ap.add_argument("--blank-total-csv", type=pathlib.Path, default=DEFAULT_BLANK_TOTAL_CSV,
                    help="Upstream total.csv of the blank-ECG run (loop-level Step 1 footnote)")
    ap.add_argument("--ptbxl-db", type=pathlib.Path, default=None, help="Optional ptbxl_database.csv for ecg_id->patient_id")
    ap.add_argument("--output-json", type=pathlib.Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--output-md", type=pathlib.Path, default=DEFAULT_OUT_MD)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--allow-partial", action="store_true", help="Gracefully skip missing optional Gate 3 inputs")
    args = ap.parse_args(argv)

    try:
        report = build_gate3_report(
            qwen3vl_full_path=args.qwen3vl_full,
            ecgr1_full_path=args.ecgr1_full,
            qwen3vl_stage1_path=args.qwen3vl_stage1,
            blank_stage1_path=args.blank_stage1,
            autonomous_full_path=args.autonomous_full,
            blank_total_csv_path=args.blank_total_csv,
            ptbxl_db_path=args.ptbxl_db,
            allow_partial=args.allow_partial,
            n_boot=args.n_boot,
            n_perm=args.n_perm,
            seed=args.seed,
            min_support=args.min_support,
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    md = render_markdown_tables(report)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")
    print(f"wrote {args.output_json} and {args.output_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
