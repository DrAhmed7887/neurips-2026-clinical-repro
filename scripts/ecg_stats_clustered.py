"""Patient-clustered paired statistics for Paper 3 (arXiv:2603.14326v2, TMLR).

Implements the statistical design in `docs/MASTER_PLAN_NOV30.md` §8.3 and
`docs/CONTRACTS.md` §C3-S:
1. Paired patient-level bootstrap CIs: resamples `patient_id` clusters with
   replacement so every ECG from the same patient stays together.
2. Patient-clustered paired permutation test: flips condition labels at the
   patient-cluster level (NEVER unadjusted McNemar across multiple ECGs/patient).
3. Micro and macro averages across the 17 PTB-XL diagnoses, flagging
   small-support diagnoses (`n_cases < min_support`).
4. Holm-Bonferroni step-down multiplicity correction for secondary endpoints
   (primary endpoints E1 and E2 are reported separately without pooling into the
   secondary family).
"""
from __future__ import annotations

import collections
from typing import Any, Mapping, Sequence

import numpy as np


def _group_by_patient(
    records: Sequence[Mapping[str, Any]],
    *,
    patient_key: str,
    keys: Sequence[str],
) -> tuple[list[str], list[np.ndarray], int]:
    """Group numeric values from `records` by `patient_id`.

    Raises ValueError if `records` is empty or any record lacks a valid
    `patient_id` (refuses to fall back to unclustered case-level statistics).
    """
    if not records:
        raise ValueError("records must be non-empty")

    grouped: dict[str, list[tuple[float, ...]]] = collections.defaultdict(list)
    for idx, rec in enumerate(records):
        pid = rec.get(patient_key)
        if pid is None or str(pid).strip() == "":
            raise ValueError(
                f"record at index {idx} lacks {patient_key!r}; patient clustering is mandatory"
            )
        vals = tuple(float(rec[k]) for k in keys)
        grouped[str(pid)].append(vals)

    patient_ids = sorted(grouped)
    clusters = [np.asarray(grouped[pid], dtype=np.float64) for pid in patient_ids]
    n_cases = sum(c.shape[0] for c in clusters)
    return patient_ids, clusters, n_cases


def cluster_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    *,
    value_key: str = "value",
    patient_key: str = "patient_id",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute a patient-clustered bootstrap confidence interval for a single arm."""
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    patient_ids, clusters, n_cases = _group_by_patient(
        records, patient_key=patient_key, keys=(value_key,)
    )
    n_patients = len(patient_ids)
    cluster_sums = np.array([c[:, 0].sum() for c in clusters], dtype=np.float64)
    cluster_counts = np.array([c.shape[0] for c in clusters], dtype=np.float64)

    point = float(cluster_sums.sum() / cluster_counts.sum())
    rng = np.random.default_rng(seed)

    boot_means = np.empty(n_boot, dtype=np.float64)
    batch = min(n_boot, 500)
    for start in range(0, n_boot, batch):
        end = min(start + batch, n_boot)
        idx = rng.integers(0, n_patients, size=(end - start, n_patients))
        num = cluster_sums[idx].sum(axis=1)
        den = cluster_counts[idx].sum(axis=1)
        boot_means[start:end] = num / den

    ci_low, ci_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean": point,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "se_boot": float(np.std(boot_means, ddof=1)) if n_boot > 1 else 0.0,
        "n_cases": n_cases,
        "n_patients": n_patients,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
    }


def paired_patient_bootstrap_ci(
    records: Sequence[Mapping[str, Any]],
    *,
    a_key: str = "metric_a",
    b_key: str = "metric_b",
    patient_key: str = "patient_id",
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired patient-clustered bootstrap CIs for `A - B`.

    All ECG records belonging to the same `patient_id` are resampled together.
    """
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    patient_ids, clusters, n_cases = _group_by_patient(
        records, patient_key=patient_key, keys=(a_key, b_key)
    )
    n_patients = len(patient_ids)
    sums_a = np.array([c[:, 0].sum() for c in clusters], dtype=np.float64)
    sums_b = np.array([c[:, 1].sum() for c in clusters], dtype=np.float64)
    counts = np.array([c.shape[0] for c in clusters], dtype=np.float64)

    total_n = counts.sum()
    mean_a = float(sums_a.sum() / total_n)
    mean_b = float(sums_b.sum() / total_n)
    diff = mean_a - mean_b

    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_b = np.empty(n_boot, dtype=np.float64)

    batch = min(n_boot, 500)
    for start in range(0, n_boot, batch):
        end = min(start + batch, n_boot)
        idx = rng.integers(0, n_patients, size=(end - start, n_patients))
        den = counts[idx].sum(axis=1)
        ma = sums_a[idx].sum(axis=1) / den
        mb = sums_b[idx].sum(axis=1) / den
        boot_a[start:end] = ma
        boot_b[start:end] = mb
        boot_diffs[start:end] = ma - mb

    ci_low, ci_high = np.quantile(boot_diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    ci_a_low, ci_a_high = np.quantile(boot_a, [alpha / 2.0, 1.0 - alpha / 2.0])
    ci_b_low, ci_b_high = np.quantile(boot_b, [alpha / 2.0, 1.0 - alpha / 2.0])

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff": float(diff),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_a": (float(ci_a_low), float(ci_a_high)),
        "ci_b": (float(ci_b_low), float(ci_b_high)),
        "se_boot": float(np.std(boot_diffs, ddof=1)) if n_boot > 1 else 0.0,
        "n_cases": n_cases,
        "n_patients": n_patients,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "alpha": float(alpha),
    }


def patient_clustered_paired_permutation_test(
    records: Sequence[Mapping[str, Any]],
    *,
    a_key: str = "metric_a",
    b_key: str = "metric_b",
    patient_key: str = "patient_id",
    n_perm: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Patient-clustered paired sign-flip permutation test for `mean(A) - mean(B)`.

    Under the sharp null of cluster exchangeability between conditions A and B,
    all ECGs from the same `patient_id` flip condition assignment together.
    Never reduces to unadjusted case-level McNemar across correlated ECGs.
    """
    if n_perm <= 0:
        raise ValueError(f"n_perm must be positive, got {n_perm}")

    patient_ids, clusters, n_cases = _group_by_patient(
        records, patient_key=patient_key, keys=(a_key, b_key)
    )
    n_patients = len(patient_ids)
    cluster_diffs = np.array(
        [(c[:, 0] - c[:, 1]).sum() for c in clusters], dtype=np.float64
    )
    obs_diff = float(cluster_diffs.sum() / n_cases)
    non_zero_clusters = int(np.sum(np.abs(cluster_diffs) > 1e-12))

    rng = np.random.default_rng(seed)
    exceed_count = 0
    batch = min(n_perm, 1000)
    abs_obs = abs(obs_diff)
    for start in range(0, n_perm, batch):
        size = min(batch, n_perm - start)
        signs = 2.0 * rng.integers(0, 2, size=(size, n_patients)) - 1.0
        perm_diffs = (signs @ cluster_diffs) / float(n_cases)
        exceed_count += int(np.sum(np.abs(perm_diffs) >= abs_obs - 1e-12))

    p_value = float((1 + exceed_count) / (n_perm + 1))
    return {
        "diff": obs_diff,
        "p_value": p_value,
        "n_cases": n_cases,
        "n_patients": n_patients,
        "discordant_patients": non_zero_clusters,
        "n_perm": int(n_perm),
        "seed": int(seed),
    }


def micro_macro_across_diagnoses(
    records: Sequence[Mapping[str, Any]],
    *,
    value_key: str = "value",
    dx_key: str = "diagnosis",
    patient_key: str = "patient_id",
    expected_diagnoses: Sequence[str] | None = None,
    expected_n_diagnoses: int = 17,
    min_support: int = 20,
    compute_ci: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute micro (case-pooled) and macro (per-diagnosis mean) averages."""
    if not records:
        raise ValueError("records must be non-empty")

    by_dx: dict[str, list[Mapping[str, Any]]] = collections.defaultdict(list)
    all_vals: list[float] = []
    all_patients: set[str] = set()

    for idx, rec in enumerate(records):
        pid = rec.get(patient_key)
        if pid is None or str(pid).strip() == "":
            raise ValueError(
                f"record at index {idx} lacks {patient_key!r}; patient clustering is mandatory"
            )
        dx = str(rec.get(dx_key) or "unknown")
        val = float(rec[value_key])
        by_dx[dx].append(rec)
        all_vals.append(val)
        all_patients.add(str(pid))

    micro = float(np.mean(all_vals))
    per_dx: dict[str, dict[str, Any]] = {}
    dx_means: list[float] = []

    for dx in sorted(by_dx):
        dx_recs = by_dx[dx]
        dx_vals = [float(r[value_key]) for r in dx_recs]
        dx_mean = float(np.mean(dx_vals))
        dx_means.append(dx_mean)
        entry: dict[str, Any] = {
            "n_cases": len(dx_recs),
            "n_patients": len({str(r[patient_key]) for r in dx_recs}),
            "mean": dx_mean,
            "small_support": len(dx_recs) < min_support,
        }
        if compute_ci:
            ci = cluster_bootstrap_ci(
                dx_recs,
                value_key=value_key,
                patient_key=patient_key,
                n_boot=n_boot,
                seed=seed,
            )
            entry["ci_low"] = ci["ci_low"]
            entry["ci_high"] = ci["ci_high"]
        per_dx[dx] = entry

    macro = float(np.mean(dx_means))
    target_n_dx = (
        len(expected_diagnoses) if expected_diagnoses is not None else expected_n_diagnoses
    )
    missing_dx = (
        [dx for dx in expected_diagnoses if dx not in per_dx]
        if expected_diagnoses is not None
        else []
    )

    return {
        "micro_average": micro,
        "macro_average": macro,
        "n_cases": len(records),
        "n_patients": len(all_patients),
        "n_diagnoses_present": len(per_dx),
        "n_diagnoses_expected": target_n_dx,
        "missing_diagnoses": missing_dx,
        "small_support_threshold": int(min_support),
        "per_diagnosis": per_dx,
    }


def holm_bonferroni(
    p_values: Sequence[float] | Mapping[str, float],
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply step-down Holm-Bonferroni multiplicity correction.

    Accepts a sequence of raw p-values or a mapping `{endpoint_name: p_value}`.
    Returns adjusted p-values (clamped to `[0, 1]`, monotonically non-decreasing
    in sorted order) and boolean rejection flags at level `alpha`.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if isinstance(p_values, Mapping):
        keys: list[str] | None = list(p_values.keys())
        raw = [float(p_values[k]) for k in keys]
    else:
        keys = None
        raw = [float(p) for p in p_values]

    m = len(raw)
    if m == 0:
        raise ValueError("p_values must be non-empty")
    for idx, p in enumerate(raw):
        if np.isnan(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"invalid p-value at index {idx}: {p!r} (must be in [0, 1])")

    order = sorted(range(m), key=lambda i: raw[i])
    adj_sorted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = (m - rank) * raw[orig_idx]
        running_max = min(1.0, max(running_max, scaled))
        adj_sorted[rank] = running_max

    adjusted = [0.0] * m
    rejected = [False] * m
    # Step-down rejection stops at the first rank failing p_(r) <= alpha / (m - r).
    still_rejecting = True
    for rank, orig_idx in enumerate(order):
        adjusted[orig_idx] = adj_sorted[rank]
        if still_rejecting and raw[orig_idx] <= alpha / (m - rank):
            rejected[orig_idx] = True
        else:
            still_rejecting = False
            rejected[orig_idx] = False

    if keys is not None:
        return {
            "alpha": float(alpha),
            "m": m,
            "raw_p_values": {k: raw[i] for i, k in enumerate(keys)},
            "adjusted_p_values": {k: adjusted[i] for i, k in enumerate(keys)},
            "rejected": {k: rejected[i] for i, k in enumerate(keys)},
        }
    return {
        "alpha": float(alpha),
        "m": m,
        "raw_p_values": raw,
        "adjusted_p_values": adjusted,
        "rejected": rejected,
    }
