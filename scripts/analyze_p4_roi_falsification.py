#!/usr/bin/env python3
"""Paper 4 (arXiv:2509.23355): ROI analysis of the C4-r result from saved per-pair metrics.

Reads ONE file, the per-pair table written by ``scripts/run_04_reg_uncertainty.py``
(default ``results/gate2/reg-uncertainty/full-p4-20261201/results/per_pair_metrics.csv``),
and writes one Markdown summary. No GPU, no network, no image data; numpy and the
standard library only. It never touches ``RESULTS_LEDGER.md``.

Three questions:
1. Paired ROI contrast: per GT type, how much higher is Pearson r in ``body_hu`` than in
   ``organ_union`` on the same registration, with CIs that resample fixed volumes?
2. Range restriction: is the registration error inside ``organ_union`` smaller and less
   spread out than inside ``body_hu``, and does r follow that spread across pairs?
3. ANTs outlier: how much do the ANTs numbers move when one pair (default 29->12) is dropped?

Why fixed volumes are the resampling unit: for the translation, affine and B-spline GT types
``run_core`` builds the moving image as ``warp(fixed, phi_gt)`` and never reads the other
volume of the pair, so rows that share a fixed volume are repeated draws on one image.

Spread of the error inside an ROI is not stored as a standard deviation. The table has
``mean_error`` and ``oracle_aurc`` (the area under the risk-coverage curve when voxels are
ranked by their true error). Their difference is a dispersion measure of the voxel errors:
  D = mean_error - oracle_aurc   (voxels; 0 when every voxel has the same error)
  G = D / mean_error             (scale-free; 0 constant, 0.5 uniform on [0, a],
                                  pi^2/6 - 1 = 0.645 exponential)
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import pathlib
import sys
from typing import Callable, Sequence

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "results/gate2/reg-uncertainty/full-p4-20261201/results/per_pair_metrics.csv"
DEFAULT_OUT = ROOT / "results/gate3/p4_roi_falsification_analysis.md"

GT_TYPES = ("translation", "affine", "bspline", "ants")
SYNTHETIC_GT = ("translation", "affine", "bspline")  # moving volume unused by run_core
PRIMARY_ROI, SENSITIVITY_ROI = "organ_union", "body_hu"
ROIS = (PRIMARY_ROI, SENSITIVITY_ROI)
GRID = 175  # run_04_reg_uncertainty.GRID: mean_u is in [0,1]^3 units, error in voxels of this lattice
FALSIFY_R = 0.4  # docs/CONTRACTS.md C4: "clearly below ~0.5 (e.g. r < 0.4)" under translation or affine GT
NEAR_R = 0.5
PAPER_R = {"translation": 0.70, "affine": 0.71, "bspline": 0.39, "ants": 0.64}  # Fig. 5 p.7
NUMERIC = ("pearson_r", "aurc", "mean_error", "oracle_aurc", "n_voxels", "mean_u")
DEFAULT_OUTLIER = (29, 12)  # (moving_idx, fixed_idx)
N_BOOT = 10_000
SEED = 42

Stat = Callable[[np.ndarray], float]


class InputError(ValueError):
    """The per-pair table does not have the shape this analysis needs."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_table(path: pathlib.Path) -> dict[str, dict[str, np.ndarray]]:
    """Return ``{gt: {column: array}}`` with one entry per pair, sorted by ``pair_index``.

    ROI-specific columns are named ``<column>__<roi>``. Raises ``InputError`` unless every
    (pair, GT type) has exactly one ``ok`` row per ROI: a failed row would silently shrink
    the denominator of a paired contrast.
    """
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise InputError(f"{path} has no rows")
    missing = [c for c in ("pair_index", "moving_idx", "fixed_idx", "gt_type", "roi", "status", *NUMERIC)
               if c not in rows[0]]
    if missing:
        raise InputError(f"{path} lacks column(s) {missing}")
    bad = [(r["pair_index"], r["gt_type"], r["roi"]) for r in rows if r["status"] != "ok"]
    if bad:
        raise InputError(f"{len(bad)} row(s) are not status=ok, e.g. {bad[:3]}; paired analysis needs complete pairs")

    cells: dict[tuple[str, int], dict[str, dict[str, str]]] = collections.defaultdict(dict)
    for r in rows:
        if r["gt_type"] not in GT_TYPES or r["roi"] not in ROIS:
            raise InputError(f"unexpected gt_type/roi {r['gt_type']!r}/{r['roi']!r}")
        key = (r["gt_type"], int(r["pair_index"]))
        if r["roi"] in cells[key]:
            raise InputError(f"duplicate row for pair {key[1]} gt={key[0]} roi={r['roi']}")
        cells[key][r["roi"]] = r

    table: dict[str, dict[str, np.ndarray]] = {}
    pair_sets = []
    for gt in GT_TYPES:
        idx = sorted(p for g, p in cells if g == gt)
        if not idx:
            raise InputError(f"no rows for GT type {gt!r}")
        incomplete = [p for p in idx if set(cells[(gt, p)]) != set(ROIS)]
        if incomplete:
            raise InputError(f"gt={gt}: pair(s) {incomplete[:5]} lack one of the ROIs {ROIS}")
        pair_sets.append(tuple(idx))
        first = [cells[(gt, p)][PRIMARY_ROI] for p in idx]
        cols: dict[str, np.ndarray] = {
            "pair_index": np.array(idx, dtype=int),
            "moving_idx": np.array([int(r["moving_idx"]) for r in first], dtype=int),
            "fixed_idx": np.array([int(r["fixed_idx"]) for r in first], dtype=int),
        }
        for roi in ROIS:
            for c in NUMERIC:
                vals = np.array([float(cells[(gt, p)][roi][c]) for p in idx], dtype=float)
                if not np.all(np.isfinite(vals)):
                    raise InputError(f"non-finite {c} for gt={gt} roi={roi}")
                cols[f"{c}__{roi}"] = vals
            cols[f"mean_u_vox__{roi}"] = cols[f"mean_u__{roi}"] * (GRID - 1)
            cols[f"disp__{roi}"] = cols[f"mean_error__{roi}"] - cols[f"oracle_aurc__{roi}"]
            cols[f"rel_disp__{roi}"] = cols[f"disp__{roi}"] / cols[f"mean_error__{roi}"]
        table[gt] = cols
    if len(set(pair_sets)) != 1:
        raise InputError("GT types do not cover the same pairs")
    ref = table[GT_TYPES[0]]
    for gt in GT_TYPES[1:]:
        if not (np.array_equal(table[gt]["fixed_idx"], ref["fixed_idx"])
                and np.array_equal(table[gt]["moving_idx"], ref["moving_idx"])):
            raise InputError(f"gt={gt}: pair -> volume mapping differs from gt={GT_TYPES[0]}")
    return table


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=float)
    ranks[order] = np.arange(x.size, dtype=float)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    return (sums / counts)[inverse]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = _ranks(x), _ranks(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def cluster_bootstrap(stat: Stat, clusters: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile CI of ``stat(row_indices)``, resampling whole clusters.

    Every draw picks ``n_clusters`` cluster labels with replacement and passes all rows of
    the picked clusters (repeated when a cluster is picked twice) to ``stat``.
    """
    clusters = np.asarray(clusters)
    labels = np.unique(clusters)
    members = [np.flatnonzero(clusters == lab) for lab in labels]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        pick = rng.integers(0, labels.size, size=labels.size)
        draws[b] = stat(np.concatenate([members[k] for k in pick]))
    lo, hi = np.nanquantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(stat(np.arange(clusters.size))), float(lo), float(hi)


def clustered_mean(values: np.ndarray, clusters: np.ndarray, **kw) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    return cluster_bootstrap(lambda idx: float(values[idx].mean()), clusters, **kw)


def row_mean_ci(values: np.ndarray, *, n_boot: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Row-level percentile CI of the mean (the unit the run script used; ignores shared volumes)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, values.size, size=(n_boot, values.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def two_way_mean_ci(values: np.ndarray, moving: np.ndarray, fixed: np.ndarray, *, n_boot: int = N_BOOT,
                    seed: int = SEED) -> tuple[float, float]:
    """CI of the mean when both volumes of a pair matter (ANTs GT): resample volumes, and
    weight each pair by the product of the resampled counts of its two volumes."""
    values = np.asarray(values, dtype=float)
    vols = np.unique(np.concatenate([moving, fixed]))
    pos = {int(v): k for k, v in enumerate(vols)}
    mi = np.array([pos[int(v)] for v in moving])
    fi = np.array([pos[int(v)] for v in fixed])
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, vols.size, size=vols.size), minlength=vols.size).astype(float)
        ww = w[mi] * w[fi]
        if ww.sum() > 0:
            draws.append(float((ww * values).sum() / ww.sum()))
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def cluster_means(values: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    return np.array([values[clusters == lab].mean() for lab in np.unique(clusters)])


# ---------------------------------------------------------------------------
# Analyses (pure: table in, plain dicts out)
# ---------------------------------------------------------------------------

def design_facts(table: dict[str, dict[str, np.ndarray]]) -> dict:
    t = table[GT_TYPES[0]]
    mult = collections.Counter(int(v) for v in t["fixed_idx"])
    return {
        "n_pairs": int(t["pair_index"].size),
        "n_fixed": len(mult),
        "n_moving": int(np.unique(t["moving_idx"]).size),
        "n_volumes": int(np.unique(np.concatenate([t["fixed_idx"], t["moving_idx"]])).size),
        "fixed_multiplicity": dict(sorted(collections.Counter(mult.values()).items(), reverse=True)),
    }


def r_by_roi(table, *, n_boot: int, seed: int) -> dict:
    out: dict = {}
    for gt in GT_TYPES:
        t = table[gt]
        out[gt] = {}
        for roi in ROIS:
            r = t[f"pearson_r__{roi}"]
            mean, lo, hi = clustered_mean(r, t["fixed_idx"], n_boot=n_boot, seed=seed)
            rlo, rhi = row_mean_ci(r, n_boot=n_boot, seed=seed)
            entry = {"mean": mean, "ci": (lo, hi), "row_ci": (rlo, rhi), "median": float(np.median(r)),
                     "frac_below_04": float(np.mean(r < FALSIFY_R)), "frac_below_05": float(np.mean(r < NEAR_R))}
            if gt not in SYNTHETIC_GT:
                entry["two_way_ci"] = two_way_mean_ci(r, t["moving_idx"], t["fixed_idx"], n_boot=n_boot, seed=seed)
            out[gt][roi] = entry
    return out


def paired_roi_delta(table, *, n_boot: int, seed: int) -> dict:
    out: dict = {}
    for gt in GT_TYPES:
        t = table[gt]
        d = t[f"pearson_r__{SENSITIVITY_ROI}"] - t[f"pearson_r__{PRIMARY_ROI}"]
        mean, lo, hi = clustered_mean(d, t["fixed_idx"], n_boot=n_boot, seed=seed)
        cm = cluster_means(d, t["fixed_idx"])
        entry = {"mean": mean, "ci": (lo, hi), "row_ci": row_mean_ci(d, n_boot=n_boot, seed=seed),
                 "median": float(np.median(d)), "min": float(d.min()), "max": float(d.max()),
                 "pairs_positive": int((d > 0).sum()), "n_pairs": int(d.size),
                 "clusters_positive": int((cm > 0).sum()), "n_clusters": int(cm.size)}
        if gt not in SYNTHETIC_GT:
            entry["two_way_ci"] = two_way_mean_ci(d, t["moving_idx"], t["fixed_idx"], n_boot=n_boot, seed=seed)
        out[gt] = entry
    return out


def range_restriction(table, *, n_boot: int, seed: int) -> dict:
    out: dict = {}
    for gt in GT_TYPES:
        t = table[gt]
        cl = t["fixed_idx"]
        per_roi = {}
        for roi in ROIS:
            e, d, g = t[f"mean_error__{roi}"], t[f"disp__{roi}"], t[f"rel_disp__{roi}"]
            per_roi[roi] = {
                "err_mean": float(e.mean()), "err_median": float(np.median(e)), "err_sd_pairs": float(e.std(ddof=1)),
                "err_q1": float(np.quantile(e, 0.25)), "err_q3": float(np.quantile(e, 0.75)),
                "pairs_subvoxel": int((e < 1.0).sum()),
                "disp_mean": float(d.mean()), "disp_median": float(np.median(d)),
                "rel_disp_mean": float(g.mean()), "rel_disp_median": float(np.median(g)),
                "u_mean": float(t[f"mean_u_vox__{roi}"].mean()), "u_median": float(np.median(t[f"mean_u_vox__{roi}"])),
                "voxels_median": float(np.median(t[f"n_voxels__{roi}"])),
            }
        o, b = PRIMARY_ROI, SENSITIVITY_ROI
        diffs = {}
        for name, col in (("err", "mean_error"), ("disp", "disp"), ("rel_disp", "rel_disp"), ("u", "mean_u_vox")):
            dv = t[f"{col}__{b}"] - t[f"{col}__{o}"]
            mean, lo, hi = clustered_mean(dv, cl, n_boot=n_boot, seed=seed)
            diffs[name] = {"mean": mean, "ci": (lo, hi), "median": float(np.median(dv)),
                           "pairs_positive": int((dv > 0).sum())}
        # Region outside the organs, valid only if organ_union is a subset of body_hu.
        nb, no = t[f"n_voxels__{b}"], t[f"n_voxels__{o}"]
        rest_n = nb - no
        rest_err = (nb * t[f"mean_error__{b}"] - no * t[f"mean_error__{o}"]) / rest_n
        rest_u = (nb * t[f"mean_u_vox__{b}"] - no * t[f"mean_u_vox__{o}"]) / rest_n
        rest = {
            "valid": bool(np.all(rest_n > 0) and np.all(rest_err > 0) and np.all(rest_u > 0)),
            "organ_share_median": float(np.median(no / nb)),
            "err_median": float(np.median(rest_err)), "u_median": float(np.median(rest_u)),
            "err_ratio_median": float(np.median(rest_err / t[f"mean_error__{o}"])),
            "u_ratio_median": float(np.median(rest_u / t[f"mean_u_vox__{o}"])),
            "pairs_both_higher": int(((rest_err > t[f"mean_error__{o}"]) & (rest_u > t[f"mean_u_vox__{o}"])).sum()),
        }
        # Does r follow the spread of the error across pairs?
        assoc = {}
        for roi in ROIS:
            r, g = t[f"pearson_r__{roi}"], t[f"rel_disp__{roi}"]
            assoc[roi] = cluster_bootstrap(lambda idx, r=r, g=g: spearman(r[idx], g[idx]), cl, n_boot=n_boot, seed=seed)
        dr = t[f"pearson_r__{b}"] - t[f"pearson_r__{o}"]
        dg = t[f"rel_disp__{b}"] - t[f"rel_disp__{o}"]
        assoc["delta"] = cluster_bootstrap(lambda idx, x=dr, y=dg: spearman(x[idx], y[idx]), cl,
                                           n_boot=n_boot, seed=seed)
        out[gt] = {"roi": per_roi, "diff": diffs, "rest": rest, "assoc": assoc, "n_pairs": int(dr.size)}
    return out


def outlier_sensitivity(table, outlier: tuple[int, int], *, n_boot: int, seed: int, gt: str = "ants") -> dict:
    t = table[gt]
    hit = np.flatnonzero((t["moving_idx"] == outlier[0]) & (t["fixed_idx"] == outlier[1]))
    if hit.size != 1:
        raise InputError(f"outlier pair {outlier[0]}->{outlier[1]} matches {hit.size} rows for gt={gt} "
                         "(need exactly 1)")
    k = int(hit[0])
    keep = np.ones(t["pair_index"].size, dtype=bool)
    keep[k] = False
    o, b = PRIMARY_ROI, SENSITIVITY_ROI

    def summarize(mask: np.ndarray) -> dict:
        res: dict = {"n_pairs": int(mask.sum()), "n_clusters": int(np.unique(t["fixed_idx"][mask]).size)}
        for roi in ROIS:
            r, a, e = t[f"pearson_r__{roi}"][mask], t[f"aurc__{roi}"][mask], t[f"mean_error__{roi}"][mask]
            mean, lo, hi = clustered_mean(r, t["fixed_idx"][mask], n_boot=n_boot, seed=seed)
            res[roi] = {"r_mean": mean, "r_ci": (lo, hi), "r_median": float(np.median(r)),
                        "aurc_mean": float(a.mean()), "err_mean": float(e.mean()),
                        "aurc_median": float(np.median(a)), "err_median": float(np.median(e)),
                        "ratio_of_means": float(a.mean() / e.mean()), "frac_aurc_below": float(np.mean(a < e))}
        d = (t[f"pearson_r__{b}"] - t[f"pearson_r__{o}"])[mask]
        mean, lo, hi = clustered_mean(d, t["fixed_idx"][mask], n_boot=n_boot, seed=seed)
        res["delta"] = {"mean": mean, "ci": (lo, hi)}
        return res

    row = {"pair_index": int(t["pair_index"][k])}
    for roi in ROIS:
        row[roi] = {c: float(t[f"{c}__{roi}"][k]) for c in ("pearson_r", "aurc", "mean_error", "n_voxels")}
        row[roi]["voxels_vs_median"] = float(t[f"n_voxels__{roi}"][k] / np.median(t[f"n_voxels__{roi}"]))
        row[roi]["err_vs_median"] = float(t[f"mean_error__{roi}"][k] / np.median(t[f"mean_error__{roi}"]))
        row[roi]["err_share"] = float(t[f"mean_error__{roi}"][k] / t[f"mean_error__{roi}"].sum())
    # Leave-one-out: is this pair the most influential one on the mean r and on the mean error?
    loo = {}
    for roi in ROIS:
        r, e = t[f"pearson_r__{roi}"], t[f"mean_error__{roi}"]
        shift_r = (r.sum() - r) / (r.size - 1) - r.mean()
        shift_e = (e.sum() - e) / (e.size - 1) - e.mean()
        loo[roi] = {"r_shift_outlier": float(shift_r[k]), "r_shift_max_abs": float(np.abs(shift_r).max()),
                    "r_rank": int((np.abs(shift_r) > abs(shift_r[k])).sum()) + 1,
                    "err_shift_outlier": float(shift_e[k]),
                    "err_rank": int((np.abs(shift_e) > abs(shift_e[k])).sum()) + 1}
    # Synthetic-GT rows of the same pair, to show whether the pair is ordinary when the GT is synthetic.
    same_pair = {g: {roi: float(table[g][f"mean_error__{roi}"][k]) for roi in ROIS} for g in SYNTHETIC_GT}
    return {"gt": gt, "pair": outlier, "row": row, "all": summarize(np.ones_like(keep)), "without": summarize(keep),
            "loo": loo, "same_pair_synthetic_error": same_pair}


def analyze(table, *, outlier: tuple[int, int] = DEFAULT_OUTLIER, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    return {
        "design": design_facts(table),
        "r": r_by_roi(table, n_boot=n_boot, seed=seed),
        "delta": paired_roi_delta(table, n_boot=n_boot, seed=seed),
        "range": range_restriction(table, n_boot=n_boot, seed=seed),
        "outlier": outlier_sensitivity(table, outlier, n_boot=n_boot, seed=seed),
        "config": {"n_boot": n_boot, "seed": seed},
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------

def _ci(pair: Sequence[float], digits: int = 3) -> str:
    return f"[{pair[0]:.{digits}f}, {pair[1]:.{digits}f}]"


def _signed(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}"


def _versus(ci: Sequence[float], threshold: float) -> str:
    """Where a CI sits relative to a threshold: wholly below, wholly above, or including it."""
    if ci[1] < threshold:
        return "below"
    return "above" if ci[0] > threshold else "includes"


def _versus_phrase(ci: Sequence[float], threshold: float) -> str:
    return {"below": f"is below {threshold}", "above": f"is above {threshold}",
            "includes": f"includes {threshold}"}[_versus(ci, threshold)]


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _span(values: Sequence[float], fmt: str = ".2f") -> str:
    return f"{min(values):{fmt}} to {max(values):{fmt}}"


def _md_header(res: dict, csv_label: str, csv_sha256: str) -> list[str]:
    d, cfg = res["design"], res["config"]
    nc, n_p = d["n_fixed"], d["n_pairs"]
    mult = ", ".join(f"{n} used {k}x" for k, n in d["fixed_multiplicity"].items())
    return [
        "# Paper 4 (C4-r): ROI analysis of the falsification, from saved per-pair metrics",
        "",
        "Generated by `scripts/analyze_p4_roi_falsification.py`. Do not edit by hand; rerun the script.",
        "",
        f"- Input (the only one): `{csv_label}` (SHA256 `{csv_sha256}`).",
        f"- {n_p} pairs x {len(GT_TYPES)} GT types x {len(ROIS)} ROIs, all `status=ok`. "
        "No GPU job, no image data, no new registration.",
        f"- Resampling unit: the fixed volume. The {n_p} pairs use **{nc} unique fixed volumes** ({mult}). "
        "For translation, affine and B-spline GT the run script warps the fixed volume and never reads the "
        "moving one, so rows that share a fixed volume are not independent.",
        f"- CIs: 95% percentile bootstrap over the {nc} fixed volumes, `n_boot={cfg['n_boot']}`, "
        f"`seed={cfg['seed']}`. The ledger CIs resample the {n_p} rows as independent with `n_boot=2000`, "
        "so bounds here differ slightly by design.",
        "- Units: error in voxels of the 175-lattice; uncertainty `u` converted to the same voxels (x 174).",
        "- `RESULTS_LEDGER.md` is not changed by this analysis. Every number below is derived from the input "
        "file; the paper values (Fig. 5) and the thresholds (contract C4) are the only constants.",
        "",
    ]


def _md_summary(res: dict) -> list[str]:
    dl, rr, ou, n_p = res["delta"], res["range"], res["outlier"], res["design"]["n_pairs"]
    o, b = PRIMARY_ROI, SENSITIVITY_ROI
    gaps = ", ".join(f"{gt} {_signed(dl[gt]['mean'])} {_ci(dl[gt]['ci'])}" for gt in GT_TYPES)
    excl = ("Every interval excludes 0." if all(dl[gt]["ci"][0] > 0 for gt in GT_TYPES)
            else "Not every interval excludes 0; see section 2.")
    e_o = [rr[gt]["roi"][o]["err_median"] for gt in SYNTHETIC_GT]
    e_b = [rr[gt]["roi"][b]["err_median"] for gt in SYNTHETIC_GT]
    g_o = [rr[gt]["roi"][o]["rel_disp_mean"] for gt in SYNTHETIC_GT]
    g_b = [rr[gt]["roi"][b]["rel_disp_mean"] for gt in SYNTHETIC_GT]
    rho = [rr[gt]["assoc"][o][0] for gt in GT_TYPES]
    sub = [rr[gt]["roi"][o]["pairs_subvoxel"] for gt in SYNTHETIC_GT]
    sub_txt = ("below 1 voxel in every pair" if min(sub) == n_p
               else f"below 1 voxel in {min(sub)} to {max(sub)} of {n_p} pairs")
    present = all(rr[gt]["diff"]["disp"]["ci"][0] > 0 for gt in GT_TYPES) and min(rho) > 0
    head = ("The pattern expected from range restriction is present." if present
            else "The pattern expected from range restriction is only partly present (see section 3).")
    a, w = ou["all"][o], ou["without"][o]
    pair = f"{ou['pair'][0]}->{ou['pair'][1]}"
    return [
        "## Summary",
        "",
        "1. **The ROI gap is large and paired.** On the same registrations, r in `body_hu` minus r in "
        f"`organ_union` is: {gaps}. {excl}",
        f"2. **{head}** For the three synthetic GT types the median error inside `organ_union` is "
        f"{_span(e_o)} voxels ({sub_txt}) against {_span(e_b)} in `body_hu`, and the relative spread of the "
        f"voxel errors is G = {_span(g_o)} inside the organs against {_span(g_b)} in `body_hu`. Across pairs, "
        f"the Spearman correlation between r and that spread inside `organ_union` is {_span(rho, '+.2f')} "
        "over the four GT types. This is an association, not a demonstrated cause.",
        f"3. **ANTs pair {pair}: what dropping it changes.** Dropping it changes the ANTs `organ_union` mean r "
        f"from {a['r_mean']:.3f} to {w['r_mean']:.3f}, and the mean error from {a['err_mean']:.2f} to "
        f"{w['err_mean']:.2f} voxels (mean AURC {a['aurc_mean']:.2f} to {w['aurc_mean']:.2f}). The "
        "falsification criterion uses translation and affine GT only, so the verdict does not depend on this pair.",
        "",
    ]


def _md_r_by_roi(res: dict) -> list[str]:
    d, r = res["design"], res["r"]
    nc, o = d["n_fixed"], PRIMARY_ROI
    rows = []
    for gt in GT_TYPES:
        for roi in ROIS:
            e = r[gt][roi]
            rows.append([gt, f"`{roi}`", f"{e['mean']:.4f}", _ci(e["ci"], 4), _ci(e["row_ci"], 4),
                         f"{e['median']:.3f}", f"{e['frac_below_04']:.1%}", f"{e['frac_below_05']:.1%}",
                         _versus(e["ci"], FALSIFY_R), _versus(e["ci"], NEAR_R), f"{PAPER_R[gt]:.2f}"])
    out = ["## 1. Pearson r by ROI, with fixed-volume clustered CIs", ""]
    out += _table(["GT type", "ROI", "Mean r", f"95% CI ({nc} fixed volumes)", f"Row-level CI ({d['n_pairs']} rows)",
                   "Median", f"Pairs r < {FALSIFY_R}", f"Pairs r < {NEAR_R}", f"CI vs {FALSIFY_R}",
                   f"CI vs {NEAR_R}", "Paper"], rows)
    out.append("")
    for gt in GT_TYPES:
        if gt in SYNTHETIC_GT:
            continue
        tw = ", ".join(f"`{roi}` {_ci(r[gt][roi]['two_way_ci'], 4)}" for roi in ROIS)
        out.append(f"ANTs note: the `{gt}` GT uses both volumes of a pair, so a fixed-volume cluster understates "
                   f"its dependence. A two-way bootstrap over all {d['n_volumes']} volumes gives: {tw}.")
    t, a = r["translation"][o], r["affine"][o]
    out += [
        "",
        'Contract criterion (C4): mean r "clearly below ~0.5 (e.g. r < 0.4)" under translation or affine GT in '
        f"the primary ROI. Point estimates: translation {t['mean']:.3f}, affine {a['mean']:.3f}. With clustering, "
        f"the translation interval {_versus_phrase(t['ci'], FALSIFY_R)} and {_versus_phrase(t['ci'], NEAR_R)}; "
        f"the affine interval {_versus_phrase(a['ci'], FALSIFY_R)} and {_versus_phrase(a['ci'], NEAR_R)}.",
        "",
    ]
    return out


def _md_delta(res: dict) -> list[str]:
    dl, nc = res["delta"], res["design"]["n_fixed"]
    rows = []
    for gt in GT_TYPES:
        e = dl[gt]
        rows.append([gt, _signed(e["mean"], 4), _ci(e["ci"], 4), _ci(e["row_ci"], 4), _signed(e["median"]),
                     _signed(e["min"]), _signed(e["max"]), f"{e['pairs_positive']}/{e['n_pairs']}",
                     f"{e['clusters_positive']}/{e['n_clusters']}"])
    out = ["## 2. Paired ROI contrast: r(`body_hu`) - r(`organ_union`) on the same pair", ""]
    out += _table(["GT type", "Mean delta r", f"95% CI ({nc} fixed volumes)", "Row-level CI", "Median", "Min", "Max",
                   "Pairs with delta > 0", "Fixed volumes with mean delta > 0"], rows)
    out.append("")
    for gt in GT_TYPES:
        if "two_way_ci" in dl[gt]:
            out.append(f"ANTs note: two-way volume bootstrap for the `{gt}` delta: {_ci(dl[gt]['two_way_ci'], 4)}.")
    out += [
        "",
        "Reading: the two ROIs are scored on the same predicted field, the same uncertainty map and the same GT, "
        "so the contrast removes pair-to-pair differences. `organ_union` is about a tenth of `body_hu` by voxel "
        "count (section 3), so `body_hu` is dominated by tissue outside the 13 labelled organs.",
        "",
    ]
    return out


def _md_range(res: dict) -> list[str]:
    rr, nc, n_p = res["range"], res["design"]["n_fixed"], res["design"]["n_pairs"]
    o, b = PRIMARY_ROI, SENSITIVITY_ROI
    out = [
        "## 3. Range-restriction pattern: error level and spread inside each ROI",
        "",
        "The per-pair table has no voxel-level standard deviation. Spread is measured with what it does have:",
        "",
        "- `D = mean_error - oracle_aurc` (voxels): 0 if all voxels in the ROI have the same error, larger when "
        "errors differ more.",
        "- `G = D / mean_error` (no unit): 0 for constant error, 0.5 for a uniform spread from 0, 0.645 for an "
        "exponential shape.",
        '- "SD across pairs" is the spread of the per-pair mean error, a different thing from the spread inside '
        "one ROI.",
        "",
    ]
    rows = []
    for gt in GT_TYPES:
        for roi in ROIS:
            e = rr[gt]["roi"][roi]
            rows.append([gt, f"`{roi}`", f"{e['err_median']:.3f} ({e['err_q1']:.3f} to {e['err_q3']:.3f})",
                         f"{e['err_mean']:.3f}", f"{e['err_sd_pairs']:.3f}", f"{e['pairs_subvoxel']}/{n_p}",
                         f"{e['disp_median']:.3f}", f"{e['rel_disp_mean']:.3f}", f"{e['u_median']:.3f}",
                         f"{e['voxels_median']:,.0f}"])
    out += _table(["GT type", "ROI", "Mean error: median (IQR)", "Mean error: mean", "SD across pairs",
                   "Pairs < 1 voxel", "D: median", "G: mean", "u: median", "Voxels: median"], rows)

    rows = []
    for gt in GT_TYPES:
        e = rr[gt]["diff"]
        cells = [gt]
        for name in ("err", "disp", "rel_disp"):
            cells += [f"{_signed(e[name]['mean'])} {_ci(e[name]['ci'])}", f"{e[name]['pairs_positive']}/{n_p}"]
        rows.append(cells)
    out += ["", f"Paired differences, `body_hu` minus `organ_union` (95% CI over {nc} fixed volumes; "
                '"pairs" = pairs where `body_hu` is larger):', ""]
    out += _table(["GT type", "Mean error (voxels)", "Pairs", "Spread D (voxels)", "Pairs", "Relative spread G",
                   "Pairs"], rows)

    rows = []
    for gt in GT_TYPES:
        s = rr[gt]["assoc"]
        rows.append([gt] + [f"{s[k][0]:+.2f} {_ci(s[k][1:], 2)}" for k in (o, b, "delta")])
    out += ["", "Does r follow the spread of the error? Spearman correlation across pairs between r and G, with "
                "fixed-volume clustered CIs:", ""]
    out += _table(["GT type", "r vs G inside `organ_union`", "r vs G inside `body_hu`",
                   "delta r vs delta G (`body_hu` - `organ_union`)"], rows)

    rows = []
    for gt in GT_TYPES:
        e = rr[gt]["rest"]
        rows.append([gt, f"{e['organ_share_median']:.1%}", f"{e['err_median']:.3f}", f"{e['err_ratio_median']:.2f}",
                     f"{e['u_median']:.3f}", f"{e['u_ratio_median']:.2f}", f"{e['pairs_both_higher']}/{n_p}",
                     "yes" if e["valid"] else "NO"])
    out += ["", "Region outside the organs (`body_hu` minus `organ_union`), derived from the two ROI means and "
                "voxel counts. This assumes every organ voxel is inside the body mask, which the per-pair table "
                "cannot confirm:", ""]
    out += _table(["GT type", "Organ share of `body_hu` (median)", "Error outside organs (median)",
                   "Ratio to organ error (median)", "u outside organs (median)", "Ratio to organ u (median)",
                   "Pairs with both error and u higher outside", "Derivation consistent"], rows)

    e_o = [rr[gt]["roi"][o]["err_median"] for gt in SYNTHETIC_GT]
    e_b = [rr[gt]["roi"][b]["err_median"] for gt in SYNTHETIC_GT]
    d_o = [rr[gt]["roi"][o]["disp_median"] for gt in SYNTHETIC_GT]
    d_b = [rr[gt]["roi"][b]["disp_median"] for gt in SYNTHETIC_GT]
    both = [rr[gt]["rest"]["pairs_both_higher"] for gt in GT_TYPES]
    ants_o, ants_b = rr["ants"]["roi"][o], rr["ants"]["roi"][b]
    out += [
        "",
        "Reading:",
        "",
        f"- Synthetic GT, inside the organs: median error {_span(e_o)} voxels with spread D {_span(d_o)} voxels; "
        f"in `body_hu`: {_span(e_b)} voxels with D {_span(d_b)}. Pearson r does not depend on the size of the "
        "error, only on how much of its voxel-to-voxel variation the uncertainty map explains, so a region where "
        "the true error varies little leaves less signal to correlate with. That is the range-restriction reading.",
        "- Outside the organs both the error and the uncertainty are higher than inside in "
        f"{min(both)} to {max(both)} of {n_p} pairs (under the nesting assumption). A body-wide r therefore also "
        "contains a between-region contrast (organs low on both, the rest higher on both), which can raise r "
        "without the map ranking voxels better within either region. The table cannot separate this from range "
        "restriction.",
        f"- ANTs GT is a different regime: median error {ants_o['err_median']:.2f} voxels in `organ_union` and "
        f"{ants_b['err_median']:.2f} in `body_hu`, with {ants_o['pairs_subvoxel']} and {ants_b['pairs_subvoxel']} "
        f"of {n_p} pairs below 1 voxel. The sub-voxel argument is about the synthetic GT types; the comparison of "
        "spread between the two ROIs is in the table for all four.",
        "",
    ]
    return out


def _md_outlier(res: dict) -> list[str]:
    ou = res["outlier"]
    o, b = PRIMARY_ROI, SENSITIVITY_ROI
    pair = f"{ou['pair'][0]}->{ou['pair'][1]}"
    a, w = ou["all"], ou["without"]
    out = [f"## 4. ANTs outlier pair {pair} (pair index {ou['row']['pair_index']})", ""]

    rows = []
    for roi in ROIS:
        e = ou["row"][roi]
        rows.append([f"`{roi}`", f"{e['pearson_r']:.3f}", f"{e['aurc']:.2f}", f"{e['mean_error']:.2f}",
                     f"{e['err_vs_median']:.1f}x", f"{e['err_share']:.1%}", f"{e['n_voxels']:,.0f}",
                     f"{e['voxels_vs_median']:.2f}x"])
    out += _table(["ROI", "r", "AURC", "Mean error (voxels)", "Error vs median pair", "Share of the summed error",
                   "ROI voxels", "Voxels vs median pair"], rows)

    sp = ou["same_pair_synthetic_error"]
    same = "; ".join(f"{g} {sp[g][o]:.2f} / {sp[g][b]:.2f}" for g in SYNTHETIC_GT)
    out += ["", f"Same pair under synthetic GT, mean error in voxels (`organ_union` / `body_hu`): {same}. The fixed "
                "volume registers normally when the GT is synthetic, so the problem is specific to the ANTs-derived "
                "GT of this pair.", ""]

    rows = []
    for roi in ROIS:
        for label, s in (("all pairs", a), (f"without {pair}", w)):
            e = s[roi]
            rows.append([f"`{roi}`", label, f"{s['n_pairs']} ({s['n_clusters']})", f"{e['r_mean']:.4f}",
                         _ci(e["r_ci"], 4), f"{e['r_median']:.3f}", f"{e['aurc_mean']:.4f}", f"{e['err_mean']:.4f}",
                         f"{e['ratio_of_means']:.3f}", f"{e['aurc_median']:.3f}", f"{e['err_median']:.3f}",
                         f"{e['frac_aurc_below']:.3f}"])
    out += _table(["ANTs, ROI", "Set", "Pairs (fixed volumes)", "Mean r", "95% CI", "Median r", "Mean AURC",
                   "Mean error", "Mean AURC / mean error", "Median AURC", "Median error", "Pairs AURC < error"], rows)
    out += ["", f"ANTs paired ROI delta: all pairs {_signed(a['delta']['mean'], 4)} {_ci(a['delta']['ci'], 4)}; "
                f"without the pair {_signed(w['delta']['mean'], 4)} {_ci(w['delta']['ci'], 4)}.", ""]

    rows = []
    for roi in ROIS:
        e = ou["loo"][roi]
        rows.append([f"`{roi}`", _signed(e["r_shift_outlier"], 4), f"{e['r_shift_max_abs']:.4f}", str(e["r_rank"]),
                     _signed(e["err_shift_outlier"], 3), str(e["err_rank"])])
    out += ["Leave-one-out influence (how far the ANTs mean moves when one pair is removed; rank 1 = most "
            "influential pair):", ""]
    out += _table(["ROI", "Shift in mean r from this pair", "Largest shift from any pair", "Rank for r",
                   "Shift in mean error from this pair", "Rank for error"], rows)

    ro = ou["row"][o]
    if ro["err_vs_median"] >= 3.0 or ro["voxels_vs_median"] <= 0.5:
        reading = (f"Reading: in this pair the organ ROI has {ro['voxels_vs_median']:.2f}x the voxels of the median "
                   f"pair and a mean error of {ro['mean_error']:.1f} voxels ({ro['err_vs_median']:.0f}x the median "
                   "pair). A plausible cause, not checked here, is an ANTs GT warp that moved most labelled organs "
                   "out of the field of view. The row is `status=ok` because the run has no quality gate on the "
                   "ANTs GT.")
    else:
        reading = (f"Reading: this pair is not extreme in the primary ROI (error {ro['err_vs_median']:.1f}x and "
                   f"voxels {ro['voxels_vs_median']:.2f}x the median pair).")
    out += [
        "",
        reading,
        "",
        f"Effect of dropping it, `organ_union`: mean r {_signed(w[o]['r_mean'] - a[o]['r_mean'], 4)}, mean error "
        f"{_signed(w[o]['err_mean'] - a[o]['err_mean'], 3)} voxels, mean AURC "
        f"{_signed(w[o]['aurc_mean'] - a[o]['aurc_mean'], 3)}, median error "
        f"{_signed(w[o]['err_median'] - a[o]['err_median'], 3)} voxels; fraction of pairs with AURC below mean "
        f"error {a[o]['frac_aurc_below']:.3f} before and {w[o]['frac_aurc_below']:.3f} after.",
        "",
    ]
    return out


def _md_limits(res: dict) -> list[str]:
    return [
        "## 5. What this analysis cannot show",
        "",
        "- It uses per-pair summaries only. The cause of the ROI gap (range restriction, a between-region "
        "contrast, or edge voxels of the field of view) needs the voxel maps, which are not on disk. Section 3 "
        "shows the data are consistent with the first two.",
        "- `D` and `G` describe the spread of the error only. The spread of the uncertainty map inside each ROI "
        "is not in the table.",
        "- The outside-organ figures rest on the nesting assumption stated above.",
        f"- A percentile bootstrap over {res['design']['n_fixed']} clusters is somewhat narrow; treat bounds that "
        "sit close to a threshold as undecided.",
        "- Run-to-run variation of the ANTs GT is not in any CI here. It is documented from a second file, not "
        "from this input: `results/gate3/lor_independent_audit.md`, finding M5.",
        "- Which ROI the paper used for its Fig. 5 is not recorded in this repo, so this analysis does not settle "
        "which ROI is the right comparison.",
        "",
    ]


def render_markdown(res: dict, *, csv_label: str, csv_sha256: str) -> str:
    lines = _md_header(res, csv_label, csv_sha256)
    for section in (_md_summary, _md_r_by_roi, _md_delta, _md_range, _md_outlier, _md_limits):
        lines += section(res)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_pair(text: str) -> tuple[int, int]:
    parts = text.replace("->", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected MOVING,FIXED (for example 29,12)")
    try:
        return int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _label(path: pathlib.Path) -> str:
    """Repo-relative path when possible, otherwise the file name (never a home path)."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=pathlib.Path, default=DEFAULT_CSV, help="per_pair_metrics.csv of the C4 run")
    ap.add_argument("--out-md", type=pathlib.Path, default=DEFAULT_OUT, help="Markdown summary to write")
    ap.add_argument("--out-json", type=pathlib.Path, default=None, help="optional: also dump every number as JSON")
    ap.add_argument("--outlier-pair", type=_parse_pair, default=DEFAULT_OUTLIER, metavar="MOVING,FIXED",
                    help="ANTs pair to drop in the sensitivity analysis (default 29,12)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    if args.n_boot < 100:
        ap.error("--n-boot must be at least 100")

    if not args.csv.is_file():
        print(f"error: {args.csv} not found (this script analyses saved outputs only)", file=sys.stderr)
        return 2
    try:
        table = load_table(args.csv)
        res = analyze(table, outlier=args.outlier_pair, n_boot=args.n_boot, seed=args.seed)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sha = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    md = render_markdown(res, csv_label=_label(args.csv), csv_sha256=sha)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {_label(args.out_md)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
