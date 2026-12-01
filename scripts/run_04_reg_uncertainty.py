"""Paper 4: registration uncertainty via transformation equivariance (arXiv 2509.23355).

NOT RUN on real data yet. Definitions signed in docs/CONTRACTS.md C4 (coordinate frames and
compose_field in scripts/reg_uncertainty_core.py, the 4 GT builders, primary ROI = organ union).

Order of work (fails loudly at each gate):
  1. CUDA >= 4 GB, then BOTH tests/test_equivariance.py and tests/test_equivariance_full.py on
     CPU (hard gate: C4 says a mismatch only counts as falsification once this suite passes).
  2. Learn2Reg AbdomenCTCT layout: >= 30 imagesTr volumes with matching labelsTr.
  3. run_core(): ordered pairs (i, j) sampled with --seed; per pair and GT type, a known warp
     phi_gt builds the moving image from the fixed one, uniGradICON registers it, the
     translation-perturbation uncertainty u = sqrt(trace S) (N = --n-perturb) is compared with
     the voxel-wise error |phi_pred - phi_gt| inside the organ-union ROI (primary) and the HU
     body ROI (sensitivity): Pearson r and AURC vs mean error.

Field convention (the one reg_uncertainty_core.estimate_translation_uncertainty assumes):
  register_fn(moving, fixed) returns phi on [0,1]^3 with fixed(phi(x)) ~ moving(x).
  uniGradICON's phi_AB satisfies A(phi_AB(x)) ~ B(x), so we call it with A=fixed, B=moving.
  A runtime sign check (convention_check) stops the run before the main loop if the predicted
  displacement does not point the same way as a known translation.
Synthetic GT: moving = warp_volume(fixed, phi_gt), so phi_gt is exactly the target field and the
ROIs are carried into the moving frame by the same warp. 'ants' GT: an ANTs SyN field between two
real volumes (antspyx) used the same way (a realistic, exactly known deformation).
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
import time
from typing import Any, Callable, Sequence

import numpy as np

import _common as c
import reg_uncertainty_core as core

SEED = 42  # notebook skeleton + test_repo_schema.py: "Seed 42"
N_PERTURB = 50  # PLAN step 3
EXPECTED_VOLUMES = 30  # PLAN data table: 30 training volumes
PAPER = {"translation_GT": 0.70, "affine_GT": 0.71, "ANTs_real_GT": 0.64, "bspline_GT": 0.39}  # Fig. 5 p.7
GT_TYPES = ("translation", "affine", "bspline", "ants")
GT_PAPER_KEY = {"translation": "translation_GT", "affine": "affine_GT", "bspline": "bspline_GT",
                "ants": "ANTs_real_GT"}
ROIS = ("organ_union", "body_hu")  # organ_union is the LOCKED primary ROI (C4)
PRIMARY_ROI = "organ_union"
GRID = 175  # uniGradICON input size 175^3
HU_CLAMP = (-1000.0, 1000.0)  # uniGradICON CT convention: clamp, then rescale to [0, 1]
BODY_HU_THRESHOLD = -500.0  # reg_uncertainty_core.body_hu_mask default
PERTURB_MAX_SHIFT = 0.01  # reg_uncertainty_core default ([0,1]^3 units, ~1.7 voxels at 175)
# GT sampling ranges ([0,1]^3 units). Implementation parameters, recorded in the summary.
TRANSLATION_MAX = 0.05
AFFINE_LINEAR_MAX = 0.05
AFFINE_TRANSLATION_MAX = 0.03
BSPLINE_CONTROL = (5, 5, 5)
BSPLINE_MAX_DISP = 0.03
CONVENTION_SHIFT = (0.03, -0.02, 0.01)
FALSIFY_R = 0.4  # C4: "dataset-mean Pearson r clearly below ~0.5 (e.g. r < 0.4) under translation or affine GT"
N_BOOT = 2000

RegisterFn = Callable[[Any, Any], Any]


# ---------------------------------------------------------------------------
# Array backends: numpy (matches reg_uncertainty_core exactly) and torch/CUDA (fast path)
# ---------------------------------------------------------------------------

class NumpyOps:
    """Uses reg_uncertainty_core directly: order-1 interpolation, mode='nearest' (edge clamp)."""
    name = "numpy"

    def asarray(self, x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def f64(self, x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def identity(self, shape: Sequence[int]) -> np.ndarray:
        return core.make_identity_grid(shape, normalized=True)

    def warp(self, vol: Any, phi: Any) -> np.ndarray:
        return core.warp_volume(vol, phi, order=1, mode="nearest")

    def compose(self, outer: Any, inner: Any) -> np.ndarray:
        return core.compose_field(outer, inner, order=1, mode="nearest")


class TorchOps:
    """grid_sample(align_corners=True, padding_mode='border', trilinear) == core's order-1 'nearest'
    on [0,1]^3 maps; channel k of a field indexes array axis k (grid_sample wants (x,y,z) = axes 2,1,0)."""
    name = "torch"

    def __init__(self, device: str = "cuda") -> None:
        import torch
        import torch.nn.functional as F
        self.torch, self.F, self.device = torch, F, device
        self._id: dict[tuple[int, ...], Any] = {}

    def asarray(self, x: Any) -> Any:
        return self.torch.as_tensor(np.asarray(x) if not isinstance(x, self.torch.Tensor) else x,
                                    dtype=self.torch.float32, device=self.device)

    def to_numpy(self, x: Any) -> np.ndarray:
        return x.detach().double().cpu().numpy() if isinstance(x, self.torch.Tensor) else np.asarray(x, np.float64)

    def f64(self, x: Any) -> Any:
        return x.double()

    def identity(self, shape: Sequence[int]) -> Any:
        key = tuple(int(s) for s in shape)
        if key not in self._id:
            self._id[key] = self.asarray(core.make_identity_grid(key, normalized=True))
        return self._id[key]

    def _sample(self, vol_cdhw: Any, phi: Any) -> Any:
        grid = (phi.flip(-1) * 2.0 - 1.0)[None]  # (1, D, H, W, 3), [-1, 1], (x, y, z) order
        return self.F.grid_sample(vol_cdhw[None], grid, mode="bilinear", padding_mode="border",
                                  align_corners=True)[0]

    def warp(self, vol: Any, phi: Any) -> Any:
        return self._sample(vol[None].float(), phi.float())[0]

    def compose(self, outer: Any, inner: Any) -> Any:
        disp = (outer.float() - self.identity(outer.shape[:3])).permute(3, 0, 1, 2)
        return inner.float() + self._sample(disp, inner.float()).permute(1, 2, 3, 0)


def translation_uncertainty(moving: Any, fixed: Any, register_fn: RegisterFn, ops: Any, *,
                            n_perturb: int = N_PERTURB, max_shift: float = PERTURB_MAX_SHIFT,
                            seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Streaming (Welford) twin of core.estimate_translation_uncertainty: same shifts, same
    tau / tau_inv, same warp and compose, same ddof=1 variance, without holding N fields in memory.
    Returns (u, mean_field) as float64 numpy arrays."""
    if n_perturb < 2:
        raise ValueError(f"sample covariance requires N >= 2 perturbations, got N={n_perturb}")
    shifts = core.sample_translation_perturbations(n_perturb, max_shift=max_shift, seed=seed)
    idg = ops.identity(tuple(fixed.shape))
    mean = m2 = None
    for k, s in enumerate(shifts, start=1):
        shift = ops.asarray(s)
        moving_perturbed = ops.warp(moving, idg + shift)  # tau = id + s
        phi = register_fn(moving_perturbed, fixed)
        g = ops.f64(ops.compose(phi, idg - shift))  # phi_perturbed o tau_inv
        if mean is None:
            mean, m2 = g * 0.0, g * 0.0
        delta = g - mean
        mean = mean + delta / k
        m2 = m2 + delta * (g - mean)
    var = m2 / (n_perturb - 1)
    return ops.to_numpy(var.sum(-1) ** 0.5), ops.to_numpy(mean)


# ---------------------------------------------------------------------------
# Data: NIfTI loading and uniGradICON preprocessing
# ---------------------------------------------------------------------------

def resample_to_grid(vol: np.ndarray, grid: int, order: int) -> np.ndarray:
    """Corner-aligned resampling to grid^3 (index 0 -> 0, index s-1 -> grid-1), as on [0,1]^3."""
    from scipy import ndimage
    coords = np.meshgrid(*[np.linspace(0.0, s - 1.0, grid) for s in vol.shape], indexing="ij")
    return ndimage.map_coordinates(np.asarray(vol, dtype=np.float32 if order else vol.dtype), coords,
                                   order=order, mode="nearest")


def preprocess_ct(hu: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """(image in [0,1] for uniGradICON, resampled HU) at grid^3."""
    hu_g = resample_to_grid(np.asarray(hu, dtype=np.float32), grid, order=1)
    lo, hi = HU_CLAMP
    img = (np.clip(hu_g, lo, hi) - lo) / (hi - lo)
    return img.astype(np.float32), hu_g.astype(np.float32)


def list_volumes(data_dir: pathlib.Path) -> list[tuple[pathlib.Path, pathlib.Path]]:
    images = sorted((data_dir / "imagesTr").glob("*.nii.gz"))
    pairs = []
    for img in images:
        lab = data_dir / "labelsTr" / img.name
        if not lab.is_file():
            c.die(f"no label for {img.name} in {data_dir / 'labelsTr'}")
        pairs.append((img, lab))
    return pairs


def sample_pairs(n_volumes: int, max_pairs: int, seed: int) -> list[tuple[int, int]]:
    """Deterministic ordered pairs (i, j), i != j: a seeded permutation of all of them, first max_pairs."""
    every = [(i, j) for i in range(n_volumes) for j in range(n_volumes) if i != j]
    order = np.random.default_rng(seed).permutation(len(every))
    return [every[k] for k in order[:max(0, max_pairs)]]


class VolumeCache:
    def __init__(self, vols: list[tuple[pathlib.Path, pathlib.Path]], grid: int, maxsize: int = 8) -> None:
        self.vols, self.grid, self.maxsize = vols, grid, maxsize
        self._cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def get(self, idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(image [0,1], HU, labels) at grid^3."""
        if idx not in self._cache:
            import nibabel as nib
            img_p, lab_p = self.vols[idx]
            img, hu = preprocess_ct(nib.load(str(img_p)).get_fdata(dtype=np.float32), self.grid)
            lab = resample_to_grid(np.asarray(nib.load(str(lab_p)).dataobj).astype(np.int16), self.grid, order=0)
            if len(self._cache) >= self.maxsize:
                self._cache.pop(next(iter(self._cache)))
            self._cache[idx] = (img, hu, lab)
        return self._cache[idx]


# ---------------------------------------------------------------------------
# GT builders, registration backends
# ---------------------------------------------------------------------------

def build_synthetic_gt(kind: str, shape: Sequence[int], rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    if kind == "translation":
        s = rng.uniform(-TRANSLATION_MAX, TRANSLATION_MAX, size=3)
        return core.build_translation_gt(shape, s), {"shift": s.tolist()}
    if kind == "affine":
        mat = np.eye(3) + rng.uniform(-AFFINE_LINEAR_MAX, AFFINE_LINEAR_MAX, size=(3, 3))
        t = rng.uniform(-AFFINE_TRANSLATION_MAX, AFFINE_TRANSLATION_MAX, size=3)
        return core.build_affine_gt(shape, mat, t), {"linear": mat.tolist(), "translation": t.tolist()}
    if kind == "bspline":
        bseed = int(rng.integers(0, 2**31 - 1))
        return (core.build_bspline_gt(shape, control_grid_shape=BSPLINE_CONTROL, max_disp=BSPLINE_MAX_DISP, seed=bseed),
                {"control_grid": list(BSPLINE_CONTROL), "max_disp": BSPLINE_MAX_DISP, "seed": bseed})
    raise ValueError(f"not a synthetic GT type: {kind!r}")


def make_ants_gt_fn(workdir: pathlib.Path) -> Callable[[np.ndarray, np.ndarray, int], np.ndarray]:
    """antspyx SyN between two preprocessed volumes on the grid^3 lattice (spacing 1, origin 0,
    identity direction, so physical displacement == voxel displacement along array axes).
    Returns phi on [0,1]^3 with ants_moving(phi(x)) ~ ants_fixed(x). Raises ImportError without antspyx."""
    import ants  # type: ignore

    def fn(ants_fixed: np.ndarray, ants_moving: np.ndarray, seed: int) -> np.ndarray:
        workdir.mkdir(parents=True, exist_ok=True)
        f = ants.from_numpy(np.ascontiguousarray(ants_fixed, dtype=np.float32))
        m = ants.from_numpy(np.ascontiguousarray(ants_moving, dtype=np.float32))
        reg = ants.registration(fixed=f, moving=m, type_of_transform="SyN", random_seed=seed,
                                outprefix=str(workdir / "syn_"))
        comp = ants.apply_transforms(fixed=f, moving=m, transformlist=reg["fwdtransforms"],
                                     compose=str(workdir / "comp_"))
        disp = np.asarray(ants.image_read(comp).numpy(), dtype=np.float64)  # (D, H, W, 3) voxels
        shape = ants_fixed.shape
        if disp.shape != (*shape, 3):
            raise ValueError(f"ANTs composite field shape {disp.shape} != {(*shape, 3)}")
        return core.make_identity_grid(shape) + disp / np.array([s - 1.0 for s in shape])
    return fn


def make_unigradicon_register(device: str = "cuda") -> RegisterFn:
    """uniGradICON (uncbiag/uniGradICON @7678cebe39) in the core convention: fixed(phi(x)) ~ moving(x).
    Accepts torch tensors (returns a torch (D,H,W,3) field) or numpy arrays (returns numpy)."""
    import torch
    from unigradicon import get_unigradicon  # type: ignore

    net = get_unigradicon()
    net.to(device)
    net.eval()

    def register(moving: Any, fixed: Any) -> Any:
        a = torch.as_tensor(fixed, dtype=torch.float32, device=device)[None, None]  # image_A = fixed
        b = torch.as_tensor(moving, dtype=torch.float32, device=device)[None, None]  # image_B = moving
        with torch.no_grad():
            net(a, b)
            phi = net.phi_AB_vectorfield[0].permute(1, 2, 3, 0).float()  # A(phi_AB(x)) ~ B(x)
        return phi if isinstance(moving, torch.Tensor) else phi.double().cpu().numpy()
    return register


def convention_check(register_fn: RegisterFn, ops: Any, fixed_img: np.ndarray, body: np.ndarray) -> dict:
    """Known translation in, predicted displacement out: cosine of the mean displacements in the body ROI."""
    shape = fixed_img.shape
    phi_gt = core.build_translation_gt(shape, CONVENTION_SHIFT)
    moving = core.warp_volume(fixed_img, phi_gt, order=1, mode="nearest")
    phi = ops.to_numpy(register_fn(ops.asarray(moving), ops.asarray(fixed_img)))
    m = body if body.sum() >= 2 else np.ones(shape, bool)
    pred = (phi - core.make_identity_grid(shape))[m].mean(axis=0)
    gt = np.asarray(CONVENTION_SHIFT)
    cos = float(pred @ gt / (np.linalg.norm(pred) * np.linalg.norm(gt) + 1e-12))
    return {"gt_shift": gt.tolist(), "pred_mean_disp": pred.tolist(), "cosine": cos, "ok": cos > 0.5}


# ---------------------------------------------------------------------------
# Statistics and outputs
# ---------------------------------------------------------------------------

def bootstrap_mean_ci(vals: Sequence[float], n_boot: int = N_BOOT, seed: int = SEED,
                      alpha: float = 0.05) -> dict:
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(v.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(v.size)}


def summarize(rows: list[dict], gt_types: Sequence[str], n_boot: int, seed: int) -> dict:
    out: dict = {}
    for gt in gt_types:
        out[gt] = {}
        for roi in ROIS:
            sel = [r for r in rows if r["gt_type"] == gt and r["roi"] == roi]
            ok = [r for r in sel if r["status"] == "ok"]
            rs = [float(r["pearson_r"]) for r in ok]
            out[gt][roi] = {
                "pearson_r": bootstrap_mean_ci(rs, n_boot=n_boot, seed=seed),
                "n_pairs": len(sel), "n_failed": len(sel) - len(ok),
                "failed_pairs": [r["pair_index"] for r in sel if r["status"] != "ok"],
                "frac_r_positive": (sum(x > 0 for x in rs) / len(rs)) if rs else None,
                "mean_aurc": float(np.mean([r["aurc"] for r in ok])) if ok else None,
                "mean_error": float(np.mean([r["mean_error"] for r in ok])) if ok else None,
                "frac_aurc_below_mean": (sum(bool(r["aurc_below_mean"]) for r in ok) / len(ok)) if ok else None,
            }
    return out


def decide_verdict(summary: dict, gt_types: Sequence[str], tol_r: float | None) -> tuple[str, list[str]]:
    """C4 falsification: mean r < 0.4 under translation or affine GT (primary ROI), or a non-positive
    mean r in any setting, or mean AURC not below mean error in any setting. 'verified' needs all
    four GT types and |r - paper| <= tol_r on the primary ROI; otherwise 'inconclusive'."""
    reasons: list[str] = []
    for gt in gt_types:
        for roi in ROIS:
            s = summary[gt][roi]
            r = s["pearson_r"]["mean"]
            if r is None:
                continue
            if roi == PRIMARY_ROI and gt in ("translation", "affine") and r < FALSIFY_R:
                reasons.append(f"{gt}/{roi}: mean r {r:.3f} < {FALSIFY_R}")
            if r <= 0:
                reasons.append(f"{gt}/{roi}: mean r {r:.3f} <= 0")
            if s["mean_aurc"] is not None and s["mean_aurc"] >= s["mean_error"]:
                reasons.append(f"{gt}/{roi}: mean AURC {s['mean_aurc']:.4g} >= mean error {s['mean_error']:.4g}")
    if reasons:
        return "falsified", reasons
    complete = all(g in gt_types and summary[g][PRIMARY_ROI]["pearson_r"]["mean"] is not None for g in GT_TYPES)
    if tol_r is not None and complete and all(
            abs(summary[g][PRIMARY_ROI]["pearson_r"]["mean"] - PAPER[GT_PAPER_KEY[g]]) <= tol_r for g in GT_TYPES):
        return "verified", []
    return "inconclusive", []


CSV_FIELDS = ["pair_index", "moving_idx", "fixed_idx", "moving_name", "fixed_name", "gt_type", "roi", "status",
              "error", "pearson_r", "aurc", "mean_error", "oracle_aurc", "e_aurc", "aurc_below_mean",
              "n_voxels", "mean_u", "gt_params", "seconds"]


def run_core(data_dir: pathlib.Path, *, max_pairs: int = 120, n_perturb: int = N_PERTURB,
             gt_types: Sequence[str] = GT_TYPES, seed: int = SEED, grid: int = GRID,
             register_fn: RegisterFn | None = None, ops: Any = None,
             ants_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray] | None = None,
             max_shift: float = PERTURB_MAX_SHIFT, n_boot: int = N_BOOT, tol_r: float | None = None,
             scale_reduction: str = "none", command: str = "") -> dict:
    """Per-pair loop; writes per_pair_metrics.csv, summary_reg_uncertainty.json and the verdict file.

    register_fn / ops / ants_fn are injectable (tests use a numpy translation-equivariant
    register on tiny NIfTI volumes); by default uniGradICON on CUDA with the torch backend.
    """
    gt_types = [g for g in gt_types]
    bad = [g for g in gt_types if g not in GT_TYPES]
    if bad:
        c.die(f"unknown --gt-types {bad}; choose from {list(GT_TYPES)}")
    if register_fn is None:
        ops = ops or TorchOps("cuda")
        register_fn = make_unigradicon_register("cuda")
    ops = ops or NumpyOps()
    ants_error = None
    if "ants" in gt_types and ants_fn is None:
        try:
            ants_fn = make_ants_gt_fn(c.RESULTS / "ants_work")
        except Exception as exc:  # noqa: BLE001 - report, keep the other GT types running
            ants_error = f"antspyx unavailable: {type(exc).__name__}: {exc}"
            print(f"WARNING: {ants_error}; 'ants' GT rows are recorded as failed.", file=sys.stderr)

    vols = list_volumes(data_dir)
    if len(vols) < 2:
        c.die(f"{data_dir}/imagesTr needs >= 2 volumes, found {len(vols)}")
    cache = VolumeCache(vols, grid)
    pairs = sample_pairs(len(vols), max_pairs, seed)
    shape = (grid, grid, grid)

    first_img, first_hu, _ = cache.get(pairs[0][1])
    conv = convention_check(register_fn, ops, first_img, core.body_hu_mask(first_hu, hu_threshold=BODY_HU_THRESHOLD))
    print(f"convention check: {conv}")
    if not conv["ok"]:
        c.die(f"register_fn convention check failed (cosine {conv['cosine']:.3f}): predicted displacement does "
              "not follow a known translation; fix the field convention before spending GPU time.")

    rows: list[dict] = []
    for p_idx, (i, j) in enumerate(pairs):
        fixed_img, fixed_hu, fixed_lab = cache.get(j)
        for g_idx, gt in enumerate(gt_types):
            t0 = time.time()
            base = {"pair_index": p_idx, "moving_idx": i, "fixed_idx": j, "moving_name": vols[i][0].name,
                    "fixed_name": vols[j][0].name, "gt_type": gt}
            try:
                if gt == "ants":
                    if ants_fn is None:
                        raise RuntimeError(ants_error or "no ANTs backend")
                    src_img = cache.get(i)[0]
                    phi_gt = ants_fn(src_img, fixed_img, seed)  # fixed_img(phi_gt(x)) ~ src_img(x)
                    params = {"ants": "SyN", "jacobian": core.check_jacobian_determinant(phi_gt)}
                else:
                    phi_gt, params = build_synthetic_gt(gt, shape, np.random.default_rng([seed, p_idx, g_idx]))
                moving = core.warp_volume(fixed_img, phi_gt, order=1, mode="nearest")
                masks = {
                    "organ_union": core.organ_union_mask(
                        np.rint(core.warp_volume(fixed_lab.astype(np.float64), phi_gt, order=0)).astype(np.int16)),
                    "body_hu": core.body_hu_mask(core.warp_volume(fixed_hu, phi_gt, order=1),
                                                 hu_threshold=BODY_HU_THRESHOLD),
                }
                mov_t, fix_t = ops.asarray(moving), ops.asarray(fixed_img)
                phi_pred = ops.to_numpy(register_fn(mov_t, fix_t))
                u, _mean = translation_uncertainty(mov_t, fix_t, register_fn, ops, n_perturb=n_perturb,
                                                   max_shift=max_shift, seed=seed)
                err = core.voxelwise_l2_error(phi_pred, phi_gt, spacing=[grid - 1.0] * 3)  # grid voxels
                for roi in ROIS:
                    row = {**base, "roi": roi, "gt_params": json.dumps(params), "seconds": round(time.time() - t0, 2)}
                    try:
                        au = core.compute_aurc(u, err, mask=masks[roi])
                        row.update({"status": "ok", "error": "",
                                    "pearson_r": core.masked_pearson_r(u, err, mask=masks[roi]),
                                    "mean_u": float(u[masks[roi]].mean()),
                                    **{k: au[k] for k in ("aurc", "mean_error", "oracle_aurc", "e_aurc",
                                                          "aurc_below_mean", "n_voxels")}})
                    except ValueError as exc:
                        row.update({"status": "failed", "error": str(exc)})
                    rows.append(row)
            except Exception as exc:  # noqa: BLE001 - C4: failed pairs stay in and are listed
                for roi in ROIS:
                    rows.append({**base, "roi": roi, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                 "seconds": round(time.time() - t0, 2)})
            print(f"pair {p_idx + 1}/{len(pairs)} ({i}->{j}) gt={gt} "
                  f"r={[r.get('pearson_r') for r in rows[-2:]]} {time.time() - t0:.1f}s", flush=True)

    c.RESULTS.mkdir(parents=True, exist_ok=True)
    c.LOGS.mkdir(parents=True, exist_ok=True)
    with open(c.RESULTS / "per_pair_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    per_gt = summarize(rows, gt_types, n_boot, seed)
    verdict, reasons = decide_verdict(per_gt, gt_types, tol_r)
    summary = {
        "paper": "2509.23355", "dataset": "Learn2Reg AbdomenCTCT", "n_volumes": len(vols),
        "n_pairs": len(pairs), "pairs": pairs, "gt_types": gt_types, "rois": list(ROIS),
        "primary_roi": PRIMARY_ROI, "n_perturb": n_perturb, "max_shift": max_shift, "seed": seed,
        "grid": grid, "backend": ops.name, "n_boot": n_boot, "error_units": "voxels of the grid^3 lattice",
        "convention_check": conv, "ants_error": ants_error, "paper_reference": PAPER,
        "gt_ranges": {"translation_max": TRANSLATION_MAX, "affine_linear_max": AFFINE_LINEAR_MAX,
                      "affine_translation_max": AFFINE_TRANSLATION_MAX, "bspline_control": list(BSPLINE_CONTROL),
                      "bspline_max_disp": BSPLINE_MAX_DISP},
        "per_gt": per_gt, "verdict": verdict, "falsification_reasons": reasons, "tol_r": tol_r,
    }
    (c.RESULTS / "summary_reg_uncertainty.json").write_text(json.dumps(summary, indent=2, default=str))

    def r_txt(g: str) -> str:
        s = per_gt[g][PRIMARY_ROI]["pearson_r"]
        return (f"{g} r={s['mean']:.3f} [{s['ci_low']:.3f}, {s['ci_high']:.3f}]" if s["mean"] is not None
                else f"{g} r=n/a")
    n_failed = sum(per_gt[g][roi]["n_failed"] for g in gt_types for roi in ROIS)
    c.write_verdict(
        "reg-uncertainty", 4, "2509.23355",
        "; ".join(f"{k} r={v}" for k, v in PAPER.items()) + " (Fig. 5 p.7)",
        "; ".join(r_txt(g) for g in gt_types) + f" ({PRIMARY_ROI} ROI, mean over pairs, 95% bootstrap CI)",
        verdict, scale_reduction, command,
        f"Pairs: {len(pairs)} (failed pair x GT x ROI rows: {n_failed}, listed in summary). "
        f"Sensitivity ROI body_hu: " + "; ".join(
            f"{g} r={per_gt[g]['body_hu']['pearson_r']['mean']}" for g in gt_types) + ". "
        f"Falsification reasons: {reasons or 'none'}. ANTs: {ants_error or 'ok'}. "
        f"verified needs all 4 GT types and --tol-r (given: {tol_r}).")
    print(f"core finished: verdict={verdict} rows={len(rows)}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="unzipped Learn2Reg AbdomenCTCT folder (imagesTr/, labelsTr/)")
    ap.add_argument("--scale-reduction", required=True)
    ap.add_argument("--max-pairs", type=int, default=120, help="ordered (i, j) pairs sampled with --seed")
    ap.add_argument("--n-perturb", type=int, default=N_PERTURB, help="translation perturbations per registration")
    ap.add_argument("--gt-types", default=",".join(GT_TYPES), help=f"comma list from {','.join(GT_TYPES)}")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tol-r", type=float, default=None,
                    help="tolerance on mean r vs Fig. 5 for 'verified' (none given -> at best inconclusive)")
    a = ap.parse_args()
    gt_types = [g.strip() for g in a.gt_types.split(",") if g.strip()]
    bad = [g for g in gt_types if g not in GT_TYPES]
    if bad or not gt_types:
        c.die(f"--gt-types {a.gt_types!r}: choose from {list(GT_TYPES)}")

    c.require_cuda(4)  # PLAN: peak ~2.7 GB VRAM
    c.run([sys.executable, "-m", "pytest", "-q", str(c.ROOT / "tests" / "test_equivariance.py"),
           str(c.ROOT / "tests" / "test_equivariance_full.py")], "reg_uncertainty_unit_test")
    data = pathlib.Path(a.data_dir)
    images = sorted((data / "imagesTr").glob("*.nii.gz")) if (data / "imagesTr").is_dir() else []
    if len(images) < EXPECTED_VOLUMES:
        c.die(f"{data}/imagesTr has {len(images)} volumes, expected {EXPECTED_VOLUMES} (Learn2Reg Abdomen CT-CT, CC BY 4.0). "
              "PLAN: layout unverified until first run.")
    if not (data / "labelsTr").is_dir():
        c.die(f"{data}/labelsTr missing (needed for the 13-organ ROI).")
    c.freeze_versions("reg_uncertainty")
    run_core(data, max_pairs=a.max_pairs, n_perturb=a.n_perturb, gt_types=gt_types, seed=a.seed,
             tol_r=a.tol_r, scale_reduction=a.scale_reduction, command=" ".join(sys.argv))


if __name__ == "__main__":
    main()
