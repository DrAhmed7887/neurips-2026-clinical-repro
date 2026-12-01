"""Clean-room Paper 4 registration uncertainty core (arXiv:2509.23355v2).

Scope: Learn2Reg Abdomen CT-CT (`AbdomenCTCT`, CC BY 4.0) ONLY.
Provides:
1. Coordinate-frame helpers (`[0, 1]^3` normalized grids <-> voxel <-> world mm).
2. Field composition `compose_field(outer, inner)`, volume warping, fixed-point
   inversion, and 3x3 Jacobian determinant checks.
3. Translation-perturbation equivariance uncertainty estimator `u = sqrt(trace S)`
   over `N` random shifts (default `N=50`, `seed=42`).
4. Synthetic GT builders (translation, affine, 3D cubic B-spline) and a clean
   ANTs SyN CLI wrapper interface.
5. Dual ROI mask helpers (organ union from `labelsTr` + HU-thresholded body
   mask), voxel-wise Pearson `r`, and AURC (Area Under Risk-Coverage Curve).
"""
from __future__ import annotations

import dataclasses
import pathlib
import shutil
import subprocess
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import ndimage

DEFAULT_SEED = 42
DEFAULT_N_PERTURB = 50
ABDOMEN_ORGAN_LABELS = tuple(range(1, 14))  # 13 abdominal organs in AbdomenCTCT

RegisterFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# 1. Coordinate-frame helpers ([0, 1]^3 normalized <-> voxel <-> world mm)
# ---------------------------------------------------------------------------

def make_identity_grid(
    shape: Sequence[int],
    *,
    normalized: bool = True,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float64,
) -> np.ndarray:
    """Create a 3D coordinate grid of shape `(D, H, W, 3)` with `indexing='ij'`.

    When `normalized=True`, axis `k` spans `np.linspace(0.0, 1.0, shape[k])`
    (matching `icon_registration` / `uniGradICON` `[0, 1]^3` maps). When
    `normalized=False`, axis `k` spans voxel indices `0 .. shape[k] - 1`.
    """
    if len(shape) != 3 or any(int(s) < 2 for s in shape):
        raise ValueError(f"shape must be a 3-tuple with each dim >= 2, got {shape!r}")
    axes = [
        np.linspace(0.0, 1.0, int(s), dtype=dtype)
        if normalized
        else np.arange(int(s), dtype=dtype)
        for s in shape
    ]
    xx, yy, zz = np.meshgrid(*axes, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1)


def norm_to_voxel(coords_norm: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Convert `[0, 1]^3` normalized coordinates `(..., 3)` to voxel indices."""
    arr = np.asarray(coords_norm, dtype=np.float64)
    if arr.shape[-1] != 3 or len(shape) != 3:
        raise ValueError(f"expected (..., 3) coords and 3D shape, got {arr.shape} and {shape}")
    scale = np.array([float(s - 1) for s in shape], dtype=np.float64)
    return arr * scale


def voxel_to_norm(coords_vox: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Convert voxel index coordinates `(..., 3)` to `[0, 1]^3` normalized coords."""
    arr = np.asarray(coords_vox, dtype=np.float64)
    if arr.shape[-1] != 3 or len(shape) != 3:
        raise ValueError(f"expected (..., 3) coords and 3D shape, got {arr.shape} and {shape}")
    if any(int(s) < 2 for s in shape):
        raise ValueError(f"each shape dimension must be >= 2, got {shape}")
    scale = np.array([float(s - 1) for s in shape], dtype=np.float64)
    return arr / scale


def voxel_to_world(coords_vox: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map voxel coordinates `(..., 3)` to world millimetres via 4x4 affine."""
    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4):
        raise ValueError(f"affine must be (4, 4), got {aff.shape}")
    pts = np.asarray(coords_vox, dtype=np.float64)
    return pts @ aff[:3, :3].T + aff[:3, 3]


def world_to_voxel(coords_world: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Map world millimetre coordinates `(..., 3)` to voxel indices via 4x4 affine."""
    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4):
        raise ValueError(f"affine must be (4, 4), got {aff.shape}")
    inv_aff = np.linalg.inv(aff)
    pts = np.asarray(coords_world, dtype=np.float64)
    return pts @ inv_aff[:3, :3].T + inv_aff[:3, 3]


def norm_to_world(
    coords_norm: np.ndarray, shape: Sequence[int], affine: np.ndarray
) -> np.ndarray:
    """Map `[0, 1]^3` normalized coordinates directly to world millimetres."""
    return voxel_to_world(norm_to_voxel(coords_norm, shape), affine)


def world_to_norm(
    coords_world: np.ndarray, shape: Sequence[int], affine: np.ndarray
) -> np.ndarray:
    """Map world millimetre coordinates directly to `[0, 1]^3` normalized coords."""
    return voxel_to_norm(world_to_voxel(coords_world, affine), shape)


# ---------------------------------------------------------------------------
# 2. Field composition, volume warping, inversion, and Jacobian determinant
# ---------------------------------------------------------------------------

def _validate_field(field: np.ndarray, name: str = "field") -> np.ndarray:
    arr = np.asarray(field, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (D, H, W, 3), got {arr.shape}")
    return arr


def compose_field(
    outer: np.ndarray,
    inner: np.ndarray,
    *,
    order: int = 1,
    mode: str = "nearest",
) -> np.ndarray:
    """Compute `(outer o inner)(x) = outer(inner(x))` on `[0, 1]^3` maps.

    Interpolates the *displacement* `u_outer = outer - id` at `inner(x)` and
    adds `inner(x)` back, which matches `map_coordinates(outer, inner)` inside
    `[0, 1]^3` for linear/trilinear interpolation while preserving exact
    affine/translation behavior near boundaries instead of clamping `id`.
    """
    outer_arr = _validate_field(outer, "outer")
    inner_arr = _validate_field(inner, "inner")
    if outer_arr.shape != inner_arr.shape:
        raise ValueError(
            f"outer shape {outer_arr.shape} != inner shape {inner_arr.shape}"
        )

    shape = outer_arr.shape[:3]
    id_grid = make_identity_grid(shape, normalized=True, dtype=np.float64)
    disp_outer = outer_arr - id_grid
    inner_vox = norm_to_voxel(inner_arr, shape)
    sample_coords = [inner_vox[..., 0], inner_vox[..., 1], inner_vox[..., 2]]

    interp_disp = np.empty_like(inner_arr)
    for c in range(3):
        interp_disp[..., c] = ndimage.map_coordinates(
            disp_outer[..., c],
            sample_coords,
            order=order,
            mode=mode,
            cval=0.0,
        )
    return inner_arr + interp_disp


def warp_volume(
    volume: np.ndarray,
    phi_norm: np.ndarray,
    *,
    order: int = 1,
    mode: str = "nearest",
    cval: float = 0.0,
) -> np.ndarray:
    """Resample 3D scalar volume `V` at `[0, 1]^3` field `phi_norm`: `V(phi(x))`."""
    vol = np.asarray(volume, dtype=np.float64)
    phi = _validate_field(phi_norm, "phi_norm")
    if vol.ndim != 3 or vol.shape != phi.shape[:3]:
        raise ValueError(f"volume shape {vol.shape} incompatible with phi {phi.shape}")

    vox = norm_to_voxel(phi, vol.shape)
    return ndimage.map_coordinates(
        vol,
        [vox[..., 0], vox[..., 1], vox[..., 2]],
        order=order,
        mode=mode,
        cval=cval,
    )


def invert_field_fixed_point(
    phi_norm: np.ndarray,
    *,
    n_iter: int = 30,
    tol: float = 1e-7,
    order: int = 1,
) -> np.ndarray:
    """Invert a smooth `[0, 1]^3` diffeomorphism via fixed-point iteration."""
    phi = _validate_field(phi_norm, "phi_norm")
    id_grid = make_identity_grid(phi.shape[:3], normalized=True, dtype=np.float64)
    psi = id_grid - (phi - id_grid)
    for _ in range(n_iter):
        residual = id_grid - compose_field(phi, psi, order=order, mode="nearest")
        psi = psi + residual
        if float(np.max(np.abs(residual))) < tol:
            break
    return psi


def jacobian_determinant(phi: np.ndarray, *, normalized: bool = True) -> np.ndarray:
    """Compute the 3x3 Jacobian determinant `det(d phi / d x)` at every voxel."""
    arr = _validate_field(phi, "phi")
    shape = arr.shape[:3]
    spacings = (
        [1.0 / float(s - 1) for s in shape]
        if normalized
        else [1.0, 1.0, 1.0]
    )

    # J[i, j] = d(phi_i) / d(x_j)
    jac = np.empty((*shape, 3, 3), dtype=np.float64)
    for i in range(3):
        grads = np.gradient(arr[..., i], *spacings, edge_order=1)
        for j in range(3):
            jac[..., i, j] = grads[j]

    return np.linalg.det(jac)


def check_jacobian_determinant(
    phi: np.ndarray,
    *,
    normalized: bool = True,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize Jacobian determinant statistics and folding fraction."""
    det = jacobian_determinant(phi, normalized=normalized)
    vals = det[np.asarray(mask, dtype=bool)] if mask is not None else det.ravel()
    if vals.size == 0:
        raise ValueError("mask selects zero voxels")
    nonpos = int(np.sum(vals <= 0.0))
    return {
        "min_det": float(np.min(vals)),
        "max_det": float(np.max(vals)),
        "mean_det": float(np.mean(vals)),
        "nonpositive_count": nonpos,
        "nonpositive_fraction": float(nonpos / vals.size),
        "is_diffeomorphic": bool(np.min(vals) > 0.0),
    }


# ---------------------------------------------------------------------------
# 3. Equivariance perturbations & u = sqrt(trace S)
# ---------------------------------------------------------------------------

def sample_translation_perturbations(
    n: int = DEFAULT_N_PERTURB,
    *,
    max_shift: float = 0.01,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Sample `n` 3D normalized translations uniformly in `[-max_shift, max_shift]^3`."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if max_shift < 0.0:
        raise ValueError(f"max_shift must be >= 0, got {max_shift}")
    rng = np.random.default_rng(seed)
    return rng.uniform(-float(max_shift), float(max_shift), size=(int(n), 3))


def translation_field(
    shape: Sequence[int],
    shift_norm: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(tau, tau_inv)` `[0, 1]^3` fields for translation by `shift_norm`."""
    shift = np.asarray(shift_norm, dtype=np.float64)
    if shift.shape != (3,):
        raise ValueError(f"shift_norm must have length 3, got {shift.shape}")
    id_grid = make_identity_grid(shape, normalized=True, dtype=np.float64)
    return id_grid + shift, id_grid - shift


def uncertainty_from_fields(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute `u = sqrt(trace S)` and mean field over `(N, D, H, W, 3)` composed fields."""
    arr = np.asarray(fields, dtype=np.float64)
    if arr.ndim != 5 or arr.shape[-1] != 3:
        raise ValueError(f"fields must have shape (N, D, H, W, 3), got {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError(
            f"sample covariance requires N >= 2 perturbations, got N={arr.shape[0]}"
        )
    mean_field = np.mean(arr, axis=0)
    var = np.var(arr, axis=0, ddof=1)  # diagonal of S: (D, H, W, 3)
    u = np.sqrt(np.sum(var, axis=-1))  # sqrt(trace(S))
    return u, mean_field


def estimate_translation_uncertainty(
    moving_vol: np.ndarray,
    fixed_vol: np.ndarray,
    register_fn: RegisterFn,
    *,
    n_perturb: int = DEFAULT_N_PERTURB,
    max_shift: float = 0.01,
    seed: int = DEFAULT_SEED,
    warp_order: int = 1,
    compose_order: int = 1,
) -> dict[str, Any]:
    """Estimate voxel-wise uncertainty `u = sqrt(trace S)` via `N` translation shifts."""
    moving = np.asarray(moving_vol, dtype=np.float64)
    fixed = np.asarray(fixed_vol, dtype=np.float64)
    if moving.shape != fixed.shape or moving.ndim != 3:
        raise ValueError(f"moving/fixed must be matching 3D volumes, got {moving.shape} vs {fixed.shape}")

    shifts = sample_translation_perturbations(n_perturb, max_shift=max_shift, seed=seed)
    composed: list[np.ndarray] = []
    for shift in shifts:
        tau, tau_inv = translation_field(moving.shape, shift)
        moving_perturbed = warp_volume(moving, tau, order=warp_order, mode="nearest")
        phi_perturbed = register_fn(moving_perturbed, fixed)
        g_n = compose_field(phi_perturbed, tau_inv, order=compose_order, mode="nearest")
        composed.append(g_n)

    stacked = np.stack(composed, axis=0)
    u, mean_field = uncertainty_from_fields(stacked)
    return {
        "uncertainty": u,
        "mean_field": mean_field,
        "composed_fields": stacked,
        "perturbations": shifts,
        "n_perturb": int(n_perturb),
        "max_shift": float(max_shift),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 4. Synthetic GT builders & ANTs SyN CLI wrapper
# ---------------------------------------------------------------------------

def build_translation_gt(
    shape: Sequence[int],
    shift_norm: Sequence[float],
) -> np.ndarray:
    """Build a synthetic pure-translation `[0, 1]^3` ground-truth field."""
    tau, _ = translation_field(shape, shift_norm)
    return tau


def build_affine_gt(
    shape: Sequence[int],
    linear_matrix: np.ndarray,
    translation_norm: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    center: Sequence[float] = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """Build a synthetic affine `[0, 1]^3` field: `c + A(x - c) + t`."""
    mat = np.asarray(linear_matrix, dtype=np.float64)
    if mat.shape != (3, 3):
        raise ValueError(f"linear_matrix must be (3, 3), got {mat.shape}")
    t = np.asarray(translation_norm, dtype=np.float64)
    c = np.asarray(center, dtype=np.float64)
    if t.shape != (3,) or c.shape != (3,):
        raise ValueError("translation_norm and center must have length 3")

    id_grid = make_identity_grid(shape, normalized=True, dtype=np.float64)
    return c + (id_grid - c) @ mat.T + t


def _cubic_bspline_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniform cubic B-spline basis weights for fractional coordinate `t in [0, 1)`."""
    omt = 1.0 - t
    w0 = (omt ** 3) / 6.0
    w1 = (3.0 * t ** 3 - 6.0 * t ** 2 + 4.0) / 6.0
    w2 = (-3.0 * t ** 3 + 3.0 * t ** 2 + 3.0 * t + 1.0) / 6.0
    w3 = (t ** 3) / 6.0
    return w0, w1, w2, w3


def build_bspline_gt(
    shape: Sequence[int],
    *,
    control_grid_shape: Sequence[int] = (5, 5, 5),
    control_displacements: np.ndarray | None = None,
    max_disp: float = 0.03,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Build a `C^2`-smooth 3D uniform cubic B-spline `[0, 1]^3` warp field.

    If `control_displacements` is provided, it must have shape
    `(*control_grid_shape, 3)`. Otherwise random displacements in
    `[-max_disp, max_disp]` are sampled with `seed`.
    """
    if len(control_grid_shape) != 3 or any(int(k) < 4 for k in control_grid_shape):
        raise ValueError(
            f"control_grid_shape must be 3 ints >= 4, got {control_grid_shape!r}"
        )
    k_shape = tuple(int(k) for k in control_grid_shape)
    if control_displacements is None:
        rng = np.random.default_rng(seed)
        ctrl = rng.uniform(-float(max_disp), float(max_disp), size=(*k_shape, 3))
    else:
        ctrl = np.asarray(control_displacements, dtype=np.float64)
        if ctrl.shape != (*k_shape, 3):
            raise ValueError(
                f"control_displacements shape {ctrl.shape} != {(*k_shape, 3)}"
            )

    # Pad control lattice by 1 on low end and 2 on high end (clamped border)
    # so [0, 1]^3 spans k_shape - 3 interior intervals cleanly.
    # Actually: map x_d in [0, 1] -> u_d = x_d * (K_d - 3), index i_d = floor(u_d),
    # accessing control indices i_d + {0, 1, 2, 3} in [0, K_d - 1].
    # At x_d = 1.0, clamp i_d = K_d - 4, t_d = 1.0 -> weights evaluate cleanly!
    id_grid = make_identity_grid(shape, normalized=True, dtype=np.float64)
    axis_weights: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = []
    for d in range(3):
        n_intervals = k_shape[d] - 3
        coords_1d = np.linspace(0.0, float(n_intervals), int(shape[d]), dtype=np.float64)
        idx0 = np.minimum(np.floor(coords_1d).astype(np.int64), n_intervals - 1)
        t = coords_1d - idx0
        axis_weights.append((idx0, _cubic_bspline_weights(t)))

    disp = np.zeros((*shape, 3), dtype=np.float64)
    i0, wx = axis_weights[0]
    j0, wy = axis_weights[1]
    k0, wz = axis_weights[2]

    for a in range(4):
        wa = wx[a][:, None, None, None]
        ia = i0 + a
        for b in range(4):
            wb = wy[b][None, :, None, None]
            jb = j0 + b
            wab = wa * wb
            for c in range(4):
                wc = wz[c][None, None, :, None]
                kc = k0 + c
                disp += (wab * wc) * ctrl[np.ix_(ia, jb, kc)]

    return id_grid + disp


@dataclasses.dataclass(frozen=True)
class AntsSynConfig:
    """Configuration for ANTs SyN real-deformation reference GT (Abdomen CT)."""

    dimensionality: int = 3
    syn_step: float = 0.1
    update_field_sigma: float = 3.0
    total_field_sigma: float = 0.0
    iterations: str = "100x70x50x20"
    shrink_factors: str = "8x4x2x1"
    smoothing_sigmas: str = "3x2x1x0vox"
    metric_bins: int = 32
    seed: int = DEFAULT_SEED
    ants_bin: str = "antsRegistration"


def build_ants_syn_command(
    fixed_path: str | pathlib.Path,
    moving_path: str | pathlib.Path,
    out_prefix: str | pathlib.Path,
    config: AntsSynConfig = AntsSynConfig(),
) -> list[str]:
    """Build a deterministic `antsRegistration` SyN CLI invocation (no shell)."""
    fixed = str(fixed_path)
    moving = str(moving_path)
    prefix = str(out_prefix)
    return [
        config.ants_bin,
        "--dimensionality", str(config.dimensionality),
        "--float", "0",
        "--output", f"[{prefix},{prefix}Warped.nii.gz,{prefix}InverseWarped.nii.gz]",
        "--interpolation", "Linear",
        "--use-histogram-matching", "1",
        "--winsorize-image-intensities", "[0.005,0.995]",
        "--initial-moving-transform", f"[{fixed},{moving},1]",
        "--transform", "Rigid[0.1]",
        "--metric", f"MI[{fixed},{moving},1,{config.metric_bins},Regular,0.25]",
        "--convergence", "[1000x500x250x100,1e-6,10]",
        "--shrink-factors", config.shrink_factors,
        "--smoothing-sigmas", config.smoothing_sigmas,
        "--transform", "Affine[0.1]",
        "--metric", f"MI[{fixed},{moving},1,{config.metric_bins},Regular,0.25]",
        "--convergence", "[1000x500x250x100,1e-6,10]",
        "--shrink-factors", config.shrink_factors,
        "--smoothing-sigmas", config.smoothing_sigmas,
        "--transform",
        f"SyN[{config.syn_step},{config.update_field_sigma},{config.total_field_sigma}]",
        "--metric", f"CC[{fixed},{moving},1,4]",
        "--convergence", f"[{config.iterations},1e-6,10]",
        "--shrink-factors", config.shrink_factors,
        "--smoothing-sigmas", config.smoothing_sigmas,
        "--random-seed", str(config.seed),
    ]


def run_ants_syn(
    fixed_path: str | pathlib.Path,
    moving_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    *,
    config: AntsSynConfig = AntsSynConfig(),
    runner: Callable[..., Any] = subprocess.run,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run the ANTs SyN CLI wrapper."""
    out_root = pathlib.Path(out_dir)
    out_prefix = out_root / "ants_syn_"
    cmd = build_ants_syn_command(fixed_path, moving_path, out_prefix, config=config)
    if dry_run:
        return {"dry_run": True, "command": cmd, "out_prefix": str(out_prefix)}

    if shutil.which(config.ants_bin) is None and runner is subprocess.run:
        raise FileNotFoundError(
            f"{config.ants_bin!r} binary not found on PATH; install ANTs or pass dry_run=True."
        )
    out_root.mkdir(parents=True, exist_ok=True)
    proc = runner(cmd, check=True, capture_output=True, text=True)
    return {
        "dry_run": False,
        "command": cmd,
        "out_prefix": str(out_prefix),
        "warp_path": f"{out_prefix}1Warp.nii.gz",
        "affine_path": f"{out_prefix}0GenericAffine.mat",
        "returncode": getattr(proc, "returncode", 0),
    }


def ants_displacement_to_norm_field(
    disp_world_mm: np.ndarray,
    affine: np.ndarray,
    *,
    itk_lps_to_ras: bool = True,
) -> np.ndarray:
    """Convert a 3D ANTs world displacement `(D, H, W, 3)` to `[0, 1]^3` coords.

    ANTs/ITK displacement NIfTIs store vector offsets in LPS physical space;
    when converting to RAS NIfTI `affine`, x and y displacement signs flip
    (`(-dx, -dy, dz)`). Set `itk_lps_to_ras=False` if displacements are already
    in the same world frame as `affine`.
    """
    disp = _validate_field(disp_world_mm, "disp_world_mm").copy()
    if itk_lps_to_ras:
        disp[..., 0] = -disp[..., 0]
        disp[..., 1] = -disp[..., 1]

    shape = disp.shape[:3]
    id_vox = make_identity_grid(shape, normalized=False, dtype=np.float64)
    world_src = voxel_to_world(id_vox, affine)
    world_dst = world_src + disp
    return world_to_norm(world_dst, shape, affine)


# ---------------------------------------------------------------------------
# 5. Dual Abdomen CT ROIs, voxel-wise error, Pearson r, and AURC
# ---------------------------------------------------------------------------

def organ_union_mask(
    labels_vol: np.ndarray,
    *,
    organ_labels: Sequence[int] | None = ABDOMEN_ORGAN_LABELS,
) -> np.ndarray:
    """Return boolean organ-union ROI mask from Learn2Reg Abdomen CT `labelsTr`."""
    arr = np.asarray(labels_vol)
    if arr.ndim != 3:
        raise ValueError(f"labels_vol must be 3D, got shape {arr.shape}")
    if organ_labels is None:
        return arr > 0
    return np.isin(arr, list(organ_labels))


def body_hu_mask(
    ct_vol: np.ndarray,
    *,
    hu_threshold: float = -500.0,
    fill_holes: bool = True,
    largest_component: bool = True,
) -> np.ndarray:
    """Return boolean HU-thresholded body ROI mask for Abdomen CT volumes."""
    arr = np.asarray(ct_vol, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"ct_vol must be 3D, got shape {arr.shape}")
    mask = arr > float(hu_threshold)
    if not np.any(mask):
        return mask
    if largest_component:
        labeled, n_comp = ndimage.label(mask)
        if n_comp > 1:
            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            mask = labeled == int(np.argmax(sizes))
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    return np.asarray(mask, dtype=bool)


def voxelwise_l2_error(
    phi_pred: np.ndarray,
    phi_gt: np.ndarray,
    *,
    spacing: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute voxel-wise L2 registration error map `||phi_pred - phi_gt||_2`."""
    pred = _validate_field(phi_pred, "phi_pred")
    gt = _validate_field(phi_gt, "phi_gt")
    if pred.shape != gt.shape:
        raise ValueError(f"phi_pred {pred.shape} != phi_gt {gt.shape}")
    diff = pred - gt
    if spacing is not None:
        sp = np.asarray(spacing, dtype=np.float64)
        if sp.shape != (3,):
            raise ValueError(f"spacing must have length 3, got {sp.shape}")
        diff = diff * sp
    return np.linalg.norm(diff, axis=-1)


def _extract_masked_pair(
    uncertainty_map: np.ndarray,
    error_map: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(uncertainty_map, dtype=np.float64)
    e = np.asarray(error_map, dtype=np.float64)
    if u.shape != e.shape:
        raise ValueError(f"uncertainty shape {u.shape} != error shape {e.shape}")
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != u.shape:
            raise ValueError(f"mask shape {m.shape} != map shape {u.shape}")
        u_vals = u[m]
        e_vals = e[m]
    else:
        u_vals = u.ravel()
        e_vals = e.ravel()

    valid = np.isfinite(u_vals) & np.isfinite(e_vals)
    u_vals = u_vals[valid]
    e_vals = e_vals[valid]
    if u_vals.size < 2:
        raise ValueError(f"need at least 2 finite masked voxels, got {u_vals.size}")
    return u_vals, e_vals


def masked_pearson_r(
    uncertainty_map: np.ndarray,
    error_map: np.ndarray,
    mask: np.ndarray | None = None,
) -> float:
    """Compute voxel-wise Pearson `r` between uncertainty and error inside `mask`."""
    u_vals, e_vals = _extract_masked_pair(uncertainty_map, error_map, mask=mask)
    uc = u_vals - np.mean(u_vals)
    ec = e_vals - np.mean(e_vals)
    denom = float(np.sqrt(np.sum(uc * uc) * np.sum(ec * ec)))
    if denom == 0.0:
        return 0.0
    return float(np.sum(uc * ec) / denom)


def compute_aurc(
    uncertainty_map: np.ndarray,
    error_map: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Area Under the Risk-Coverage Curve (AURC) inside `mask`.

    Voxels are sorted ascending by uncertainty `u`. At each coverage `k / M`,
    risk is the cumulative mean error of the `k` lowest-uncertainty voxels.
    Also reports `mean_error`, `oracle_aurc` (sorted by true error), `e_aurc`,
    and `aurc_below_mean` (`aurc < mean_error`).
    """
    u_vals, e_vals = _extract_masked_pair(uncertainty_map, error_map, mask=mask)
    m = u_vals.size
    mean_error = float(np.mean(e_vals))

    # Deterministic tie-breaking via mergesort / stable sort; average risk over
    # uncertainty order vs oracle error order.
    order_u = np.argsort(u_vals, kind="mergesort")
    e_sorted_u = e_vals[order_u]
    ks = np.arange(1, m + 1, dtype=np.float64)
    risk_u = np.cumsum(e_sorted_u) / ks
    aurc = float(np.mean(risk_u))

    e_sorted_oracle = np.sort(e_vals, kind="mergesort")
    risk_oracle = np.cumsum(e_sorted_oracle) / ks
    oracle_aurc = float(np.mean(risk_oracle))

    return {
        "aurc": aurc,
        "mean_error": mean_error,
        "oracle_aurc": oracle_aurc,
        "e_aurc": float(aurc - oracle_aurc),
        "aurc_below_mean": bool(aurc < mean_error),
        "n_voxels": int(m),
    }
