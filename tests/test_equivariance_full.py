"""Full CPU synthetic verification suite for Paper 4 (arXiv:2509.23355v2).

Scope: Learn2Reg Abdomen CT ONLY (numpy + scipy + pytest, zero GPU, zero network).
Verifies before any real-data run (docs/CONTRACTS.md C4, Phase 2B):
1. Coordinate round-trips ([0, 1]^3 normalized <-> voxel <-> world mm).
2. Field composition identities, inverse composition, and boundary interpolation.
3. Jacobian determinant closed-form exactness and folding detection.
4. Exact transformation equivariance & uncertainty u = sqrt(trace S) across
   synthetic translation, affine, and 3D B-spline warps (plus negative control).
5. ANTs SyN CLI wrapper interface (dry-run, mock runner, LPS->RAS conversion).
6. Dual Abdomen CT ROIs (organ union from labelsTr + HU body mask), Pearson r,
   and AURC sanity checks.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import reg_uncertainty_core as reg  # noqa: E402


def _make_smooth_volume(shape: tuple[int, int, int] = (16, 16, 16)) -> np.ndarray:
    grid = reg.make_identity_grid(shape, normalized=True)
    x, y, z = grid[..., 0], grid[..., 1], grid[..., 2]
    return (
        np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
        + 0.5 * np.exp(-((x - 0.5) ** 2 + (y - 0.45) ** 2 + (z - 0.55) ** 2) / 0.08)
    )


def test_coordinate_round_trips_and_axis_ordering():
    shape = (10, 14, 18)
    id_norm = reg.make_identity_grid(shape, normalized=True)
    id_vox = reg.make_identity_grid(shape, normalized=False)
    assert id_norm.shape == (*shape, 3)
    assert np.allclose(reg.norm_to_voxel(id_norm, shape), id_vox, atol=1e-12)
    assert np.allclose(reg.voxel_to_norm(id_vox, shape), id_norm, atol=1e-12)

    # Verify non-isotropic axis ordering (i, j, k).
    assert np.allclose(id_vox[3, 7, 11], [3.0, 7.0, 11.0])
    assert np.allclose(id_norm[9, 13, 17], [1.0, 1.0, 1.0])
    assert np.allclose(id_norm[0, 0, 0], [0.0, 0.0, 0.0])

    # Non-diagonal affine with anisotropic spacing + rotation + translation.
    theta = 0.25
    rot = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ])
    spacing = np.diag([1.5, 1.5, 2.5])
    affine = np.eye(4)
    affine[:3, :3] = rot @ spacing
    affine[:3, 3] = np.array([-120.0, 45.0, -30.0])

    world = reg.norm_to_world(id_norm, shape, affine)
    back_norm = reg.world_to_norm(world, shape, affine)
    assert np.allclose(back_norm, id_norm, atol=1e-12)


def test_compose_identity_inverse_and_boundary_interpolation():
    shape = (14, 14, 14)
    id_grid = reg.make_identity_grid(shape, normalized=True)

    # 1. Exact identity laws with smooth non-linear B-spline field.
    phi = reg.build_bspline_gt(shape, control_grid_shape=(5, 5, 5), max_disp=0.025, seed=42)
    assert np.allclose(reg.compose_field(phi, id_grid), phi, atol=1e-12)
    assert np.allclose(reg.compose_field(id_grid, phi), phi, atol=1e-12)

    # 2. Analytic composition of two translations (exact even at boundaries!).
    t1, _ = reg.translation_field(shape, [0.03, -0.02, 0.01])
    t2, t2_inv = reg.translation_field(shape, [-0.015, 0.025, -0.005])
    composed_t = reg.compose_field(t1, t2)
    expected_t = id_grid + np.array([0.015, 0.005, 0.005])
    assert np.allclose(composed_t, expected_t, atol=1e-12)
    assert np.allclose(reg.compose_field(t2, t2_inv), id_grid, atol=1e-12)

    # 3. Fixed-point inversion of smooth B-spline warp recovers identity in interior.
    phi_inv = reg.invert_field_fixed_point(phi, n_iter=30, tol=1e-8)
    round_trip = reg.compose_field(phi, phi_inv)
    sl = slice(2, -2)
    assert np.allclose(round_trip[sl, sl, sl], id_grid[sl, sl, sl], atol=2e-3)

    # 4. Volume warping matches analytic evaluation for affine map.
    shift = np.array([0.02, -0.01, 0.015])
    tau, _ = reg.translation_field(shape, shift)
    # Linear function f(x, y, z) = 2x - 3y + 4z is reproduced exactly by trilinear warp inside bounds.
    linear_vol = 2.0 * id_grid[..., 0] - 3.0 * id_grid[..., 1] + 4.0 * id_grid[..., 2]
    warped = reg.warp_volume(linear_vol, tau, order=1)
    sl_in = slice(1, -1)
    expected_warped = (
        2.0 * (id_grid[..., 0] + shift[0])
        - 3.0 * (id_grid[..., 1] + shift[1])
        + 4.0 * (id_grid[..., 2] + shift[2])
    )
    assert np.allclose(warped[sl_in, sl_in, sl_in], expected_warped[sl_in, sl_in, sl_in], atol=1e-12)


def test_jacobian_determinant_closed_form_and_folding_detection():
    shape = (12, 12, 12)
    id_grid = reg.make_identity_grid(shape, normalized=True)
    rep_id = reg.check_jacobian_determinant(id_grid, normalized=True)
    assert rep_id["min_det"] == pytest.approx(1.0, abs=1e-12)
    assert rep_id["max_det"] == pytest.approx(1.0, abs=1e-12)
    assert rep_id["is_diffeomorphic"] is True

    # Closed-form affine determinant: det(A)
    mat = np.array([
        [1.1, 0.05, 0.0],
        [-0.03, 0.95, 0.02],
        [0.0, 0.0, 1.08],
    ])
    expected_det = float(np.linalg.det(mat))
    aff = reg.build_affine_gt(shape, mat, [0.02, -0.01, 0.01])
    rep_aff = reg.check_jacobian_determinant(aff, normalized=True)
    assert rep_aff["min_det"] == pytest.approx(expected_det, abs=1e-10)
    assert rep_aff["max_det"] == pytest.approx(expected_det, abs=1e-10)
    assert rep_aff["is_diffeomorphic"] is True

    # Smooth small B-spline must remain diffeomorphic.
    bspl = reg.build_bspline_gt(shape, control_grid_shape=(5, 5, 5), max_disp=0.02, seed=42)
    rep_bspl = reg.check_jacobian_determinant(bspl, normalized=True)
    assert rep_bspl["is_diffeomorphic"] is True
    assert rep_bspl["nonpositive_count"] == 0

    # Intentional folding (negative determinant) must be caught.
    folded = id_grid.copy()
    folded[..., 0] = id_grid[..., 0] - 2.0 * np.exp(
        -((id_grid[..., 0] - 0.5) ** 2 + (id_grid[..., 1] - 0.5) ** 2 + (id_grid[..., 2] - 0.5) ** 2) / 0.05
    ) * (id_grid[..., 0] - 0.5)
    rep_fold = reg.check_jacobian_determinant(folded, normalized=True)
    assert rep_fold["is_diffeomorphic"] is False
    assert rep_fold["nonpositive_count"] > 0


@pytest.mark.parametrize("gt_kind", ["translation", "affine", "bspline"])
def test_exact_equivariance_on_synthetic_warps_and_negative_control(gt_kind):
    shape = (14, 14, 14)
    if gt_kind == "translation":
        phi_true = reg.build_translation_gt(shape, [0.02, -0.015, 0.01])
    elif gt_kind == "affine":
        mat = np.array([[1.04, 0.02, 0.0], [-0.02, 0.97, 0.01], [0.0, 0.0, 1.02]])
        phi_true = reg.build_affine_gt(shape, mat, [0.01, -0.01, 0.005])
    else:
        phi_true = reg.build_bspline_gt(shape, control_grid_shape=(5, 5, 5), max_disp=0.02, seed=42)

    fixed_vol = _make_smooth_volume(shape)
    moving_vol = reg.warp_volume(fixed_vol, phi_true, order=3)

    # Ideal equivariant oracle: when moving is perturbed by tau, A' = A o tau,
    # an equivariant model predicts phi_A'B = phi_AB o tau.
    def equivariant_reg(m_vol: np.ndarray, f_vol: np.ndarray) -> np.ndarray:
        # Recover exact shift applied in estimate_translation_uncertainty by matching m_vol
        # or test via analytic oracle parameterized by current perturbation in closure;
        # here we verify full compose_field(phi_true o tau, tau_inv) == phi_true!
        raise NotImplementedError  # replaced below per perturbation via analytic wrapper

    # Direct full-pipeline test using an oracle that tracks the volume's centroid shift
    # or closed-form equivariant perturbation:
    id_grid = reg.make_identity_grid(shape, normalized=True)
    # Build a synthetic linear-coordinate channel trick? Better: test BOTH:
    # (a) exact field-level composition across N=50 perturbations from sample_translation_perturbations
    shifts = reg.sample_translation_perturbations(n=50, max_shift=0.01, seed=42)
    fields_eq = []
    fields_biased = []
    for s in shifts:
        tau, tau_inv = reg.translation_field(shape, s)
        phi_perturbed = reg.compose_field(phi_true, tau, order=1, mode="nearest")
        fields_eq.append(reg.compose_field(phi_perturbed, tau_inv, order=1, mode="nearest"))
        # Negative control: position-dependent bias breaks equivariance.
        biased_phi = phi_perturbed + 0.015 * np.sin(18.0 * id_grid)
        fields_biased.append(reg.compose_field(biased_phi, tau_inv, order=1, mode="nearest"))

    u_eq, mean_eq = reg.uncertainty_from_fields(np.stack(fields_eq, axis=0))
    u_bias, _ = reg.uncertainty_from_fields(np.stack(fields_biased, axis=0))

    # Interior ROI (avoiding 1-voxel boundary resampling of non-linear warps).
    sl = slice(2, -2)
    assert u_eq.shape == shape
    assert np.allclose(u_eq[sl, sl, sl], 0.0, atol=2e-3)
    assert np.allclose(mean_eq[sl, sl, sl], phi_true[sl, sl, sl], atol=2e-3)
    assert float(np.mean(u_bias[sl, sl, sl])) > 1e-3

    # Also test end-to-end estimate_translation_uncertainty with a genuinely 3D
    # translation-equivariant center-of-mass registration on a smooth Gaussian blob.
    blob_shape = (18, 18, 18)
    b_grid = reg.make_identity_grid(blob_shape, normalized=True)
    fixed_blob = np.exp(-np.sum((b_grid - 0.5) ** 2, axis=-1) / (2.0 * 0.11 ** 2))
    true_shift = np.array([0.02, -0.015, 0.01])
    moving_blob = np.exp(
        -np.sum((b_grid + true_shift - 0.5) ** 2, axis=-1) / (2.0 * 0.11 ** 2)
    )

    def com_equivariant_register(m_vol: np.ndarray, f_vol: np.ndarray) -> np.ndarray:
        com_m = np.sum(b_grid * m_vol[..., None], axis=(0, 1, 2)) / np.sum(m_vol)
        com_f = np.sum(b_grid * f_vol[..., None], axis=(0, 1, 2)) / np.sum(f_vol)
        est_shift = com_f - com_m
        return b_grid + est_shift

    est1 = reg.estimate_translation_uncertainty(
        moving_blob,
        fixed_blob,
        com_equivariant_register,
        n_perturb=12,
        max_shift=0.01,
        seed=42,
        warp_order=3,
    )
    est2 = reg.estimate_translation_uncertainty(
        moving_blob,
        fixed_blob,
        com_equivariant_register,
        n_perturb=12,
        max_shift=0.01,
        seed=42,
        warp_order=3,
    )
    assert np.array_equal(est1["uncertainty"], est2["uncertainty"])
    assert np.allclose(est1["uncertainty"][sl, sl, sl], 0.0, atol=5e-4)
    assert np.allclose(
        est1["mean_field"][sl, sl, sl] - b_grid[sl, sl, sl],
        true_shift,
        atol=5e-4,
    )


def test_bspline_constant_reproduction_and_ants_wrapper(tmp_path):
    shape = (10, 10, 10)
    ctrl = np.full((5, 5, 5, 3), [0.02, -0.01, 0.03], dtype=np.float64)
    field = reg.build_bspline_gt(shape, control_grid_shape=(5, 5, 5), control_displacements=ctrl)
    id_grid = reg.make_identity_grid(shape, normalized=True)
    assert np.allclose(field - id_grid, np.array([0.02, -0.01, 0.03]), atol=1e-12)

    dry = reg.run_ants_syn(
        tmp_path / "fixed.nii.gz",
        tmp_path / "moving.nii.gz",
        tmp_path / "ants_out",
        dry_run=True,
    )
    assert dry["dry_run"] is True
    assert dry["command"][0] == "antsRegistration"
    assert any(arg.startswith("SyN[") for arg in dry["command"])

    seen = {}

    def fake_runner(cmd, **kwargs):
        seen["cmd"] = cmd

        class Proc:
            returncode = 0

        return Proc()

    ran = reg.run_ants_syn(
        tmp_path / "fixed.nii.gz",
        tmp_path / "moving.nii.gz",
        tmp_path / "ants_out",
        runner=fake_runner,
        dry_run=False,
    )
    assert ran["returncode"] == 0
    assert ran["warp_path"].endswith("1Warp.nii.gz")

    # LPS->RAS displacement conversion test
    aff = np.diag([2.0, 2.0, 2.0, 1.0])
    # +4 mm in LPS x,y -> -4 mm in RAS x,y -> -2 voxels -> -2/(9) in [0,1] norm
    disp_lps = np.zeros((*shape, 3), dtype=np.float64)
    disp_lps[..., 0] = 4.0
    disp_lps[..., 1] = -2.0
    disp_lps[..., 2] = 6.0
    norm_field = reg.ants_displacement_to_norm_field(disp_lps, aff, itk_lps_to_ras=True)
    expected_delta = np.array([-2.0 / 9.0, 1.0 / 9.0, 3.0 / 9.0])
    assert np.allclose(norm_field - id_grid, expected_delta, atol=1e-12)


def test_dual_rois_pearson_r_and_aurc_sanity():
    shape = (12, 12, 12)
    # LabelsTr with 13 abdominal organs + background 0
    labels = np.zeros(shape, dtype=np.int32)
    labels[3:6, 3:6, 3:6] = 1
    labels[6:9, 6:9, 6:9] = 13
    organ_mask = reg.organ_union_mask(labels)
    assert organ_mask.sum() == 2 * 27

    # Synthetic CT volume: air (-1000 HU), body (+50 HU), internal lung/gas pocket (-800 HU)
    ct = np.full(shape, -1000.0, dtype=np.float64)
    ct[2:10, 2:10, 2:10] = 50.0
    ct[5:7, 5:7, 5:7] = -800.0  # internal hole filled by binary_fill_holes
    ct[0, 0, 0] = 100.0  # small stray table artifact removed by largest_component
    body_mask = reg.body_hu_mask(ct, hu_threshold=-500.0, fill_holes=True, largest_component=True)
    assert body_mask.sum() == 8 * 8 * 8
    assert not body_mask[0, 0, 0]
    assert body_mask[5, 5, 5]

    # Monotonically related uncertainty and error -> r near 1, AURC < mean_error
    rng = np.random.default_rng(42)
    u = rng.uniform(0.0, 1.0, size=shape)
    err_pos = 2.0 * u + 0.05 * rng.normal(size=shape)
    err_pos = np.clip(err_pos, 0.0, None)

    r_pos = reg.masked_pearson_r(u, err_pos, mask=organ_mask)
    aurc_pos = reg.compute_aurc(u, err_pos, mask=organ_mask)
    assert r_pos > 0.95
    assert aurc_pos["aurc_below_mean"] is True
    assert aurc_pos["oracle_aurc"] <= aurc_pos["aurc"] < aurc_pos["mean_error"]

    # Anti-correlated uncertainty -> r < -0.95, AURC > mean_error
    err_neg = 3.0 - 2.0 * u
    r_neg = reg.masked_pearson_r(u, err_neg, mask=body_mask)
    aurc_neg = reg.compute_aurc(u, err_neg, mask=body_mask)
    assert r_neg < -0.95
    assert aurc_neg["aurc_below_mean"] is False
    assert aurc_neg["aurc"] > aurc_neg["mean_error"]


# ---------------------------------------------------------------------------
# 7. run_04 wiring: streaming estimator == core estimator; torch backend == numpy; run_core end-to-end
# ---------------------------------------------------------------------------

import json  # noqa: E402

import run_04_reg_uncertainty as m4  # noqa: E402


def _com_register(m_vol, f_vol):
    """Translation-equivariant centre-of-mass registration in the core convention fixed(phi(x)) ~ moving(x)."""
    m = np.asarray(m_vol, dtype=np.float64)
    f = np.asarray(f_vol, dtype=np.float64)
    grid = reg.make_identity_grid(m.shape, normalized=True)
    com_m = np.sum(grid * m[..., None], axis=(0, 1, 2)) / np.sum(m)
    com_f = np.sum(grid * f[..., None], axis=(0, 1, 2)) / np.sum(f)
    return grid + (com_f - com_m)


def _biased_register(m_vol, f_vol):
    """Not equivariant: output depends on the moving image's intensities voxel by voxel (u > 0)."""
    phi = _com_register(m_vol, f_vol)
    return phi + 0.02 * np.asarray(m_vol, dtype=np.float64)[..., None]


@pytest.mark.parametrize("register", [_com_register, _biased_register])
def test_streaming_translation_uncertainty_matches_core_estimator(register):
    shape = (12, 12, 12)
    grid = reg.make_identity_grid(shape, normalized=True)
    fixed = np.exp(-np.sum((grid - 0.5) ** 2, axis=-1) / (2.0 * 0.12 ** 2))
    moving = reg.warp_volume(fixed, reg.build_translation_gt(shape, [0.02, -0.01, 0.015]), order=1)
    ref = reg.estimate_translation_uncertainty(moving, fixed, register, n_perturb=7, max_shift=0.01, seed=42)
    u, mean = m4.translation_uncertainty(moving, fixed, register, m4.NumpyOps(), n_perturb=7, max_shift=0.01, seed=42)
    assert np.allclose(u, ref["uncertainty"], atol=1e-10)
    assert np.allclose(mean, ref["mean_field"], atol=1e-10)
    if register is _biased_register:
        assert float(u.max()) > 1e-6  # the comparison is not vacuous


def test_torch_backend_matches_numpy_core_warp_and_compose():
    torch = pytest.importorskip("torch")
    shape = (10, 11, 9)
    ops_t, ops_n = m4.TorchOps("cpu"), m4.NumpyOps()
    outer = reg.build_bspline_gt(shape, control_grid_shape=(5, 5, 5), max_disp=0.03, seed=7)
    inner = reg.build_affine_gt(shape, np.array([[1.03, 0.02, 0.0], [-0.01, 0.98, 0.02], [0.0, 0.01, 1.02]]),
                                [0.02, -0.03, 0.01])
    vol = _make_smooth_volume(shape)
    warped_t = ops_t.to_numpy(ops_t.warp(ops_t.asarray(vol), ops_t.asarray(inner)))
    assert np.allclose(warped_t, ops_n.warp(vol, inner), atol=2e-5)
    comp_t = ops_t.to_numpy(ops_t.compose(ops_t.asarray(outer), ops_t.asarray(inner)))
    assert np.allclose(comp_t, ops_n.compose(outer, inner), atol=2e-5)
    assert isinstance(ops_t.warp(ops_t.asarray(vol), ops_t.asarray(inner)), torch.Tensor)


def test_sample_pairs_deterministic_ordered_and_distinct():
    p1 = m4.sample_pairs(30, 120, 42)
    assert p1 == m4.sample_pairs(30, 120, 42) and len(p1) == 120 == len(set(p1))
    assert all(i != j and 0 <= i < 30 and 0 <= j < 30 for i, j in p1)
    assert m4.sample_pairs(30, 120, 43) != p1  # the seed matters
    assert len(m4.sample_pairs(3, 120, 42)) == 6  # capped at n * (n - 1)


def _write_tiny_abdomen(root, n=3, shape=(14, 12, 10)):
    nib = pytest.importorskip("nibabel")
    (root / "imagesTr").mkdir(parents=True)
    (root / "labelsTr").mkdir(parents=True)
    idx = np.stack(np.meshgrid(*[np.linspace(0.0, 1.0, s) for s in shape], indexing="ij"), axis=-1)
    for k in range(n):
        centre = np.array([0.5, 0.5, 0.5]) + 0.03 * k
        body = np.sum(((idx - centre) / np.array([0.35, 0.3, 0.3])) ** 2, axis=-1) <= 1.0
        organ = np.sum(((idx - centre) / 0.15) ** 2, axis=-1) <= 1.0
        hu = np.where(body, 40.0, -1000.0) + np.where(organ, 60.0, 0.0)
        lab = np.where(organ, 1 + (k % 13), 0).astype(np.int16)
        name = f"AbdomenCTCT_{k + 1:04d}_0000.nii.gz"
        nib.save(nib.Nifti1Image(hu.astype(np.float32), np.eye(4)), str(root / "imagesTr" / name))
        nib.save(nib.Nifti1Image(lab, np.eye(4)), str(root / "labelsTr" / name))


def test_run_core_end_to_end_on_tiny_nifti_with_mocked_register(tmp_path, monkeypatch):
    data = tmp_path / "AbdomenCTCT"
    _write_tiny_abdomen(data)
    monkeypatch.setattr(m4.c, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(m4.c, "LOGS", tmp_path / "logs")
    monkeypatch.setitem(sys.modules, "ants", None)  # antspyx missing -> 'ants' rows reported, run continues
    summary = m4.run_core(data, max_pairs=3, n_perturb=3, gt_types=["translation", "affine", "bspline", "ants"],
                          seed=42, grid=12, register_fn=_com_register, ops=m4.NumpyOps(), n_boot=200,
                          scale_reduction="tiny synthetic test", command="pytest")
    assert summary["convention_check"]["ok"] is True
    assert summary["ants_error"] and "antspyx unavailable" in summary["ants_error"]
    assert summary["n_pairs"] == 3 and summary["backend"] == "numpy" and summary["primary_roi"] == "organ_union"
    assert summary["verdict"] in {"verified", "falsified", "inconclusive"}

    import csv
    with open(tmp_path / "results" / "per_pair_metrics.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 * 4 * 2  # pairs x GT types x ROIs; failed rows stay in
    assert {r["roi"] for r in rows} == {"organ_union", "body_hu"}
    assert all(r["status"] == "failed" for r in rows if r["gt_type"] == "ants")
    ok = [r for r in rows if r["gt_type"] != "ants"]
    assert all(r["status"] == "ok" for r in ok), [r["error"] for r in ok if r["status"] != "ok"]
    assert all(np.isfinite(float(r["pearson_r"])) and float(r["n_voxels"]) >= 2 for r in ok)

    on_disk = json.loads((tmp_path / "results" / "summary_reg_uncertainty.json").read_text())
    for gt in ("translation", "affine", "bspline"):
        for roi in ("organ_union", "body_hu"):
            s = on_disk["per_gt"][gt][roi]
            assert s["n_pairs"] == 3 and s["n_failed"] == 0 and s["pearson_r"]["n"] == 3
            assert s["pearson_r"]["ci_low"] <= s["pearson_r"]["mean"] <= s["pearson_r"]["ci_high"]
    assert on_disk["per_gt"]["ants"]["organ_union"]["n_failed"] == 3
    verdicts = list((tmp_path / "logs").glob("verdict-reg-uncertainty-*.md"))
    assert len(verdicts) == 1 and "2509.23355" in verdicts[0].read_text()


def test_decide_verdict_applies_c4_falsification_and_tolerance():
    def s(r, aurc=0.1, err=0.2):
        return {"pearson_r": {"mean": r}, "mean_aurc": aurc, "mean_error": err}
    good = {g: {roi: s(m4.PAPER[m4.GT_PAPER_KEY[g]]) for roi in m4.ROIS} for g in m4.GT_TYPES}
    assert m4.decide_verdict(good, m4.GT_TYPES, tol_r=0.05) == ("verified", [])
    assert m4.decide_verdict(good, m4.GT_TYPES, tol_r=None)[0] == "inconclusive"
    assert m4.decide_verdict({g: good[g] for g in ("translation",)}, ["translation"], tol_r=0.05)[0] == "inconclusive"
    low = {**good, "affine": {roi: s(0.3) for roi in m4.ROIS}}
    assert m4.decide_verdict(low, m4.GT_TYPES, tol_r=0.05)[0] == "falsified"
    bad_aurc = {**good, "bspline": {roi: s(0.39, aurc=0.3, err=0.2) for roi in m4.ROIS}}
    assert m4.decide_verdict(bad_aurc, m4.GT_TYPES, tol_r=0.05)[0] == "falsified"
