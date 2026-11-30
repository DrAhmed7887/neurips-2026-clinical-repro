"""Paper 4 (arXiv 2509.23355) synthetic equivariance unit test. CPU only, numpy only.

RUN.md: this test must pass before any paper-4 result is reported.

Convention (coordinates in [0,1]^3, as in uniGradICON): a registration field phi_AB maps
coordinates of A to coordinates of B. If A' = A o tau (A'(x) = A(tau(x))) then
phi_A'B = phi_AB o tau, so the composed field g = phi_A'B o tau^{-1} recovers phi_AB.
For an exactly equivariant registration every g_n coincides, so the sample
covariance over n perturbations is zero and u = sqrt(trace S) = 0.

The "images" here are analytic: an image A is represented by the callable T with
A(x) = B(T(x)), and an ideal registration returns T. This tests our composition
and uncertainty code, not uniGradICON.
"""
import numpy as np
import pytest

SEED = 42
GRID = 8
N_PERTURB = 50


def make_grid(n=GRID):
    axis = np.linspace(0.2, 0.8, n)
    xx, yy, zz = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([xx, yy, zz], axis=-1)


def true_warp(x):
    """Smooth non-affine ground-truth map phi_AB (nonlinear, so the test is not trivial)."""
    return x + 0.03 * np.sin(6.0 * x[..., ::-1]) + np.array([0.02, -0.01, 0.015])


def translation(vec):
    vec = np.asarray(vec, dtype=float)
    return (lambda x: x + vec), (lambda x: x - vec)


def ideal_registration(t_of_a):
    """Exactly equivariant registration: returns the true map T of the (possibly perturbed) A."""
    return t_of_a


def biased_registration(t_of_a):
    """Negative control: an error that depends on absolute position breaks equivariance."""
    return lambda x: t_of_a(x) + 0.01 * np.sin(25.0 * x)


def compose_fields(register, rng, grid, n=N_PERTURB, max_shift=0.01):
    """g_n(x) = phi_A'_nB(tau_n^{-1}(x)) for n random translations tau_n (<= 1% of size)."""
    fields = []
    for _ in range(n):
        tau, tau_inv = translation(rng.uniform(-max_shift, max_shift, size=3))
        perturbed = lambda x, tau=tau: true_warp(tau(x))  # T of A o tau
        phi_perturbed = register(perturbed)
        fields.append(phi_perturbed(tau_inv(grid)))
    return np.stack(fields)


def uncertainty(fields):
    """u(x) = sqrt(trace of the sample covariance over the N composed fields)."""
    var = fields.var(axis=0, ddof=1)  # (grid..., 3) per-component variance
    return np.sqrt(var.sum(axis=-1))


def test_ideal_registration_has_zero_uncertainty():
    rng = np.random.default_rng(SEED)
    grid = make_grid()
    u = uncertainty(compose_fields(ideal_registration, rng, grid))
    assert u.shape == grid.shape[:-1]
    assert np.allclose(u, 0.0, atol=1e-5)


def test_composed_field_recovers_true_warp():
    rng = np.random.default_rng(SEED)
    grid = make_grid()
    fields = compose_fields(ideal_registration, rng, grid, n=5)
    for g in fields:
        assert np.allclose(g, true_warp(grid), atol=1e-9)


def test_biased_registration_has_positive_uncertainty():
    rng = np.random.default_rng(SEED)
    grid = make_grid()
    u = uncertainty(compose_fields(biased_registration, rng, grid))
    assert u.mean() > 1e-5


def test_uncertainty_is_deterministic_for_fixed_seed():
    grid = make_grid()
    u1 = uncertainty(compose_fields(biased_registration, np.random.default_rng(SEED), grid))
    u2 = uncertainty(compose_fields(biased_registration, np.random.default_rng(SEED), grid))
    assert np.array_equal(u1, u2)


def test_uncertainty_needs_two_samples():
    grid = make_grid()
    fields = compose_fields(ideal_registration, np.random.default_rng(SEED), grid, n=1)
    with pytest.warns(RuntimeWarning):
        uncertainty(fields)
