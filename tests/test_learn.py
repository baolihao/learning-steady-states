import numpy as np
import pytest

import learning_steady_states as ss
from learning_steady_states import diagnostics as dg
from learning_steady_states import metrics as mt
from learning_steady_states import models


@pytest.fixture(scope="module")
def ring_data():
    system, x0 = models.ring(N=12)
    return system, ss.generate(system, x0, M=6, rng=0, tol=1e-8, t_max=1e3)


def test_ring_direction_is_exact_in_the_affine_space(ring_data):
    system, ens = ring_data
    snap = ens.snapshots
    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True))
    learned, res = ss.learn(snap, spaces)
    s = dg.spectrum(res[0])
    assert res[0].regime == "zero-rhs" and s["dim"] == 2
    assert s["lam1"] < 1e-12 * s["lam_max"]
    ss.choose_signs(snap, learned, rng=0)
    assert mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)] < 1e-6


def test_ring_rich_space_has_a_multidimensional_null_space(ring_data):
    # all equilibrium identities of a ring reduce to one equation, so a space that resolves the
    # floor(N/2) distances has a null space of dimension floor(N/2) - 1
    system, ens = ring_data
    snap = ens.snapshots
    spaces = ss.build_spaces(snap, dict(kind="piecewise", P_tol=0.01, degree=0))
    _, res = ss.learn(snap, spaces)
    lam = res[0].eigenvalues
    assert np.sum(lam < 1e-10 * lam[-1]) == 12 // 2 - 1


def test_proposition1_bound_holds(ring_data):
    system, ens = ring_data
    snap = ens.snapshots
    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=3, clamped=True))
    _, res = ss.learn(snap, spaces)
    alpha = dg.project(res[0], {0: system.phi_E[(0, 0)]})
    bound = dg.proposition1_bound(res[0], alpha)
    angle = dg.g_angle(alpha, res[0].coef, res[0].ops.G)
    assert np.sin(angle) <= bound + 1e-12


def test_least_squares_recovers_kernels_in_the_space():
    # nonzero right-hand side: arbitrary configurations of a two-species system whose kernels are
    # quadratic polynomials are recovered exactly
    kernels = {(0, 0): lambda r: 1 - r ** 2, (0, 1): lambda r: 0.5 * r, (1, 0): lambda r: -0.3 + r,
               (1, 1): lambda r: 0.2 * r ** 2}
    system = ss.InteractionSystem(np.array([0] * 6 + [1] * 4), kernels)
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (5, 10, 2))
    deriv = np.stack([system.velocity_field(xm) for xm in x])
    snap = ss.Snapshots(x, system.types, deriv=deriv)
    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.1, degree=2))
    learned, res = ss.learn(snap, spaces)
    assert all(r.regime == "least-squares" for r in res.values())
    errs = mt.kernel_errors(snap, learned, kernels, kind="relative")
    assert max(errs.values()) < 1e-8


def test_known_force_is_subtracted():
    kernels = {(0, 0): lambda r: 1 - r}
    force = lambda x: -0.1 * x
    system = ss.InteractionSystem(np.zeros(8, int), kernels, force=force)
    x = np.random.default_rng(2).uniform(0, 1, (4, 8, 2))
    snap = ss.Snapshots(x, system.types, deriv=np.stack([system.velocity_field(xm) for xm in x]))
    learned, _ = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True)), force=force)
    assert mt.kernel_errors(snap, learned, kernels, kind="relative")[(0, 0)] < 1e-8


def test_select_space_picks_the_affine_space_for_the_ring(ring_data):
    system, ens = ring_data
    spec, table = dg.select_space(ens.snapshots, P_tols=(1.0, 0.5, 0.2), degrees=(1, 2, 3), clamped=True)
    assert spec == dict(kind="bspline", P_tol=1.0, degree=1, clamped=True)
    assert sum(row["admissible"] for row in table) == 1
