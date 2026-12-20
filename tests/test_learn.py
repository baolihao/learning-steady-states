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
    # default entry: P_tol = 1 gives the global polynomials, and the affine space is selected
    spec, table = dg.select_space(ens.snapshots)
    assert spec["P_tol"] == 1.0 and spec["degree"] == 1
    assert any(row["P_tol"] == 1.0 for row in table)


def test_a_known_force_needs_the_observed_derivatives():
    system = ss.InteractionSystem(np.zeros(6, int), {(0, 0): lambda r: 1 - r}, force=lambda x: -0.1 * x)
    snap = ss.Snapshots(np.random.default_rng(0).uniform(0, 1, (3, 6, 2)), system.types)
    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1))
    with pytest.raises(ValueError):
        ss.learn(snap, spaces, force=system.force)
    _, res = ss.learn(snap, spaces)                       # positions only, no force: static data
    assert res[0].regime == "zero-rhs"


def test_fixed_observable_subspace(ring_data):
    system, ens = ring_data
    snap = ens.snapshots
    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.2, degree=2))
    _, clean = ss.learn(snap, spaces)
    _, noisy = ss.learn(snap.with_position_noise(1e-3, rng=0), spaces, observable=clean)
    assert noisy[0].W is clean[0].W and len(noisy[0].eigenvalues) == clean[0].W.shape[1]


def test_rollout_uses_only_learned_kernels():
    template = ss.InteractionSystem(np.zeros(4, int), {(0, 0): lambda r: 1 - r}, order=2,
                                    phi_A={(0, 0): lambda r: 1.0 + 0 * r})
    space = ss.BSplineSpace(np.array([0.0, 2.0]), degree=1)
    learned = ss.LearnedKernels({(0, 0): space}, {(0, 0): np.zeros(space.dim)})
    x = np.random.default_rng(0).uniform(0, 1, (4, 2))
    v = np.random.default_rng(1).normal(size=(4, 2))
    assert np.allclose(learned.as_system(template).velocity_field(x, v), 0.0)
    known = learned.as_system(template, known_A=template.phi_A).velocity_field(x, v)
    assert not np.allclose(known, 0.0)


def test_fit_result_summary_and_unpacking():
    system, x0 = models.ring(N=12)
    snap = ss.generate(system, x0, M=3, rng=0, tol=1e-9).snapshots
    fit = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1)))
    learned, res = fit
    assert learned is fit.kernels and res is fit.by_type
    line = fit.summary()
    assert line.startswith("type 0  zero-rhs") and line.endswith("null 1")


def test_predator_prey_regimes():
    for regime in ("static", "flock"):
        system, x0 = models.predator_prey(regime)
        assert system.K == 2 and x0(np.random.default_rng(0)).shape == (40, 2)


def test_diagnose_reports_the_nullity(ring_data):
    system, ens = ring_data
    snap = ens.snapshots
    fit = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True)))
    d = fit.diagnose()
    assert d[0].nullity == 1 and d.unique and d[0].observable == 2
    assert "Unique direction" in str(d)
    rich = ss.learn(snap, ss.build_spaces(snap, dict(kind="piecewise", P_tol=0.01, degree=0))).diagnose()
    assert rich[0].nullity == 12 // 2 - 1 and not rich.unique
    assert "independent kernel directions" in str(rich)


def test_admissible_kernels_fit_the_data_equally_well(ring_data):
    system, ens = ring_data
    snap = ens.snapshots
    fit = ss.learn(snap, ss.build_spaces(snap, dict(kind="piecewise", P_tol=0.01, degree=0)))
    kernels, lambdas = fit.admissible(k=0, n=4, rng=0)
    lam = fit.by_type[0].eigenvalues
    assert len(kernels) == 4 and max(lambdas) <= 1e-10 * lam[-1]
    r = snap.block(0, 0).r
    f0, f1 = kernels[0][("E", 0)](r), kernels[1][("E", 0)](r)
    cos = abs(np.mean(f0 * f1 * r ** 2)) / np.sqrt(np.mean(f0 ** 2 * r ** 2) * np.mean(f1 ** 2 * r ** 2))
    assert cos < 0.99                                 # different kernels, same residual


def test_admissible_and_eigenmodes_are_separate(ring_data):
    system, ens = ring_data
    snap = ens.snapshots
    fit = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True)))
    kernels, lambdas = fit.admissible(n=5)
    assert len(kernels) == 1                          # nullity 1: only the estimate fits the data
    modes, lam = fit.eigenmodes(n=5)
    assert len(modes) == 2 and lam[1] > 1e-10 * lam[-1]


def test_diagnose_least_squares():
    kernels = {(0, 0): lambda r: 1 - r ** 2}
    system = ss.InteractionSystem(np.zeros(8, int), kernels)
    x = np.random.default_rng(2).uniform(0, 1, (4, 8, 2))
    snap = ss.Snapshots(x, system.types, deriv=np.stack([system.velocity_field(xm) for xm in x]))
    d = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=0.2, degree=2))).diagnose()
    assert d[0].regime == "least-squares" and d.unique and "unique in the chosen space" in str(d)


def test_least_squares_needs_injectivity():
    """Four agents on a square: every force points to the center, so with an affine kernel the design
    matrix has rank 1 on an observable space of dimension 2, even though the right-hand side is nonzero."""
    kernels = {(0, 0): lambda r: r - 0.5}
    system = ss.InteractionSystem(np.zeros(4, int), kernels)
    x = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    snap = ss.Snapshots(x, system.types, deriv=system.velocity_field(x[0])[None])
    fit = ss.learn(snap, ss.build_spaces(snap, dict(kind="piecewise", P_tol=1.0, degree=1)))
    d = fit.diagnose()
    assert d[0].regime == "least-squares" and d[0].observable == 2 and d[0].rank == 1
    assert d[0].nullity == 1 and not d.unique and "not unique" in str(d)
    kernels, residuals = fit.admissible(n=3, rng=0)
    r = snap.block(0, 0).r
    vals = [kset[("E", 0)](r) for kset in kernels]
    assert len(kernels) == 3 and not np.allclose(vals[0], vals[1])
    for kset in kernels:                              # every admissible kernel gives the same velocities
        v = ss.InteractionSystem(np.zeros(4, int), {(0, 0): kset[("E", 0)]}).velocity_field(x[0])
        assert np.allclose(v, snap.deriv[0], atol=1e-10)


def test_convenience_api(ring_data):
    system, ens = ring_data
    snap = ss.Snapshots.from_positions(ens.snapshots.x)
    fit = ss.learn(snap, basis="bspline", P_tol=1.0, degree=1, clamped=True)
    assert fit.spectrum()["dim"] == 2
    spec_fit = ss.learn(snap, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True))
    assert np.allclose(spec_fit.by_type[0].eigenvalues, fit.by_type[0].eigenvalues)
    learned, res = fit                                   # still unpacks as before
    cal = fit.calibrate(snap, system, ens.x0[:3], ens.T_types[:3], tol=1e-8, t_max=1e3, correct_tol=True)
    r = np.linspace(0.3, 1.0, 5)
    assert np.allclose(cal.kernel()(r), system.phi_E[(0, 0)](r), rtol=1e-2, atol=1e-2)
    assert cal.as_system(system).N == system.N


def test_automatic_space_selection(ring_data):
    _, ens = ring_data
    fit = ss.learn(ens.snapshots, basis="auto", degrees=(1, 2), P_tols=(1.0, 0.5, 0.1))
    sel = fit.by_type[0].selection
    assert sel["spec"]["P_tol"] == 1.0 and sel["spec"]["degree"] == 1     # the affine space
    assert fit.diagnose()[0].nullity == 1
