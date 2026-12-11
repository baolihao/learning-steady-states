import numpy as np

from learning_steady_states.basis import BSplineSpace, PiecewisePolynomialSpace, adaptive_partition


def test_partition_respects_mass_tolerance():
    rng = np.random.default_rng(0)
    r = np.concatenate([rng.normal(1.0, 0.02, 4000), rng.uniform(0.5, 2.0, 1000)])
    P_tol = 0.05
    knots = adaptive_partition(r, P_tol, bins=500)
    rho, edges = np.histogram(r, bins=500, range=(r.min(), r.max()), density=True)
    for a, b in zip(knots[:-1], knots[1:]):
        lo, hi = np.maximum(edges[:-1], a), np.minimum(edges[1:], b)
        assert np.sum(rho * np.clip(hi - lo, 0, None)) <= P_tol + 1e-12
    # more cells where the data concentrate
    assert np.sum((knots > 0.95) & (knots < 1.05)) > np.sum((knots > 1.5) & (knots < 1.6))


def test_single_cell_when_P_tol_is_one():
    r = np.linspace(0.3, 1.7, 50)
    assert np.allclose(adaptive_partition(r, 1.0), [0.3, 1.7])


def test_bspline_partition_of_unity_and_dimension():
    space = BSplineSpace(np.array([0.0, 0.3, 0.5, 1.0]), degree=3, clamped=True)
    assert space.dim == 3 + 3
    r = np.linspace(0.0, 1.0, 101)
    assert np.allclose(np.asarray(space.design(r).sum(1)).ravel(), 1.0)


def test_spaces_reproduce_polynomials_and_extrapolate():
    bp = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.8, 1.0])
    f = lambda r: 1.0 - 2.0 * r + 0.5 * r ** 3
    r = np.linspace(0.0, 1.0, 200)
    for space in (BSplineSpace(bp, 3), BSplineSpace(bp, 3, clamped=True), PiecewisePolynomialSpace(bp, 3)):
        coef = np.linalg.lstsq(space.design(r).toarray(), f(r), rcond=None)[0]
        assert np.allclose(space.evaluate(coef, r), f(r), atol=1e-10)
        out = np.array([-0.2, 1.3])                       # outside the domain the end polynomial continues
        assert np.allclose(space.evaluate(coef, out), f(out), atol=1e-8)


def test_unclamped_dimension_matches_the_breakpoints():
    bp = np.linspace(0.0, 1.0, 9)                         # 8 cells
    assert BSplineSpace(bp, 3).dim == 9 - 3 - 1
    assert BSplineSpace(bp, 3, clamped=True).dim == 8 + 3


def test_function_matches_design_and_has_a_derivative():
    bp = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.55, 0.7, 0.8, 1.0])
    r = np.linspace(-0.1, 1.1, 50)
    rng = np.random.default_rng(0)
    for space in (BSplineSpace(bp, 3), BSplineSpace(bp, 2, clamped=True), PiecewisePolynomialSpace(bp, 2),
                  BSplineSpace(bp, 3, extrapolate=False), PiecewisePolynomialSpace(bp, 2, extrapolate=False)):
        coef = rng.normal(size=space.dim)
        f = space.function(coef)
        assert np.allclose(f(r), space.evaluate(coef, r))
        h, x = 1e-6, np.array([0.15, 0.62])
        assert np.allclose(f.derivative()(x), (f(x + h) - f(x - h)) / (2 * h), atol=1e-5)
