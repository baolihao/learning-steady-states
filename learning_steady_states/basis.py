"""Hypothesis spaces on a data-driven partition (Section 3.6).

adaptive_partition implements Algorithm 2: starting from [r_min, r_max], every cell whose empirical
rho_T mass exceeds P_tol is bisected, until no cell is flagged. Two spaces share this partition:
B-splines of degree p, smooth across cells, and piecewise polynomials of degree p, independent on
each cell. With P_tol >= 1 the partition is a single cell, and the piecewise polynomials and the
clamped B-splines reduce to polynomials of degree p on [r_min, r_max].
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline, PPoly


def adaptive_partition(r, P_tol, bins=500, max_iter=200):
    """Algorithm 2. r: samples of rho^M_T. Returns the sorted breakpoints."""
    r = np.asarray(r, float)
    lo, hi = r.min(), r.max()
    if P_tol >= 1.0 or hi <= lo:
        return np.array([lo, hi])
    rho, edges = np.histogram(r, bins=bins, range=(lo, hi), density=True)

    def mass(a, b):
        left = np.maximum(edges[:-1], a)
        right = np.minimum(edges[1:], b)
        return float(np.sum(rho * np.clip(right - left, 0.0, None)))

    knots = np.array([lo, hi])
    for _ in range(max_iter):
        flagged = [mass(knots[i], knots[i + 1]) > P_tol for i in range(len(knots) - 1)]
        if not any(flagged):
            break
        new = [knots[0]]
        for i, f in enumerate(flagged):
            if f:
                new.append(0.5 * (knots[i] + knots[i + 1]))
            new.append(knots[i + 1])
        knots = np.array(new)
    return knots


class FunctionSpace:
    """Finite-dimensional space of radial functions. Subclasses provide design(r)."""

    breakpoints: np.ndarray
    degree: int
    dim: int

    def design(self, r) -> sp.csr_matrix:
        """(len(r), dim) matrix of basis values. Outside [r_min, r_max] the polynomial of the end cell
        is continued (extrapolate=True, the default) or the boundary value is held (extrapolate=False).
        Only the values on supp(rho_T) are learned. The continuation matters when the learned kernel
        drives new trajectories, as in Algorithm 1."""
        raise NotImplementedError

    def evaluate(self, coef, r):
        r = np.asarray(r, float)
        return (self.design(np.ascontiguousarray(r.ravel())) @ np.asarray(coef)).reshape(r.shape)

    def function(self, coef):
        """The kernel sum_l coef_l psi_l as a callable with a .derivative() method."""
        coef = np.array(coef, float)
        f = lambda r: self.evaluate(coef, r)
        return f

    def _clipped(self, f, lo, hi):
        """Hold the boundary values outside [lo, hi] (extrapolate=False)."""
        g = lambda r: f(np.clip(r, lo, hi))
        df = f.derivative()
        g.derivative = lambda: (lambda r: np.where((np.asarray(r) >= lo) & (np.asarray(r) <= hi), df(np.clip(r, lo, hi)), 0.0))
        return g

    @property
    def domain(self):
        return self.breakpoints[0], self.breakpoints[-1]


class BSplineSpace(FunctionSpace):
    """B-splines of degree p.

    clamped=False (default, the convention of the code behind the paper): the breakpoints themselves
    form the knot vector, so dim = (#breakpoints) - p - 1. The splines live on the base interval
    [b_p, b_{m-p}] and, with extrapolate=True, the polynomials of its first and last cells are continued
    over the rest of [r_min, r_max] and beyond. This needs at least 2 p + 2 breakpoints, so that the space
    contains the polynomials of degree p.
    clamped=True: the end breakpoints are repeated p times, dim = (#cells) + p.
    A single cell (P_tol >= 1) always gives the polynomials of degree p on [r_min, r_max].
    """

    def __init__(self, breakpoints, degree=3, clamped=False, extrapolate=True):
        self.breakpoints = np.asarray(breakpoints, float)
        self.degree = int(degree)
        self.extrapolate = extrapolate
        p = self.degree
        self.clamped = clamped = clamped or len(self.breakpoints) == 2
        if clamped:
            self.t = np.concatenate([[self.breakpoints[0]] * p, self.breakpoints, [self.breakpoints[-1]] * p])
        else:
            if len(self.breakpoints) < 2 * p + 2:
                raise ValueError(f"an unclamped spline of degree {p} needs at least {2 * p + 2} breakpoints, "
                                 f"got {len(self.breakpoints)}: lower P_tol or use clamped=True")
            self.t = self.breakpoints
        self.dim = len(self.t) - p - 1

    def design(self, r):
        r = np.asarray(r, float)
        if not self.extrapolate:
            p = self.degree
            r = np.clip(r, self.t[p], self.t[-p - 1])
        return sp.csr_matrix(BSpline.design_matrix(r, self.t, self.degree, extrapolate=True))

    def function(self, coef):
        f = BSpline(self.t, np.array(coef, float), self.degree, extrapolate=True)
        p = self.degree
        return f if self.extrapolate else self._clipped(f, self.t[p], self.t[-p - 1])


class PiecewisePolynomialSpace(FunctionSpace):
    """Polynomials of degree p on each cell, no continuity, dim = (#cells) (p + 1).
    On the cell [b_i, b_{i+1}] the basis is ((r - b_i) / (b_{i+1} - b_i))^q, q = 0, ..., p, as in the code
    behind the paper. A point on a breakpoint belongs to the cell on its right."""

    def __init__(self, breakpoints, degree=1, extrapolate=True):
        self.breakpoints = np.asarray(breakpoints, float)
        self.degree = int(degree)
        self.extrapolate = extrapolate
        self.n_cells = len(self.breakpoints) - 1
        self.dim = self.n_cells * (self.degree + 1)

    def design(self, r):
        r = np.asarray(r, float)
        bp, p = self.breakpoints, self.degree
        if not self.extrapolate:
            r = np.clip(r, bp[0], bp[-1])
        cell = np.clip(np.searchsorted(bp, r, side="right") - 1, 0, self.n_cells - 1)
        a, b = bp[cell], bp[cell + 1]
        vals = ((r - a) / (b - a))[:, None] ** np.arange(p + 1)[None, :]          # (P, p + 1)
        rows = np.repeat(np.arange(len(r)), p + 1)
        cols = (cell[:, None] * (p + 1) + np.arange(p + 1)[None, :]).ravel()
        return sp.csr_matrix((vals.ravel(), (rows, cols)), shape=(len(r), self.dim))

    def function(self, coef):
        p, bp = self.degree, self.breakpoints
        a = np.array(coef, float).reshape(self.n_cells, p + 1)                    # a[i, q]
        width = np.diff(bp)
        c = (a / width[:, None] ** np.arange(p + 1)[None, :]).T[::-1]           # PPoly: highest power first
        f = PPoly(c, bp, extrapolate=True)
        return f if self.extrapolate else self._clipped(f, bp[0], bp[-1])


SPACES = {"bspline": BSplineSpace, "piecewise": PiecewisePolynomialSpace}


def make_space(r, kind="bspline", P_tol=0.01, degree=3, bins=500, max_iter=200, **options):
    """Space of the given kind on the Algorithm 2 partition of the samples r.
    options: extrapolate (both kinds), clamped (B-splines)."""
    return SPACES[kind](adaptive_partition(r, P_tol, bins, max_iter), degree, **options)


def build_spaces(snapshots, spec):
    """One space per (k, k') block of the snapshots.

    spec is either one dictionary dict(kind=..., P_tol=..., degree=..., [clamped=..., extrapolate=...])
    used for every block, or a dictionary {(k, k'): dict(...)}. As in Section 3.6 the partition is computed for k <= k', and
    (k, k') and (k', k) share it, since they see the same distances. Each still gets its own coefficients.
    """
    K = snapshots.K
    per_block = spec if all(isinstance(key, tuple) for key in spec) else {(k, kp): spec for k in range(K) for kp in range(K)}
    spaces, partitions = {}, {}
    for (k, kp), s in per_block.items():
        s = dict(s)
        kind, degree = s.pop("kind", "bspline"), s.pop("degree", 3)
        P_tol = s.pop("P_tol", 0.01)
        options = {o: s.pop(o) for o in ("clamped", "extrapolate") if o in s}
        key = (min(k, kp), max(k, kp), P_tol, tuple(sorted(s.items())))
        if key not in partitions:
            partitions[key] = adaptive_partition(snapshots.distances(min(k, kp), max(k, kp)), P_tol, **s)
        spaces[(k, kp)] = SPACES[kind](partitions[key], degree, **options)
    return spaces
