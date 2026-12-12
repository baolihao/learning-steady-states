"""Sign and scale of a kernel learned from zero right-hand-side data (Sections 3.5 and 3.6).

Steady-state data fix phi^E_k only up to a constant c_k per receiving type k (Theorem 1).

Sign: for a gradient system the observed steady state is a minimum of the energy. With the other
types held fixed, the receiving-type-k dynamics is the gradient flow of
    E_k(x) = sum_{i in C_k} sum_{j not in C_k} U_{k,k_j}(r_ij) / N_{k_j}
             + 1/2 sum_{i != j in C_k} U_{k,k}(r_ij) / N_k,       U'_{k,k'}(r) = r phi_{k,k'}(r),
which is the energy of Section 2 when K = 1. The sign of c_k is chosen so that perturbing the type-k
agents of the observed configurations raises E_k.

Scale: Algorithm 1. For K = 1, c = mean(T_hat_m / T_m) from the stopping times: for a first-order
system the learned dynamics follows the same path c times slower. For K > 1 the constants are found
by matching the per-type stopping times of simulations from the observed initial conditions, and this
search can also be used for K = 1 (method="search").
The speeds along the two paths differ by the factor c, so the learned run reaches the threshold Tol at
a slightly different point of the path. With correct_tol=True the learned run is stopped at Tol / c
instead, iterating c a few times, which removes this bias.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar

from .learn import LearnedKernels
from .systems import simulate


# ------------------------------------------------------------------------------------- sign
def potential(phi, r_lo, r_hi, n=4000):
    """U with U'(r) = r phi(r), U(r_lo) = 0, tabulated on [r_lo, r_hi] and extended linearly."""
    grid = np.linspace(r_lo, r_hi, n)
    U = cumulative_trapezoid(grid * phi(grid), grid, initial=0.0)
    slope_lo, slope_hi = r_lo * phi(np.array([r_lo]))[0], r_hi * phi(np.array([r_hi]))[0]

    def U_of(r):
        r = np.asarray(r, float)
        out = np.interp(r, grid, U)
        out = np.where(r < r_lo, U[0] + slope_lo * (r - r_lo), out)
        return np.where(r > r_hi, U[-1] + slope_hi * (r - r_hi), out)
    return U_of


def receiving_energy(x, types, potentials, k):
    """E_k of one configuration x (N, d); potentials = {(k, k'): U_{k,k'}}."""
    Nk = np.bincount(types)
    E = 0.0
    for i in np.where(types == k)[0]:
        for kp in range(len(Nk)):
            if (k, kp) not in potentials:
                continue
            j = np.where(types == kp)[0]
            j = j[j != i]
            r = np.linalg.norm(x[j] - x[i], axis=1)
            E += (0.5 if kp == k else 1.0) * np.sum(potentials[(k, kp)](r)) / Nk[kp]
    return E


def choose_signs(snap, learned: LearnedKernels, types_zero_rhs=None, sigma=1e-3, n_perturb=3, rng=None):
    """Fix the sign of each zero-rhs receiving type in place. Returns {k: fraction of perturbations
    that raised E_k with the chosen sign}."""
    rng = np.random.default_rng(rng)
    types_zero_rhs = range(snap.K) if types_zero_rhs is None else types_zero_rhs
    out = {}
    for k in types_zero_rhs:
        pots = {}
        for (kk, kp), space in learned.spaces_E.items():
            if kk == k:
                a, b = space.domain
                pots[(kk, kp)] = potential(learned.phi_E(kk, kp), 0.5 * a, 1.5 * b)
        up, total = 0, 0
        Ck = snap.types == k
        for m in range(snap.M):
            E0 = receiving_energy(snap.x[m], snap.types, pots, k)
            for _ in range(n_perturb):
                x = snap.x[m].copy()
                x[Ck] += rng.normal(0.0, sigma, x[Ck].shape)
                up += receiving_energy(x, snap.types, pots, k) > E0
                total += 1
        frac = up / total
        if frac < 0.5:
            learned.flip(k)
            frac = 1.0 - frac
        out[k] = frac
    return out


# ------------------------------------------------------------------------------------ scale
def _stopping_times(template, learned, scale, x0s, v0s, tol, criterion, **sim_kwargs):
    system = learned.with_scale(scale).as_system(template)
    T = []
    for m in range(len(x0s)):
        s = simulate(system, x0s[m], None if v0s is None else v0s[m], tol=tol, criterion=criterion, **sim_kwargs)
        T.append(s.T_types)                       # NaN for a type that never meets the criterion
    return np.array(T)


def _ratio(T_learned, T_obs, valid):
    """Mean of T_learned / T_obs over the valid entries of each type; NaN where none is usable."""
    r = np.where(valid, T_learned / np.where(valid, T_obs, 1.0), np.nan)
    with np.errstate(all="ignore"):
        return np.array([np.nanmean(r[:, k]) if np.any(np.isfinite(r[:, k])) else np.nan
                         for k in range(r.shape[1])])


def recover_scale(template, learned: LearnedKernels, x0s, T_types, v0s=None, tol=1e-9, criterion="auto",
                  method="auto", grid=None, refine=True, correct_tol=False, n_iter=5, **sim_kwargs):
    """Algorithm 1. Returns a copy of learned with the recovered constants c_k and a dict of details.

    template : the system with known types, order and force (its kernels are not used).
    x0s, v0s : observed initial states of M_est runs, T_types : (M_est, K) observed stopping times.
    method   : "ratio" (closed form, K = 1), "search", or "auto" (ratio for K = 1, search otherwise).
    grid     : {k: candidate values of c_k} for the search. By default a geometric grid of 15 points
               over two decades around the stopping-time ratio of the unscaled kernels.

    Only observed stopping times that are positive and finite enter: a type that met the criterion at
    t = 0, or never met it, carries no information on its time scale. A learned run in which a type
    never meets the criterion makes that candidate inadmissible.
    """
    T_types = np.asarray(T_types, float).reshape(len(x0s), -1)
    K = T_types.shape[1]
    valid = np.isfinite(T_types) & (T_types > 0)
    if not valid.any(axis=0).all():
        raise ValueError("every type needs at least one positive, finite observed stopping time")
    T1 = _stopping_times(template, learned, {k: 1.0 for k in range(K)}, x0s, v0s, tol, criterion, **sim_kwargs)
    ratio = _ratio(T1, T_types, valid)
    if not np.all(np.isfinite(ratio)):
        raise RuntimeError("the unscaled learned dynamics does not meet the criterion: raise t_max")
    if method == "auto":
        method = "ratio" if K == 1 else "search"
    if method == "ratio":
        c = float(ratio[0])
        if correct_tol:
            for _ in range(n_iter):
                T1 = _stopping_times(template, learned, {0: 1.0}, x0s, v0s, tol / c, criterion, **sim_kwargs)
                c_new = float(_ratio(T1, T_types, valid)[0])
                done = abs(c_new - c) <= 1e-8 * abs(c)
                c = c_new
                if done:
                    break
        return learned.with_scale({0: c}), dict(method="ratio", ratio=ratio)

    if grid is None:
        grid = {k: np.geomspace(ratio[k] / 10, ratio[k] * 10, 15) for k in range(K)}

    def objective(scale):
        T = _stopping_times(template, learned, scale, x0s, v0s, tol, criterion, **sim_kwargs)
        d = (T - T_types)[valid]
        return float(np.sum(d ** 2)) if np.all(np.isfinite(d)) else np.inf

    best, best_val = None, np.inf
    for combo in itertools.product(*[grid[k] for k in range(K)]):
        scale = {k: float(c) for k, c in enumerate(combo)}
        val = objective(scale)
        if val < best_val:
            best, best_val = scale, val
    if refine and K == 1:
        g = np.sort(grid[0])
        i = int(np.argmin(np.abs(g - best[0])))
        lo, hi = np.log(g[max(i - 1, 0)]), np.log(g[min(i + 1, len(g) - 1)])
        opt = minimize_scalar(lambda s: objective({0: float(np.exp(s))}), bounds=(lo, hi), method="bounded",
                              options=dict(xatol=1e-4))
        if opt.fun < best_val:
            best, best_val = {0: float(np.exp(opt.x))}, float(opt.fun)
    return learned.with_scale(best), dict(method="search", ratio=ratio, objective=best_val)


def stopping_time_curve(template, learned: LearnedKernels, x0s, scales, v0s=None, tol=1e-9, criterion="auto",
                        **sim_kwargs):
    """Mean stopping time T(c) of the learned dynamics rescaled by c, for each c in scales (one species).

    This is the curve behind Algorithm 1: the recovered c is where T(c) meets the observed mean T^m."""
    T = [np.nanmean(_stopping_times(template, learned, {0: float(c)}, x0s, v0s, tol, criterion, **sim_kwargs)[:, 0])
         for c in scales]
    return np.asarray(scales, float), np.array(T)
