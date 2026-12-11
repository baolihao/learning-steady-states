"""Performance measures of Section 3.1."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp


def inner(phi, psi, r, weight=None):
    """<phi, psi>_{rho_T} with the empirical rho_T given by the samples r (eq. weighted_norm, weight r^2)."""
    w = r ** 2 if weight is None else weight
    return float(np.mean(phi(r) * psi(r) * w))


def angle(phi, phi_hat, r, weight=None):
    """theta = arccos(<phi, phi_hat> / (||phi|| ||phi_hat||)), invariant to a positive scaling of phi_hat."""
    w = r ** 2 if weight is None else weight
    u, v = phi(r) * np.sqrt(w), phi_hat(r) * np.sqrt(w)
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    return float(2.0 * np.arcsin(min(1.0, np.linalg.norm(u - v) / 2.0)))     # accurate for small angles


def relative_error(phi, phi_hat, r, weight=None):
    """||phi - phi_hat|| / ||phi|| in the rho_T-weighted norm."""
    diff = lambda s: phi(s) - phi_hat(s)
    return float(np.sqrt(inner(diff, diff, r, weight) / inner(phi, phi, r, weight)))


def kernel_errors(snap, learned, true_E, kind="angle"):
    """{(k, k'): angle ("angle") or relative error ("relative") of phi^E_{k,k'}} on the pair distances."""
    f = {"angle": angle, "relative": relative_error}[kind]
    return {key: f(true_E[key], learned.phi_E(*key), snap.block(*key).r) for key in learned.coef_E}


def type_norm(X, types):
    """||X||_{N,K} = (sum_i |x_i|^2 / N_{k_i})^{1/2}."""
    Nk = np.bincount(types)
    return float(np.sqrt(np.sum(np.sum(X ** 2, 1) / Nk[types])))


def trajectory_error(system, X_T, T, rtol=1e-9, atol=1e-12):
    """Err_Traj = (1/M) sum_m ||X_T^m - X_hat_{2T}^m||_{N,K}, evolving the observed state X_T^m
    for a time T^m under system (first order). X_T : (M, N, d), T : (M,)."""
    errs = []
    for x, t in zip(X_T, np.broadcast_to(T, (len(X_T),))):
        sol = solve_ivp(system.rhs, (0.0, float(t)), x.ravel(), method="LSODA", rtol=rtol, atol=atol)
        errs.append(type_norm(x - sol.y[:, -1].reshape(x.shape), system.types))
    return float(np.mean(errs))


def flocking_score(v):
    """I_flock = |sum_i v_i| / sum_i |v_i| (eq. Iflock)."""
    return float(np.linalg.norm(v.sum(0)) / np.sum(np.linalg.norm(v, axis=1)))


def milling_score(x, v):
    """I_mill = sum_i |(x_i - xbar) x v_i| / sum_i |x_i - xbar| |v_i| (eq. Imill), d = 2."""
    y = x - x.mean(0)
    cross = np.abs(y[:, 0] * v[:, 1] - y[:, 1] * v[:, 0])
    return float(np.sum(cross) / np.sum(np.linalg.norm(y, axis=1) * np.linalg.norm(v, axis=1)))
