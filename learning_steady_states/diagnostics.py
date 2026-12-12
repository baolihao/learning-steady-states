"""Spectral diagnostics of a zero right-hand-side problem (Proposition 1, Section 4.4, Appendix C)."""
from __future__ import annotations

import numpy as np
from .basis import build_spaces
from .learn import ReceivingResult
from .operators import solve_spectrum


def spectrum(res: ReceivingResult, floor=1e-14):
    """lambda_{k,1}, lambda_{k,2}, their ratio and the gap gamma_k = lambda_{k,2} - lambda_{k,1}.
    lambda_{k,1} below floor * lambda_max is treated as zero when forming the ratio."""
    lam = res.eigenvalues
    l1, l2, lmax = lam[0], lam[1] if len(lam) > 1 else np.nan, lam[-1]
    return dict(dim=len(lam), lam1=l1, lam2=l2, lam_max=lmax, gap=l2 - l1, ratio=l2 / max(l1, floor * lmax))


def g_angle(a, b, G):
    """G-angle in [0, pi/2] between two coefficient vectors, i.e. the angle between the kernels in
    the rho_T-weighted norm, independent of sign."""
    a, b = a / np.sqrt(a @ G @ a), b / np.sqrt(b @ G @ b)
    if a @ G @ b < 0:
        b = -b
    d = a - b
    return float(2.0 * np.arcsin(min(1.0, np.sqrt(max(d @ G @ d, 0.0)) / 2.0)))


def project(res: ReceivingResult, true_E, true_A=None):
    """G-normalized rho_T-weighted least-squares projection alpha_* of the true kernels onto H_k.
    true_E, true_A : {k': phi_{k,k'}} for the receiving type of res."""
    parts = []
    for b in res.ops.blocks:
        phi = (true_E if b.kind == "E" else true_A)[b.kp]
        sw = np.sqrt(b.weight)
        A = b.B.multiply(sw[:, None]).toarray()
        parts.append(np.linalg.lstsq(A, phi(b.pairs.r) * sw, rcond=None)[0])
    a = np.concatenate(parts)
    return a / np.sqrt(a @ res.ops.G @ a)


def proposition1_bound(res: ReceivingResult, alpha):
    """sqrt((alpha^T H alpha - lambda_1) / (lambda_2 - lambda_1)) for a G-normalized alpha.
    Proposition 1: the G-angle between alpha and the computed direction is at most arcsin of this."""
    s = spectrum(res)
    return float(np.sqrt(max(alpha @ res.ops.H @ alpha - s["lam1"], 0.0) / s["gap"]))


def counting_bound(snap, k):
    """Upper bound on rank H_k, i.e. on the number of independent equilibrium equations.
    Net force and torque of radial interactions vanish, so a single species gives at most
    d N - d (d + 1) / 2 equations per snapshot. A receiving type of a multi-species system gives at most
    d N_k. Hence dim N_k >= dim H_k - (this bound)."""
    if snap.K == 1:
        return (snap.d * snap.N - snap.d * (snap.d + 1) // 2) * snap.M
    return snap.d * int(snap.Nk[k]) * snap.M


P_TOLS = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)


def select_space(snap, k=0, kinds=("bspline",), P_tols=P_TOLS, degrees=(1, 2, 3), clamped=False,
                 eps=1e-5, delta=1e-8, floor=1e-14, ker_tol=1e-12):
    """Choice of the hypothesis space from the spectrum (Appendix C), for receiving type k.

    Every candidate (kind, P_tol, degree) is used for all blocks (k, k'). Candidates with
    lambda_1 > eps lambda_max contain no approximate equilibrium direction, and candidates with
    lambda_2 < delta lambda_max have a numerically multi-dimensional null space. Among the others the
    one with the largest lambda_2 / lambda_1 is returned (lambda_1 below floor lambda_max counts as
    floor lambda_max). A large ratio means that the minimizing direction is isolated in the selected
    space, not that the true kernel lies in it.

    Returns (spec of the selected candidate or None, list of dictionaries, one per candidate).
    P_tol = 1 gives a single cell, i.e. the polynomials of degree p on [r_min, r_max]. Candidates that
    cannot be built, such as an unclamped spline on too few breakpoints, are skipped.
    """
    table, best = [], None
    for kind in kinds:
        for P_tol in P_tols:
            for p in degrees:
                spec = dict(kind=kind, P_tol=P_tol, degree=p)
                if kind == "bspline":
                    spec["clamped"] = clamped
                try:
                    spaces = build_spaces(snap, spec)
                except ValueError:
                    continue
                _, _, lam, _ = solve_spectrum(snap, k, {key: sp for key, sp in spaces.items() if key[0] == k},
                                              ker_tol=ker_tol, vectors=False)
                if len(lam) < 2:
                    continue
                l1, l2, lmax = lam[0], lam[1], lam[-1]
                row = dict(spec, dim=len(lam), lam1=l1, lam2=l2, lam_max=lmax,
                           ratio=l2 / max(l1, floor * lmax),
                           admissible=bool(l1 <= eps * lmax and l2 >= delta * lmax))
                table.append(row)
                if row["admissible"] and (best is None or row["ratio"] > best["ratio"]):
                    best = row
    if best is None:
        return None, table
    spec = {key: best[key] for key in ("kind", "P_tol", "degree", "clamped") if key in best}
    return spec, table


def noise_sweep(snap, spaces_E, true_E, sigmas, rng=None, ker_tol=1e-12, force=None):
    """Angle between true and learned kernels when the observed positions carry noise of size sigma.

    For each sigma the positions are perturbed as in Snapshots.with_position_noise and the kernels are
    learned again; theta^eps = min(theta, pi - theta) (the sign is not fixed by the data) is recorded.
    spaces_E: built spaces, kept fixed for every sigma (as in Appendix C), or a build_spaces
    specification, rebuilt on the noisy data for every sigma (as in the noise figures of Section 4).
    Returns {(k, k'): array over sigmas}."""
    from .learn import learn
    from .metrics import angle
    rng = np.random.default_rng(rng)
    rebuild = isinstance(spaces_E, dict) and ("kind" in spaces_E or any(isinstance(v, dict) for v in spaces_E.values()))
    out = {}
    for s in sigmas:
        noisy = snap if s == 0 else snap.with_position_noise(s, rng)
        spaces = build_spaces(noisy, spaces_E) if rebuild else spaces_E
        learned, _ = learn(noisy, spaces, force=force, ker_tol=ker_tol)
        for key in learned.coef_E:
            th = angle(true_E[key], learned.phi_E(*key), snap.block(*key).r)
            out.setdefault(key, []).append(min(th, np.pi - th))
    return {key: np.array(v) for key, v in out.items()}
