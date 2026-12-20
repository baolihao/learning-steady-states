"""Spectral diagnostics of a zero right-hand-side problem (Proposition 1, Section 4.4, Appendix C), and
what the data identify within a hypothesis space (identifiability, admissible_kernels)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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


# ------------------------------------------------------------------------------ identifiability
@dataclass
class Identifiability:
    """What the data determine for receiving type k, within the chosen hypothesis space.

    nullity : number of observable kernel directions that leave the fit unchanged at tolerance
              null_tol (ReceivingResult.nullity). Zero right-hand side: the kernel is determined up to
              sign and scale when nullity == 1. Least squares: the solution is unique when nullity == 0,
              which is the injectivity condition of the design matrix.
    """

    k: int
    regime: str
    dim: int
    observable: int
    null_tol: float
    nullity: int
    lam1: Optional[float] = None
    lam2: Optional[float] = None
    lam_max: Optional[float] = None
    residual: Optional[float] = None

    @property
    def rank(self):
        """Rank of the design matrix on the observable subspace (least squares)."""
        return None if self.regime == "zero-rhs" else self.observable - self.nullity

    @property
    def gap(self):
        return None if self.lam1 is None else self.lam2 - self.lam1

    @property
    def ratio(self):
        if self.lam1 is None:
            return None
        return self.lam2 / max(self.lam1, 1e-14 * self.lam_max)

    @property
    def unique(self):
        """True if the data determine one kernel direction (zero right-hand side) or one kernel
        (least squares) in the chosen space."""
        return self.nullity == (1 if self.regime == "zero-rhs" else 0)

    def verdict(self):
        if self.regime != "zero-rhs":
            if self.nullity == 0:
                return "Nonzero right-hand side: the least-squares solution is unique in the chosen space."
            return (f"Nonzero right-hand side, but the design matrix has rank {self.rank} on an observable "
                    f"space of dimension {self.observable}: {self.nullity} kernel directions leave the fit "
                    "unchanged, so the least-squares solution is not unique.")
        if self.nullity == 1:
            return "Unique direction within the chosen space, up to sign and scale."
        if self.nullity > 1:
            return (f"{self.nullity} independent kernel directions explain the steady states equally well. "
                    "The data determine only this subspace.")
        weak = " The separation is weak." if self.ratio < 10 else ""
        return (f"No exact null direction at this tolerance. The closest direction is separated from "
                f"the next by lambda_2 / lambda_1 = {self.ratio:.1e}.{weak}")

    def __str__(self):
        rows = [("Regime", self.regime), ("Dimension of the space", f"{self.dim}"),
                ("Observable dimension", f"{self.observable}")]
        if self.regime != "zero-rhs":
            rows += [("Design matrix rank", f"{self.rank}"), ("Residual", f"{self.residual:.2e}")]
        else:
            rows += [("Numerical nullity", f"{self.nullity}"), ("lambda_1", f"{self.lam1:.2e}"),
                     ("lambda_2", f"{self.lam2:.2e}"), ("Spectral gap", f"{self.gap:.2e}")]
        width = max(len(a) for a, _ in rows)
        body = "\n".join(f"  {a:<{width}}  {b}" for a, b in rows)
        return f"Identifiability, receiving type {self.k}\n{body}\n  {self.verdict()}"


class Diagnosis(dict):
    """{k: Identifiability}, printed as one block per receiving type."""

    @property
    def unique(self):
        return all(v.unique for v in self.values())

    def __str__(self):
        return "\n\n".join(str(v) for _, v in sorted(self.items()))

    __repr__ = __str__


def identifiability(fit, null_tol=1e-10) -> Diagnosis:
    """Identifiability of each receiving type of a fit (learn's FitResult), relative to the chosen
    hypothesis space and the tolerance null_tol (relative to lambda_max, or to sigma_max^2 for least squares)."""
    out = Diagnosis()
    for k, r in fit.by_type.items():
        base = dict(k=k, regime=r.regime, dim=r.ops.n, observable=r.W.shape[1], null_tol=null_tol,
                    nullity=r.nullity(null_tol))
        if r.regime == "zero-rhs":
            lam = r.eigenvalues
            out[k] = Identifiability(**base, lam1=float(lam[0]),
                                     lam2=float(lam[1]) if len(lam) > 1 else float("nan"), lam_max=float(lam[-1]))
        else:
            out[k] = Identifiability(**base, residual=r.residual)
    return out


def _as_kernels(fit, k, coefs):
    """Coefficient vectors of receiving type k as {("E" or "A", k'): callable}."""
    r = fit.by_type[k]
    spaces = {**{("E", kp): s for (kk, kp), s in fit.kernels.spaces_E.items() if kk == k},
              **{("A", kp): s for (kk, kp), s in fit.kernels.spaces_A.items() if kk == k}}
    return [{key: spaces[key].function(c) for key, c in r.ops.split(a).items()} for a in coefs]


def admissible_kernels(fit, k=0, n=5, null_tol=1e-10, rng=None):
    """Kernel blocks of receiving type k that fit the data as well as the estimate, at tolerance null_tol.

    Zero right-hand side: the estimate, followed, if the numerical null space has dimension m >= 2, by
    n - 1 random unit combinations of the m null directions (G_k-normalized, Rayleigh quotient at most
    null_tol * lambda_max). With m = 1 only the estimate is returned, and with m = 0 nothing.
    Least squares: the minimum-norm solution, followed, if the design matrix is not injective on the
    observable subspace, by n - 1 solutions that differ from it by random null directions of the same
    G_k-norm as the solution. Their residual is the residual of the estimate.
    For the next spectral directions, which do not fit the data, see eigenmodes.

    Returns (kernels, values): a list of {("E" or "A", k'): callable} and, per kernel, its Rayleigh
    quotient (zero right-hand side) or its residual (least squares).
    """
    r = fit.by_type[k]
    m = r.nullity(null_tol)
    rng = np.random.default_rng(rng)
    if r.regime == "zero-rhs":
        if m == 0:
            return [], []
        lam, vecs = r.eigenvalues, r.eigenvectors
        C = [np.eye(m)[0]] + ([c / np.linalg.norm(c) for c in rng.standard_normal((n - 1, m))] if m >= 2 else [])
        return _as_kernels(fit, k, [vecs[:, :m] @ c for c in C]), [float(c @ (lam[:m] * c)) for c in C]
    z = np.linalg.lstsq(r.W, r.coef, rcond=None)[0]            # observable coordinates (W is G-orthonormal)
    N = r.null_vectors[:, r.W.shape[1] - m:]
    C = [np.zeros(m)] + ([c / np.linalg.norm(c) * np.linalg.norm(z) for c in rng.standard_normal((n - 1, m))]
                         if m >= 1 else [])
    return _as_kernels(fit, k, [r.W @ (z + N @ c) for c in C]), [r.residual] * len(C)


def eigenmodes(fit, k=0, n=5):
    """The first n G_k-orthonormal generalized eigenvectors of receiving type k as kernel blocks, with
    their eigenvalues (zero right-hand side). The first is the estimate. The others show how far the
    next spectral directions are from fitting the steady states.

    Returns (kernels, lambdas)."""
    r = fit.by_type[k]
    if r.regime != "zero-rhs":
        raise ValueError("eigenmodes are defined for a zero right-hand side")
    m = min(n, r.eigenvectors.shape[1])
    return _as_kernels(fit, k, [r.eigenvectors[:, j] for j in range(m)]), [float(v) for v in r.eigenvalues[:m]]
