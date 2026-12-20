"""The estimator: one problem per receiving type k (Sections 3.2 to 3.4).

Zero right-hand side (static states, second-order flocks): the loss reduces to the collective
steady-state loss, and with the normalization ||phi_k||_{rho_T,k} = 1 its minimizer is the
eigenvector of the smallest generalized eigenvalue of H_k a = lambda G_k a (eq. generalized-eigenproblem).
The kernel is then known up to sign and scale (Theorem 1), see sign_scale.py.

Nonzero right-hand side (first-order moving flocks, milling with observed accelerations, a known
force that does not vanish on the data): the loss (loss_1st) or (loss_2nd) is an ordinary least-squares
problem and is solved directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, NamedTuple, Optional, Tuple

import numpy as np

from .basis import FunctionSpace, build_spaces
from .data import Snapshots
from .operators import ReceivingOperators, solve_spectrum


@dataclass
class ReceivingResult:
    """Outcome for receiving type k.

    regime      : "zero-rhs" or "least-squares".
    rhs_rms     : type-weighted rms of the right-hand side on the data.
    eigenvalues : generalized eigenvalues lambda_{k,1} <= lambda_{k,2} <= ... (zero-rhs only).
    eigenvectors: G_k-orthonormal eigenvectors as columns, in the full coefficient layout.
    coef        : selected coefficients (eigenvector of lambda_{k,1}, or least-squares solution).
    """

    k: int
    regime: str
    rhs_rms: float
    ops: ReceivingOperators
    coef: np.ndarray
    eigenvalues: Optional[np.ndarray] = None
    eigenvectors: Optional[np.ndarray] = None
    residual: Optional[float] = None
    W: Optional[np.ndarray] = None      # G_k-orthonormal basis of the observable subspace used
    selection: Optional[dict] = None    # with basis="auto": {"spec": chosen space, "table": all candidates}
    singular_values: Optional[np.ndarray] = None   # of the design matrix on the observable subspace (least squares)
    null_vectors: Optional[np.ndarray] = None      # its right singular vectors, in observable coordinates

    def nullity(self, null_tol=1e-10):
        """Number of observable kernel directions that leave the fit unchanged, at tolerance null_tol.

        Zero right-hand side: generalized eigenvalues lambda_j <= null_tol * lambda_max. The kernel is
        determined up to sign and scale when this is 1.
        Least squares: observable dimension minus the number of squared singular values of the design
        matrix above null_tol * sigma_max^2. The solution is unique (injectivity) when this is 0."""
        if self.regime == "zero-rhs":
            lam = self.eigenvalues
            return int(np.sum(lam <= null_tol * lam[-1]))
        s2 = self.singular_values ** 2
        return int(self.W.shape[1] - np.sum(s2 > null_tol * s2[0])) if len(s2) else int(self.W.shape[1])


@dataclass
class LearnedKernels:
    """Learned phi^E_{k,k'} (and phi^A_{k,k'}) with a scaling constant c_k per receiving type."""

    spaces_E: Dict[Tuple[int, int], FunctionSpace]
    coef_E: Dict[Tuple[int, int], np.ndarray]
    spaces_A: Dict[Tuple[int, int], FunctionSpace] = field(default_factory=dict)
    coef_A: Dict[Tuple[int, int], np.ndarray] = field(default_factory=dict)
    scale: Dict[int, float] = field(default_factory=dict)

    def c(self, k):
        return self.scale.get(k, 1.0)

    def phi_E(self, k, kp):
        """c_k phi_hat^E_{k,k'} as a callable (with .derivative())."""
        return self.spaces_E[(k, kp)].function(self.c(k) * self.coef_E[(k, kp)])

    def phi_A(self, k, kp):
        return self.spaces_A[(k, kp)].function(self.c(k) * self.coef_A[(k, kp)])

    def kernels_E(self):
        return {key: self.phi_E(*key) for key in self.coef_E}

    def kernels_A(self):
        return {key: self.phi_A(*key) for key in self.coef_A}

    def with_scale(self, scale):
        return LearnedKernels(self.spaces_E, dict(self.coef_E), self.spaces_A, dict(self.coef_A), dict(scale))

    def flip(self, k):
        """Change the sign of every kernel received by type k."""
        for d in (self.coef_E, self.coef_A):
            for key in d:
                if key[0] == k:
                    d[key] = -d[key]

    def as_system(self, template, known_E=None, known_A=None):
        """The template system (types, order, known non-collective force) driven by the learned kernels.

        Only learned kernels are used: the template's kernels are not inherited. Kernels that are known
        rather than learned are passed explicitly as known_E, known_A = {(k, k'): phi}."""
        phi_E = {**(known_E or {}), **self.kernels_E()}
        phi_A = {**(known_A or {}), **self.kernels_A()} or None
        return template.with_kernels(phi_E, phi_A)


class FitResult(NamedTuple):
    """What learn returns: the learned kernels and the outcome per receiving type.

    Unpacks as before: learned, results = learn(...)."""

    kernels: LearnedKernels
    by_type: Dict[int, ReceivingResult]

    def summary(self, null_tol=1e-10):
        """One line per receiving type. For a zero right-hand side: the dimension of the space, the
        observable dimension (rank G_k), lambda_1, lambda_2 and the number of null directions, i.e.
        eigenvalues below null_tol * lambda_max, all of which fit the data equally well.
        For least squares: the residual and the number of directions that leave the fit unchanged."""
        lines = []
        for k, r in sorted(self.by_type.items()):
            head = f"type {k}  {r.regime:<13}  dim {r.ops.n:>4}  observable {r.W.shape[1]:>4}"
            if r.regime == "zero-rhs":
                lam = r.eigenvalues
                l2 = lam[1] if len(lam) > 1 else float("nan")
                lines.append(f"{head}  lambda_1 {lam[0]:9.1e}  lambda_2 {l2:9.1e}  null {r.nullity(null_tol)}")
            else:
                lines.append(f"{head}  residual {r.residual:9.1e}  null {r.nullity(null_tol)}")
        return "\n".join(lines)

    def diagnose(self, null_tol=1e-10):
        """What the data determine within the chosen hypothesis space, per receiving type: observable
        dimension, numerical nullity (eigenvalues at most null_tol * lambda_max), lambda_1, lambda_2 and
        the spectral gap. Returns diagnostics.Diagnosis, which prints as a report."""
        from .diagnostics import identifiability
        return identifiability(self, null_tol)

    def admissible(self, k=0, n=5, null_tol=1e-10, rng=None):
        """Kernel blocks of receiving type k that fit the data as well as the estimate, within the
        tolerance null_tol, see diagnostics.admissible_kernels."""
        from .diagnostics import admissible_kernels
        return admissible_kernels(self, k, n, null_tol, rng)

    def eigenmodes(self, k=0, n=5):
        """The first n generalized eigenvectors of receiving type k as kernel blocks, with their
        eigenvalues (zero right-hand side), see diagnostics.eigenmodes."""
        from .diagnostics import eigenmodes
        return eigenmodes(self, k, n)

    def plot_ambiguity(self, snap, k=0, n=2, true_kernels=None, null_tol=1e-10, rng=0, path=None, names=None):
        """Plot kernels that explain the same steady states, see plotting.plot_ambiguity."""
        from .plotting import plot_ambiguity
        return plot_ambiguity(snap, self, k, n, true_kernels, null_tol, rng, path, names)

    # ------------------------------------------------------------------ convenience
    def kernel(self, k=0, kp=0, kind="E"):
        """The learned kernel phi^E_{k,k'} (or phi^A_{k,k'} with kind="A"), scaled by c_k, as a callable."""
        return self.kernels.phi_E(k, kp) if kind == "E" else self.kernels.phi_A(k, kp)

    def spectrum(self, k=0):
        """lambda_{k,1}, lambda_{k,2}, their ratio and the gap of receiving type k (zero right-hand side)."""
        from .diagnostics import spectrum
        return spectrum(self.by_type[k])

    def calibrate(self, snap, template, x0s, T_types, v0s=None, rng=0, return_details=False, **scale_kwargs):
        """Sign and scale of the kernels of zero right-hand-side types (Sections 3.5, 3.6).

        The sign is chosen by the energy comparison, the scale by Algorithm 1 from M_est observed initial
        states x0s (and v0s) and stopping times T_types. Keyword arguments go to recover_scale (tol,
        criterion, t_max, correct_tol, ...). Returns a new FitResult; types with a nonzero right-hand side
        are left as they are."""
        from .sign_scale import choose_signs, recover_scale
        zero = [k for k, r in self.by_type.items() if r.regime == "zero-rhs"]
        if not zero:
            return (self, {}) if return_details else self
        learned = self.kernels.with_scale(self.kernels.scale)
        choose_signs(snap, learned, types_zero_rhs=zero, rng=rng)
        learned, details = recover_scale(template, learned, x0s, T_types, v0s, **scale_kwargs)
        fit = FitResult(learned, self.by_type)
        return (fit, details) if return_details else fit

    def as_system(self, template, known_E=None, known_A=None):
        """The template system (types, order, known force) driven by the learned kernels."""
        return self.kernels.as_system(template, known_E, known_A)

    def plot(self, snap, true_kernels=None, path=None, normalize=None, names=None, snap_ref=None):
        """Learned kernels over rho_T, with the true kernels if given. normalize defaults to True when
        some type has a zero right-hand side and has not been calibrated."""
        from .plotting import plot_kernels
        if normalize is None:
            normalize = any(r.regime == "zero-rhs" and k not in self.kernels.scale for k, r in self.by_type.items())
        return plot_kernels(snap, self.kernels, true_kernels, path, normalize, names, snap_ref)

    def plot_selection(self, k=0, path=None):
        """Heat map of the candidate spaces of the automatic selection (learn with basis="auto")."""
        from .plotting import plot_selection
        sel = self.by_type[k].selection
        if sel is None:
            raise ValueError('no selection was made: call learn(snap, basis="auto")')
        return plot_selection(sel["table"], sel["spec"], path)

    def animate(self, template, x0, v0=None, true_system=None, path=None, **kwargs):
        """Side-by-side movie of the true and the learned dynamics from the same initial state, see
        plotting.animate. The learned system is the template driven by the learned kernels, so
        calibrate first to compare time scales."""
        from .plotting import animate
        return animate(true_system or template, self.as_system(template), x0, v0, path, **kwargs)


def learn(snap: Snapshots, spaces_E=None, spaces_A=None, force=None, regime="auto", rhs_tol=1e-6, ker_tol=1e-12,
          observable=None, basis=None, **space_options):
    """Learn all kernels from the snapshots.

    spaces_E, spaces_A : {(k, k'): FunctionSpace}, e.g. from basis.build_spaces, or a build_spaces
                         specification such as dict(kind="bspline", P_tol=0.01, degree=3).
    basis              : instead of spaces_E, the kind of space ("bspline" or "piecewise") with
                         space_options (P_tol, degree, clamped), or "auto" to choose the space of each
                         receiving type from the spectrum as in Appendix C (diagnostics.select_space;
                         space_options are passed to it, e.g. degrees=(1, 2, 3)).
    force              : known non-collective force f^E(x) or f^EA(x, v), subtracted from the data.
                         It needs the observed derivatives: pass zeros for a static state.
    regime             : "auto", "zero-rhs" or "least-squares". With "auto" a receiving type whose
                         right-hand side has type-weighted rms <= rhs_tol is treated as zero-rhs.
                         Snapshots without derivatives and without a force are static data (zero-rhs).
    ker_tol            : relative threshold below which eigenvalues of G_k are treated as ker G_k.
    observable         : {k: W} or {k: ReceivingResult} fixing the observable subspace per receiving
                         type, e.g. results of noise-free data (Appendix C keeps ker G of clean data).
    Returns FitResult(kernels, by_type), which unpacks as (LearnedKernels, {k: ReceivingResult}).
    """
    if snap.deriv is None and force is not None:
        raise ValueError("a known force needs the observed derivatives: pass deriv (zeros for a static state)")
    selections = {}
    if spaces_E is None:
        if basis is None:
            raise ValueError('give spaces_E or basis ("bspline", "piecewise" or "auto")')
        if basis == "auto":
            from .diagnostics import select_space
            per_block = {}
            for k in range(snap.K):
                spec, table = select_space(snap, k, **space_options)
                if spec is None:
                    raise ValueError(f"no candidate space passed the spectral tests for receiving type {k}")
                selections[k] = dict(spec=spec, table=table)
                per_block.update({(k, kp): spec for kp in range(snap.K)})
            spaces_E = build_spaces(snap, per_block)
        else:
            spaces_E = build_spaces(snap, dict(kind=basis, **space_options))
    elif isinstance(spaces_E, dict) and "kind" in spaces_E:
        spaces_E = build_spaces(snap, spaces_E)
    if isinstance(spaces_A, dict) and "kind" in spaces_A:
        spaces_A = build_spaces(snap, spaces_A)
    rhs = snap.right_hand_side(force) if snap.deriv is not None else None
    coef_E, coef_A, results = {}, {}, {}
    for k in range(snap.K):
        W0 = None if observable is None else observable[k]
        W0 = getattr(W0, "W", W0)
        ops, W, lam, vecs = solve_spectrum(snap, k, spaces_E, spaces_A, ker_tol, W0)
        Ck = snap.types == k
        b = None if rhs is None else rhs[:, Ck, :].reshape(-1, snap.d)
        rhs_rms = 0.0 if b is None else float(np.sqrt(ops.scale * np.sum(b ** 2)))
        mode = regime if regime != "auto" else ("zero-rhs" if rhs_rms <= rhs_tol else "least-squares")
        if mode == "zero-rhs":
            res = ReceivingResult(k, mode, rhs_rms, ops, vecs[:, 0], lam, vecs, W=W)
        elif mode == "least-squares":
            if b is None:
                raise ValueError("least squares needs the observed derivatives")
            A = np.concatenate([P @ W for P in ops.Psi], axis=0)
            y = np.concatenate([b[:, c] for c in range(snap.d)])
            U, sv, Vt = np.linalg.svd(A, full_matrices=False)
            keep = sv > max(A.shape) * np.finfo(float).eps * (sv[0] if len(sv) else 0.0)
            z = Vt[keep].T @ ((U[:, keep].T @ y) / sv[keep])            # minimum-norm solution
            V = Vt.T if Vt.shape[0] == A.shape[1] else np.linalg.qr(Vt.T, mode="complete")[0]
            residual = float(ops.scale * np.sum((A @ z - y) ** 2))
            res = ReceivingResult(k, mode, rhs_rms, ops, W @ z, residual=residual, W=W,
                                  singular_values=sv, null_vectors=V)
        else:
            raise ValueError(f"unknown regime {regime!r}")
        for (kind, kp), c in ops.split(res.coef).items():
            (coef_E if kind == "E" else coef_A)[(k, kp)] = c
        res.selection = selections.get(k)
        results[k] = res
    learned = LearnedKernels(dict(spaces_E), coef_E, dict(spaces_A or {}), coef_A)
    return FitResult(learned, results)
