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
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import eigh

from .basis import FunctionSpace
from .data import Snapshots
from .operators import ReceivingOperators, assemble, range_of_G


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

    def as_system(self, template):
        """The template system (types, order, force) driven by the learned kernels."""
        return template.with_kernels(self.kernels_E(), self.kernels_A() if self.coef_A else None)


def learn(snap: Snapshots, spaces_E, spaces_A=None, force=None, regime="auto", rhs_tol=1e-6, ker_tol=1e-12):
    """Learn all kernels from the snapshots.

    spaces_E, spaces_A : {(k, k'): FunctionSpace}, e.g. from basis.build_spaces.
    force              : known non-collective force f^E(x) or f^EA(x, v), subtracted from the data.
    regime             : "auto", "zero-rhs" or "least-squares". With "auto" a receiving type whose
                         right-hand side has type-weighted rms <= rhs_tol is treated as zero-rhs.
    ker_tol            : relative threshold below which eigenvalues of G_k are treated as ker G_k.
    Returns (LearnedKernels, {k: ReceivingResult}).
    """
    rhs = snap.right_hand_side(force) if snap.deriv is not None else None
    coef_E, coef_A, results = {}, {}, {}
    for k in range(snap.K):
        ops = assemble(snap, k, spaces_E, spaces_A)
        Ck = snap.types == k
        b = None if rhs is None else rhs[:, Ck, :].reshape(-1, snap.d)
        rhs_rms = 0.0 if b is None else float(np.sqrt(ops.scale * np.sum(b ** 2)))
        mode = regime if regime != "auto" else ("zero-rhs" if rhs_rms <= rhs_tol else "least-squares")
        W = range_of_G(ops.G, ker_tol)
        if mode == "zero-rhs":
            lam, U = eigh(W.T @ ops.H @ W)
            vecs = W @ U
            res = ReceivingResult(k, mode, rhs_rms, ops, vecs[:, 0], lam, vecs)
        elif mode == "least-squares":
            if b is None:
                raise ValueError("least squares needs the observed derivatives")
            A = np.concatenate([P @ W for P in ops.Psi], axis=0)
            y = np.concatenate([b[:, c] for c in range(snap.d)])
            z, *_ = np.linalg.lstsq(A, y, rcond=None)
            a = W @ z
            residual = float(ops.scale * np.sum((A @ z - y) ** 2))
            res = ReceivingResult(k, mode, rhs_rms, ops, a, residual=residual)
        else:
            raise ValueError(f"unknown regime {regime!r}")
        for (kind, kp), c in ops.split(res.coef).items():
            (coef_E if kind == "E" else coef_A)[(k, kp)] = c
        results[k] = res
    learned = LearnedKernels(dict(spaces_E), coef_E, dict(spaces_A or {}), coef_A)
    return learned, results
