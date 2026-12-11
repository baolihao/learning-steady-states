"""Anticipation dynamics (Section 4.2.3).

Agents react to the anticipated positions x_i + tau v_i. Both kernels come from one radial potential U:
    dv_i/dt = (tau / N) sum_{j != i} [ phi^E(r_ij, xi_ij) (x_j - x_i) + phi^A(r_ij) (v_j - v_i) ],
    xi_ij = (x_j - x_i)^T (v_j - v_i),
    phi^A(r) = U'(r) / r,   phi^E(r, xi) = -U'(r) xi / r^3 + U''(r) xi / r^2 + U'(r) / (tau r).
Writing phi = U'/r, so that U'' = phi + r phi', this is
    phi^A = phi,            phi^E(r, xi) = phi'(r) xi / r + phi(r) / tau.

On a rigid flock v_j - v_i = 0, so xi = 0, the alignment term vanishes and tau phi^E(r, 0) = phi(r): the data
see the single function phi = U'/r, which is learned up to scale like a static kernel. The potential and
both kernels are then reconstructed from it.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .systems import InteractionSystem


def derivative(f, h=1e-6):
    """Central difference of a scalar function, as used to differentiate a learned kernel."""
    return lambda r: (f(np.asarray(r) + h) - f(np.asarray(r) - h)) / (2.0 * h)


class AnticipationSystem(InteractionSystem):
    """Second-order single-species system driven by phi = U'/r. phi_E = {(0, 0): phi}.
    phi_prime is the derivative of phi (computed by central differences if not given)."""

    def __init__(self, N, phi, tau=40.0, phi_prime=None, d=2):
        super().__init__(np.zeros(N, int), {(0, 0): phi}, order=2, d=d)
        self.tau = tau
        self.phi = phi
        self.phi_prime = phi_prime if phi_prime is not None else derivative(phi)

    def interaction(self, x, v=None):
        dx = x[None, :, :] - x[:, None, :]
        dv = v[None, :, :] - v[:, None, :]
        r = np.linalg.norm(dx, axis=-1)
        np.fill_diagonal(r, 1.0)
        xi = np.sum(dx * dv, axis=-1)
        phi, dphi = self.phi(r), self.phi_prime(r)
        WE = dphi * xi / r + phi / self.tau
        WA = phi.copy()
        np.fill_diagonal(WE, 0.0)
        np.fill_diagonal(WA, 0.0)
        return self.tau / self.N * (np.einsum("ij,ijk->ik", WE, dx) + np.einsum("ij,ijk->ik", WA, dv))

    def with_kernels(self, phi_E, phi_A=None):
        """The same anticipation system driven by another phi = U'/r (phi_E[(0, 0)])."""
        phi = phi_E[(0, 0)]
        dphi = phi.derivative() if hasattr(phi, "derivative") else None
        return AnticipationSystem(self.N, phi, self.tau, dphi, self.d)


def reconstruct(phi_hat, tau, r_lo, r_hi, n=4000):
    """Potential and kernels from a learned phi_hat = U'/r.

    Returns U_hat(r) = int_{r_lo}^r s phi_hat(s) ds (tabulated on [r_lo, r_hi]), phi_A_hat(r) and
    phi_E_hat(r, xi), all carrying the scaling constant of phi_hat.
    """
    grid = np.linspace(r_lo, r_hi, n)
    U = cumulative_trapezoid(grid * phi_hat(grid), grid, initial=0.0)
    dphi = phi_hat.derivative() if hasattr(phi_hat, "derivative") else derivative(phi_hat)
    return dict(
        U=lambda r: np.interp(r, grid, U),
        phi_A=phi_hat,
        phi_E=lambda r, xi: dphi(r) * xi / r + phi_hat(r) / tau,
    )
