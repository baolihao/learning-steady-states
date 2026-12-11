"""Finite-dimensional operators of Section 3.4 and Appendix A, for one receiving type k.

For coefficients a of phi_k = sum_l a_l psi_{k,l} (all source types k', and phi^A for second order),
the collective term on the receiving agents of type k is Psi_k a, with
    column of psi^{k,k'}_eta : sum_{j in C_{k'}, j != i} psi^{k,k'}_eta(r_ij) (x_j - x_i) / N_{k'},  i in C_k,
and the same with (v_j - v_i) for an alignment basis function. Then
    H_k = Psi_k^T Psi_k / (M N_k),
    G_k = block-diagonal Gram matrix of the rho_T-weighted inner product (eq. weighted_norm),
          weight r^2 for phi^E and s^2 = |v_j - v_i|^2 for phi^A.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh

from .basis import FunctionSpace
from .data import PairBlock, Snapshots


@dataclass
class BlockDesign:
    kind: str                  # "E" or "A"
    kp: int                    # source type
    space: FunctionSpace
    B: sp.csr_matrix           # basis values at the pair distances, (P, n)
    pairs: PairBlock
    weight: np.ndarray         # r^2 or s^2 at each pair
    offset: int                # first coefficient of this block in a


@dataclass
class ReceivingOperators:
    """Psi_k (one sparse matrix per coordinate), H_k, G_k and the layout of the coefficient vector."""

    k: int
    blocks: List[BlockDesign]
    Psi: List[sp.csr_matrix]
    H: np.ndarray
    G: np.ndarray
    scale: float               # 1 / (M N_k)

    @property
    def n(self):
        return self.H.shape[0]

    def apply(self, a):
        """Psi_k a as an array of shape (M N_k, d)."""
        return np.stack([P @ a for P in self.Psi], axis=1)

    def split(self, a):
        """Coefficient vector -> {("E" or "A", k'): coefficients of that block}."""
        return {(b.kind, b.kp): a[b.offset:b.offset + b.space.dim] for b in self.blocks}


def assemble(snap: Snapshots, k: int, spaces_E: Dict[Tuple[int, int], FunctionSpace],
             spaces_A: Optional[Dict[Tuple[int, int], FunctionSpace]] = None) -> ReceivingOperators:
    blocks, offset = [], 0
    for kind, spaces in (("E", spaces_E), ("A", spaces_A or {})):
        for kp in range(snap.K):
            if (k, kp) not in spaces:
                continue
            pairs = snap.block(k, kp)
            if kind == "A" and pairs.du is None:
                raise ValueError("alignment kernels need velocities in the snapshots")
            space = spaces[(k, kp)]
            w = pairs.r ** 2 if kind == "E" else np.sum(pairs.du ** 2, 1)
            blocks.append(BlockDesign(kind, kp, space, space.design(pairs.r), pairs, w, offset))
            offset += space.dim
    if not blocks:
        raise ValueError(f"no hypothesis space acts on receiving type {k}")

    Psi = []
    for c in range(snap.d):
        cols = []
        for b in blocks:
            vec = b.pairs.dr[:, c] if b.kind == "E" else b.pairs.du[:, c]
            S = sp.csr_matrix((vec / snap.Nk[b.kp], (b.pairs.rows, np.arange(len(vec)))),
                              shape=(b.pairs.n_rows, len(vec)))
            cols.append(S @ b.B)
        Psi.append(sp.hstack(cols).tocsr())
    scale = 1.0 / (snap.M * snap.Nk[k])
    H = scale * sum((P.T @ P).toarray() for P in Psi)
    G = np.zeros_like(H)
    for b in blocks:
        n = b.space.dim
        G[b.offset:b.offset + n, b.offset:b.offset + n] = (b.B.T @ b.B.multiply(b.weight[:, None])).toarray() / len(b.weight)
    return ReceivingOperators(k, blocks, Psi, 0.5 * (H + H.T), 0.5 * (G + G.T), scale)


def range_of_G(G, tol=1e-12):
    """Columns W with W^T G W = I spanning range(G); directions below tol * max eigenvalue form ker G.
    Kernels that agree rho_T-almost everywhere are identified, so H is used through its image in L^2(rho_T)."""
    g, V = np.linalg.eigh(G)
    keep = g > tol * g.max()
    return V[:, keep] / np.sqrt(g[keep])


def solve_spectrum(snap: Snapshots, k, spaces_E, spaces_A=None, ker_tol=1e-12, observable=None, vectors=True):
    """Operators of receiving type k, a G_k-orthonormal basis W of the observable subspace (range G_k),
    and the generalized eigenvalues of H_k on it, with the eigenvectors in the full coefficient layout
    if vectors=True (otherwise None).

    observable: a basis W to use instead of range(G_k), e.g. that of noise-free data, so that spectra
    of perturbed data are computed on the same subspace (Appendix C). Used by learn and by
    diagnostics.select_space, so that both follow the same numerical rules.
    """
    ops = assemble(snap, k, spaces_E, spaces_A)
    W = range_of_G(ops.G, ker_tol) if observable is None else observable
    A = W.T @ ops.H @ W
    if not vectors:
        return ops, W, eigh(A, eigvals_only=True), None
    lam, U = eigh(A)
    return ops, W, lam, W @ U
