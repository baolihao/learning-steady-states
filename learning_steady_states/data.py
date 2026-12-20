"""Steady-state snapshots (Section 3) and their pair geometry.

A data set is M independent snapshots of N agents. For a first-order system each snapshot holds
positions x and the observed velocities dx/dt, for a second-order system positions x, velocities v
and the observed accelerations dv/dt. Pairs are grouped by (receiving type k, source type k').
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .systems import InteractionSystem, SteadyState, simulate


@dataclass
class PairBlock:
    """All ordered pairs (i, j), i of type k and j != i of type k', over the M snapshots.

    r    : (P,) distances r_ij.
    dr   : (P, d) relative positions x_j - x_i.
    du   : (P, d) relative velocities v_j - v_i (second order), else None.
    rows : (P,) index of the receiving agent i among the M * N_k receiving rows (m * N_k + local index).
    """

    r: np.ndarray
    dr: np.ndarray
    du: Optional[np.ndarray]
    rows: np.ndarray
    n_rows: int


@dataclass
class Snapshots:
    """x : (M, N, d) positions, v : (M, N, d) velocities (second order),
    deriv : (M, N, d) observed dx/dt (order 1) or dv/dt (order 2), types : (N,) agent types."""

    x: np.ndarray
    types: np.ndarray
    order: int = 1
    v: Optional[np.ndarray] = None
    deriv: Optional[np.ndarray] = None
    _blocks: dict = field(default_factory=dict, init=False, repr=False)

    @classmethod
    def from_positions(cls, x, types=None, velocities=None):
        """First-order snapshots from positions x of shape (M, N, d). types defaults to one species.
        velocities (dx/dt, same shape) are needed only for a nonzero right-hand side (moving flocks)."""
        x = np.asarray(x, float)
        types = np.zeros(x.shape[1], int) if types is None else types
        return cls(x, types, order=1, deriv=None if velocities is None else np.asarray(velocities, float))

    @classmethod
    def from_states(cls, x, v, accelerations=None, types=None):
        """Second-order snapshots from positions and velocities, shape (M, N, d), and the accelerations
        dv/dt if observed (zero for flocks; see with_centripetal_accelerations for rigid rotation)."""
        x = np.asarray(x, float)
        types = np.zeros(x.shape[1], int) if types is None else types
        return cls(x, types, order=2, v=np.asarray(v, float),
                   deriv=None if accelerations is None else np.asarray(accelerations, float))

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.types = np.asarray(self.types, int)
        self.M, self.N, self.d = self.x.shape
        self.K = int(self.types.max()) + 1
        self.Nk = np.bincount(self.types, minlength=self.K)

    def block(self, k, kp):
        """Pair geometry of the (k, k') block, cached."""
        if (k, kp) not in self._blocks:
            Ck, Ckp = np.where(self.types == k)[0], np.where(self.types == kp)[0]
            local = {i: a for a, i in enumerate(Ck)}
            ii, jj = np.meshgrid(Ck, Ckp, indexing="ij")
            keep = ii != jj
            ii, jj = ii[keep], jj[keep]
            dr = self.x[:, jj, :] - self.x[:, ii, :]
            du = self.v[:, jj, :] - self.v[:, ii, :] if self.v is not None else None
            rows = (np.arange(self.M)[:, None] * len(Ck) + np.array([local[i] for i in ii])[None, :]).ravel()
            self._blocks[(k, kp)] = PairBlock(
                r=np.linalg.norm(dr, axis=-1).ravel(), dr=dr.reshape(-1, self.d),
                du=None if du is None else du.reshape(-1, self.d), rows=rows, n_rows=self.M * len(Ck))
        return self._blocks[(k, kp)]

    def distances(self, k, kp):
        """Samples of the empirical rho^M_{T,k,k'} (eq. rhoMT), each unordered pair once when k = k'."""
        Ck, Ckp = np.where(self.types == k)[0], np.where(self.types == kp)[0]
        ii, jj = np.meshgrid(Ck, Ckp, indexing="ij")
        keep = ii < jj if k == kp else np.ones_like(ii, bool)
        return np.linalg.norm(self.x[:, jj[keep], :] - self.x[:, ii[keep], :], axis=-1).ravel()

    def right_hand_side(self, force: Optional[Callable] = None):
        """Observed left-hand side minus the known non-collective force, shape (M, N, d)."""
        if self.deriv is None:
            raise ValueError("snapshots carry no observed derivative")
        b = self.deriv.copy()
        if force is not None:
            for m in range(self.M):
                b[m] -= force(self.x[m]) if self.order == 1 else force(self.x[m], self.v[m])
        return b

    def with_position_noise(self, sigma, rng=None):
        """Positions perturbed as x + gamma (cos t, sin t), gamma ~ N(0, sigma^2), t ~ U[0, 2 pi) (d = 2)."""
        rng = np.random.default_rng(rng)
        gamma = rng.normal(0.0, sigma, self.x.shape[:2])
        ang = rng.uniform(0.0, 2 * np.pi, self.x.shape[:2])
        x = self.x + gamma[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1)
        return Snapshots(x, self.types, self.order, self.v, self.deriv)

    def with_centripetal_accelerations(self):
        """Snapshots whose accelerations are reconstructed from x and v by eq. (centripetal), for rigidly
        rotating (milling) states where dv/dt is not observed."""
        deriv = np.stack([centripetal_acceleration(self.x[m], self.v[m]) for m in range(self.M)])
        return Snapshots(self.x, self.types, self.order, self.v, deriv)

    def subset(self, idx):
        idx = np.asarray(idx)
        return Snapshots(self.x[idx], self.types, self.order,
                         None if self.v is None else self.v[idx],
                         None if self.deriv is None else self.deriv[idx])


def centripetal_acceleration(x, v):
    """Eq. (centripetal): dv_i/dt = -|v_i|^2 / |x_i - xbar|^2 (x_i - xbar), the acceleration of a rigid
    rotation about the center xbar. It uses only the speed, so it holds for both senses of rotation."""
    xc = x - x.mean(0)
    return -(np.sum(v ** 2, 1) / np.sum(xc ** 2, 1))[:, None] * xc


@dataclass
class Ensemble:
    """Snapshots together with the information Algorithm 1 uses: initial states and stopping times."""

    snapshots: Snapshots
    x0: np.ndarray
    v0: Optional[np.ndarray]
    T: np.ndarray            # (M,) stopping times
    T_types: np.ndarray      # (M, K) first stopping time of each type
    states: List[SteadyState]
    discarded: int = 0       # runs left out because they did not reach the criterion


def generate(system: InteractionSystem, sample_x0, M, rng=None, sample_v0=None, keep_unconverged=False,
             max_draws=None, **sim_kwargs):
    """Simulate independent initial conditions to a steady state (keyword arguments go to simulate).

    sample_x0(rng) -> (N, d) and sample_v0(rng) -> (N, d) draw the initial positions and velocities.
    Runs that end at t_max or fail without meeting the criterion are left out, with a warning, unless
    keep_unconverged=True. Runs with criterion=None (sampling at a fixed time) are always kept.
    max_draws: draw initial conditions until M runs are kept or max_draws have been drawn (default M,
    i.e. M draws), for systems where only part of the runs settle before t_max.
    """
    rng = np.random.default_rng(rng)
    x0s, v0s, states = [], [], []
    discarded = 0
    for _ in range(max(M, max_draws or M)):
        if len(states) == M:
            break
        x0 = sample_x0(rng)
        v0 = sample_v0(rng) if system.order == 2 else None
        s = simulate(system, x0, v0, **sim_kwargs)
        if s.status in ("t_max", "failed") and not keep_unconverged:
            discarded += 1
            continue
        states.append(s)
        x0s.append(x0)
        v0s.append(v0)
    if discarded:
        warnings.warn(f"{discarded} of {discarded + len(states)} runs did not reach the stopping criterion "
                      f"and were left out")
    if not states:
        raise RuntimeError("no run reached the stopping criterion: raise t_max or tol")
    snaps = Snapshots(np.stack([s.x for s in states]), system.types, system.order,
                      np.stack([s.v for s in states]) if system.order == 2 else None,
                      np.stack([s.deriv for s in states]))
    return Ensemble(snaps, np.stack(x0s), np.stack(v0s) if system.order == 2 else None,
                    np.array([s.T for s in states]), np.stack([s.T_types for s in states]), states, discarded)
