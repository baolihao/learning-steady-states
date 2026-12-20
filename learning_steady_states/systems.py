"""Interacting particle systems (Section 2) and their simulation to a collective steady state.

First-order system, eq. (1):
    dx_i/dt = f^E(x_i) + sum_{j != i} phi^E_{k_i,k_j}(|x_j - x_i|) (x_j - x_i) / N_{k_j}
Second-order system, eq. (2):
    dx_i/dt = v_i
    dv_i/dt = f^EA(x_i, v_i) + sum_{j != i} [phi^E_{k_i,k_j}(r_ij) (x_j - x_i)
                                            + phi^A_{k_i,k_j}(r_ij) (v_j - v_i)] / N_{k_j}

Agent types are integers 0, ..., K-1. A kernel dictionary maps (k, k') to the function that
describes how an agent of type k' acts on an agent of type k.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

Kernel = Callable[[np.ndarray], np.ndarray]
KernelDict = Dict[Tuple[int, int], Kernel]


@dataclass
class InteractionSystem:
    """A first-order (order=1) or second-order (order=2) system with K agent types.

    types : (N,) integer array with types[i] = k_i.
    phi_E : {(k, k'): phi^E_{k,k'}}.
    phi_A : {(k, k'): phi^A_{k,k'}}, second order only (optional).
    force : non-collective force, f^E(x) for order 1 and f^EA(x, v) for order 2, returning (N, d).
    """

    types: np.ndarray
    phi_E: KernelDict
    order: int = 1
    phi_A: Optional[KernelDict] = None
    force: Optional[Callable] = None
    d: int = 2
    _masks: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.types = np.asarray(self.types, dtype=int)
        self.N = len(self.types)
        self.K = int(self.types.max()) + 1
        self.Nk = np.bincount(self.types, minlength=self.K)
        off = ~np.eye(self.N, dtype=bool)
        for k in range(self.K):
            for kp in range(self.K):
                self._masks[(k, kp)] = (self.types[:, None] == k) & (self.types[None, :] == kp) & off

    # ------------------------------------------------------------------ right-hand side
    def _weights(self, r, kernels):
        W = np.zeros_like(r)
        for key, phi in kernels.items():
            m = self._masks[key]
            W[m] = phi(r[m]) / self.Nk[key[1]]
        return W

    def interaction(self, x, v=None):
        """Collective term of (1) or (2) at one configuration, shape (N, d)."""
        dx = x[None, :, :] - x[:, None, :]                 # dx[i, j] = x_j - x_i
        r = np.linalg.norm(dx, axis=-1)
        W = self._weights(r, self.phi_E)
        out = W @ x - W.sum(1)[:, None] * x
        if self.order == 2 and self.phi_A:
            WA = self._weights(r, self.phi_A)
            out = out + WA @ v - WA.sum(1)[:, None] * v
        return out

    def velocity_field(self, x, v=None):
        """dx/dt (order 1) or dv/dt (order 2) at one configuration, shape (N, d)."""
        out = self.interaction(x, v)
        if self.force is not None:
            out = out + (self.force(x) if self.order == 1 else self.force(x, v))
        return out

    def rhs(self, t, y):
        n = self.N * self.d
        if self.order == 1:
            return self.velocity_field(y.reshape(self.N, self.d)).ravel()
        x, v = y[:n].reshape(self.N, self.d), y[n:].reshape(self.N, self.d)
        return np.concatenate([v.ravel(), self.velocity_field(x, v).ravel()])

    def with_kernels(self, phi_E, phi_A=None):
        """Same system (types, order, force) with the given interaction kernels only."""
        return InteractionSystem(self.types, phi_E, self.order, phi_A, self.force, self.d)


# ---------------------------------------------------------------------- stopping criteria
def _milling_score(p, q):
    """I_mill of eq. (Imill) evaluated on the pair (p, q)."""
    y = p - p.mean(0)
    den = np.sum(np.linalg.norm(y, axis=1) * np.linalg.norm(q, axis=1))
    return np.sum(np.abs(y[:, 0] * q[:, 1] - y[:, 1] * q[:, 0])) / den if den > 0 else 0.0


def _monitored(system, y, criterion):
    """Per-agent quantity whose type-weighted rms defines the stopping criterion."""
    n = system.N * system.d
    if system.order == 1:
        xd = system.velocity_field(y.reshape(system.N, system.d))
        if criterion == "speed":                          # eq. (c1)
            return xd
        if criterion == "flock":                          # eq. (c1-flock)
            return xd - xd.mean(0)
    else:
        x, v = y[:n].reshape(system.N, system.d), y[n:].reshape(system.N, system.d)
        if criterion == "accel":                          # eq. (c2)
            return system.velocity_field(x, v)
    raise ValueError(f"criterion {criterion!r} is not defined for order {system.order}")


def _criterion(system, y, criterion, k=None):
    """Value compared with Tol. For "mill" it is 1 - I_mill evaluated on (v, dv/dt), as in the code
    behind the paper: it vanishes when every acceleration is perpendicular to the velocity measured
    from the mean velocity, which holds for a rigid rotation. Otherwise it is the (type-weighted) rms
    of the monitored quantity, over all agents (k=None) or over the agents of type k."""
    m = slice(None) if k is None else system.types == k
    if criterion == "mill":
        n = system.N * system.d
        x, v = y[:n].reshape(system.N, system.d), y[n:].reshape(system.N, system.d)
        return 1.0 - _milling_score(v[m], system.velocity_field(x, v)[m])
    q = _monitored(system, y, criterion)
    if k is None:
        return np.sqrt(np.sum(np.sum(q ** 2, 1) / system.Nk[system.types]))
    return np.sqrt(np.mean(np.sum(q[m] ** 2, 1)))


@dataclass
class Trajectory:
    """Saved path of one simulation: times t (n,), positions x (n, N, d), velocities v (n, N, d) or None."""

    t: np.ndarray
    x: np.ndarray
    v: Optional[np.ndarray]


@dataclass
class SteadyState:
    """End point of one simulation.

    x, v      : final positions (and velocities), shape (N, d).
    deriv     : dx/dt (order 1) or dv/dt (order 2) at the final state, the observed left-hand side.
    T         : stopping time of the whole system (t_max if the criterion was not met).
    T_types   : first time the criterion holds for the agents of each type, used by Algorithm 1;
                0 for a type that satisfies it from the start, NaN for one that never does.
    status    : "event" (criterion met), "initial" (met at t = 0), "t_max" (not met before t_max),
                "failed" (the integrator stopped) or "fixed-time" (criterion=None).
    trajectory: the path from t = 0 to T at n_save times, if simulate was asked to keep it.
    """

    x: np.ndarray
    v: Optional[np.ndarray]
    deriv: np.ndarray
    T: float
    T_types: np.ndarray
    status: str
    trajectory: Optional[Trajectory] = None

    @property
    def converged(self):
        """True when the stopping criterion was met (at t = 0 or later)."""
        return self.status in ("event", "initial")


def simulate(system, x0, v0=None, tol=1e-9, criterion="auto", t_max=1e4,
             rtol=1e-9, atol=1e-12, method="LSODA", n_save=None):
    """Integrate from (x0, v0) until the criterion is <= tol.

    criterion: "speed" (c1) or "flock" (c1-flock) for first order, "accel" (c2) or "mill" (milling,
    stops when 1 - I_mill(v, dv/dt) <= tol) for second order, "auto" for speed or accel, None to
    integrate up to t_max and sample there. See SteadyState for how the outcome is reported.
    n_save: keep the path at n_save equally spaced times in [0, T] (for plotting trajectories), or at the
            times of an array n_save.
    """
    if criterion == "auto":
        criterion = "speed" if system.order == 1 else "accel"
    y0 = np.asarray(x0, float).ravel()
    if system.order == 2:
        y0 = np.concatenate([y0, np.asarray(v0, float).ravel()])
    n = system.N * system.d
    keep = n_save is not None and (np.ndim(n_save) > 0 or bool(n_save))   # keep the path

    def state(y):
        x = y[:n].reshape(system.N, system.d)
        v = y[n:].reshape(system.N, system.d) if system.order == 2 else None
        return x, v, system.velocity_field(x, v)

    def path(sol):
        if not keep:
            return None
        if np.ndim(n_save):                                       # given times, within [0, T]
            t = np.clip(np.asarray(n_save, float), 0.0, sol.t[-1])
        else:
            t = np.linspace(0.0, sol.t[-1], int(n_save))
        Y = sol.sol(t).T if sol.sol is not None else np.repeat(sol.y[:, -1][None], len(t), 0)
        x = Y[:, :n].reshape(len(t), system.N, system.d)
        v = Y[:, n:].reshape(len(t), system.N, system.d) if system.order == 2 else None
        return Trajectory(t, x, v)

    if criterion is None:
        sol = solve_ivp(system.rhs, (0.0, t_max), y0, method=method, rtol=rtol, atol=atol,
                        dense_output=keep)
        status = "fixed-time" if sol.status == 0 else "failed"
        return SteadyState(*state(sol.y[:, -1]), sol.t[-1], np.full(system.K, np.nan), status, path(sol))

    met_at_start = np.array([_criterion(system, y0, criterion, k) <= tol for k in range(system.K)])
    if _criterion(system, y0, criterion) <= tol:
        T_types = np.where(met_at_start, 0.0, np.nan)
        traj = None
        if keep:
            x, v, _ = state(y0)
            traj = Trajectory(np.zeros(1), x[None], None if v is None else v[None])
        return SteadyState(*state(y0), 0.0, T_types, "initial", traj)

    def total(t, y):
        return _criterion(system, y, criterion) - tol
    total.terminal, total.direction = True, -1
    events = [total]
    for k in range(system.K):
        def by_type(t, y, k=k):
            return _criterion(system, y, criterion, k) - tol
        by_type.terminal, by_type.direction = False, -1
        events.append(by_type)

    sol = solve_ivp(system.rhs, (0.0, t_max), y0, method=method, rtol=rtol, atol=atol, events=events,
                    dense_output=keep)
    status = {1: "event", 0: "t_max"}.get(sol.status, "failed")
    T_types = np.full(system.K, np.nan)
    for k in range(system.K):
        if met_at_start[k]:
            T_types[k] = 0.0
        elif len(sol.t_events[k + 1]):
            T_types[k] = sol.t_events[k + 1][0]
        elif status == "event" and _criterion(system, sol.y[:, -1], criterion, k) <= tol * (1 + 1e-6):
            T_types[k] = sol.t[-1]                 # met at the same step as the whole system
    return SteadyState(*state(sol.y[:, -1]), sol.t[-1], T_types, status, path(sol))
