"""The examples of Section 4 with the settings of the paper, in one place.

Examples (examples/) and the appendix experiments (experiments/) read their settings from here, so
that a change of a parameter in the paper is made once. Each case gives the model, the initial
distributions, the stopping criterion and tolerance, the hypothesis space of Section 4 and how the
kernels are learned.

    case = cases.get("crystal")
    ens  = case.generate(M=250, rng=0)            # steady states with the settings of the paper
    snap = case.snapshots(ens)                    # observed data (centripetal accelerations if needed)
    fit  = case.learn(snap)                       # Section 4 hypothesis space, force subtracted if known

Common settings (Table 1): N = 40, M = 250, M_true = 2000, d = 2, 10 trials, LSODA with rtol = 1e-9 and
atol = 1e-12, Tol = 1e-9 for static and semi-static states and 1e-6 for milling.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from . import models
from .basis import build_spaces
from .data import generate
from .learn import learn

M_DEFAULT, M_TRUE, TRIALS = 250, 2000, 10


@dataclass(frozen=True)
class Case:
    """One example of Section 4.

    model          : N -> (system, sample_x0), the system with N agents and the initial positions.
    v0             : initial velocities of second-order systems, "uniform" on [0, 1]^d or "zero".
    sim            : keyword arguments of simulate (tolerance, criterion, t_max).
    space          : hypothesis space of Section 4, a build_spaces specification.
    scale_ambiguous: zero right-hand side, so sign and scale are recovered afterwards (Algorithm 1).
    accelerations  : "observed", or "centripetal" when dv/dt is reconstructed by eq. (centripetal).
    draws          : at most draws * M initial conditions are drawn until M runs reach the criterion.
                     t_max is large (1e6) so that runs end by the criterion, except for the static
                     predator-prey system, where runs that have not settled by t = 6000 are left out.
    names          : letters of the types, for labels.
    sigma_max      : largest noise level of the noise figure (Appendix B).
    N_values       : numbers of agents of the N-dependence figure (Appendix B).
    """

    name: str
    section: str
    model: Callable[[int], tuple]
    sim: Dict
    space: Dict
    scale_ambiguous: bool
    N: int = 40
    v0: Optional[str] = None
    accelerations: str = "observed"
    draws: int = 1
    names: Optional[Dict[int, str]] = None
    sigma_max: float = 0.1
    N_values: Tuple[int, ...] = (10, 20, 40, 80)
    extra: Dict = field(default_factory=dict)

    def system(self, N=None):
        """(system, sample_x0, sample_v0) with N agents (default: the N of the paper)."""
        N = N or self.N
        system, sample_x0 = self.model(N)
        sample_v0 = None
        if self.v0 == "uniform":
            sample_v0 = lambda rng, n=N: rng.uniform(0.0, 1.0, (n, 2))
        elif self.v0 == "zero":
            sample_v0 = lambda rng, n=N: np.zeros((n, 2))
        return system, sample_x0, sample_v0

    def simulate_kwargs(self, **override):
        return {**self.sim, **override}

    def generate(self, M=M_DEFAULT, rng=None, N=None, **override):
        """M steady states with the settings of the paper (keyword arguments override them)."""
        system, sample_x0, sample_v0 = self.system(N)
        return generate(system, sample_x0, M, rng=rng, sample_v0=sample_v0, max_draws=self.draws * M,
                        **self.simulate_kwargs(**override))

    def snapshots(self, ens):
        """The observed data: snapshots of the ensemble, with centripetal accelerations if the case asks."""
        snap = ens.snapshots
        return snap.with_centripetal_accelerations() if self.accelerations == "centripetal" else snap

    def learn(self, snap, space=None, N=None, **kwargs):
        """learn(...) on the space of Section 4 (or space), with the known force of the case subtracted."""
        system = self.system(N or _agents(snap))[0]
        spaces = build_spaces(snap, space or self.space)
        return learn(snap, spaces, force=getattr(system, "force", None), **kwargs)

    def fit(self, ens, M_est=5, calibrate=True, rng=0, space=None, scale_kwargs=None, **kwargs):
        """Learn from an ensemble of this case and, for a zero right-hand side, recover sign and scale
        from the first M_est initial states and stopping times (Sections 3.5, 3.6). Returns a FitResult.
        scale_kwargs go to recover_scale, other keyword arguments to learn. For one species the closed form
        of Algorithm 1 is refined with correct_tol=True, which re-evaluates the learned stopping times at the
        tolerance Tol / c (pass scale_kwargs=dict(correct_tol=False) for the plain closed form)."""
        snap = self.snapshots(ens)
        N = _agents(snap)
        fit = self.learn(snap, space=space, N=N, **kwargs)
        if not (calibrate and self.scale_ambiguous):
            return fit
        template = self.system(N)[0]
        v0s = None if ens.v0 is None else ens.v0[:M_est]
        return fit.calibrate(snap, template, ens.x0[:M_est], ens.T_types[:M_est], v0s, rng=rng,
                             **{**self.sim, "correct_tol": True, **(scale_kwargs or {})})


def _agents(snap):
    return snap.x.shape[1]


def _predator_prey(regime):
    def model(N):
        Np = int(round(0.3 * N))                     # 28 + 12 for N = 40, 14 + 6 for 20, 7 + 3 for 10
        return models.predator_prey(regime, Ns=N - Np, Np=Np)
    return model


CASES = {
    "ring": Case(
        "ring", "4.1.1", models.ring, dict(tol=1e-9, criterion="speed", t_max=1e6),
        dict(kind="bspline", P_tol=1.0, degree=1), True, sigma_max=0.5),
    "crystal": Case(
        "crystal", "4.1.2", models.crystal, dict(tol=1e-9, criterion="speed", t_max=1e6),
        dict(kind="bspline", P_tol=0.01, degree=3), True, sigma_max=0.1),
    "soccer_ball": Case(
        "soccer_ball", "4.1.3", models.soccer_ball, dict(tol=1e-9, criterion="speed", t_max=1e6),
        dict(kind="bspline", P_tol=0.005, degree=1), True, sigma_max=0.25),
    "predator_prey_static": Case(
        "predator_prey_static", "4.1.4", _predator_prey("static"), dict(tol=1e-9, criterion="speed", t_max=6000.0),
        dict(kind="bspline", P_tol=0.008, degree=2), True, draws=16, names={0: "s", 1: "p"}, sigma_max=0.05,
        N_values=(10, 20, 40)),
    "predator_prey_flock": Case(
        "predator_prey_flock", "4.2.1", _predator_prey("flock"), dict(tol=1e-9, criterion="flock", t_max=1e6),
        dict(kind="bspline", P_tol=0.008, degree=2), False, names={0: "s", 1: "p"}, sigma_max=0.25,
        N_values=(10, 20, 40)),
    "fish_flocking": Case(
        "fish_flocking", "4.2.2", lambda N: models.fish(N, C_r=0.6), dict(tol=1e-9, criterion="accel", t_max=1e6),
        dict(kind="bspline", P_tol=0.01, degree=2), True, v0="uniform", sigma_max=0.25, N_values=(10, 20, 40)),
    "anticipation": Case(
        "anticipation", "4.2.3", lambda N: models.anticipation(N, tau=40.0), dict(tol=1e-9, criterion="accel", t_max=1e6),
        dict(kind="bspline", P_tol=0.02, degree=2), True, v0="uniform", sigma_max=0.25, extra=dict(tau=40.0)),
    "ring_milling": Case(
        "ring_milling", "4.3.1", lambda N: models.fish(N, C_r=0.5), dict(tol=1e-6, criterion="mill", t_max=1e6),
        dict(kind="bspline", P_tol=0.05, degree=1), False, v0="zero", accelerations="centripetal", sigma_max=0.5,
        N_values=(40,)),
    "double_milling": Case(
        "double_milling", "4.3.2", lambda N: models.fish(N, C_r=0.6), dict(tol=1e-6, criterion="mill", t_max=1e6),
        dict(kind="bspline", P_tol=0.01, degree=1), False, v0="zero", sigma_max=0.5, N_values=(40,)),
}

# the zero-right-hand-side examples of the spectral diagnostics (Section 4.4, Appendix C)
SCALE_AMBIGUOUS = tuple(name for name, c in CASES.items() if c.scale_ambiguous)


def get(name) -> Case:
    try:
        return CASES[name]
    except KeyError:
        raise KeyError(f"unknown case {name!r}: one of {', '.join(CASES)}") from None
