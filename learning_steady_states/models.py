"""The models of Section 4, with their initial distributions (d = 2)."""
from __future__ import annotations

import numpy as np

from .systems import InteractionSystem


def cut(r, rc):
    """Kernels are held constant below the cutoff r_c."""
    return np.maximum(r, rc)


def uniform_square(N, d=2):
    return lambda rng: rng.uniform(0.0, 1.0, (N, d))


def uniform_disk(n, center, radius):
    def sample(rng):
        rad = radius * np.sqrt(rng.uniform(0.0, 1.0, n))
        ang = rng.uniform(0.0, 2 * np.pi, n)
        return np.asarray(center) + np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1)
    return sample


# ---------------------------------------------------------------- static first-order patterns
def ring(N=40):
    """phi(r) = r - 1. Equilibria are rings, all identities reduce to sum_k phi(d_k) d_k^2 = 0."""
    return InteractionSystem(np.zeros(N, int), {(0, 0): lambda r: r - 1.0}), uniform_square(N)


def crystal(N=40):
    """Lennard-Jones type kernel, hexagonal crystals."""
    def phi(r):
        r = cut(r, 0.5)
        return 0.1 * (10.0 / r ** 8 - 10.0 / r ** 14)
    return InteractionSystem(np.zeros(N, int), {(0, 0): phi}), uniform_square(N)


def soccer_ball(N=40):
    def phi(r):
        r = cut(r, 0.05)
        return -(np.tanh(5.0 * (1.0 - r)) + 0.6) / r
    return InteractionSystem(np.zeros(N, int), {(0, 0): phi}), uniform_square(N)


def predator_prey(regime="static", Ns=28, Np=12):
    """Two species, type 0 = prey (s), type 1 = predators (p). phi[(k, k')] is the action of k' on k.

    regime="static": the prey settle around the predators at rest (Section 4.1.3), zero right-hand side.
    regime="flock" : the group moves rigidly with a common velocity (Section 4.2.1), nonzero right-hand
                     side; simulate it with criterion="flock".
    """
    if regime == "static":
        rc = 0.01
        kernels = {
            (0, 0): lambda r: 1.0 - 1.0 / cut(r, rc) ** 2,
            (0, 1): lambda r: -0.5 / cut(r, rc) ** 2,
            (1, 0): lambda r: 0.6 / cut(r, rc) ** 2,
            (1, 1): lambda r: -(np.tanh(8.0 * (1.0 - cut(r, rc))) + 0.1) / cut(r, rc),
        }
    elif regime == "flock":
        rc = 0.1
        kernels = {
            (0, 0): lambda r: 2.0 - 1.0 / cut(r, rc) ** 2,
            (0, 1): lambda r: -0.5 / cut(r, rc) ** 2,
            (1, 0): lambda r: 0.5 / cut(r, rc) ** 2,
            (1, 1): lambda r: -(np.tanh(4.0 * (1.0 - cut(r, rc))) + 0.5) / cut(r, rc),
        }
    else:
        raise ValueError(f"unknown regime {regime!r}: use 'static' or 'flock'")
    types = np.array([0] * Ns + [1] * Np)
    prey, pred = uniform_disk(Ns, (0.0, 0.0), 0.4), uniform_disk(Np, (2.5, 0.0), 0.1)
    return InteractionSystem(types, kernels), lambda rng: np.concatenate([prey(rng), pred(rng)])


# ---------------------------------------------------------------- second-order fish models
def self_propulsion(alpha=1.0, beta=0.5):
    """f^EA(x, v) = (alpha - beta |v|^2) v, eq. (morse_force)."""
    return lambda x, v: (alpha - beta * np.sum(v ** 2, 1))[:, None] * v


def morse(C_a=1.0, l_a=1.0, C_r=0.6, l_r=0.5, r_c=0.01):
    """phi^E = U'(r)/r for the generalized Morse potential, eq. (morse)."""
    def phi(r):
        r = cut(r, r_c)
        return (C_a / l_a * np.exp(-r / l_a) - C_r / l_r * np.exp(-r / l_r)) / r
    return phi


def anticipation(N=40, tau=40.0, r_c=0.1):
    """Anticipation dynamics with U(r) = r^2 / 2 - ln r, i.e. phi = U'/r = 1 - 1/r^2 (Section 4.2.3)."""
    from .anticipation import AnticipationSystem
    phi = lambda r: 1.0 - 1.0 / cut(r, r_c) ** 2
    phi_prime = lambda r: np.where(r > r_c, 2.0 / np.maximum(r, r_c) ** 3, 0.0)
    return AnticipationSystem(N, phi, tau, phi_prime), uniform_square(N)


def fish(N=40, C_r=0.6, alpha=1.0, beta=0.5):
    """Second-order self-propelled particles with Morse interaction and no alignment."""
    system = InteractionSystem(np.zeros(N, int), {(0, 0): morse(C_r=C_r)}, order=2,
                               force=self_propulsion(alpha, beta))
    return system, uniform_square(N)
