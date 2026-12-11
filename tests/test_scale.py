import numpy as np
import pytest

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states.basis import BSplineSpace
from learning_steady_states.learn import LearnedKernels


def test_single_species_scale():
    system, x0 = models.ring(N=12)
    ens = ss.generate(system, x0, M=4, rng=0, tol=1e-8, t_max=1e3)
    snap = ens.snapshots
    learned, _ = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True)))
    ss.choose_signs(snap, learned, rng=0)
    scaled, info = ss.recover_scale(system, learned, ens.x0[:2], ens.T_types[:2], tol=1e-8, t_max=1e4,
                                    correct_tol=True)
    assert info["method"] == "ratio"
    r = snap.block(0, 0).r
    assert mt.relative_error(system.phi_E[(0, 0)], scaled.phi_E(0, 0), r) < 1e-3


def test_multispecies_scale_search():
    # Algorithm 1 for K = 2: affine kernels known up to (c_0, c_1) = (2, 0.5) are rescaled by
    # matching the per-type stopping times on a grid containing the true constants
    kernels = {(0, 0): lambda r: r - 1.0, (0, 1): lambda r: r - 1.5,
               (1, 0): lambda r: r - 1.5, (1, 1): lambda r: r - 0.8}
    system = ss.InteractionSystem(np.array([0] * 6 + [1] * 4), kernels)
    ens = ss.generate(system, lambda rng: rng.uniform(0, 1, (10, 2)), M=2, rng=0, tol=1e-7, t_max=1e3)
    c_true = {0: 2.0, 1: 0.5}
    space = BSplineSpace(np.array([0.0, 3.0]), degree=1, clamped=True)   # affine functions, exact
    r = np.linspace(0.0, 3.0, 50)
    coef = {key: np.linalg.lstsq(space.design(r).toarray(), phi(r), rcond=None)[0] / c_true[key[0]]
            for key, phi in kernels.items()}
    learned = LearnedKernels({key: space for key in kernels}, coef)
    grid = {0: np.array([1.0, 2.0, 4.0]), 1: np.array([0.25, 0.5, 1.0])}
    scaled, info = ss.recover_scale(system, learned, ens.x0, ens.T_types, tol=1e-7, t_max=1e3, grid=grid)
    assert info["method"] == "search"
    assert scaled.scale == c_true


def test_stopping_time_of_a_type_at_rest_from_the_start():
    # type 0 feels no force and never moves: its stopping time is 0, not the system's
    kernels = {(0, 0): lambda r: 0 * r, (0, 1): lambda r: 0 * r, (1, 0): lambda r: r - 1.0, (1, 1): lambda r: r - 1.0}
    system = ss.InteractionSystem(np.array([0] * 3 + [1] * 3), kernels)
    s = ss.simulate(system, np.random.default_rng(0).uniform(0, 1, (6, 2)), tol=1e-6, t_max=1e3)
    assert s.status == "event" and s.T_types[0] == 0.0 and 0 < s.T_types[1] <= s.T


def test_unconverged_runs_are_left_out():
    system, x0 = models.ring(N=8)
    with pytest.raises(RuntimeError), pytest.warns(UserWarning):
        ss.generate(system, x0, M=3, rng=0, tol=1e-12, t_max=1.0)
    ens = ss.generate(system, x0, M=3, rng=0, tol=1e-12, t_max=1.0, keep_unconverged=True)
    assert all(s.status == "t_max" for s in ens.states)
