import numpy as np

import learning_steady_states as ss
from learning_steady_states import anticipation, models


def test_centripetal_acceleration_of_a_rigid_rotation():
    ang = np.linspace(0, 2 * np.pi, 9)[:-1]
    R, omega = 1.3, 0.7
    x = np.stack([R * np.cos(ang), R * np.sin(ang)], 1) + np.array([2.0, -1.0])
    v = omega * R * np.stack([-np.sin(ang), np.cos(ang)], 1)
    v[::2] *= -1                                     # two counter-rotating subgroups
    a = ss.centripetal_acceleration(x, v)
    assert np.allclose(a, -omega ** 2 * (x - x.mean(0)))


def test_anticipation_kernels_match_the_paper():
    # U = r^2/2 - ln r: phi^A = 1 - 1/r^2 and phi^E(r, xi) = 2 xi / r^4 + (1 - 1/r^2) / tau
    tau = 40.0
    rec = anticipation.reconstruct(lambda r: 1.0 - 1.0 / r ** 2, tau, 0.5, 3.0)
    r, xi = np.linspace(0.6, 2.5, 7), np.linspace(-0.3, 0.3, 7)
    assert np.allclose(rec["phi_E"](r, xi), 2 * xi / r ** 4 + (1 - 1 / r ** 2) / tau, atol=1e-6)
    U = lambda s: s ** 2 / 2 - np.log(s)
    assert np.allclose(rec["U"](r), U(r) - U(0.5), atol=1e-6)


def test_anticipation_system_on_a_flock_reduces_to_phi():
    # with equal velocities xi = 0 and the force is (1/N) sum phi(r_ij) (x_j - x_i)
    system, _ = models.anticipation(N=6)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (6, 2))
    v = np.tile([0.3, -0.2], (6, 1))
    plain = ss.InteractionSystem(np.zeros(6, int), {(0, 0): system.phi})
    assert np.allclose(system.interaction(x, v), plain.interaction(x))


def test_milling_criterion_vanishes_on_a_rigid_rotation():
    # phi = c gives dv_i/dt = -c (x_i - xbar): a rigid rotation with omega^2 = c is an exact solution
    from learning_steady_states.systems import _criterion
    N, c = 10, 0.49
    system = ss.InteractionSystem(np.zeros(N, int), {(0, 0): lambda r: c + 0 * r}, order=2)
    ang = np.linspace(0, 2 * np.pi, N + 1)[:-1]
    x = np.stack([np.cos(ang), np.sin(ang)], 1)
    v = np.sqrt(c) * np.stack([-np.sin(ang), np.cos(ang)], 1)
    y = np.concatenate([x.ravel(), v.ravel()])
    assert _criterion(system, y, "mill") < 1e-12
    s = ss.simulate(system, x, v, tol=1e-6, criterion="mill")
    assert s.T == 0.0 and s.converged
    y_not = np.concatenate([x.ravel(), (0.3 * x).ravel()])          # radial motion is not milling
    assert _criterion(system, y_not, "mill") > 0.5
