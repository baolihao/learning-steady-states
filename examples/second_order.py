"""Second-order fish flocking (Section 4.2.2): Morse interaction and the self-propulsion force
f^EA(x, v) = (alpha - beta |v|^2) v, which is known.

Initial positions and velocities are uniform on [0, 1]^2, which selects the flocking branch, and each run
stops when the root-mean-squared acceleration falls below Tol = 1e-9 (criterion c2). On the flock the
accelerations vanish and |v|^2 = alpha / beta, so f^EA is zero on the data: learn(...) switches to the
generalized eigenvalue problem and phi^E is recovered up to sign and scale, as for the static examples.
The sign follows from the energy and the scale from the stopping times (Algorithm 1).

For a rigidly rotating (milling) state without observed accelerations,
snap.with_centripetal_accelerations() reconstructs them by eq. (centripetal) before calling learn.
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl


def main():
    N, M, tol, t_max = 40, 250, 1e-9, 1e5          # Table 1 of the paper, Tol = 1e-9
    system, sample_x0 = models.fish(N)                              # C_r = 0.6, alpha = 1, beta = 0.5
    sample_v0 = lambda rng: rng.uniform(0.0, 1.0, (N, 2))
    ens = ss.generate(system, sample_x0, M=M, rng=0, sample_v0=sample_v0, tol=tol, t_max=t_max)
    snap = ens.snapshots
    print(f"mean squared speed = {np.mean(np.sum(snap.v ** 2, -1)):.3f} (alpha / beta = 2)")

    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.01, degree=2))
    learned, res = ss.learn(snap, spaces, force=system.force)
    print(f"{res[0].regime}, rms of the right-hand side = {res[0].rhs_rms:.1e}, dim H = {res[0].ops.n}")
    ss.choose_signs(snap, learned, rng=0)
    print(f"theta = {mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]:.1e}")
    scaled, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], v0s=ens.v0[:5], tol=tol,
                                 t_max=t_max)
    print(f"c_hat = {scaled.scale[0]:.4f}")
    pl.plot_kernels(snap, learned, system.phi_E, "second_order_kernel.png")

    # the rescaled learned interaction from new initial conditions
    rng = np.random.default_rng(5)
    ics = [(sample_x0(rng), sample_v0(rng)) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, v0, tol=tol, t_max=t_max, n_save=400) for x0, v0 in ics]
    learned_runs = [ss.simulate(scaled.as_system(system), x0, v0, tol=tol, t_max=t_max, n_save=400)
                    for x0, v0 in ics]
    for a, b in zip(true_runs, learned_runs):
        print(f"new initial condition: I_flock true = {mt.flocking_score(a.v):.4f}, "
              f"learned = {mt.flocking_score(b.v):.4f}")
    pl.plot_steady_states(true_runs, learned_runs, order=2, path="second_order_states.png")
    pl.plot_trajectories(true_runs, learned_runs, order=2, path="second_order_trajectories.png")
    print("figures: second_order_kernel.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
