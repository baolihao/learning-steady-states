"""Second-order self-propelled particles (Sections 4.2.2 and 4.3): Morse interaction and the
self-propulsion force f^EA(x, v) = (alpha - beta |v|^2) v, which is known.

The snapshots are taken at a fixed time with positions, velocities and accelerations observed, as in
the milling examples. The accelerations do not vanish, so after subtracting the known force the loss
(loss_2nd) is an ordinary least-squares problem and phi^E is recovered directly.

For a rigidly rotating (milling) state without observed accelerations,
snap.with_centripetal_accelerations() reconstructs them by eq. (centripetal) before calling learn.

On a rigid second-order flock the accelerations vanish and f^EA is zero on the data, so the same call
learn(...) switches to the generalized eigenvalue problem and phi^E is recovered up to sign and scale,
as for the static examples. Such flocks take a long time to become rigid, so this script does not
simulate one.
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl


def main():
    N, M, T = 40, 10, 200.0
    system, sample_x0 = models.fish(N, C_r=0.5)
    sample_v0 = lambda rng: rng.uniform(-0.1, 0.1, (N, 2))
    ens = ss.generate(system, sample_x0, M=M, rng=0, sample_v0=sample_v0, criterion=None, t_max=T)
    snap = ens.snapshots
    print(f"mean squared speed = {np.mean(np.sum(snap.v ** 2, -1)):.3f} (alpha / beta = 2)")

    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.01, degree=3))
    learned, res = ss.learn(snap, spaces, force=system.force)
    r = res[0]
    print(f"{r.regime}, rms of the right-hand side = {r.rhs_rms:.1e}, dim H = {r.ops.n}")
    print(f"relative error of phi^E = {mt.kernel_errors(snap, learned, system.phi_E, kind='relative')[(0, 0)]:.1e}")
    pl.plot_kernels(snap, learned, system.phi_E, "second_order_kernel.png", normalize=False)

    rng = np.random.default_rng(5)
    ics = [(sample_x0(rng), sample_v0(rng)) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, v0, criterion=None, t_max=T, n_save=400) for x0, v0 in ics]
    learned_runs = [ss.simulate(learned.as_system(system), x0, v0, criterion=None, t_max=T, n_save=400)
                    for x0, v0 in ics]
    pl.plot_steady_states(true_runs, learned_runs, order=2, path="second_order_states.png")
    pl.plot_trajectories(true_runs, learned_runs, order=2, path="second_order_trajectories.png")
    print("figures: second_order_kernel.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
