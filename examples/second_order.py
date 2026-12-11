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
from _plot import plot_kernels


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
    plot_kernels("second_order_kernel.png", snap, learned, system.phi_E, scale_free=False)


if __name__ == "__main__":
    main()
