"""Ring (Section 4.1.1): phi(r) = r - 1, a static first-order pattern.

All equilibrium identities of a ring reduce to sum_k phi(d_k) d_k^2 = 0, so a space that resolves
the floor(N/2) observed distances has a null space of dimension floor(N/2) - 1, while the affine space
has a one-dimensional null space and recovers the direction exactly. The sign follows from the energy
(Section 3.5) and the scale from the stopping times (Algorithm 1).
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import diagnostics as dg
from learning_steady_states import metrics as mt
from learning_steady_states import models


def main():
    N, M = 40, 20
    system, sample_x0 = models.ring(N)
    ens = ss.generate(system, sample_x0, M=M, rng=0, tol=1e-9, t_max=1e4)
    snap = ens.snapshots
    phi = system.phi_E[(0, 0)]

    print("rich space (piecewise constants on a fine partition)")
    _, res = ss.learn(snap, ss.build_spaces(snap, dict(kind="piecewise", P_tol=0.001, degree=0)))
    lam = res[0].eigenvalues
    print(f"  dim H = {len(lam)}, numerically zero eigenvalues = {np.sum(lam < 1e-10 * lam[-1])}, floor(N/2) - 1 = {N // 2 - 1}")

    print("affine space")
    learned, res = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1)))
    s = dg.spectrum(res[0])
    print(f"  lambda_1 = {s['lam1']:.1e}, lambda_2 = {s['lam2']:.1e}")
    print(f"  sign votes = {ss.choose_signs(snap, learned, rng=0)}")
    print(f"  theta = {mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]:.1e}")

    r = snap.block(0, 0).r
    c_star = mt.inner(phi, learned.phi_E(0, 0), r) / mt.inner(learned.phi_E(0, 0), learned.phi_E(0, 0), r)
    for correct in (False, True):
        scaled, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], tol=1e-9, t_max=1e4,
                                     correct_tol=correct)
        print(f"  Algorithm 1 (correct_tol={correct}): c_hat = {scaled.scale[0]:.4f}, c_* = {c_star:.4f}, "
              f"relative error of c_hat phi_hat = {mt.relative_error(phi, scaled.phi_E(0, 0), r):.1e}")
    print(f"  Err_Traj = {mt.trajectory_error(scaled.as_system(system), snap.x[:5], ens.T[:5]):.1e}")


if __name__ == "__main__":
    main()
