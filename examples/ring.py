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
from learning_steady_states import plotting as pl


def main():
    N, M = 40, 250                                  # Table 1 of the paper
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

    # figures in the style of the paper
    pl.plot_kernels(snap, learned, system.phi_E, "ring_kernel.png")
    c_hat = scaled.scale[0]
    c, T = ss.stopping_time_curve(system, learned, ens.x0[:5], np.linspace(0.5 * c_hat, 2 * c_hat, 16), tol=1e-9,
                                  t_max=1e4)
    pl.plot_scale_recovery(c, T, np.mean(ens.T_types[:5, 0]), c_true=c_star, c_hat=c_hat, path="ring_scale.png")
    rng = np.random.default_rng(7)
    x0s = [sample_x0(rng) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, tol=1e-9, t_max=1e4, n_save=300) for x0 in x0s]
    learned_runs = [ss.simulate(scaled.as_system(system), x0, tol=1e-9, t_max=1e4, n_save=300) for x0 in x0s]
    pl.plot_steady_states(true_runs, learned_runs, path="ring_states.png")
    pl.plot_trajectories(true_runs, learned_runs, path="ring_trajectories.png")
    sigmas = np.linspace(0.0, 0.1, 11)
    theta = dg.noise_sweep(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1)), system.phi_E,
                           sigmas, rng=1)
    pl.plot_noise(sigmas, theta[(0, 0)], path="ring_noise.png")
    print("figures: ring_kernel.png, ring_scale.png, ring_states.png, ring_trajectories.png, ring_noise.png")


if __name__ == "__main__":
    main()
