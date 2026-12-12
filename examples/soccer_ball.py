"""Soccer ball (Section 4.1.3): the tanh-type kernel, a static first-order pattern whose rho_T fills a
full interval of distances.

N = 40, M = 250 and Tol = 1e-9 (speed criterion), degree-1 B-splines on the finest partition of the
three static examples (P_tol = 0.005). The right-hand side vanishes, so phi is recovered up to sign
and scale; the sign follows from the energy and the scale from the stopping times (Algorithm 1).
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl


def main():
    N, M, tol, t_max = 40, 250, 1e-9, 1e4                     # Table 1 of the paper
    system, sample_x0 = models.soccer_ball(N)
    ens = ss.generate(system, sample_x0, M=M, rng=0, tol=tol, t_max=t_max)
    snap = ens.snapshots

    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.005, degree=1))
    fit = ss.learn(snap, spaces)
    print(fit.summary())
    learned = fit.kernels
    ss.choose_signs(snap, learned, rng=0)
    print(f"theta = {mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]:.1e}")
    scaled, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], tol=tol, t_max=t_max)
    r = snap.block(0, 0).r
    print(f"c_hat = {scaled.scale[0]:.4f}, relative error of c_hat phi_hat = "
          f"{mt.relative_error(system.phi_E[(0, 0)], scaled.phi_E(0, 0), r):.1e}")

    pl.plot_kernels(snap, learned, system.phi_E, "soccer_ball_kernel.png")
    rng = np.random.default_rng(7)
    x0s = [sample_x0(rng) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, tol=tol, t_max=t_max, n_save=300) for x0 in x0s]
    learned_runs = [ss.simulate(scaled.as_system(system), x0, tol=tol, t_max=t_max, n_save=300) for x0 in x0s]
    pl.plot_steady_states(true_runs, learned_runs, path="soccer_ball_states.png")
    pl.plot_trajectories(true_runs, learned_runs, path="soccer_ball_trajectories.png")
    print("figures: soccer_ball_kernel.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
