"""Soccer ball (Section 4.1.3): the tanh-type kernel, a static first-order pattern whose rho_T fills a
full interval of distances.

N = 40, M = 250 and Tol = 1e-9 (speed criterion), degree-1 B-splines on the finest partition of the
three static examples (P_tol = 0.005). The right-hand side vanishes, so phi is recovered up to sign
and scale; the sign follows from the energy and the scale from the stopping times (Algorithm 1).
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import cases
from learning_steady_states import plotting as pl


def main():
    case = cases.get("soccer_ball")                           # settings of the paper
    M, sim = cases.M_DEFAULT, case.simulate_kwargs()
    system, sample_x0, _ = case.system()
    ens = case.generate(M, rng=0)
    snap = ens.snapshots

    fit = case.learn(snap)
    print(fit.summary())
    learned = fit.kernels
    ss.choose_signs(snap, learned, rng=0)
    print(f"theta = {mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]:.1e}")
    scaled, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], **sim)
    r = snap.block(0, 0).r
    print(f"c_hat = {scaled.scale[0]:.4f}, relative error of c_hat phi_hat = "
          f"{mt.relative_error(system.phi_E[(0, 0)], scaled.phi_E(0, 0), r):.1e}")

    pl.plot_kernels(snap, learned, system.phi_E, "soccer_ball_kernel.png")
    rng = np.random.default_rng(7)
    x0s = [sample_x0(rng) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, n_save=300, **sim) for x0 in x0s]
    learned_runs = [ss.simulate(scaled.as_system(system), x0, n_save=300, **sim) for x0 in x0s]
    pl.plot_steady_states(true_runs, learned_runs, path="soccer_ball_states.png")
    pl.plot_trajectories(true_runs, learned_runs, path="soccer_ball_trajectories.png")
    print("figures: soccer_ball_kernel.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
