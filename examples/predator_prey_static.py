"""Static predator-prey (Section 4.1.4): two species, four kernels learned at once.

N_s = 28 prey around N_p = 12 predators, initial positions uniform on B([0, 0], 0.4) and B([2.5, 0], 0.1),
M = 250 and Tol = 1e-9 (speed criterion with the 1/N_k weights). Only part of the runs settle by t = 6000,
so initial conditions are drawn (at most 4000) until M runs have settled. Each kernel has its own degree-2
B-spline basis on its own rho_T (P_tol = 0.008). The right-hand side of both receiving types vanishes,
so the kernels acting on each type are recovered up to a common sign and scale per type; the signs
follow from the energies and the two scales from the per-type stopping times (Algorithm 1, search).
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl


def main():
    M, tol, t_max = 250, 1e-9, 6000.0                          # Table 1 of the paper
    system, sample_x0 = models.predator_prey("static")
    ens = ss.generate(system, sample_x0, M=M, rng=0, tol=tol, t_max=t_max, max_draws=4000)
    snap = ens.snapshots

    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.008, degree=2))
    fit = ss.learn(snap, spaces)
    print(fit.summary())
    learned = fit.kernels
    ss.choose_signs(snap, learned, rng=0)
    for key, th in mt.kernel_errors(snap, learned, system.phi_E).items():
        print(f"  theta{key} = {th:.1e}")
    scaled, info = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], tol=tol, t_max=t_max)
    print(f"c_hat = {scaled.scale}")

    names = {0: "s", 1: "p"}
    pl.plot_kernels(snap, learned, system.phi_E, "predator_prey_static_kernels.png", names=names)
    rng = np.random.default_rng(7)
    x0s = [sample_x0(rng) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, tol=tol, t_max=t_max, n_save=300) for x0 in x0s]
    learned_runs = [ss.simulate(scaled.as_system(system), x0, tol=tol, t_max=t_max, n_save=300) for x0 in x0s]
    pl.plot_steady_states(true_runs, learned_runs, types=system.types, path="predator_prey_static_states.png")
    pl.plot_trajectories(true_runs, learned_runs, types=system.types, path="predator_prey_static_trajectories.png")
    print("figures: predator_prey_static_kernels.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
