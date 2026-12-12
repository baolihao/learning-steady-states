"""First-order predator-prey flock (Section 4.2.1): two species, nonzero right-hand side.

On a moving flock dx_i/dt = v_* != 0, so the loss is an ordinary least-squares problem for each
receiving type, and the four kernels are recovered directly, without sign or scale. Type 0 is the
prey (s), type 1 the predators (p), and phi[(k, k')] is the action of type k' on type k.
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl


def main():
    M = 250                                         # Table 1 of the paper
    system, sample_x0 = models.predator_prey("flock")
    kernels = system.phi_E

    ens = ss.generate(system, sample_x0, M=M, rng=0, tol=1e-9, criterion="flock", t_max=1e4)
    snap = ens.snapshots
    print(f"|v_*| = {np.mean([np.linalg.norm(s.deriv.mean(0)) for s in ens.states]):.3f}")

    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.008, degree=2))
    learned, res = ss.learn(snap, spaces)
    for k, r in res.items():
        print(f"receiving type {k}: {r.regime}, dim H = {r.ops.n}, residual = {r.residual:.1e}")
    for key, e in mt.kernel_errors(snap, learned, kernels, kind="relative").items():
        print(f"  phi{key}: relative error {e:.1e}")
    pl.plot_kernels(snap, learned, kernels, "predator_prey_flock_kernels.png", normalize=False, names={0: "s", 1: "p"})

    # the learned interaction from new initial conditions
    rng = np.random.default_rng(99)
    x0s = [sample_x0(rng) for _ in range(2)]
    true_runs = [ss.simulate(system, x0, tol=1e-9, criterion="flock", t_max=1e4, n_save=300) for x0 in x0s]
    learned_runs = [ss.simulate(learned.as_system(system), x0, tol=1e-9, criterion="flock", t_max=1e4, n_save=300)
                    for x0 in x0s]
    for a, b in zip(true_runs, learned_runs):
        print(f"new initial condition: I_flock true = {mt.flocking_score(a.deriv):.4f}, "
              f"learned = {mt.flocking_score(b.deriv):.4f}")
    pl.plot_steady_states(true_runs, learned_runs, types=system.types, path="predator_prey_flock_states.png")
    pl.plot_trajectories(true_runs, learned_runs, types=system.types, path="predator_prey_flock_trajectories.png")
    print("figures: predator_prey_flock_kernels.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
