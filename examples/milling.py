"""Fish milling (Section 4.3): ring milling (C_r = 0.5) and double milling (C_r = 0.6).

Same Morse kernel and self-propulsion force as fish flocking, but zero initial velocities, which select
a milling branch. Each run stops when 1 - I_mill(v, dv/dt) <= Tol = 1e-6 (milling criterion), M = 250.
On the mill |v|^2 = alpha / beta, so the known force is zero on the data while dv/dt is not: the problem
has a nonzero right-hand side and phi^E is recovered directly, with no sign or scale step.

Ring milling: the accelerations are not observed. For a rigid rotation they are centripetal and are
reconstructed from x and v by eq. (centripetal), Snapshots.with_centripetal_accelerations().
Double milling: two counter-rotating groups share the annulus, the rigid-rotation reconstruction no
longer holds, and the accelerations are taken as observed.
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl

CASES = [
    # name, C_r, accelerations, hypothesis space
    ("ring_milling", 0.5, "centripetal", dict(kind="bspline", P_tol=0.05, degree=1)),
    ("double_milling", 0.6, "observed", dict(kind="bspline", P_tol=0.01, degree=1)),
]


def main():
    N, M, tol, t_max = 40, 250, 1e-6, 1e5                      # Table 1 of the paper, Tol = 1e-6 for milling
    for name, C_r, accel, space in CASES:
        print(name)
        system, sample_x0 = models.fish(N, C_r=C_r)
        sample_v0 = lambda rng: np.zeros((N, 2))
        ens = ss.generate(system, sample_x0, M=M, rng=0, sample_v0=sample_v0, tol=tol, criterion="mill",
                          t_max=t_max)
        snap = ens.snapshots
        if accel == "centripetal":
            snap = snap.with_centripetal_accelerations()
        print(f"  I_mill = {np.mean([mt.milling_score(s.x, s.v) for s in ens.states]):.4f}")

        fit = ss.learn(snap, ss.build_spaces(snap, space), force=system.force)
        print("  " + fit.summary())
        learned = fit.kernels
        r = snap.block(0, 0).r
        print(f"  relative error of phi^E = {mt.relative_error(system.phi_E[(0, 0)], learned.phi_E(0, 0), r):.1e}")

        pl.plot_kernels(snap, learned, system.phi_E, f"{name}_kernel.png", normalize=False)
        rng = np.random.default_rng(7)
        x0s = [sample_x0(rng) for _ in range(2)]
        v0 = np.zeros((N, 2))
        true_runs = [ss.simulate(system, x0, v0, tol=tol, criterion="mill", t_max=t_max, n_save=400) for x0 in x0s]
        learned_runs = [ss.simulate(learned.as_system(system), x0, v0, tol=tol, criterion="mill", t_max=t_max,
                                    n_save=400) for x0 in x0s]
        for a, b in zip(true_runs, learned_runs):
            print(f"  new initial condition: I_mill true = {mt.milling_score(a.x, a.v):.4f}, "
                  f"learned = {mt.milling_score(b.x, b.v):.4f}")
        pl.plot_steady_states(true_runs, learned_runs, order=2, path=f"{name}_states.png")
        pl.plot_trajectories(true_runs, learned_runs, order=2, path=f"{name}_trajectories.png")
        print(f"  figures: {name}_kernel.png, _states.png, _trajectories.png")


if __name__ == "__main__":
    main()
