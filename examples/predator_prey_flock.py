"""First-order predator-prey flock (Section 4.2.1): two species, nonzero right-hand side.

On a moving flock dx_i/dt = v_* != 0, so the loss is an ordinary least-squares problem for each
receiving type, and the four kernels are recovered directly, without sign or scale. Type 0 is the
prey (s), type 1 the predators (p), and phi[(k, k')] is the action of type k' on type k.
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states.models import cut, uniform_disk
from _plot import plot_kernels

rc = 0.1
kernels = {
    (0, 0): lambda r: 2.0 - 1.0 / cut(r, rc) ** 2,
    (0, 1): lambda r: -0.5 / cut(r, rc) ** 2,
    (1, 0): lambda r: 0.5 / cut(r, rc) ** 2,
    (1, 1): lambda r: -(np.tanh(4.0 * (1.0 - cut(r, rc))) + 0.5) / cut(r, rc),
}
Ns, Np, M = 28, 12, 30
system = ss.InteractionSystem(np.array([0] * Ns + [1] * Np), kernels)
prey, pred = uniform_disk(Ns, (0.0, 0.0), 0.4), uniform_disk(Np, (2.5, 0.0), 0.1)
sample_x0 = lambda rng: np.concatenate([prey(rng), pred(rng)])

ens = ss.generate(system, sample_x0, M=M, rng=0, tol=1e-9, criterion="flock", t_max=1e4)
snap = ens.snapshots
print(f"|v_*| = {np.mean([np.linalg.norm(s.deriv.mean(0)) for s in ens.states]):.3f}")

spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.008, degree=3))
learned, res = ss.learn(snap, spaces)
for k, r in res.items():
    print(f"receiving type {k}: {r.regime}, dim H = {r.ops.n}, residual = {r.residual:.1e}")
for key, e in mt.kernel_errors(snap, learned, kernels, kind="relative").items():
    print(f"  phi{key}: relative error {e:.1e}")
plot_kernels("predator_prey_flock_kernels.png", snap, learned, kernels, scale_free=False)

# the learned interaction from a new initial condition
x0 = sample_x0(np.random.default_rng(99))
true_run = ss.simulate(system, x0, tol=1e-9, criterion="flock", t_max=1e4)
learned_run = ss.simulate(learned.as_system(system), x0, tol=1e-9, criterion="flock", t_max=1e4)
print(f"new initial condition: I_flock true = {mt.flocking_score(true_run.deriv):.4f}, "
      f"learned = {mt.flocking_score(learned_run.deriv):.4f}")
