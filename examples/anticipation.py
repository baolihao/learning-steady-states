"""Anticipated flocking (Section 4.2.3): second-order flock, zero right-hand side.

On the rigid flock xi = 0 and the alignment term vanishes, so the data see the single function
phi = U'/r. It is learned up to scale from the generalized eigenvalue problem, its sign is fixed by
the energy, and the potential U and both kernels phi^A and phi^E(r, xi) are reconstructed from it.
As in the paper's figure the reconstructions are compared after normalization on supp(rho_T).
The scale follows from recover_scale as for any single-species system. It is not run here, since it
simulates the learned anticipation dynamics from new initial conditions, which takes minutes.
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import anticipation, diagnostics as dg, metrics as mt, models
from learning_steady_states import plotting as pl


def normalized_gap(f, g):
    """max |f - c g| / max |f| with the least-squares c."""
    c = np.sum(f * g) / np.sum(g * g)
    return np.max(np.abs(f - c * g)) / np.max(np.abs(f))


def main():
    N, M, tau = 40, 250, 40.0                       # Table 1 of the paper
    system, sample_x0 = models.anticipation(N, tau)
    sample_v0 = lambda rng: rng.uniform(0.0, 1.0, (N, 2))
    ens = ss.generate(system, sample_x0, M=M, rng=0, sample_v0=sample_v0, tol=1e-9, t_max=1e5)
    snap = ens.snapshots
    print(f"I_flock = {np.mean([mt.flocking_score(s.v) for s in ens.states]):.8f}")

    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.02, degree=2))
    learned, res = ss.learn(snap, spaces)
    s = dg.spectrum(res[0])
    print(f"{res[0].regime}: dim H = {s['dim']}, lambda_1 = {s['lam1']:.1e}, lambda_2 = {s['lam2']:.1e}")
    ss.choose_signs(snap, learned, rng=0)
    print(f"theta of phi = U'/r: {mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]:.1e}")

    r = snap.block(0, 0).r
    lo, hi = r.min(), r.max()
    rec = anticipation.reconstruct(learned.phi_E(0, 0), tau, lo, hi)
    true = anticipation.reconstruct(system.phi, tau, lo, hi)
    grid = np.linspace(lo, hi, 400)

    print(f"U       : {normalized_gap(true['U'](grid), rec['U'](grid)):.1e}")
    print(f"phi^A   : {normalized_gap(true['phi_A'](grid), rec['phi_A'](grid)):.1e}")
    R, XI = np.meshgrid(grid, np.linspace(-0.2, 0.2, 41))
    print(f"phi^E   : {normalized_gap(true['phi_E'](R, XI), rec['phi_E'](R, XI)):.1e}  (r in supp(rho_T), |xi| <= 0.2)")

    pl.plot_kernels(snap, learned, system.phi_E, "anticipation_phiA.png")
    pl.plot_potential(r, true["U"], rec["U"], path="anticipation_U.png")
    c = np.sum(true["phi_A"](grid) * rec["phi_A"](grid)) / np.sum(rec["phi_A"](grid) ** 2)   # common scale
    pl.plot_kernel_surface(true["phi_E"], lambda r_, xi: c * rec["phi_E"](r_, xi), (lo, hi), (-0.2, 0.2),
                           path="anticipation_phiE.png")
    print("figures: anticipation_phiA.png, anticipation_U.png, anticipation_phiE.png")


if __name__ == "__main__":
    main()
