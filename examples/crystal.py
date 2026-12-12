"""Crystal (Section 4.1.2): a Lennard-Jones type kernel, static first-order pattern.

Compares B-spline and piecewise-polynomial spaces on the Algorithm 2 partition through the
generalized spectrum, the bound of Proposition 1 and the angle to the true kernel, and shows how
lambda_1 grows with observation noise (Appendix C).
"""
import numpy as np

import learning_steady_states as ss
from learning_steady_states import diagnostics as dg
from learning_steady_states import metrics as mt
from learning_steady_states import models
from learning_steady_states import plotting as pl


def main():
    N, M = 40, 250                                  # Table 1 of the paper
    system, sample_x0 = models.crystal(N)
    ens = ss.generate(system, sample_x0, M=M, rng=0, tol=1e-9, t_max=1e4)
    snap = ens.snapshots
    true = {0: system.phi_E[(0, 0)]}
    print(f"counting bound on rank H: {dg.counting_bound(snap, 0)}")

    # bound and sin(angle_*) refer to the projection alpha_* of the true kernel (Proposition 1),
    # theta is the angle to the true kernel itself
    print(f"{'space':>10} {'P_tol':>6} {'p':>2} {'dim':>5} {'lambda_1':>9} {'lambda_2':>9} {'ratio':>8} {'bound':>8} "
          f"{'sin_*':>8} {'theta':>8}")
    for kind in ("bspline", "piecewise"):
        for P_tol, p in ((0.1, 3), (0.05, 3), (0.02, 2)):
            learned, res = ss.learn(snap, ss.build_spaces(snap, dict(kind=kind, P_tol=P_tol, degree=p)))
            ss.choose_signs(snap, learned, rng=0)
            s = dg.spectrum(res[0])
            alpha = dg.project(res[0], true)
            bound = dg.proposition1_bound(res[0], alpha)
            sin_star = np.sin(dg.g_angle(alpha, res[0].coef, res[0].ops.G))
            theta = mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]
            print(f"{kind:>10} {P_tol:>6} {p:>2} {s['dim']:>5} {s['lam1']:>9.1e} {s['lam2']:>9.1e} {s['ratio']:>8.1e} "
                  f"{bound:>8.1e} {sin_star:>8.1e} {theta:>8.1e}")

    spec, table = dg.select_space(snap)
    print(f"space chosen from the spectrum (Appendix C): {spec}, "
          f"ratio {max(r['ratio'] for r in table if r['admissible']):.1e}")
    spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.01, degree=3))   # crystal section: cubic, P_tol = 0.01
    print("space of the paper: cubic B-splines, P_tol = 0.01")
    learned, _ = ss.learn(snap, spaces)
    ss.choose_signs(snap, learned, rng=0)
    print(f"  theta = {mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]:.1e}")
    pl.plot_kernels(snap, learned, system.phi_E, "crystal_kernel.png")

    print("noise: hypothesis space and observable subspace (ker G of the clean data) fixed")
    _, clean = ss.learn(snap, spaces)
    for sigma in (0.0, 1e-4, 1e-3, 1e-2):
        noisy = snap.with_position_noise(sigma, rng=1) if sigma > 0 else snap
        _, res = ss.learn(noisy, spaces, observable=clean)
        s = dg.spectrum(res[0])
        print(f"  sigma = {sigma:.0e}: lambda_1 = {s['lam1']:.1e}, lambda_2 = {s['lam2']:.1e}")

    sigmas = np.linspace(0.0, 0.01, 11)
    pl.plot_noise(sigmas, dg.noise_sweep(snap, spaces, system.phi_E, sigmas, rng=1)[(0, 0)], path="crystal_noise.png")
    print("figures: crystal_kernel.png, crystal_noise.png")


if __name__ == "__main__":
    main()
