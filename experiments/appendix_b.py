"""Appendix B: additional results for each example of Section 4.

    python experiments/appendix_b.py --case crystal --study N        # learned kernels for N = 10, 20, 40, 80
    python experiments/appendix_b.py --case crystal --study scale    # T(c) of Algorithm 1
    python experiments/appendix_b.py --case crystal --study noise    # theta^eps against the noise level
    python experiments/appendix_b.py --case all --study all

Every setting comes from learning_steady_states.cases. With the defaults of the paper (M = 250, a
reference sample of M_true = 2000 steady states, 10 trials) the runs take long; --M, --pool and
--trials give smaller versions. Results go to experiments/results/<case>/ as .npz files, the figures
next to them, so that a figure can be redrawn with --plot-only without simulating again.

N      : for each N a pool of M_true steady states is simulated; every trial learns from M of them on
         the space of Section 4, fixes the sign (zero right-hand side) and records the normalized
         kernel on a common grid. The figure shows rho_T of the pool, one trial, the band mean +- std,
         the true kernel and the cubic spline through the true kernel at the peaks of rho_T.
scale  : (zero right-hand side, one species) the mean stopping time T(c) of the learned dynamics
         rescaled by c, against the observed mean T^m; the true c is the rho_T-least-squares constant.
noise  : the positions are perturbed with noise of size gamma in [0, sigma_max] and the kernels are
         learned again on the space of Section 4 rebuilt on the noisy data, as in the noise figures.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import learning_steady_states as ss                                    # noqa: E402
from learning_steady_states import cases, diagnostics as dg, metrics as mt  # noqa: E402
from learning_steady_states import plotting as pl                      # noqa: E402

HERE = Path(__file__).resolve().parent


def out_dir(case, root):
    d = Path(root) / case.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def true_kernels(case, N=None):
    return case.system(N)[0].phi_E


def learned_direction(case, snap, N):
    """Learned kernels with the sign fixed (zero right-hand side) or as learned (nonzero)."""
    fit = case.learn(snap, N=N)
    if case.scale_ambiguous:
        ss.choose_signs(snap, fit.kernels, rng=0)
    return fit.kernels


# ------------------------------------------------------------------------------------------- N
def study_N(case, args):
    d = out_dir(case, args.out)
    f = d / "N.npz"
    if not args.plot_only:
        rng = np.random.default_rng(args.seed)
        data = {}
        for N in case.N_values:
            pool = case.generate(M=args.pool, rng=rng, N=N)
            snap_pool = case.snapshots(pool)
            true = true_kernels(case, N)
            for key in true:
                r = snap_pool.block(*key).r
                data[f"r_{N}_{key[0]}{key[1]}"] = r
                data[f"x_{N}_{key[0]}{key[1]}"] = np.linspace(r.min(), r.max(), 500)
            curves = {key: [] for key in true}
            for t in range(args.trials):
                idx = rng.choice(snap_pool.M, size=min(args.M, snap_pool.M), replace=False)
                snap = snap_pool.subset(idx)
                learned = learned_direction(case, snap, N)
                for key in learned.coef_E:
                    x = data[f"x_{N}_{key[0]}{key[1]}"]
                    r = snap_pool.block(*key).r
                    phi, g = true[key], learned.phi_E(*key)
                    g_r = g(r)
                    # rescale to the true kernel in L2(rho_T) (direction comparison, Appendix B figures)
                    c = np.sum(phi(r) * g_r) / np.sum(g_r ** 2)
                    curves[key].append(c * g(x))
            for key, cs in curves.items():
                data[f"curves_{N}_{key[0]}{key[1]}"] = np.array(cs)
            print(f"  N = {N}: {snap_pool.M} steady states, {args.trials} trials")
        np.savez(f, **data)
    data = np.load(f)
    true = true_kernels(case)
    letter = (lambda k: case.names[k]) if case.names else str
    for key in true:
        sets = []
        for N in case.N_values:
            tag = f"{N}_{key[0]}{key[1]}"
            if f"curves_{tag}" in data:
                sets.append((f"N={N}", data[f"r_{tag}"], data[f"x_{tag}"], data[f"curves_{tag}"]))
        suffix = "" if len(true) == 1 else f"_{letter(key[0])}{letter(key[1])}"
        pl.plot_kernel_ensemble(sets, true[key], path=d / f"{case.name}_rhoT{suffix}.png")
    print(f"  figures in {d}")


# --------------------------------------------------------------------------------------- scale
def study_scale(case, args):
    if not case.scale_ambiguous:
        print("  nonzero right-hand side: no scale to recover")
        return
    d = out_dir(case, args.out)
    f = d / "scale.npz"
    system, _, _ = case.system()
    if not args.plot_only:
        ens = case.generate(M=args.M, rng=args.seed)
        snap = case.snapshots(ens)
        fit = case.learn(snap)
        learned = fit.kernels
        ss.choose_signs(snap, learned, rng=0)
        n = min(args.M_est, len(ens.x0))
        x0s, v0s, T_obs = ens.x0[:n], None if ens.v0 is None else ens.v0[:n], ens.T_types[:n]
        sim = case.simulate_kwargs()
        scaled, _ = ss.recover_scale(system, learned, x0s, T_obs, v0s=v0s, **sim)
        if len(learned.coef_E) > 1 or system.K > 1:
            np.savez(f, scale=np.array([scaled.scale[k] for k in sorted(scaled.scale)]))
            print(f"  c_hat = {scaled.scale} (several species: the search of Algorithm 1, no T(c) curve)")
            return
        c_hat = scaled.scale[0]
        r = snap.block(0, 0).r
        phi, g = system.phi_E[(0, 0)], learned.phi_E(0, 0)
        c_true = mt.inner(phi, g, r) / mt.inner(g, g, r)
        c, T = ss.stopping_time_curve(system, learned, x0s, np.geomspace(c_hat / 4, c_hat * 4, args.points),
                                      v0s=v0s, **sim)
        np.savez(f, c=c, T=T, T_m=np.mean(T_obs[:, 0]), c_true=c_true, c_hat=c_hat)
        print(f"  c_hat = {c_hat:.4g}, c_true = {c_true:.4g}")
    data = np.load(f)
    if "c" in data:
        pl.plot_scale_recovery(data["c"], data["T"], float(data["T_m"]), c_true=float(data["c_true"]),
                               c_hat=float(data["c_hat"]), path=d / f"T-{case.name}.png")
        print(f"  figure in {d}")


# --------------------------------------------------------------------------------------- noise
def study_noise(case, args):
    d = out_dir(case, args.out)
    f = d / "noise.npz"
    system, _, _ = case.system()
    if not args.plot_only:
        ens = case.generate(M=args.M, rng=args.seed)
        snap = case.snapshots(ens)
        sigmas = np.linspace(0.0, case.sigma_max, args.points)
        theta = dg.noise_sweep(snap, case.space, system.phi_E, sigmas, rng=args.seed,
                               force=getattr(system, "force", None))
        np.savez(f, sigmas=sigmas, **{f"theta_{k[0]}{k[1]}": v for k, v in theta.items()})
    data = np.load(f)
    theta = {(int(k[6]), int(k[7])): data[k] for k in data.files if k.startswith("theta_")}
    pl.plot_noise(data["sigmas"], theta, path=d / f"theta-{case.name}.png", names=case.names)
    print(f"  figure in {d}")


STUDIES = dict(N=study_N, scale=study_scale, noise=study_noise)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", default="all", help=f"one of {', '.join(cases.CASES)} or all")
    ap.add_argument("--study", default="all", choices=list(STUDIES) + ["all"])
    ap.add_argument("--M", type=int, default=cases.M_DEFAULT, help="snapshots per trial (paper: 250)")
    ap.add_argument("--pool", type=int, default=cases.M_TRUE, help="steady states per N (paper: M_true = 2000)")
    ap.add_argument("--trials", type=int, default=cases.TRIALS, help="trials per N (paper: 10)")
    ap.add_argument("--M-est", dest="M_est", type=int, default=5, help="runs used by Algorithm 1")
    ap.add_argument("--points", type=int, default=51, help="noise levels / values of c")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--plot-only", action="store_true", help="redraw the figures from the saved results")
    args = ap.parse_args(argv)
    names = list(cases.CASES) if args.case == "all" else [args.case]
    studies = list(STUDIES) if args.study == "all" else [args.study]
    for name in names:
        case = cases.get(name)
        for study in studies:
            print(f"{name} ({case.section}): {study}")
            STUDIES[study](case, args)


if __name__ == "__main__":
    main()
