"""Section 4.4 and Appendix C: spectral diagnostics of the zero-right-hand-side examples.

    python experiments/appendix_c.py --study table   # Table of Section 4.4: spectrum, Proposition 1, angle
    python experiments/appendix_c.py --study N       # dependence on N, space chosen from the spectrum
    python experiments/appendix_c.py --study M       # dependence on M, space chosen from the spectrum
    python experiments/appendix_c.py --study noise   # dependence on noise, spaces of Section 4 kept fixed
    python experiments/appendix_c.py --study tol     # dependence on the stopping tolerance (static examples)
    python experiments/appendix_c.py --study all

Examples: ring, crystal, soccer ball, static predator-prey (both receiving types), fish flocking and
anticipated flocking, with the settings of learning_steady_states.cases. For every example a pool of
M_true = 2000 steady states is simulated once (per N for the N study) and each of the 10 trials learns
from M = 250 of them. Every trial is written to experiments/results/appendix_c/<study>_trials.csv.

Tables and heat maps take one trial per cell: the trial whose gap lambda_{k,2} - lambda_{k,1} is the
median (lower median), so that the entries of a row come from one experiment. For k = p in the table
only trials with lambda_{p,2} above round-off level are used. The tolerance figure shows medians.

--pool, --M, --trials and --cases give smaller versions; --plot-only redraws from the saved CSV files.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import learning_steady_states as ss                                    # noqa: E402
from learning_steady_states import cases, diagnostics as dg, metrics as mt  # noqa: E402
from learning_steady_states import plotting as pl                      # noqa: E402
from learning_steady_states.systems import _criterion                  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLES = ("ring", "crystal", "soccer_ball", "predator_prey_static", "fish_flocking", "anticipation")
STATIC = ("ring", "crystal", "soccer_ball")
M_VALUES = (1, 2, 5, 10, 20, 50, 100, 250, 500)
SIGMAS = (0.0, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1)
TOLS = tuple(m * 10.0 ** e for e in range(-2, -10, -1) for m in (5, 1))      # 5e-2, 1e-2, ..., 5e-9, 1e-9
ROUND_OFF = 1e-12
LABEL = {"ring": "Ring", "crystal": "Crystal", "soccer_ball": "Soccer ball", "fish_flocking": "Fish flocking",
         "anticipation": "Anticipated flocking", ("predator_prey_static", 0): "Predator--prey, $\\idxcl=s$",
         ("predator_prey_static", 1): "Predator--prey, $\\idxcl=p$"}
SHORT = {"ring": "Ring", "crystal": "Crystal", "soccer_ball": "Soccer ball", "fish_flocking": "Fish flocking",
         "anticipation": "Antic. flocking", ("predator_prey_static", 0): "Pred.–prey, $s$",
         ("predator_prey_static", 1): "Pred.–prey, $p$"}


# ------------------------------------------------------------------------------------- helpers
def rows_of(name):
    """(example, receiving type) pairs of an example: both types for the predator-prey system."""
    return [(name, 0), (name, 1)] if name == "predator_prey_static" else [(name, 0)]


def label(name, k, short=False):
    table = SHORT if short else LABEL
    return table.get((name, k), table.get(name))


def record(case, snap, fit, k, n_agents, **extra):
    """Spectrum of receiving type k and the angle to the true kernels (the larger angle of the kernels
    acting on k)."""
    res = fit.by_type[k]
    s = dg.spectrum(res)
    true = case.system(n_agents)[0].phi_E
    th = mt.kernel_errors(snap, fit.kernels, true)
    if res.regime == "zero-rhs":                       # the sign is not fixed by the data
        th = {key: min(v, np.pi - v) for key, v in th.items()}
    theta = max(v for key, v in th.items() if key[0] == k)
    return dict(example=case.name, k=k, dim=s["dim"], lam1=s["lam1"], lam2=s["lam2"], lam_max=s["lam_max"],
                ratio=s["ratio"], gap=s["gap"], theta=theta, **extra)


def selected_spaces(case, snap):
    """Space of each receiving type chosen from the spectrum (Appendix C), as a per-block specification."""
    K = len(np.unique(snap.types))
    spec = {}
    for k in range(K):
        sk, _ = dg.select_space(snap, k)
        if sk is None:
            return None
        for kp in range(K):
            spec[(k, kp)] = sk
    return spec


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path) as fh:
        out = []
        for r in csv.DictReader(fh):
            out.append({k: (v if k == "example" else float(v) if v not in ("", "None") else np.nan)
                        for k, v in r.items()})
        return out


def median_gap(rows):
    """The trial whose gap lambda_2 - lambda_1 is the median (lower median for an even count)."""
    rows = sorted(rows, key=lambda r: (r["lam2"] - r["lam1"], r["trial"]))
    return rows[(len(rows) - 1) // 2]


def pools(name, args, N=None, rng=None):
    case = cases.get(name)
    ens = case.generate(M=args.pool, rng=rng, N=N)
    return case, case.snapshots(ens)


def trials(snap, args, rng, M=None):
    M = M or args.M
    for t in range(args.trials):
        yield t, snap.subset(rng.choice(snap.M, size=min(M, snap.M), replace=False))


# ------------------------------------------------------------------------------------- studies
def study_table(args):
    rows = []
    rng = np.random.default_rng(args.seed)
    for name in args.cases:
        case, pool = pools(name, args, rng=rng)
        true = case.system()[0].phi_E
        for t, snap in trials(pool, args, rng):
            fit = case.learn(snap)
            for _, k in rows_of(name):
                res = fit.by_type[k]
                alpha = dg.project(res, {kp: phi for (kk, kp), phi in true.items() if kk == k})
                rows.append(record(case, snap, fit, k, None, trial=t,
                                   bound=dg.proposition1_bound(res, alpha),
                                   sin=float(np.sin(dg.g_angle(alpha, res.coef, res.ops.G)))))
        print(f"  {name}: {args.trials} trials")
    return rows


def study_N(args):
    rows = []
    rng = np.random.default_rng(args.seed)
    for name in args.cases:
        for N in cases.get(name).N_values:
            case, pool = pools(name, args, N=N, rng=rng)
            for t, snap in trials(pool, args, rng):
                spec = selected_spaces(case, snap)
                if spec is None:
                    continue
                fit = case.learn(snap, space=spec, N=N)
                rows += [record(case, snap, fit, k, N, N=N, trial=t) for _, k in rows_of(name)]
            print(f"  {name}, N = {N}")
    return rows


def study_M(args):
    rows = []
    rng = np.random.default_rng(args.seed)
    for name in args.cases:
        case, pool = pools(name, args, rng=rng)
        for M in M_VALUES:
            for t, snap in trials(pool, args, rng, M=M):
                spec = selected_spaces(case, snap)
                if spec is None:
                    continue
                fit = case.learn(snap, space=spec)
                rows += [record(case, snap, fit, k, None, M=M, trial=t) for _, k in rows_of(name)]
            print(f"  {name}, M = {M}")
    return rows


def study_noise(args):
    """Spaces of Section 4 built on the clean data and kept fixed, ker G_k of the clean data."""
    rows = []
    rng = np.random.default_rng(args.seed)
    for name in args.cases:
        case, pool = pools(name, args, rng=rng)
        for t, snap in trials(pool, args, rng):
            spaces = ss.build_spaces(snap, case.space)
            system = case.system()[0]
            clean = ss.learn(snap, spaces, force=getattr(system, "force", None))
            for sigma in SIGMAS:
                noisy = snap if sigma == 0 else snap.with_position_noise(sigma, rng)
                fit = ss.learn(noisy, spaces, force=getattr(system, "force", None), observable=clean.by_type)
                rows += [record(case, snap, fit, k, None, sigma=sigma, trial=t) for _, k in rows_of(name)]
        print(f"  {name}: {args.trials} trials")
    return rows


def states_at_tolerances(system, x0, tols, t_max):
    """Positions when the root-mean-squared speed first falls below each Tol (one run)."""
    events = []
    for tol in tols:
        ev = (lambda t, y, tol=tol: _criterion(system, y, "speed") - tol)
        ev.terminal, ev.direction = tol == min(tols), -1
        events.append(ev)
    sol = solve_ivp(system.rhs, (0.0, t_max), np.asarray(x0, float).ravel(), method="LSODA", rtol=1e-9,
                    atol=1e-12, events=events, dense_output=True)
    out = []
    for j in range(len(tols)):
        te = sol.t_events[j]
        out.append(sol.sol(te[0]).reshape(system.N, system.d) if len(te) else None)
    return out


def study_tol(args):
    rows = []
    rng = np.random.default_rng(args.seed)
    for name in [n for n in args.cases if n in STATIC]:
        case = cases.get(name)
        system, sample_x0, _ = case.system()
        runs = [states_at_tolerances(system, sample_x0(rng), TOLS, case.sim["t_max"]) for _ in range(args.tol_runs)]
        for j, tol in enumerate(TOLS):
            X = np.stack([r[j] for r in runs if r[j] is not None])
            pool = ss.Snapshots(X, system.types, 1, None, np.stack([system.velocity_field(x) for x in X]))
            for t, snap in trials(pool, args, rng):
                fit = case.learn(snap, regime="zero-rhs")      # the generalized eigenproblem at every Tol
                rows.append(record(case, snap, fit, 0, None, tol=tol, trial=t))
        print(f"  {name}: {args.tol_runs} runs, {len(TOLS)} tolerances")
    return rows


# ----------------------------------------------------------------------------------- outputs
def sci(x, sig=2):
    if not np.isfinite(x):
        return "--"
    if x == 0:
        return "$0$"
    e = math.floor(math.log10(abs(x)))
    m = round(x / 10 ** e, sig - 1)
    if abs(m) >= 10:
        m, e = m / 10, e + 1
    return f"${m:.{sig - 1}f}\\times10^{{{e}}}$"


def fmt_lam1(x, sig=2):
    return "$<10^{-15}$" if x < 1e-15 else sci(x, sig)


def fmt_theta(x, sig=2):
    return "$<10^{-8}$" if x < 1e-8 else sci(x, sig)


def fmt_ratio(x, sig=2):
    return "$>10^{14}$" if x >= 1e14 else sci(x, sig)


def select(rows, name, k, **match):
    return [r for r in rows if r["example"] == name and int(r["k"]) == k
            and all(np.isclose(r[key], v) for key, v in match.items())]


def outputs_table(rows, d, names):
    lines = []
    for name in names:
        for _, k in rows_of(name):
            group = select(rows, name, k)
            if name == "predator_prey_static" and k == 1:
                group = [r for r in group if r["lam2"] > ROUND_OFF]
            if not group:
                continue
            r = median_gap(group)
            lines.append(f"{label(name, k)} & ${int(r['dim'])}$ & {fmt_lam1(r['lam1'], 3)} & {sci(r['lam2'], 3)} & "
                         f"{fmt_ratio(r['ratio'])} & {sci(r['bound'])} & {fmt_theta(r['sin'])} \\\\")
    (d / "rows_table.tex").write_text("\n".join(lines) + "\n")


def grid(rows, names, var, values):
    labels, R, T = [], [], []
    for name in names:
        for _, k in rows_of(name):
            labels.append(label(name, k, short=True))
            R.append([np.nan] * len(values)); T.append([np.nan] * len(values))
            for j, v in enumerate(values):
                group = select(rows, name, k, **{var: v})
                if group:
                    r = median_gap(group)
                    R[-1][j], T[-1][j] = r["ratio"], r["theta"]
    return labels, np.array(R), np.array(T)


def outputs_sweep(rows, d, names, var, values, xlabel, columns):
    lines = []
    for name in names:
        for _, k in rows_of(name):
            for v in values:
                group = select(rows, name, k, **{var: v})
                if group:
                    r = median_gap(group)
                    lines.append(f"{label(name, k)} & {v:g} & {int(r['dim'])} & {fmt_lam1(r['lam1'])} & "
                                 f"{sci(r['lam2'])} & {fmt_ratio(r['ratio'])} & {fmt_theta(r['theta'])} \\\\")
    (d / f"rows_{var}.tex").write_text("\n".join(lines) + "\n")
    labels, R, T = grid(rows, names, var, values)
    size = (2.35, 3.544) if var == "N" else (2.6, 3.92)
    pl.plot_spectral_heatmap(R, T, labels, columns, xlabel, path=d / f"spectral-{var}-heat.png", size=size,
                             font_size=7 if var == "N" else 6.5, rotate=0 if var == "N" else 90)


def sigma_label(v):
    if v == 0:
        return "0"
    e = math.floor(math.log10(v))
    m = round(v / 10 ** e)
    return f"$10^{{{e}}}$" if m == 1 else f"${m}{{\\times}}10^{{{e}}}$"


def outputs_tol(rows, d, names):
    names = [n for n in names if n in STATIC]
    if not names:
        return
    med = {name: {key: [np.median([r[key] for r in select(rows, name, 0, tol=tol)]) for tol in TOLS]
                  for key in ("lam1", "lam2", "theta")} for name in names}
    pl.plot_tolerance(TOLS, med, path_lambda=d / "tol-lambda12.png", path_theta=d / "tol-theta.png",
                      labels={n: LABEL[n] for n in names})


STUDIES = dict(table=study_table, N=study_N, M=study_M, noise=study_noise, tol=study_tol)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--study", default="all", choices=list(STUDIES) + ["all"])
    ap.add_argument("--cases", nargs="+", default=list(EXAMPLES), choices=list(EXAMPLES))
    ap.add_argument("--pool", type=int, default=cases.M_TRUE, help="steady states per example (paper: 2000)")
    ap.add_argument("--M", type=int, default=cases.M_DEFAULT, help="snapshots per trial (paper: 250)")
    ap.add_argument("--trials", type=int, default=cases.TRIALS, help="trials (paper: 10)")
    ap.add_argument("--tol-runs", dest="tol_runs", type=int, default=500, help="runs of the tolerance study")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results" / "appendix_c"))
    ap.add_argument("--plot-only", action="store_true", help="redo tables and figures from the saved CSV files")
    args = ap.parse_args(argv)
    d = Path(args.out)
    d.mkdir(parents=True, exist_ok=True)
    for study in (list(STUDIES) if args.study == "all" else [args.study]):
        print(f"study {study}")
        path = d / f"{study}_trials.csv"
        if not args.plot_only:
            write_csv(path, STUDIES[study](args))
        rows = read_csv(path)
        if study == "table":
            outputs_table(rows, d, args.cases)
        elif study == "N":
            outputs_sweep(rows, d, args.cases, "N", (10, 20, 40, 80), "$N$", ["10", "20", "40", "80"])
        elif study == "M":
            outputs_sweep(rows, d, args.cases, "M", M_VALUES, "$M$", [str(m) for m in M_VALUES])
        elif study == "noise":
            outputs_sweep(rows, d, args.cases, "sigma", SIGMAS, r"$\sigma$", [sigma_label(s) for s in SIGMAS])
        elif study == "tol":
            outputs_tol(rows, d, args.cases)
        print(f"  results in {d}")


if __name__ == "__main__":
    main()
