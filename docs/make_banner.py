"""Draws docs/banner.png: four observed steady states and their learned kernels.

1. Each model of Section 4 (N = 40, d = 2) is simulated from 15 random initial conditions to its steady state.
2. Top row: one observed configuration; for the flock, prey in blue and predators in orange.
3. The kernel is learned from the 15 snapshots: generalized eigenproblem (ring, crystal, soccer ball),
   least squares (flock).
4. Bottom row: true and learned kernel on the observed distances, over the histogram of rho_T (grey).
5. Scale-ambiguous kernels are shown after a least-squares rescaling, since steady states fix them only up to scale.

Run from the repository root: python docs/make_banner.py  (about one minute)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import learning_steady_states as ss
from learning_steady_states import metrics as mt
from learning_steady_states import models


def panel_zero_rhs(name, system, sample_x0, tol, spec):
    ens = ss.generate(system, sample_x0, M=15, rng=0, tol=tol, t_max=1e4)
    snap = ens.snapshots
    learned, _ = ss.learn(snap, ss.build_spaces(snap, spec))
    ss.choose_signs(snap, learned, rng=0)
    r, phi, phi_hat = snap.block(0, 0).r, system.phi_E[(0, 0)], learned.phi_E(0, 0)
    c = mt.inner(phi, phi_hat, r) / mt.inner(phi_hat, phi_hat, r)
    grid = np.linspace(r.min(), r.max(), 400)
    theta = mt.kernel_errors(snap, learned, system.phi_E)[(0, 0)]
    return dict(name=name, x=snap.x[0], types=np.zeros(system.N, int), r=r, grid=grid, true=phi(grid),
                learned=c * phi_hat(grid), metric=("theta", theta))


def panel_flock():
    system, sample_x0 = models.predator_prey("flock")
    kernels = system.phi_E
    ens = ss.generate(system, sample_x0, M=15, rng=0, tol=1e-9, criterion="flock", t_max=1e4)
    snap = ens.snapshots
    learned, _ = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=0.008, degree=3)))
    r = snap.block(0, 0).r
    grid = np.linspace(r.min(), r.max(), 400)
    err = mt.kernel_errors(snap, learned, kernels, kind="relative")[(0, 0)]
    return dict(name="Predator-prey flock", x=snap.x[0], types=system.types, r=r, grid=grid,
                true=kernels[(0, 0)](grid), learned=learned.phi_E(0, 0)(grid), metric=("rel. err.", err))


def sci(val):
    e = int(np.floor(np.log10(val)))
    return rf"{val / 10 ** e:.0f}\times10^{{{e}}}"


def main():
    panels = [
        panel_zero_rhs("Ring", *models.ring(40), 1e-9, dict(kind="bspline", P_tol=1.0, degree=1, clamped=True)),
        panel_zero_rhs("Crystal", *models.crystal(40), 1e-9, dict(kind="bspline", P_tol=0.05, degree=3)),
        panel_zero_rhs("Soccer ball", *models.soccer_ball(40), 1e-6, dict(kind="bspline", P_tol=0.002, degree=3)),
        panel_flock(),
    ]
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    agent, prey, pred = "#1f3b73", "#2c7fb8", "#e6862e"
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.5),
                             gridspec_kw=dict(height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.42))
    for j, p in enumerate(panels):
        ax = axes[0, j]
        if p["types"].max() == 0:
            ax.scatter(p["x"][:, 0], p["x"][:, 1], s=9, color=agent, lw=0)
        else:
            for k, col in ((0, prey), (1, pred)):
                m = p["types"] == k
                ax.scatter(p["x"][m, 0], p["x"][m, 1], s=9, color=col, lw=0)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.12)
        ax.axis("off")
        ax.set_title(p["name"])

        ax = axes[1, j]
        hx = ax.twinx()
        hx.hist(p["r"], bins=60, density=True, color="0.85", lw=0)
        hx.axis("off")
        ax.set_zorder(hx.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(p["grid"], p["true"], color="black", lw=1.6, label="true")
        ax.plot(p["grid"], p["learned"], color="#e6862e", lw=1.6, ls=(0, (3, 2)), label="learned")
        ax.axhline(0, color="0.6", lw=0.5, zorder=0)
        ax.set_xlabel("$r$")
        ax.margins(x=0.02, y=0.08)
        name, val = p["metric"]
        txt = ((r"$\theta<10^{-12}$" if val < 1e-12 else rf"$\theta = {sci(val)}$") if name == "theta"
               else rf"rel. err. ${sci(val)}$")
        ax.text(0.97, 0.06, txt, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color="0.25")
    axes[1, 0].set_ylabel(r"$\phi(r)$")
    axes[1, 1].legend(loc="upper right", handlelength=1.8, borderaxespad=0.2)
    axes[1, 3].set_title(r"$\phi_{ss}$ (prey on prey)", fontsize=7, color="0.25")
    fig.savefig(Path(__file__).with_name("banner.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
