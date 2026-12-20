"""Figures in the style of the paper (needs matplotlib).

The functions reproduce the figure types of Section 4 with the settings of the notebooks used for
the paper: Helvetica, true kernels black, learned kernels blue and dashed, the empirical rho_T as an
orange histogram behind them, trajectories coloured by time (viridis, spring for a second species),
final states as blue (and red) dots with unit velocity arrows, figures saved at 200 dpi.

    plot_kernels            true and learned kernels over rho_T, one panel per block (k, k')
    plot_kernel_ensemble    learned kernels of several runs (mean +- std) for several data sets
    plot_potential          U and U_hat over rho_T (anticipation dynamics)
    plot_kernel_surface     phi^E(r, xi), its estimate and the error as surfaces
    plot_steady_states      final states, true (top) and learned (bottom), one column per initial state
    plot_trajectories       the same with the paths coloured by time and the final state as an inset
    plot_scale_recovery     T(c), T^m, the true and the estimated c (Algorithm 1)
    plot_noise              theta^eps against the noise level
    plot_spectral_heatmap   lambda_2 / lambda_1 and theta as heat maps (Appendix C)
    plot_tolerance          lambda_1, lambda_2 and theta against the stopping tolerance (Appendix C)
    plot_ambiguity          kernels that explain the same steady states (null space of dimension > 1)
    plot_selection          lambda_2 / lambda_1 of the candidate spaces of the automatic selection
    animate                 true and learned dynamics side by side, as a GIF
"""
from __future__ import annotations

import numpy as np

ORANGE = np.array([0.85, 0.325, 0.098])
_FONTS = ("Helvetica", "Arial", "TeX Gyre Heros", "Nimbus Sans", "DejaVu Sans")
_DOT = ("blue", "red")                    # final positions of type 0 and type 1
_ARROW = ("royalblue", "tomato")          # velocity arrows of type 0 and type 1
_CMAP = ("viridis", "spring")             # trajectories of type 0 and type 1


# ------------------------------------------------------------------------------------- style
def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as err:                                   # matplotlib is an optional dependency
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from err
    return plt


def paper_style(font_size=22):
    """rcParams of the paper's figures, for matplotlib.rc_context or rcParams.update."""
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in _FONTS if f in names), "DejaVu Sans")
    return {"font.family": font, "font.size": font_size, "mathtext.fontset": "custom",
            "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
            "mathtext.sf": font, "mathtext.cal": font}


def _save(fig, path, dpi=200):
    if path is not None:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")


def _rho_background(ax, r, r_ref=None, bins=500):
    """rho_T of the learning data (orange) and, if given, of a larger reference sample (darker, dashed),
    on a second axis behind ax."""
    ax2 = ax.twinx()
    rho, edges = np.histogram(r, bins=bins, density=True)
    ax2.plot(edges[:-1], rho, color="black", linestyle="-", linewidth=0.5)
    ax2.fill_between(edges[:-1], rho, color=ORANGE, alpha=0.25, label=r"$\rho_T^{M}$")
    if r_ref is not None:
        rho, edges = np.histogram(r_ref, bins=bins, density=True)
        ax2.plot(edges[:-1], rho, color=ORANGE / 1.5, linestyle="--", linewidth=1.0)
        ax2.fill_between(edges[:-1], rho, color=ORANGE / 1.5, alpha=0.25, label=r"$\rho_T^{M_{\rm true}}$")
    ax.set_zorder(ax2.get_zorder() + 1)                          # curves in front of the histogram
    ax.patch.set_visible(False)
    return ax2


def _legend(ax, ax2, **kw):
    l1, t1 = ax.get_legend_handles_labels()
    l2, t2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, t1 + t2, **kw)


# ----------------------------------------------------------------------------------- kernels
def _matched(phi, phi_hat, x, normalize):
    """phi and phi_hat on the grid x. normalize=True rescales phi_hat to the norm of phi and matches its
    sign (directions are compared, as for a zero right-hand side)."""
    g = phi_hat(x)
    if phi is None:
        return None, g
    f = phi(x)
    if normalize:
        g = g * np.sqrt(np.sum(f ** 2) / np.sum(g ** 2))
        if np.sum(f * g) < 0:
            g = -g
    return f, g


def kernel_panel(ax, r, phi, phi_hat, sub="", normalize=True, r_ref=None, linewidth=3, bins=500,
                 legend=True, legend_kw=None):
    """True and learned kernel over the histogram of the observed pair distances r."""
    r = np.asarray(r)
    x = np.linspace(r.min(), r.max(), bins)
    f, g = _matched(phi, phi_hat, x, normalize)
    if f is not None:
        ax.plot(x, f, color="black", linestyle="-", linewidth=linewidth, label=rf"$\phi{sub}$")
    ax.plot(x, g, color="blue", linestyle="--", linewidth=linewidth, label=rf"$\hat{{\phi}}{sub}$")
    ax.set_xlabel("r (pairwise distance)")
    ax2 = _rho_background(ax, r, r_ref, bins)
    if legend:
        _legend(ax, ax2, **(legend_kw or dict(loc="center right", bbox_to_anchor=(1, 0.7))))
    return ax2


def plot_kernels(snap, learned, true_kernels, path=None, normalize=True, names=None, snap_ref=None):
    """One panel per learned block (k, k'): true kernel (if true_kernels is given), learned kernel and rho_T.

    snap_ref : a larger sample of the same steady states, drawn as rho_T^{M_true} (optional).
    names    : letters for the types in the subscripts, e.g. {0: "s", 1: "p"}; dropped for one type."""
    plt = _pyplot()
    keys = sorted(learned.coef_E)
    letter = (lambda k: str(names[k])) if names else str
    single = len(keys) == 1
    with plt.rc_context(paper_style(22 if single else 18)):
        fig, axes = plt.subplots(1, len(keys), figsize=(7, 6) if single else (6 * len(keys), 5.6),
                                 squeeze=False, constrained_layout=True)
        for ax, key in zip(axes[0], keys):
            sub = "" if single else "_{%s%s}" % (letter(key[0]), letter(key[1]))
            r_ref = None if snap_ref is None else snap_ref.block(*key).r
            kernel_panel(ax, snap.block(*key).r, None if true_kernels is None else true_kernels[key],
                         learned.phi_E(*key), sub, normalize, r_ref,
                         linewidth=3 if single else 2,
                         legend_kw=None if single else dict(loc="upper right", fontsize=14))
        _save(fig, path)
    return fig


def plot_kernel_ensemble(datasets, phi, path=None, interpolate=True, bins=500):
    """Learned kernels of several runs for several data sets (e.g. N = 10, 20, 40, 80), one row each.

    datasets: list of (title, r, x, curves) with r the pair distances, x the grid and curves an
    (n_runs, len(x)) array of learned kernels (already normalized). Draws rho_T, one run (dashed),
    the band mean +- std, the true phi and, with interpolate=True, the cubic spline through the true
    kernel at the peaks of rho_T."""
    plt = _pyplot()
    from matplotlib.legend_handler import HandlerTuple
    lo = min(np.min(d[1]) for d in datasets) - 0.1
    hi = max(np.max(d[1]) for d in datasets) + 0.1
    with plt.rc_context(paper_style(16)):
        fig, axes = plt.subplots(len(datasets), 1, figsize=(6, 2.5 * len(datasets)), squeeze=False,
                                 constrained_layout=True)
        for i, (ax, (title, r, x, curves)) in enumerate(zip(axes[:, 0], datasets)):
            ax.set_xlim(lo, hi)
            rho, edges = np.histogram(r, bins=bins, density=True)
            ax.plot(edges[:-1], rho, color=ORANGE / 1.5, linestyle="-", linewidth=0.5)
            rho_patch = ax.fill_between(edges[:-1], rho, color=ORANGE / 1.5, alpha=0.25)
            ax2 = ax.twinx()
            curves = np.atleast_2d(curves)
            mean, std = curves.mean(0), curves.std(0)
            line_run, = ax2.plot(x, curves[0], color="blue", linestyle="--", linewidth=1.5)
            band = ax2.fill_between(x, mean - std, mean + std, color="blue", alpha=0.25)
            line_true, = ax2.plot(x, phi(x), color="black", linewidth=1.0)
            handles = [rho_patch, (line_run, band), line_true]
            labels = [r"$\rho_T^{M_\rho}$", r"$\hat{\phi}^{\mathrm{learn}}$ (mean $\pm$ std)", r"$\phi$"]
            if interpolate:
                from scipy.interpolate import CubicSpline
                from scipy.signal import find_peaks
                centers = 0.5 * (edges[:-1] + edges[1:])
                peaks = centers[find_peaks(rho)[0]]
                if len(peaks) >= 2:
                    line_int, = ax2.plot(x, CubicSpline(peaks, phi(peaks))(x), color="red", linewidth=0.75)
                    handles.append(line_int); labels.append(r"$\hat{\phi}^{\mathrm{interp}}$")
            ax.set_title(title)
            if i == 0:
                ax2.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)}, loc="upper right",
                           fontsize=12, frameon=False)
        axes[-1, 0].set_xlabel("r (pairwise distance)")
        _save(fig, path)
    return fig


def plot_potential(r, U, U_hat, path=None, r_ref=None, normalize=True, bins=500):
    """True and reconstructed potential over rho_T (anticipation dynamics)."""
    plt = _pyplot()
    from matplotlib.ticker import FormatStrFormatter
    r = np.asarray(r)
    x = np.linspace(r.min(), r.max(), bins)
    f, g = _matched(U, U_hat, x, normalize)
    with plt.rc_context(paper_style(20)):
        fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
        ax.plot(x, f, color="red", linestyle="-", linewidth=2.5, label=r"$U$")
        ax.plot(x, g, color="pink", linestyle="--", linewidth=2.5, label=r"$\hat{U}$")
        ax.set_xlabel("r (pairwise distance)")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax2 = _rho_background(ax, r, r_ref, bins)
        _legend(ax, ax2, loc="upper right", fontsize=15)
        _save(fig, path)
    return fig


def plot_kernel_surface(phi_E, phi_E_hat, r_range, xi_range, path=None, n=80):
    """phi^E(r, xi), its estimate and |phi^E - hat phi^E| as shaded surfaces (anticipation dynamics)."""
    plt = _pyplot()
    from matplotlib.colors import LightSource, Normalize
    RR, XI = np.meshgrid(np.linspace(*r_range, n), np.linspace(*xi_range, n))
    Z, Z_hat = phi_E(RR, XI), phi_E_hat(RR, XI)
    err = np.abs(Z - Z_hat)
    zmin, zmax = min(Z.min(), Z_hat.min()), max(Z.max(), Z_hat.max())
    ls = LightSource(azdeg=135, altdeg=45)
    with plt.rc_context(paper_style(15)):
        fig, axes = plt.subplots(1, 3, figsize=(21, 15), subplot_kw={"projection": "3d"})
        fig.patch.set_facecolor("white")
        panels = [(Z, plt.cm.coolwarm, (zmin, zmax), r"$\phi^{E}$"),
                  (Z_hat, plt.cm.coolwarm, (zmin, zmax), r"$\hat{\phi}^{E}$"),
                  (err, plt.cm.plasma, (err.min(), err.max()), r"Error: $|\phi^{E} - \hat{\phi}^{E}|$")]
        for ax, (data, cmap, (vmin, vmax), title) in zip(axes, panels):
            rgb = ls.shade(data, cmap=cmap, norm=Normalize(vmin, vmax), vert_exag=0.1, blend_mode="soft")
            ax.plot_surface(RR, XI, data, facecolors=rgb, linewidth=0, antialiased=True, shade=False)
            ax.set_xlabel("$r$", labelpad=16, fontsize=19)
            ax.set_ylabel(r"$\xi$", labelpad=16, fontsize=19)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_major_locator(plt.MaxNLocator(4))
                axis.pane.fill = False
                axis.pane.set_edgecolor("0.85")
                axis.line.set_color("0.6")
            ax.grid(False)
            ax.tick_params(axis="both", labelsize=16, pad=2)
            ax.tick_params(axis="z", labelsize=16, pad=4)
            ax.view_init(elev=30, azim=135)
            ax.set_title(title, fontsize=28, pad=8, fontweight="semibold")
        fig.subplots_adjust(bottom=0.06, wspace=0.05)
        for rect, cmap, (vmin, vmax) in [([0.15, 0.15, 0.45, 0.03], plt.cm.coolwarm, (zmin, zmax)),
                                         ([0.68, 0.15, 0.2, 0.03], plt.cm.plasma, (err.min(), err.max()))]:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(vmin=vmin, vmax=vmax))
            cb = fig.colorbar(sm, cax=fig.add_axes(rect), orientation="horizontal")
            cb.ax.tick_params(labelsize=13)
            cb.outline.set_linewidth(0.6)
        _save(fig, path, dpi=300)
    return fig


# ------------------------------------------------------------------------------- final states
def _velocity(state, order):
    """Velocities of a final state: v for second order, dx/dt for first order."""
    return state.v if order == 2 else state.deriv


def _show_arrows(states, order, arrows):
    if arrows != "auto":
        return bool(arrows)
    speed = np.mean([np.sqrt(np.mean(np.sum(_velocity(s, order) ** 2, 1))) for s in states])
    return speed > 1e-6                    # moving flocks and mills; static states have no arrows


def _unit(v):
    s = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(s == 0, 1, s)


def _draw_state(ax, x, vel, types, arrows, dot_size, quiver_kw, pad):
    for k in np.unique(types):
        m = types == k
        if arrows:
            u = _unit(vel[m])
            ax.quiver(x[m, 0], x[m, 1], u[:, 0], u[:, 1], color=_ARROW[k % 2], **quiver_kw)
        kw = dict(linewidths=2, edgecolors="white") if arrows and dot_size > 20 else {}
        ax.scatter(x[m, 0], x[m, 1], c=_DOT[k % 2], s=dot_size, zorder=5, **kw)
    if pad is not None:
        ax.set_xlim(x[:, 0].min() - pad, x[:, 0].max() + pad)
        ax.set_ylim(x[:, 1].min() - pad, x[:, 1].max() + pad)


_QUIVER = dict(scale=12, width=0.012, headwidth=6, headlength=8, headaxislength=6, minshaft=2, minlength=0)
_QUIVER_INSET = dict(scale=10, width=0.015, headwidth=5, headlength=7, headaxislength=5, minshaft=2, minlength=0)


def plot_steady_states(true_states, learned_states, types=None, order=1, path=None, arrows="auto"):
    """Final states from the same initial states: true dynamics (top row) and learned (bottom row).

    true_states, learned_states: lists of SteadyState, one per initial state (one column each).
    arrows: draw unit velocity arrows ("auto": when the agents move, i.e. flocks and mills)."""
    plt = _pyplot()
    states = list(true_states) + list(learned_states)
    types = np.zeros(len(states[0].x), int) if types is None else np.asarray(types)
    arrows = _show_arrows(states, order, arrows)
    ncol = len(true_states)
    with plt.rc_context(paper_style(18)):
        fig, axes = plt.subplots(2, ncol, figsize=(4.25 * ncol, 6 if arrows else 5.5), squeeze=False,
                                 constrained_layout=True)
        for row, group in enumerate((true_states, learned_states)):
            for col, s in enumerate(group):
                ax = axes[row, col]
                extent = max(np.ptp(s.x[:, 0]), np.ptp(s.x[:, 1]))
                pad = 0.1 if not arrows else max(0.05, 0.12 * extent)
                _draw_state(ax, s.x, _velocity(s, order), types, arrows, 70 if arrows else 50, _QUIVER, pad)
                ax.set_xlabel("Coord. 1"); ax.set_ylabel("Coord. 2")
        _save(fig, path)
    return fig


def plot_trajectories(true_states, learned_states, types=None, order=1, path=None, arrows="auto"):
    """Paths from the same initial states, coloured by time, true (top) and learned (bottom).

    The states must come from simulate(..., n_save=...). Each column shares one time scale, from 0 to
    the stopping time of the true run, shown by a colour bar on top. The inset shows the final state."""
    plt = _pyplot()
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    states = list(true_states) + list(learned_states)
    if any(s.trajectory is None for s in states):
        raise ValueError("simulate the states with n_save=... to keep their trajectories")
    types = np.zeros(len(states[0].x), int) if types is None else np.asarray(types)
    arrows = _show_arrows(states, order, arrows)
    ncol = len(true_states)
    with plt.rc_context(paper_style(18)):
        fig, axes = plt.subplots(2, ncol, figsize=(4.25 * ncol, 6.5), squeeze=False, constrained_layout=True)
        for col in range(ncol):
            t_end = true_states[col].T
            norm = plt.Normalize(0.0, t_end)
            for row, s in enumerate((true_states[col], learned_states[col])):
                ax, tr = axes[row, col], s.trajectory
                for i in range(tr.x.shape[1]):
                    pts = tr.x[:, i, :].reshape(-1, 1, 2)
                    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=_CMAP[types[i] % 2],
                                        norm=norm)
                    lc.set_array(tr.t[:-1])
                    lc.set_linewidth(2)
                    ax.add_collection(lc)
                X = tr.x.reshape(-1, 2)
                ax.set_xlim(X[:, 0].min() - 0.2, X[:, 0].max() + 0.4)
                ax.set_ylim(X[:, 1].min() - 1.0, X[:, 1].max() + 0.2)
                ax.set_xlabel("Coord. 1"); ax.set_ylabel("Coord. 2")
                ins = inset_axes(ax, width="40%" if arrows else "30%", height="40%" if arrows else "30%",
                                 loc="lower right")
                _draw_state(ins, s.x, _velocity(s, order), types, arrows, 12 if arrows else 10, _QUIVER_INSET, None)
                ins.set_xticks([]); ins.set_yticks([])
            sm = ScalarMappable(cmap=_CMAP[0], norm=norm); sm.set_array([])
            cb = fig.colorbar(sm, ax=axes[:, col], orientation="horizontal", location="top", fraction=0.04,
                              pad=0.01, aspect=35)
            cb.set_ticks([0.0, t_end]); cb.set_ticklabels(["0", f"{t_end:.0f}"])
            cb.ax.tick_params(labelsize=11)
        _save(fig, path)
    return fig


# ------------------------------------------------------------------------------ scale and noise
def plot_scale_recovery(c, T, T_m, c_true=None, c_hat=None, path=None):
    """Algorithm 1: mean stopping time T(c) of the rescaled learned dynamics, the observed mean T^m, the
    true constant and the estimate (by default the grid point where T(c) is closest to T^m)."""
    plt = _pyplot()
    c, T = np.asarray(c, float), np.asarray(T, float)
    if c_hat is None:
        c_hat = c[np.nanargmin(np.abs(T - T_m))]
    T_hat = np.interp(c_hat, c, T) if np.all(np.diff(c) > 0) else T_m
    with plt.rc_context(paper_style(26)):
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        ax.set_xlabel("c")
        ax.plot(c, T, color="black", linewidth=4, label=r"$T$")
        if c_true is not None:
            ax.axvline(x=c_true, color="blue", linestyle="--", linewidth=4, label=r"True $\hat{c}$")
        ax.axhline(y=T_m, color="tab:red", linestyle="--", linewidth=4, label=r"$T^m$")
        ax.plot(c_hat, T_hat, color="red", marker="D", markersize=12, label=r"Estimated $\tilde{c}$")
        ax.legend()
        _save(fig, path)
    return fig


def plot_noise(sigmas, theta, path=None, names=None):
    """theta^eps against the noise level gamma.

    theta: one array, or {(k, k'): array} for several kernels, drawn in a 2 x 2 grid as for the
    predator-prey system (names gives the letters of the types, e.g. {0: "s", 1: "p"})."""
    plt = _pyplot()
    if not isinstance(theta, dict) or len(theta) == 1:
        th = next(iter(theta.values())) if isinstance(theta, dict) else theta
        with plt.rc_context(paper_style(26)):
            fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
            ax.set_xlabel(r"$\gamma$")
            ax.plot(sigmas, th, color="blue", linewidth=4, label=r"$\theta^\epsilon$")
            ax.legend()
            _save(fig, path)
        return fig
    letter = (lambda k: str(names[k])) if names else str
    keys = sorted(theta)
    ncol = 2
    nrow = int(np.ceil(len(keys) / ncol))
    with plt.rc_context(paper_style(16)):
        fig, axes = plt.subplots(nrow, ncol, figsize=(8, 2.8 * nrow), squeeze=False, constrained_layout=True)
        for ax, key in zip(axes.ravel(), keys):
            sub = "_{%s%s}" % (letter(key[0]), letter(key[1]))
            ax.plot(sigmas, theta[key], color="blue", linewidth=2.5, label=rf"$\theta{sub}^\epsilon$")
            ax.set_xlabel(r"$\gamma$")
            ax.set_ylim(0, 1.6)
            ax.legend()
        for ax in axes.ravel()[len(keys):]:
            ax.set_visible(False)
        _save(fig, path)
    return fig


def plot_spectral_heatmap(ratio, theta, rows, columns, xlabel, path=None, size=(2.6, 3.92), font_size=6.5,
                          rotate=90):
    """Ratio lambda_{k,2}/lambda_{k,1} (top) and theta (bottom) as heat maps (Appendix C).

    ratio, theta: (len(rows), len(columns)) arrays, NaN for cells that were not computed (grey).
    Brighter is better in both panels. The size is the printed size beside a table, in inches."""
    plt = _pyplot()
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import LogLocator
    theta = np.where(np.isnan(theta), np.nan, np.maximum(theta, 1e-8))
    with plt.rc_context({**paper_style(font_size)}):
        fig, axes = plt.subplots(2, 1, figsize=size, constrained_layout=True)
        for ax, A, lab, cmap, (vmin, vmax) in [
                (axes[0], ratio, r"$\lambda_{k,2}/\lambda_{k,1}$", "viridis", (1, 1e14)),
                (axes[1], theta, r"$\theta$", "viridis_r", (1e-8, 2))]:
            ax.set_facecolor("0.88")
            im = ax.pcolormesh(np.ma.masked_invalid(A), cmap=cmap, norm=LogNorm(vmin, vmax), edgecolors="white",
                               linewidth=0.8)
            ax.set_xticks(np.arange(len(columns)) + 0.5, columns, rotation=rotate)
            ax.set_yticks(np.arange(len(rows)) + 0.5, rows)
            ax.invert_yaxis()
            ax.tick_params(length=0)
            ax.set_xlabel(xlabel)
            for spine in ax.spines.values():
                spine.set_visible(False)
            cb = fig.colorbar(im, ax=ax, pad=0.02, aspect=15)
            cb.set_label(lab)
            cb.outline.set_visible(False)
            cb.ax.yaxis.set_major_locator(LogLocator(numticks=5))
            cb.ax.minorticks_off()
        _save(fig, path, dpi=400)
    return fig


def plot_tolerance(tols, medians, path_lambda=None, path_theta=None, labels=None):
    """Dependence on the stopping tolerance (Appendix C): (a) lambda_1 (filled, solid) and lambda_2 (open,
    dashed) with a short segment proportional to Tol^2, (b) theta (values below 1e-8 drawn at 1e-8).

    medians: {example: {"lam1": [...], "lam2": [...], "theta": [...]}} over tols."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    style = [("blue", "o"), ("red", "s"), ("black", "^"), ("green", "D")]
    tols = np.asarray(tols, float)
    order = np.argsort(tols)
    names = list(medians)
    labels = labels or {n: n for n in names}
    with plt.rc_context(paper_style(26)):
        fig, ax = plt.subplots(figsize=(19.2, 10.8))
        handles = []
        for (c, mk), n in zip(style, names):
            m = medians[n]
            ax.plot(tols[order], np.maximum(np.asarray(m["lam1"])[order], 1e-18), "-", marker=mk, markersize=12,
                    linewidth=4, color=c)
            ax.plot(tols[order], np.asarray(m["lam2"])[order], "--", marker=mk, markersize=12, markerfacecolor="white",
                    markeredgewidth=2.5, linewidth=3, color=c)
            handles.append(Line2D([], [], color=c, marker=mk, markersize=12, linewidth=4, label=labels[n]))
        ref = medians[names[0]]["lam1"]
        j = int(np.argmin(np.abs(np.log10(tols) + 7)))            # anchor near Tol = 1e-7
        seg = tols[(tols >= 1e-8) & (tols <= 1e-6)]
        ax.plot(seg, ref[j] / 30 * (seg / tols[j]) ** 2, "--", linewidth=4, color="0.5", zorder=1)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Tol"); ax.set_ylabel(r"$\lambda_1,\ \lambda_2$")
        ax.minorticks_off()
        handles += [Line2D([], [], color="black", marker="o", markersize=12, linewidth=4, label=r"$\lambda_1$"),
                    Line2D([], [], color="black", linestyle="--", marker="o", markersize=12, markerfacecolor="white",
                           markeredgewidth=2.5, linewidth=3, label=r"$\lambda_2$"),
                    Line2D([], [], color="0.5", linestyle="--", linewidth=4, label=r"$\propto \mathrm{Tol}^2$")]
        ax.legend(handles=handles, loc="lower right", ncol=2)
        fig.tight_layout()
        _save(fig, path_lambda)

        fig2, ax = plt.subplots(figsize=(19.2, 10.8))
        for (c, mk), n in zip(style, names):
            ax.plot(tols[order], np.maximum(np.asarray(medians[n]["theta"])[order], 1e-8), "-", marker=mk,
                    markersize=12, linewidth=4, color=c, label=labels[n])
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Tol"); ax.set_ylabel(r"$\theta$")
        ax.set_ylim(1e-8 / 3, 3)
        ax.minorticks_off()
        ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.12))
        fig2.tight_layout()
        _save(fig2, path_theta)
    return fig, fig2


# ------------------------------------------------------------------------------- ambiguity
def _observed_distances(r, max_atoms=60, digits=4):
    """Distances at which to draw a kernel that the data determine only on supp(rho_T).

    Distances equal up to `digits` relative digits form one group, and each group is represented by an
    observed distance (rounding is used for grouping only, so that the value never moves to a cell of a
    piecewise space without data). Returns (x, atomic): the group representatives if there are at most
    max_atoms groups, else 400 quantiles of r."""
    _, idx = np.unique(np.round(r / r.max(), digits), return_index=True)
    if len(idx) <= max_atoms:
        return np.sort(r[idx]), True
    return np.unique(np.quantile(r, np.linspace(0, 1, 400))), False


def plot_ambiguity(snap, fit, k=0, n=2, true_kernels=None, null_tol=1e-10, rng=0, path=None, names=None):
    """Kernels of receiving type k that explain the observed steady states equally well (zero
    right-hand side).

    With a numerical null space of dimension >= 2 in the chosen space, draws the estimate and n - 1
    (by default one) random unit combinations of null directions (fit.admissible): different kernels, identical
    equilibria. Otherwise draws the estimate and the next eigenvectors (fit.eigenmodes), which do not fit
    the data. One panel per interaction block acting on k. The kernels are drawn only at the observed
    distances, marked by a rug at the bottom, since the data determine them only on supp(rho_T).
    true_kernels {(k, k'): phi} adds the true kernel, normalized like the others (optional)."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    from .diagnostics import admissible_kernels, eigenmodes
    res = fit.by_type[k]
    if res.regime != "zero-rhs":
        raise ValueError("plot_ambiguity draws a zero right-hand side problem")
    nullity = res.nullity(null_tol)
    same = nullity >= 2
    kernels, _ = admissible_kernels(fit, k, n, null_tol, rng) if same else eigenmodes(fit, k, n)
    blocks = [key for key in kernels[0] if key[0] == "E"]
    letter = (lambda j: str(names[j])) if names else str
    single = len(blocks) == 1
    rs = {b: snap.block(k, b[1]).r for b in blocks}

    def norm2(kset):                         # joint rho_T-weighted norm over the blocks of k (as G_k)
        return sum(np.mean(kset[b](rs[b]) ** 2 * rs[b] ** 2) for b in blocks)

    true = None
    if true_kernels is not None:
        tk = {b: true_kernels[(k, b[1])] for b in blocks}
        c = 1.0 / np.sqrt(norm2(tk))
        true = {b: (lambda f: (lambda x: c * f(x)))(tk[b]) for b in blocks}
    ref = true if true is not None else kernels[0]       # signs are matched to this reference
    dark, light = "#1f4e9c", "#e8902a"
    with plt.rc_context(paper_style(16 if single else 14)):
        fig, axes = plt.subplots(1, len(blocks), figsize=(6, 4.2) if single else (5 * len(blocks), 4.2),
                                 squeeze=False, constrained_layout=True)
        for ax, b in zip(axes[0], blocks):
            x, atomic = _observed_distances(rs[b])
            # on an atomic rho_T the data say nothing between atoms: draw values only, as dots
            alt = dict(linewidth=0.8, marker="o", markersize=5) if atomic else dict(linewidth=1.2)
            est = dict(linewidth=0.8, marker="o", markersize=6) if atomic else dict(linewidth=2.0)
            for kset in kernels[1:]:
                sign = np.sign(sum(np.mean(kset[bb](rs[bb]) * ref[bb](rs[bb]) * rs[bb] ** 2) for bb in blocks)) or 1.0
                ax.plot(x, sign * kset[b](x), color=light, alpha=0.9, zorder=1, **alt)
            sign = np.sign(sum(np.mean(kernels[0][bb](rs[bb]) * ref[bb](rs[bb]) * rs[bb] ** 2) for bb in blocks)) or 1.0
            ax.plot(x, sign * kernels[0][b](x), color=dark, zorder=3, **est)
            if true is not None:                        # the true kernel is known everywhere: a line
                xt = np.linspace(x.min(), x.max(), 200)
                ax.plot(xt, true[b](xt), color="black", linewidth=1.6, zorder=2)
            ax.axhline(0, color="0.85", linewidth=0.8, zorder=0)
            if not atomic:
                rug = np.quantile(rs[b], np.linspace(0, 1, 100))
                ax.plot(rug, np.zeros_like(rug), "|", color="0.55", markersize=10,
                        transform=blended_transform_factory(ax.transData, ax.transAxes), clip_on=False)
            ax.set_xlabel("r (pairwise distance)")
            if not single:
                ax.set_title(r"$\phi_{%s%s}$" % (letter(k), letter(b[1])), loc="left")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        handles = ([Line2D([], [], color="black", linewidth=1.6, label="True")] if true is not None else []) + [
            Line2D([], [], color=dark, label="Estimated", **est),
            Line2D([], [], color=light, label=("Alternative solution" if len(kernels) == 2 else "Alternative solutions") if same
                   else ("Next eigenvector" if len(kernels) == 2 else "Next eigenvectors"), **alt)]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
                   fontsize=12 if single else 11)
        fig.suptitle("Different kernels, identical equilibria" if same
                     else "Unique up to sign and scale" if nullity == 1
                     else "No exact null direction: the estimate and the next eigenvectors",
                     fontsize=15 if single else 14)
        _save(fig, path)
    return fig


# ------------------------------------------------------------------------------- selection
def plot_selection(table, spec=None, path=None):
    """lambda_2 / lambda_1 of the candidate spaces (diagnostics.select_space) as a heat map: P_tol across,
    degree down, one panel per kind of space. Candidates that fail the spectral tests are grey, those
    that could not be built (too few breakpoints for the degree) are white, the selected one is starred."""
    plt = _pyplot()
    from matplotlib.colors import LogNorm
    kinds = sorted({row["kind"] for row in table})
    P_tols = sorted({row["P_tol"] for row in table}, reverse=True)
    degrees = sorted({row["degree"] for row in table})
    ok = [row["ratio"] for row in table if row["admissible"]]
    norm = LogNorm(vmin=min(ok), vmax=max(ok)) if ok else None
    with plt.rc_context(paper_style(14)):
        fig, axes = plt.subplots(1, len(kinds), figsize=(0.75 * len(P_tols) * len(kinds) + 1.5, 0.8 * len(degrees) + 1.6),
                                 squeeze=False, constrained_layout=True)
        for ax, kind in zip(axes[0], kinds):
            Z = np.full((len(degrees), len(P_tols)), np.nan)
            grey = np.zeros_like(Z, bool)
            for row in table:
                if row["kind"] != kind:
                    continue
                i, j = degrees.index(row["degree"]), P_tols.index(row["P_tol"])
                if row["admissible"]:
                    Z[i, j] = row["ratio"]
                else:
                    grey[i, j] = True
            ax.imshow(np.where(grey, 1.0, np.nan), cmap="Greys", vmin=0, vmax=4, aspect="auto")
            im = ax.imshow(Z, cmap="viridis", norm=norm, aspect="auto")
            if spec is not None and spec.get("kind", "bspline") == kind:
                ax.plot(P_tols.index(spec["P_tol"]), degrees.index(spec["degree"]), marker="*", color="red",
                        markersize=18, markeredgecolor="white")
            ax.set_xticks(range(len(P_tols)), [f"{p:g}" for p in P_tols], rotation=45)
            ax.set_yticks(range(len(degrees)), degrees)
            ax.set_xlabel(r"$P^{\mathrm{tol}}$")
            ax.set_ylabel("degree")
            ax.set_title(kind)
        if ok:
            fig.colorbar(im, ax=axes[0].tolist(), label=r"$\lambda_2/\lambda_1$")
        _save(fig, path)
    return fig


# ------------------------------------------------------------------------------- animation
def animate(true_system, learned_system, x0, v0=None, path=None, frames=80, tol=1e-9, criterion="auto",
            t_max=1e6, t_first=1e-5, fps=12, hold=12, titles=("true dynamics", "learned dynamics"), size=(9, 4.6),
            dpi=80):
    """True and learned dynamics from the same initial state, side by side, saved as a GIF (Pillow).

    Both runs are integrated to the later of their two stopping times and sampled at frames times,
    spaced geometrically from t_first * T to T so that the early motion is visible. Each frame is centred at the mean
    position, so that moving flocks stay in view. Agents of type 0 and 1 are blue and red. The last
    frame is held for hold frames. Returns the list of frames as RGB arrays."""
    plt = _pyplot()
    from .systems import simulate
    T = max(float(np.ravel(simulate(s, x0, v0, tol=tol, criterion=criterion, t_max=t_max).T)[0])
            for s in (true_system, learned_system))
    times = np.concatenate([[0.0], np.geomspace(T * t_first, T, frames - 1)])
    runs = [simulate(s, x0, v0, criterion=None, t_max=T, n_save=times).trajectory for s in (true_system, learned_system)]
    paths = [run.x - run.x.mean(axis=1, keepdims=True) for run in runs]
    lim = 1.1 * max(np.abs(p).max() for p in paths)
    colors = np.array(_DOT)[np.asarray(true_system.types) % len(_DOT)]
    images = []
    with plt.rc_context(paper_style(14)):
        fig, axes = plt.subplots(1, 2, figsize=size, dpi=dpi)
        dots = []
        for ax, title, p in zip(axes, titles, paths):
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title)
            dots.append(ax.scatter(p[0, :, 0], p[0, :, 1], s=30, c=colors))
        label = fig.text(0.5, 0.03, "", ha="center")
        fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, wspace=0.05)
        for f in range(frames):
            for d, p in zip(dots, paths):
                d.set_offsets(p[f])
            label.set_text(f"t = {times[f]:.3g}")
            fig.canvas.draw()
            images.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    if path is not None:
        from PIL import Image
        pics = [Image.fromarray(im) for im in images + [images[-1]] * hold]
        pics[0].save(path, save_all=True, append_images=pics[1:], duration=int(1000 / fps), loop=0)
    return images
