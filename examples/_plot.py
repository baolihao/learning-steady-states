"""Optional figure: true and learned kernels over the empirical rho_T (needs matplotlib)."""
import numpy as np


def plot_kernels(path, snap, learned, true_kernels, scale_free=True):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed, no figure written")
        return
    keys = sorted(learned.coef_E)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.4), squeeze=False)
    for ax, key in zip(axes[0], keys):
        r = snap.block(*key).r
        grid = np.linspace(r.min(), r.max(), 400)
        phi, phi_hat = true_kernels[key](grid), learned.phi_E(*key)(grid)
        if scale_free:                      # compare directions: rescale the learned kernel by least squares
            phi_hat = phi_hat * np.sum(phi * phi_hat) / np.sum(phi_hat ** 2)
        ax2 = ax.twinx()
        ax2.hist(r, bins=80, density=True, color="0.85")
        ax2.set_yticks([])
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(grid, phi, "k-", lw=2, label="true")
        ax.plot(grid, phi_hat, "r--", lw=2, label="learned")
        ax.set_xlabel("r")
        ax.set_title(f"phi{key}")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"figure written to {path}")
