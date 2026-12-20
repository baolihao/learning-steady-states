import numpy as np
import pytest

import learning_steady_states as ss
from learning_steady_states import models

plotting = pytest.importorskip("learning_steady_states.plotting")
pytest.importorskip("matplotlib")


def test_plot_kernels_writes_figure(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    system, x0 = models.ring(N=12)
    snap = ss.generate(system, x0, M=3, rng=0, tol=1e-9).snapshots
    learned, _ = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1)))
    path = tmp_path / "ring.png"
    fig = plotting.plot_kernels(snap, learned, system.phi_E, path)
    assert path.exists() and len(fig.axes) == 2           # kernel axis and the rho_T axis behind it


def test_trajectory_figures_and_scale_curve(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    system, x0 = models.ring(N=12)
    rng = np.random.default_rng(0)
    runs = [ss.simulate(system, x0(rng), tol=1e-6, n_save=50) for _ in range(2)]
    assert runs[0].trajectory.x.shape == (50, 12, 2)
    assert np.allclose(runs[0].trajectory.x[-1], runs[0].x, atol=1e-6)
    plotting.plot_steady_states(runs, runs, path=tmp_path / "states.png")
    plotting.plot_trajectories(runs, runs, path=tmp_path / "traj.png")
    snap = ss.generate(system, x0, M=3, rng=0, tol=1e-9)
    learned, _ = ss.learn(snap.snapshots, ss.build_spaces(snap.snapshots, dict(kind="bspline", P_tol=1.0, degree=1)))
    ss.choose_signs(snap.snapshots, learned, rng=0)
    c, T = ss.stopping_time_curve(system, learned, snap.x0[:2], [0.5, 1.0, 2.0], tol=1e-6)
    assert np.all(np.diff(T) < 0)                        # a larger c means faster dynamics
    plotting.plot_scale_recovery(c, T, T[1], path=tmp_path / "scale.png")
    assert all((tmp_path / f).exists() for f in ("states.png", "traj.png", "scale.png"))


def test_plot_ambiguity(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    system, x0 = models.ring(N=12)
    snap = ss.generate(system, x0, M=3, rng=0, tol=1e-9).snapshots
    rich = ss.learn(snap, ss.build_spaces(snap, dict(kind="piecewise", P_tol=0.01, degree=0)))
    rich.plot_ambiguity(snap, n=4, true_kernels=system.phi_E, path=tmp_path / "rich.png")
    affine = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1)))
    affine.plot_ambiguity(snap, n=2, path=tmp_path / "affine.png")
    assert (tmp_path / "rich.png").exists() and (tmp_path / "affine.png").exists()


def test_selection_and_animation(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    system, x0 = models.ring(N=8)
    snap = ss.generate(system, x0, M=3, rng=0, tol=1e-8, t_max=1e3).snapshots
    fit = ss.learn(snap, basis="auto", degrees=(1, 2), P_tols=(1.0, 0.5))
    fit.plot_selection(path=tmp_path / "sel.png")
    fit.plot(snap, path=tmp_path / "learned.png")                     # without the true kernel
    x = x0(np.random.default_rng(3))
    frames = plotting.animate(system, system, x, path=tmp_path / "ring.gif", frames=5, tol=1e-6, t_max=1e3)
    assert len(frames) == 5 and (tmp_path / "ring.gif").exists() and (tmp_path / "sel.png").exists()
