"""Learning interaction kernels from collective steady states.

Typical use:
    system, x0 = models.crystal(N=40)
    ens = generate(system, x0, M=50, rng=0, tol=1e-9)
    spaces = build_spaces(ens.snapshots, dict(kind="bspline", P_tol=0.01, degree=3))
    fit = learn(ens.snapshots, spaces)
    print(fit.summary())
    learned = fit.kernels
    choose_signs(ens.snapshots, learned)
    learned, _ = recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], tol=1e-9)
"""
from . import anticipation, cases, diagnostics, metrics, models
from .basis import BSplineSpace, PiecewisePolynomialSpace, adaptive_partition, build_spaces, make_space
from .data import Ensemble, Snapshots, centripetal_acceleration, generate
from .learn import FitResult, LearnedKernels, ReceivingResult, learn
from .operators import assemble, solve_spectrum
from .sign_scale import choose_signs, recover_scale, stopping_time_curve
from .systems import InteractionSystem, SteadyState, Trajectory, simulate

__all__ = [
    "InteractionSystem", "SteadyState", "Trajectory", "simulate", "Snapshots", "Ensemble", "generate", "centripetal_acceleration",
    "adaptive_partition", "BSplineSpace", "PiecewisePolynomialSpace", "make_space", "build_spaces",
    "assemble", "solve_spectrum", "learn", "FitResult", "LearnedKernels", "ReceivingResult", "choose_signs", "recover_scale",
    "stopping_time_curve",
    "anticipation", "cases", "diagnostics", "metrics", "models",
]
__version__ = "0.1.0"
