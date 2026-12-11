# learning-steady-states

Learning interaction kernels of interacting particle systems from snapshots of their collective steady states.

This package implements the method of

> B. Hao, M. Maggioni, M. Zhong. *Learning Interaction Kernels from Collective Steady States.* arXiv:2609.12004.

At a steady state the observed velocities (first order) or accelerations (second order) carry little or no information, and the usual regression loss is minimized by the zero kernel. The kernel is instead identified as a direction of radial self-stress shared by the observed equilibria. With the normalization $\|\phi\|_{\rho_T}=1$ this becomes, for each receiving type $k$, the generalized eigenvalue problem $H_k\alpha=\lambda G_k\alpha$ on a hypothesis space built on a $\rho_T$-adaptive partition. The spectral gap $\lambda_{k,2}-\lambda_{k,1}$ controls the stability of the learned direction (Proposition 1). The sign follows from the energy and the scale from the stopping times. When a known force or a moving pattern makes the right-hand side nonzero, the same operators give an ordinary least-squares problem.

The code follows the paper's notation. The examples show how the method works and are not meant to reproduce the tables and figures of the paper.

## Installation

```
pip install -e .
```

Requires Python 3.9 or later, NumPy and SciPy. The examples write a figure if matplotlib is installed.

## Quick start

```python
import learning_steady_states as ss
from learning_steady_states import models, metrics, diagnostics

system, sample_x0 = models.crystal(N=40)
ens = ss.generate(system, sample_x0, M=30, rng=0, tol=1e-9)          # snapshots at the steady state
snap = ens.snapshots

spaces = ss.build_spaces(snap, dict(kind="bspline", P_tol=0.05, degree=3))   # Algorithm 2
learned, results = ss.learn(snap, spaces)                              # generalized eigenproblem
print(diagnostics.spectrum(results[0]))                                # lambda_1, lambda_2, ratio

ss.choose_signs(snap, learned)                                         # Section 3.5
learned, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], tol=1e-9)   # Algorithm 1
print(metrics.kernel_errors(snap, learned, system.phi_E))              # angle theta
```

## Code and paper

| Paper | Code |
|---|---|
| Models (1) and (2), $K$ agent types | `systems.InteractionSystem` |
| Stopping criteria (c1), (c1-flock), (c2) and the milling criterion, stopping times $T_m^{(k)}$ | `systems.simulate` |
| Snapshots, pair geometry per $(k,k')$, empirical $\rho^M_T$, noise model | `data.Snapshots`, `data.generate` |
| Centripetal reconstruction of accelerations for milling, eq. (centripetal) | `data.centripetal_acceleration`, `Snapshots.with_centripetal_accelerations` |
| Algorithm 2, adaptive partition | `basis.adaptive_partition` |
| Hypothesis spaces: B-splines, piecewise polynomials | `basis.BSplineSpace`, `basis.PiecewisePolynomialSpace`, `basis.build_spaces` |
| $\Psi_k$, $H_k$, $G_k$ with weight $r^2$ (and $s^2$ for $\phi^A$), $\ker G_k$ | `operators.assemble`, `operators.range_of_G` |
| Zero right-hand side: generalized eigenvalue problem (Sec. 3.4, App. A) | `learn.learn` |
| Nonzero right-hand side: least squares (Sec. 3.2) | `learn.learn` |
| Sign by minimal energy (Sec. 3.5) | `sign_scale.choose_signs` |
| Algorithm 1, time-scale recovery | `sign_scale.recover_scale` |
| Spectrum, gap, Proposition 1 bound, $G_k$-angle, counting bound | `diagnostics` |
| Choice of the hypothesis space from the spectrum (App. C) | `diagnostics.select_space` |
| $\theta$, relative error, $\mathrm{Err}_{\mathrm{Traj}}$, $I_{\mathrm{flock}}$, $I_{\mathrm{mill}}$ | `metrics` |
| Anticipation dynamics, reconstruction of $\hat U$, $\hat\phi^A$, $\hat\phi^E(r,\xi)$ (Sec. 4.2.3) | `anticipation` |
| Kernels and initial distributions of Section 4 | `models` |

## Choosing the hypothesis space

`diagnostics.select_space` runs over candidate spaces (kind, $P^{\mathrm{tol}}$, degree), discards those without an approximate equilibrium direction ($\lambda_{k,1}>10^{-5}\lambda_{k,\max}$) or with a numerically multi-dimensional null space ($\lambda_{k,2}<10^{-8}\lambda_{k,\max}$), and returns the one with the largest $\lambda_{k,2}/\lambda_{k,1}$, together with the whole table:

```python
spec, table = diagnostics.select_space(snap, k=0)
spaces = ss.build_spaces(snap, spec)
```

A large ratio means that the minimizing direction is isolated in the selected space, not that the true kernel lies in it.

## Multiple species

Agent types are integers $0,\dots,K-1$ given by a `types` array, and every kernel, space and coefficient vector is indexed by $(k,k')$, the action of type $k'$ on type $k$. Each block can use its own space, for example

```python
spaces = ss.build_spaces(snap, {(0, 0): dict(kind="bspline", P_tol=0.01, degree=3),
                                (0, 1): dict(kind="piecewise", P_tol=0.05, degree=1),
                                (1, 0): dict(kind="bspline", P_tol=0.02, degree=2),
                                (1, 1): dict(kind="bspline", P_tol=0.02, degree=2)})
```

The partition is computed for $k\le k'$ and shared by $(k,k')$ and $(k',k)$, which see the same distances. The problem decouples by receiving type. `learn` assembles $H_k$ and $G_k$ for each $k$, decides from the data whether its right-hand side vanishes, and solves the corresponding problem. Signs and scaling constants are one per receiving type.

## Examples

Run from the `examples` folder.

| Script | What it shows | Time |
|---|---|---|
| `ring.py` | A rich space has a null space of dimension $\lfloor N/2\rfloor-1$, the affine space recovers the direction exactly, then sign and scale | ~1 min |
| `crystal.py` | B-splines and piecewise polynomials compared through $\lambda_1$, $\lambda_2$, the bound of Proposition 1 and $\theta$, the space chosen from the spectrum, and the effect of noise | ~2 min |
| `predator_prey_flock.py` | Two species on a moving flock, nonzero right-hand side, four kernels by least squares | ~1 min |
| `second_order.py` | Second-order system with a known self-propulsion force, kernel by least squares from accelerations | ~10 s |
| `anticipation.py` | Anticipated flock: $\varphi=U'/r$ from the generalized eigenproblem, then $\hat U$, $\hat\phi^A$ and $\hat\phi^E(r,\xi)$ | ~1 min |

## Implementation notes

- B-splines follow the convention of the code used for the paper: the breakpoints of Algorithm 2 are the knot vector itself, so a space of degree $p$ on $m+1$ breakpoints has dimension $m-p$. The splines live on $[b_p,b_{m-p}]$, and the polynomials of the first and last cells are continued over the rest of the data range. This needs at least $2p+2$ breakpoints. `clamped=True` repeats the end breakpoints instead, so that a single cell ($P^{\mathrm{tol}}=1$) gives the polynomials of degree $p$ on $[r_{\min},r_{\max}]$.
- Piecewise polynomials use the scaled monomials $((r-b_i)/(b_{i+1}-b_i))^q$, $q=0,\dots,p$, on each cell and are not continuous across cells.
- Outside the data range both kinds continue the polynomial of the end cell (`extrapolate=True`). Only values on $\mathrm{supp}\,\rho_T$ are learned, but the continuation matters when the learned kernel drives new trajectories, as in Algorithm 1.
- Directions with $G_k$-eigenvalue below $10^{-12}$ times the largest form $\ker G_k$ and are removed, so the hypothesis space is used through its image in $L^2(\rho_T)$.
- Algorithm 1 uses the closed form $\hat c=\frac1M\sum_m \hat T_m/T_m$ for one species and the search over $\mathcal C$ for several, as in the paper. `method="search"` uses the search for one species too.
- In Algorithm 1 for one species the learned dynamics follows the true path $c$ times slower, but its speed is also $c$ times smaller, so it reaches the threshold $\mathrm{Tol}$ at a slightly different point of the path. `recover_scale(..., correct_tol=True)` stops the learned run at $\mathrm{Tol}/c$ instead, which removes this bias for first-order systems.
- For several species the sign of each $c_k$ is chosen with the energy $E_k$ of the receiving type $k$ with the other types held fixed, whose gradient flow is the type-$k$ dynamics. For one species $E_k$ is the energy of Section 2.
- Learned kernels are returned as `scipy` `BSpline` or `PPoly` objects, so they are fast to evaluate and have exact derivatives.

## Tests

```
pytest
```

## License

MIT
