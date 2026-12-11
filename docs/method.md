# Method notes

On a static or rigidly flocking steady state the observed velocities or accelerations vanish, so the usual regression loss is minimized by the zero kernel. The kernel is instead the radial self-stress shared by the observed equilibria. With $\|\phi\|_{\rho_T}=1$ this is a generalized eigenvalue problem $H_k\alpha=\lambda G_k\alpha$ on a $\rho_T$-adaptive space, whose gap $\lambda_{k,2}-\lambda_{k,1}$ controls the error. Sign and scale follow from the energy and the stopping times. When the right-hand side does not vanish (a moving first-order flock, milling with observed accelerations, a known force) the loss is an ordinary least-squares problem.

## Workflow

```python
import learning_steady_states as ss
from learning_steady_states import diagnostics, metrics, models

system, x0 = models.ring(N=40)
ens = ss.generate(system, x0, M=20, rng=0, tol=1e-9)              # steady-state snapshots
snap = ens.snapshots

spec, _ = diagnostics.select_space(snap)                          # choice of the space (App. C)
fit = ss.learn(snap, ss.build_spaces(snap, spec))                 # H a = lambda G a, per receiving type
print(fit.summary())
learned = fit.kernels
ss.choose_signs(snap, learned)                                    # minimal energy
learned, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], tol=1e-9)   # Algorithm 1
print(metrics.kernel_errors(snap, learned, system.phi_E))
```

`learn` returns a `FitResult` with `.kernels` (a `LearnedKernels`) and `.by_type` (one `ReceivingResult` per receiving type). It also unpacks as `learned, results = ss.learn(...)`.

## Modules

| Module | Paper |
|---|---|
| `systems` | first- and second-order models with $K$ types, stopping criteria, stopping times |
| `data` | snapshots, pair geometry, empirical $\rho_T$, noise, centripetal accelerations |
| `basis` | Algorithm 2 and the spaces: unclamped B-splines, clamped B-splines, piecewise polynomials |
| `operators` | $\Psi_k$, $H_k$, $G_k$, and the generalized spectrum on the observable subspace |
| `learn` | generalized eigenproblem or least squares, per receiving type |
| `sign_scale` | sign by minimal energy, Algorithm 1 |
| `diagnostics` | spectrum, Proposition 1, counting bound, choice of the space (App. C) |
| `anticipation` | anticipation dynamics, reconstruction of $U$, $\phi^A$, $\phi^E(r,\xi)$ |
| `metrics` | $\theta$, errors, $\mathrm{Err}_{\mathrm{Traj}}$, $I_{\mathrm{flock}}$, $I_{\mathrm{mill}}$ |
| `models` | the models of Section 4, e.g. `models.predator_prey("static")` or `models.predator_prey("flock")` |

## Examples

| Script | Shows |
|---|---|
| [`ring.py`](../examples/ring.py) | rich and affine spaces, sign, the closed form of Algorithm 1 and its Tol correction |
| [`crystal.py`](../examples/crystal.py) | spaces compared through the spectrum, Proposition 1, noise |
| [`predator_prey_flock.py`](../examples/predator_prey_flock.py) | two species, least squares on a moving flock |
| [`second_order.py`](../examples/second_order.py) | second order with a known self-propulsion force |
| [`anticipation.py`](../examples/anticipation.py) | anticipated flock, $U$ and both kernels from one function |

## Multiple species

Types are integers $0,\dots,K-1$, and kernels, spaces and coefficients are indexed by $(k,k')$, the action of type $k'$ on type $k$. Each block may use its own space:

```python
spaces = ss.build_spaces(snap, {(0, 0): dict(kind="bspline", P_tol=0.01, degree=3),
                                (0, 1): dict(kind="piecewise", P_tol=0.05, degree=1),
                                (1, 0): dict(kind="bspline", P_tol=0.02, degree=2),
                                (1, 1): dict(kind="bspline", P_tol=0.02, degree=2)})
```

`learn` solves one problem per receiving type and decides from the data whether its right-hand side vanishes.

## Implementation notes

- **B-splines** follow the convention of the code used for the paper: the breakpoints are the knot vector, the splines live on $[b_p,b_{m-p}]$ and the end polynomials continue over the rest of the data range (at least $2p+2$ breakpoints). `clamped=True` repeats the end breakpoints, so that $P^{\mathrm{tol}}=1$ gives polynomials on $[r_{\min},r_{\max}]$. **Piecewise polynomials** use $((r-b_i)/(b_{i+1}-b_i))^q$ on each cell.
- $\ker G_k$ (eigenvalues below $10^{-12}\lambda_{\max}$) is removed, so a space is used through its image in $L^2(\rho_T)$. This image is the observable dimension in `FitResult.summary()`, and `null` counts the eigenvalues below $10^{-10}\lambda_{\max}$.
- **Space selection** discards candidates with $\lambda_{k,1}>10^{-5}\lambda_{k,\max}$ or $\lambda_{k,2}<10^{-8}\lambda_{k,\max}$ and keeps the largest $\lambda_{k,2}/\lambda_{k,1}$. A large ratio means the direction is isolated in the space, not that the kernel lies in it.
- **Algorithm 1** uses the closed form for one species and the search for several. `correct_tol=True` stops the learned first-order run at $\mathrm{Tol}/c$, which removes the bias from the speeds differing by $c$.
- **Signs** for several species use the energy of each receiving type with the other types held fixed.
- **Stopping**: each run reports whether the criterion was met. `generate` leaves out runs that end at `t_max` or fail, and Algorithm 1 uses only positive, finite stopping times.
- **Rollouts** of a learned model use only the learned kernels. Known kernels are passed explicitly: `learned.as_system(template, known_A=...)`.
- **Noise studies** can fix the observable subspace of clean data: `learn(noisy, spaces, observable=clean_fit.by_type)`.
- **Milling**: `criterion="mill"` stops when $1-I_{\mathrm{mill}}(v,\dot v)\le\mathrm{Tol}$, and `Snapshots.with_centripetal_accelerations()` supplies $\dot v$ for rigid rotations.
