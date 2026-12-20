<h1 align="center">Learning Interaction Kernels from Collective Steady States</h1>

<p align="center"><i>Can we learn dynamics without observing dynamics?</i></p>

<p align="center">
  <a href="https://baolihao.org/">Baoli Hao</a> ·
  <a href="https://mauromaggioni.duckdns.org/">Mauro Maggioni</a> ·
  <a href="https://mingjzhong.github.io/">Ming Zhong</a>
</p>

<p align="center">
  <img src="docs/collective-patterns.png" alt="Experimental images of a hexagonal colloidal crystal, a school of fish swimming in one direction, and a school circling around its center" width="100%">
  <br>
  <sub>Experimental images cropped from <a href="https://doi.org/10.3390/cryst6100126">Liu &amp; Cai (2016), Fig. 1b</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) and <a href="https://doi.org/10.1371/journal.pcbi.1002915.g001">Tunstrøm et al. (2013), Fig. 1A</a> (<a href="https://doi.org/10.1371/journal.pcbi.1002915">CC BY</a>).</sub>
</p>

This package accompanies [our paper](https://arxiv.org/abs/2609.12004). It learns the interaction kernels of agent-based models from snapshots of their steady states: static patterns, flocking and milling.

## Install

```bash
pip install git+https://github.com/baolihao/learning-steady-states
```

## Quick start

Forty agents with $\phi(r)=r-1$ settle on a ring. From 20 equilibrium snapshots we learn $\phi$ up to sign and scale. An energy test resolves the sign, and observed stopping times recover the scale.

```python
import learning_steady_states as ss
from learning_steady_states import cases, metrics

case = cases.get("ring")                  # the settings of Section 4.1.1
ens = case.generate(M=20, rng=0)          # 20 observed rings
fit = case.fit(ens)                       # learn, then sign and scale (Algorithm 1)

system = case.system()[0]
err = metrics.kernel_errors(ens.snapshots, fit.kernels, system.phi_E, kind="relative")[(0, 0)]
print(f"relative error of the learned kernel: {err:.1e}")
```

```
relative error of the learned kernel: 1.8e-07
```

With your own data, positions of shape `(M, N, d)`, the hypothesis space can be chosen from the spectrum as in Appendix C of the paper:

```python
snap = ss.Snapshots.from_positions(X)
fit = ss.learn(snap, basis="auto")        # or basis="bspline", P_tol=0.01, degree=3
phi = fit.kernel()                        # the learned kernel, up to sign and scale
fit.plot_selection()                      # lambda_2 / lambda_1 of all candidate spaces
```

`fit.calibrate(...)` recovers sign and scale from a few initial states and stopping times, `fit.as_system(...)` returns the learned dynamics, and `fit.animate(...)` compares them with the true ones.

## From snapshots to dynamics

The learned crystal kernel comes from 50 final configurations only, with sign and scale from five initial states and stopping times. Started from new initial positions, the learned dynamics (right) forms the same crystal as the true one (left). The first expansion is slower, since the initial agents are closer than any distance the steady states sample, in the repulsive core of the kernel that the data do not determine.

<p align="center"><img src="docs/crystal.gif" alt="Formation of a crystal under the true and the learned dynamics from the same initial positions" width="80%"></p>

```python
import numpy as np

case = cases.get("crystal")
ens = case.generate(M=50, rng=1)
fit = case.fit(ens)
system, sample_x0, _ = case.system()
fit.animate(system, sample_x0(np.random.default_rng(7)), path="crystal.gif")
```

## Identifiability

Can different interaction kernels produce the same steady states? It depends on the hypothesis space.

```python
snap = ens.snapshots
fine = ss.learn(snap, dict(kind="piecewise", P_tol=0.01, degree=0))
fine.plot_ambiguity(snap, true_kernels=system.phi_E)
```

| Hypothesis space | Independent solutions |
|---|---|
| Affine functions | 1 |
| Piecewise constants | 19 |

The same 20 rings determine a unique affine kernel up to sign and scale, yet admit 19 independent solutions among piecewise constants. `fit.diagnose()` reports this count, and `fit.admissible()` returns the kernels that fit the data equally well.

<p align="center"><img src="docs/ring-ambiguity.png" alt="Kernels that produce the same rings, together with the true and the estimated kernel" width="60%"></p>

## Examples

[ring](examples/ring.py) · [crystal](examples/crystal.py) · [soccer ball](examples/soccer_ball.py) · [static predator–prey](examples/predator_prey_static.py) · [predator–prey flock](examples/predator_prey_flock.py) · [fish flocking](examples/fish_flocking.py) · [anticipation](examples/anticipation.py) · [milling](examples/milling.py)

The appendix experiments (dependence on N, M, noise and the stopping tolerance, Algorithm 1 curves) are in [`experiments/`](experiments). They use the settings of the paper and take long at full size.

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff).

```bibtex
@article{hao2026learning,
  title   = {Learning Interaction Kernels from Collective Steady States},
  author  = {Hao, Baoli and Maggioni, Mauro and Zhong, Ming},
  journal = {arXiv preprint arXiv:2609.12004},
  year    = {2026}
}
```

MIT License.
