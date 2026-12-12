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

Forty agents with $\phi(r)=r-1$ settle on a ring. From 20 observed rings we recover $\phi$, including its sign and scale.

```python
import learning_steady_states as ss
from learning_steady_states import metrics, models

system, x0 = models.ring(N=40)                    # phi(r) = r - 1
ens = ss.generate(system, x0, M=20, rng=0)        # 20 observed rings
snap = ens.snapshots

learned, _ = ss.learn(snap, ss.build_spaces(snap, dict(kind="bspline", P_tol=1.0, degree=1)))
ss.choose_signs(snap, learned)
learned, _ = ss.recover_scale(system, learned, ens.x0[:5], ens.T_types[:5], correct_tol=True)

err = metrics.kernel_errors(snap, learned, system.phi_E, kind="relative")[(0, 0)]
print(f"relative error of the learned kernel: {err:.1e}")
```

```
relative error of the learned kernel: 1.1e-06
```

## Examples

[ring](examples/ring.py) · [crystal](examples/crystal.py) · [soccer ball](examples/soccer_ball.py) · [static predator–prey](examples/predator_prey_static.py) · [predator–prey flock](examples/predator_prey_flock.py) · [fish flocking](examples/fish_flocking.py) · [anticipation](examples/anticipation.py) · [milling](examples/milling.py)

The appendix experiments (dependence on N, M, noise and the stopping tolerance, Algorithm 1 curves) are in [`experiments/`](experiments). They use the settings of the paper and take long at full size.

## Citation

```bibtex
@article{hao2026learning,
  title   = {Learning Interaction Kernels from Collective Steady States},
  author  = {Hao, Baoli and Maggioni, Mauro and Zhong, Ming},
  journal = {arXiv preprint arXiv:2609.12004},
  year    = {2026}
}
```

MIT License.
