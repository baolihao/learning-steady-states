<h1 align="center">Learning Interaction Kernels from Collective Steady States</h1>

<p align="center"><i>What can a collective pattern tell us about the interactions that produced it?</i></p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.12004">Paper</a> ·
  <a href="examples">Examples</a> ·
  <a href="docs/method.md">Method</a> ·
  <a href="#citation">Cite</a>
</p>

<p align="center">
  <img src="docs/collective-patterns.png" alt="Experimental images of a hexagonal colloidal crystal, a school of fish swimming in one direction, and a school circling around its center" width="100%">
  <br>
  <sub>Experimental images cropped from <a href="https://doi.org/10.3390/cryst6100126">Liu &amp; Cai (2016), Fig. 1b</a> (<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>) and <a href="https://doi.org/10.1371/journal.pcbi.1002915.g001">Tunstrøm et al. (2013), Fig. 1A</a> (<a href="https://doi.org/10.1371/journal.pcbi.1002915">CC BY</a>).</sub>
</p>

This package learns the interaction kernels of agent-based models from snapshots of their steady states: static patterns, rigid flocks and milling.

## Install

```bash
pip install git+https://github.com/baolihao/learning-steady-states
```

## Quick start

Forty agents with $\phi(r)=r-1$ settle on a ring. We observe 20 rings and fit $\phi$ in two spaces.

```python
import learning_steady_states as ss
from learning_steady_states import models

system, x0 = models.ring(N=40)                              # phi(r) = r - 1
snap = ss.generate(system, x0, M=20, rng=0).snapshots       # 20 observed rings

for spec in (dict(kind="bspline", P_tol=1.0, degree=1),     # affine
             dict(kind="bspline", P_tol=0.02, degree=3)):   # cubic splines
    fit = ss.learn(snap, ss.build_spaces(snap, spec))
    print(fit.summary())
```

```
type 0  zero-rhs       dim    2  observable    2  lambda_1  -4.9e-16  lambda_2   4.9e-01  null 1
type 0  zero-rhs       dim  156  observable   36  lambda_1  -3.6e-16  lambda_2  -6.6e-17  null 19
```

The affine space pins down $\phi$ up to sign and scale. Cubic splines leave 19 directions that fit the same rings equally well. [`examples/ring.py`](examples/ring.py) continues to the sign and the scale.

## Examples

[ring](examples/ring.py) · [crystal](examples/crystal.py) · [predator–prey flock](examples/predator_prey_flock.py) · [second order](examples/second_order.py) · [anticipation](examples/anticipation.py)

Each runs in a minute or less with `python examples/<name>.py`. The [method notes](docs/method.md) map the modules to the paper.

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@article{hao2026learning,
  title   = {Learning Interaction Kernels from Collective Steady States},
  author  = {Hao, Baoli and Maggioni, Mauro and Zhong, Ming},
  journal = {arXiv preprint arXiv:2609.12004},
  year    = {2026}
}
```
</details>

MIT License.
