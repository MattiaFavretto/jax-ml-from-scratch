# 01 — JAX Fundamentals & 3-Layer MLPs

Foundational experiments exploring JAX's core function transformations (`vmap`, `grad`, `jit`) and building a 3-layer Multi-Layer Perceptron (MLP) from scratch for 2D regression, comparing manual gradient descent against `optax.adam`.

## Contents

- [`autodiff_vmap_demo.py`](autodiff_vmap_demo.py):
  - Vectorizes `jnp.arctan` across a batch using `jax.vmap`.
  - Verifies `jax.grad` automatic differentiation against the analytical derivative $\frac{1}{1 + x^2}$ and plots both.
  - Compiles a single ReLU dense neuron with `jax.jit`.
- [`mlp_sgd.py`](mlp_sgd.py):
  - Implements a `2 -> 4 -> 4 -> 1` ReLU MLP using pure JAX arrays, vectorized over batches with `vmap`, and trained via manual SGD updates inside a `jit`-compiled training step.
- [`mlp_adam.py`](mlp_adam.py):
  - Trains the same architecture with `optax.adam` and tracks MSE convergence with early stopping tolerance.
- `data/`: Bundled `data_x.npy` and `data_y.npy` arrays for standalone execution.

## Usage

```bash
python3 autodiff_vmap_demo.py
python3 mlp_sgd.py
python3 mlp_adam.py
```
