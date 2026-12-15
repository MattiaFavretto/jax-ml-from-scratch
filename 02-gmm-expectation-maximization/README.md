# 02 — Gaussian Mixture Model via Expectation-Maximization in JAX

Expectation-Maximization (EM) for fitting a 2-component Multivariate Gaussian Mixture Model (GMM) to the Old Faithful geyser dataset (`eruption duration` vs. `waiting time`), written in pure JAX.

## Highlights

- **Vectorized E-step & M-step**: Computes per-point component responsibilities (`vmap` over `jax.scipy.stats.multivariate_normal.pdf`) and outer-product covariance updates without Python loops over samples.
- **Single-Compilation Loop**: Uses `jax.lax.fori_loop` inside `@jit` so the entire 100-iteration EM optimization compiles once into a single XLA program rather than unrolling iterations in the graph.
- **Cholesky Ellipses Visualization**: Computes Cholesky factors $L$ of learned component covariances ($\Sigma_j = L L^\top$) to plot $1\sigma$, $2\sigma$, and $3\sigma$ confidence ellipses over the data.

## Usage

```bash
python3 gmm_em.py
```
