"""Gaussian Mixture Model fitted with Expectation-Maximization in JAX."""

from functools import partial
from pathlib import Path
import timeit
from jax import jit, lax, numpy as jnp, random as rnd, vmap
from jax.scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
import pandas as pd


def responsibility_point(x, gauss, num_gauss: int):
    """Compute normalized component responsibilities for a single data point."""
    tmp = [
        gauss["weight"][j]
        * multivariate_normal.pdf(x, mean=gauss["mean"][j], cov=gauss["covariance"][j])
        for j in range(num_gauss)
    ]
    result = jnp.array(tmp)
    return result / jnp.sum(result)


def compute_outer_covariance(responsibility, x, gauss, num_gauss: int):
    """Compute responsibility-weighted outer products for a single sample."""
    tmp = [
        responsibility[j] * jnp.outer(x - gauss["mean"][j], x - gauss["mean"][j])
        for j in range(num_gauss)
    ]
    return jnp.array(tmp)


@partial(jit, static_argnums=(4,))
def one_step_em(x, responsibility, gauss, num_samples, num_gauss: int):
    """Perform a single E-step and M-step update."""
    resp_fn = vmap(lambda xi, g: responsibility_point(xi, g, num_gauss), in_axes=(0, None))
    cov_fn = vmap(lambda ri, xi, g: compute_outer_covariance(ri, xi, g, num_gauss), in_axes=(0, 0, None))

    responsibility = resp_fn(x, gauss)
    resp_sum = jnp.sum(responsibility, axis=0)

    gauss["weight"] = resp_sum / num_samples
    gauss["mean"] = (jnp.transpose(responsibility) @ x) / resp_sum[:, None]
    gauss["covariance"] = jnp.sum(cov_fn(responsibility, x, gauss), axis=0) / resp_sum[:, None, None]
    return gauss, responsibility


@partial(jit, static_argnums=(3, 4))
def expectation_maximization_fori(x, gauss, responsibility, num_iterations: int, num_gauss: int):
    """Run fixed-iteration EM inside a single XLA-compiled lax.fori_loop."""
    num_samples = len(x)

    def body_fun(_i, carry):
        g_state, resp_state = carry
        return one_step_em(x, resp_state, g_state, num_samples, num_gauss)

    gauss, _ = lax.fori_loop(0, num_iterations, body_fun, (gauss, responsibility))
    return gauss


def main() -> None:
    data_path = Path(__file__).resolve().parent / "data" / "old_faithful.tsv"
    df = pd.read_csv(data_path, sep="\t")
    x = jnp.array(df.values)

    seed = 1701
    k1, _ = rnd.split(rnd.key(seed), 2)

    num_gauss = 2
    num_iterations = 100
    responsibility = jnp.zeros((len(x), num_gauss))

    # Initialize means from random dataset points and covariances from dataset covariance
    idx = rnd.choice(k1, len(x), shape=(num_gauss,), replace=False)
    dataset_cov = jnp.cov(x, rowvar=False)
    gauss = {
        "mean": x[idx],
        "covariance": jnp.stack([dataset_cov for _ in range(num_gauss)]),
        "weight": jnp.ones(num_gauss) / num_gauss,
    }

    # Warm-up call to measure XLA compilation + first execution
    start_compile = timeit.default_timer()
    _ = expectation_maximization_fori(x, gauss, responsibility, num_iterations, num_gauss)["mean"].block_until_ready()
    print(f"First execution (compile + run): {timeit.default_timer() - start_compile:.4f}s")

    # Cached execution benchmark
    start_run = timeit.default_timer()
    gauss = expectation_maximization_fori(x, gauss, responsibility, num_iterations, num_gauss)
    gauss["mean"].block_until_ready()
    print(f"Cached execution:                {timeit.default_timer() - start_run:.6f}s")

    # Plot dataset and Cholesky confidence ellipses (1, 2, and 3 sigma)
    plt.figure(figsize=(9, 7))
    plt.scatter(x[:, 0], x[:, 1], s=18, alpha=0.75, label="Observations")

    theta = jnp.linspace(0, 2 * jnp.pi, 100)
    unit_circle = jnp.array([jnp.cos(theta), jnp.sin(theta)])
    colors = ["tab:orange", "tab:green", "tab:red", "tab:purple"]

    for j in range(num_gauss):
        color = colors[j % len(colors)]
        plt.scatter(
            gauss["mean"][j][0],
            gauss["mean"][j][1],
            color=color,
            marker="X",
            s=120,
            label=f"Component {j + 1} Mean",
        )
        chol = jnp.linalg.cholesky(gauss["covariance"][j])
        for k in (1, 2, 3):
            ellipse = gauss["mean"][j][:, None] + k * (chol @ unit_circle)
            plt.plot(ellipse[0, :], ellipse[1, :], color=color, linewidth=1.5)

    plt.title("Old Faithful GMM Fitted via JAX Expectation-Maximization")
    plt.xlabel("Eruption duration (min)")
    plt.ylabel("Waiting time (min)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
