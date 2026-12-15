"""Demonstrations of core JAX primitives: vmap, grad, and jit."""

from jax import grad, jit, numpy as jnp, random as rnd, vmap
import matplotlib.pyplot as plt


def compute_arctan(x):
    """Elementwise arctangent scalar function."""
    return jnp.arctan(x)


def dense_relu_neuron(x, weights_and_bias):
    """Single dense neuron with ReLU activation (weights followed by bias)."""
    acc = 0.0
    for i in range(len(x)):
        acc = acc + x[i] * weights_and_bias[i]
    acc = acc + weights_and_bias[-1]
    return jnp.maximum(0.0, acc)


def demo_vmap_and_grad(seed: int = 1701) -> None:
    """Compare JAX autodiff (grad + vmap) against the analytical derivative of arctan(x)."""
    key = rnd.key(seed)
    inputs_col = rnd.normal(key, (10, 1))
    inputs_1d = inputs_col.squeeze(-1)

    # Vectorized forward evaluation
    arctan_vmap = vmap(compute_arctan, in_axes=0)
    print("vmap(arctan) output:\n", arctan_vmap(inputs_col))

    # Vectorized automatic differentiation vs analytical derivative: d/dx arctan(x) = 1 / (1 + x^2)
    arctan_grad_vmap = vmap(grad(compute_arctan, argnums=0), in_axes=0)
    grad_autodiff = arctan_grad_vmap(inputs_1d)
    grad_analytical = 1.0 / (1.0 + inputs_1d**2)

    print("Autodiff gradients:  ", grad_autodiff)
    print("Analytical gradients:", grad_analytical)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(inputs_1d, grad_autodiff, color="tab:red", s=60, label="JAX grad + vmap")
    ax.scatter(inputs_1d, grad_analytical, color="tab:blue", s=16, label=r"Analytical $1 / (1 + x^2)$")
    ax.set_title(r"Derivative of $\arctan(x)$: JAX Autodiff vs Analytical")
    ax.set_xlabel("x")
    ax.set_ylabel("Gradient")
    ax.grid(True, alpha=0.4)
    ax.legend()
    fig.tight_layout()
    plt.show()


def demo_jit_neuron(seed: int = 1701) -> None:
    """Run a JIT-compiled single dense neuron with ReLU activation."""
    k1, k2 = rnd.split(rnd.key(seed), 2)
    inp = rnd.normal(k1, (10,))
    weight_bias = rnd.normal(k2, (11,))  # 10 weights + 1 bias

    dense_neuron_jit = jit(dense_relu_neuron)
    result = dense_neuron_jit(inp, weight_bias)
    print("JIT dense ReLU neuron output:", result)


def main() -> None:
    demo_vmap_and_grad()
    demo_jit_neuron()


if __name__ == "__main__":
    main()
