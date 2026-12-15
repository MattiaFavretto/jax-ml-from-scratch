"""3-layer MLP trained with manual gradient descent in pure JAX."""

from pathlib import Path
from jax import grad, jit, numpy as jnp, random as rnd, vmap
import matplotlib.pyplot as plt
import numpy as np


def neural_network(x, w1, w2, w3, b1, b2, b3):
    """Forward pass for a 3-layer MLP (2 -> 4 -> 4 -> 1) with ReLU hidden layers."""
    out1 = []
    for y in range(4):
        acc = 0.0
        for z in range(2):
            acc = acc + x[z] * w1[z][y]
        acc = acc + b1[y]
        out1.append(jnp.maximum(0.0, acc))

    out2 = []
    for y in range(4):
        acc = 0.0
        for z in range(4):
            acc = acc + out1[z] * w2[z][y]
        acc = acc + b2[y]
        out2.append(jnp.maximum(0.0, acc))

    acc = 0.0
    for y in range(4):
        acc = acc + out2[y] * w3[y][0]
    acc = acc + b3[0]
    return acc


network_vmap = vmap(neural_network, in_axes=(0, None, None, None, None, None, None))


def loss_function(inputs, y_true, w1, w2, w3, b1, b2, b3):
    """Mean Squared Error loss over the batch."""
    y_pred = network_vmap(inputs, w1, w2, w3, b1, b2, b3)
    return jnp.mean((y_pred - y_true) ** 2)


loss_function_grad = grad(loss_function, argnums=(2, 3, 4, 5, 6, 7))


def make_update_step(learning_rate: float):
    """Return a JIT-compiled SGD step for the given learning rate."""

    @jit
    def update_weights(x, y_true, w1, w2, w3, b1, b2, b3):
        error = loss_function(x, y_true, w1, w2, w3, b1, b2, b3)
        g_w1, g_w2, g_w3, g_b1, g_b2, g_b3 = loss_function_grad(x, y_true, w1, w2, w3, b1, b2, b3)
        w1 = w1 - learning_rate * g_w1
        w2 = w2 - learning_rate * g_w2
        w3 = w3 - learning_rate * g_w3
        b1 = b1 - learning_rate * g_b1
        b2 = b2 - learning_rate * g_b2
        b3 = b3 - learning_rate * g_b3
        return error, w1, w2, w3, b1, b2, b3

    return update_weights


def main() -> None:
    seed = 1701
    learning_rate = 0.001
    tolerance = 1e-10
    epochs = 200

    data_dir = Path(__file__).resolve().parent / "data"
    x = jnp.array(np.load(data_dir / "data_x.npy"))
    y_true = jnp.array(np.load(data_dir / "data_y.npy")).flatten()

    k1, k2, k3 = rnd.split(rnd.key(seed), 3)
    w1 = rnd.normal(k1, (2, 4))
    w2 = rnd.normal(k2, (4, 4))
    w3 = rnd.normal(k3, (4, 1))
    b1 = jnp.zeros((4,))
    b2 = jnp.zeros((4,))
    b3 = jnp.zeros((1,))

    update_weights_jit = make_update_step(learning_rate)
    prev_loss = float("inf")
    error_list = []

    for epoch in range(epochs):
        error, w1, w2, w3, b1, b2, b3 = update_weights_jit(x, y_true, w1, w2, w3, b1, b2, b3)
        current_loss = float(error)
        error_list.append(current_loss)
        if abs(prev_loss - current_loss) < tolerance:
            print(f"Converged at epoch {epoch + 1} with MSE={current_loss:.6f}")
            break
        prev_loss = current_loss

    print(f"Final MSE after {len(error_list)} epochs: {error_list[-1]:.6f}")

    plt.figure(figsize=(8, 5))
    plt.plot(error_list, linewidth=2)
    plt.title("3-Layer MLP Training Loss (Manual SGD)")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
