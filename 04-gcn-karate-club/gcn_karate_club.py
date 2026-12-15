"""Semi-supervised Graph Convolutional Network (GCN) on Zachary's Karate Club in JAX & Flax NNX."""

from dataclasses import dataclass, field
from pathlib import Path
import pickle
from typing import Callable
from flax import nnx
from flax.nnx import Module
import jax
from jax import jit, numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax


@jax.tree_util.register_dataclass
@dataclass
class Graph:
    """Sparse edge-list graph representation registered as a JAX PyTree."""

    source: jax.Array
    target: jax.Array
    weights: jax.Array
    num_nodes: int = field(metadata=dict(static=True))

    @classmethod
    def from_edge_list(cls, edge_list, weight_list):
        """Build an undirected Graph PyTree from an edge list and corresponding edge weights."""
        s = jnp.array([src for (src, _) in edge_list])
        t = jnp.array([dst for (_, dst) in edge_list])
        num_nodes = int(jnp.max(jnp.concatenate([s, t]))) + 1

        source = jnp.concatenate([s, t])
        target = jnp.concatenate([t, s])
        weights = jnp.array(weight_list, dtype=jnp.float32)
        weights = jnp.concatenate([weights, weights])
        return cls(source, target, weights, num_nodes)


@jit
def gcn_layer(params, graph: Graph, graph_signal):
    """Symmetric normalized graph convolution: D^{-1/2} (A + I) D^{-1/2} X Theta."""
    self_loops = jnp.arange(graph.num_nodes)
    s = jnp.concatenate([graph.source, self_loops])
    t = jnp.concatenate([graph.target, self_loops])
    w_tilde = jnp.concatenate([graph.weights, jnp.ones(graph.num_nodes)])

    d_tilde = jax.ops.segment_sum(w_tilde, s, graph.num_nodes)
    d_tilde_inv_sqrt = d_tilde ** -0.5
    w_normalized = w_tilde * d_tilde_inv_sqrt[s] * d_tilde_inv_sqrt[t]

    messages = graph_signal[s] * w_normalized[:, None]
    aggregated = jax.ops.segment_sum(messages, t, graph.num_nodes)
    return jnp.dot(aggregated, params)


class GCN(Module):
    """Single Graph Convolutional layer implemented as a Flax NNX Module."""

    _theta: nnx.Param
    _activation: Callable | None = None

    def __init__(self, in_features=1, out_features=1, activation=None, rngs=None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        init = nnx.initializers.glorot_uniform()
        self._theta = nnx.Param(init(rngs.params(), (in_features, out_features)))
        self._activation = activation

    def __call__(self, g: Graph, x):
        out = gcn_layer(self._theta[...], g, x)
        if self._activation is not None:
            out = self._activation(out)
        return out

    def update_params(self, new_params):
        if isinstance(self._theta, nnx.Param):
            self._theta.set_value(new_params)
        else:
            self._theta = new_params


class Network(Module):
    """Multi-layer GCN classifier with progressive hidden-dimension halving."""

    def __init__(self, in_features, layers, out_features=1, activation=jax.nn.relu, rngs=None):
        self.layer = nnx.List([])
        curr_in = in_features
        for i in range(layers):
            if i < layers - 1:
                curr_out = max(1, curr_in // 2)
                self.layer.append(GCN(curr_in, curr_out, activation, rngs))
                curr_in = curr_out
            else:
                self.layer.append(GCN(curr_in, out_features, jax.nn.sigmoid, rngs))

    def __call__(self, g: Graph, x):
        out = x
        for layer in self.layer:
            out = layer(g, out)
        return out


def loss_fn(net, g, inp, labels):
    """Binary cross-entropy supervised only on the two faction leader nodes (0 and 33)."""
    out = net(g, inp).squeeze(-1)
    loss = (
        -labels[0] * jnp.log(out[0] + 1e-7)
        - (1 - labels[0]) * jnp.log(1 - out[0] + 1e-7)
        - labels[-1] * jnp.log(out[-1] + 1e-7)
        - (1 - labels[-1]) * jnp.log(1 - out[-1] + 1e-7)
    )
    return loss, out


@nnx.jit
def train_step(net, optimizer, g, inp, labels):
    (loss, out), grads = nnx.value_and_grad(loss_fn, has_aux=True)(net, g, inp, labels)
    optimizer.update(net, grads)
    predictions = (out > 0.5).astype(jnp.int32)
    accuracy = jnp.mean(predictions[1:-1] == labels[1:-1])
    return accuracy, loss


def main() -> None:
    num_layers = 2
    num_epochs = 20

    data_path = Path(__file__).resolve().parent / "data" / "zachary.pickle"
    with open(data_path, "rb") as f:
        social_graph, labels, dummy_input, dummy_output, dummy_params = pickle.load(f)

    graph = Graph.from_edge_list(social_graph, [1] * len(social_graph))

    # Unit checks against reference outputs
    assert np.isclose(gcn_layer(dummy_params, graph, dummy_input), dummy_output).all()
    unit_layer = GCN()
    unit_layer.update_params(dummy_params)
    assert np.isclose(unit_layer(graph, dummy_input), dummy_output).all()

    # Train 2-layer GCN using one-hot identity node features and only nodes 0 & 33 labeled
    inp = jnp.eye(graph.num_nodes, dtype=jnp.float32)
    labels = jnp.array(labels, dtype=jnp.int32)
    net = Network(in_features=graph.num_nodes, out_features=1, activation=jax.nn.relu, layers=num_layers)
    optimizer = nnx.Optimizer(net, optax.adam(learning_rate=0.05), wrt=nnx.Param)

    losses = np.zeros(num_epochs)
    accuracies = np.zeros(num_epochs)
    for epoch in range(num_epochs):
        acc, loss = train_step(net, optimizer, graph, inp, labels)
        losses[epoch] = float(loss)
        accuracies[epoch] = float(acc)

    print(f"Final loss (nodes 0 & 33): {losses[-1]:.6f} | Unlabeled accuracy (32 nodes): {accuracies[-1]:.2%}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(losses, color="tab:red", linewidth=2)
    ax1.set_title("Training Loss (Nodes 0 & 33)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Binary Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(accuracies, color="tab:blue", linewidth=2)
    ax2.set_title("Test Accuracy (Remaining 32 Nodes)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
