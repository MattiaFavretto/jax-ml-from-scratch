"""Molecular solubility prediction on ZINC with Deep GCN and Multi-Head GAT in JAX & Flax NNX."""

import argparse
from dataclasses import dataclass, field
import os
import pickle
import timeit
from typing import Callable
from flax import nnx
import jax
from jax import Array, numpy as jnp, vmap
import numpy as np
import optax


@jax.tree_util.register_dataclass
@dataclass
class Graph:
    """Paddable molecular graph PyTree with edge weights and node validity mask."""

    source: jax.Array
    target: jax.Array
    weights: jax.Array
    num_nodes: int = field(metadata=dict(static=True))
    boolean_mask: jax.Array

    @classmethod
    def from_edge_list(cls, edge_list, weight_list=None):
        """Construct an undirected molecular Graph from an edge list and optional bond weights."""
        edge_arr = np.asarray(edge_list, dtype=np.int32)
        s, t = edge_arr[:, 0], edge_arr[:, 1]
        num_nodes = int(edge_arr.max()) + 1

        if weight_list is None:
            weight_list = np.ones(len(s), dtype=np.float32)

        source = np.concatenate([s, t])
        target = np.concatenate([t, s])
        weights = np.array(weight_list, dtype=np.float32)
        weights = np.concatenate([weights, weights])
        boolean_mask = np.ones(num_nodes, dtype=bool)
        return cls(source, target, weights, num_nodes, boolean_mask)

    def pad(self, nodes: int, edges: int) -> "Graph":
        """Pad graph arrays in NumPy before GPU batching to avoid host-device sync overhead."""
        source = np.pad(self.source, (0, edges - len(self.source)))
        target = np.pad(self.target, (0, edges - len(self.target)))
        weights = np.pad(self.weights, (0, edges - len(self.weights)))
        boolean_mask = np.concatenate(
            [np.ones(self.num_nodes, dtype=bool), np.zeros(nodes - self.num_nodes, dtype=bool)]
        )
        return Graph(source, target, weights, nodes, boolean_mask=boolean_mask)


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


class GCN(nnx.Module):
    """Graph Convolutional layer with trainable bias and padded-node masking."""

    _theta: nnx.Param
    _activation: Callable | None = None
    _bias: nnx.Param

    def __init__(self, in_features=1, out_features=1, activation=None, rngs=None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        init = nnx.initializers.glorot_uniform()
        self._theta = nnx.Param(init(rngs.params(), (in_features, out_features)))
        self._activation = activation
        self._bias = nnx.Param(jnp.zeros((out_features,)))

    def __call__(self, g: Graph, x):
        out = gcn_layer(self._theta[...], g, x) + self._bias[...]
        if self._activation is not None:
            out = self._activation(out)
        return out * g.boolean_mask[:, None]


class GAT(nnx.Module):
    """Vectorized multi-head Graph Attention layer with log-sum-exp style max subtraction."""

    def __init__(
        self,
        embedding: int,
        rngs: nnx.Rngs,
        nonlinearity_inner: Callable[[jax.Array], jax.Array] = nnx.relu,
        nonlinearity_outer: Callable[[jax.Array], jax.Array] = lambda x: x,
        head_layers: int = 1,
    ):
        self.head_layers = head_layers
        self.dout = embedding // head_layers
        self.nonlinearity_inner = nonlinearity_inner
        self.nonlinearity_outer = nonlinearity_outer

        init_w = nnx.initializers.glorot_uniform()
        init_a = nnx.initializers.uniform()
        self.W = nnx.Param(init_w(rngs.params(), (embedding, embedding)))
        self.a = nnx.Param(init_a(rngs.params(), (head_layers, 2 * self.dout)))
        self.bias = nnx.Param(jnp.zeros((head_layers, self.dout)))

    def __call__(self, g: Graph, x: Array):
        self_loops = jnp.arange(g.num_nodes)
        s = jnp.concatenate([g.source, self_loops])
        t = jnp.concatenate([g.target, self_loops])
        w = jnp.concatenate([g.weights, g.boolean_mask.astype(jnp.float32)])

        # Precompute node projections Wh once per node across all attention heads
        wh = (x @ self.W[...]).reshape(x.shape[0], self.head_layers, self.dout)
        dout = wh.shape[-1]

        logits = (
            jnp.sum(wh * self.a[...][:, :dout], axis=-1)[t]
            + jnp.sum(wh * self.a[...][:, dout:], axis=-1)[s]
        )
        logits = self.nonlinearity_inner(logits)

        # Stabilize softmax across neighborhoods via per-target max subtraction
        max_t = jax.ops.segment_max(logits, t, x.shape[0])[t]
        numerator = jnp.exp(logits - max_t) * w[:, None]
        denominator = jax.ops.segment_sum(numerator, t, x.shape[0])[t]
        attention = jnp.where(denominator > 0, numerator / denominator, 0.0)

        out = jax.ops.segment_sum(attention[:, :, None] * wh[s], t, x.shape[0]) + self.bias[...]
        out = out.reshape(x.shape[0], self.head_layers * self.dout)
        return self.nonlinearity_outer(out) * g.boolean_mask[:, None]


class MLPNetwork(nnx.Module):
    """Graph-level MLP readout head (128 -> 64 -> 32 -> 1)."""

    def __init__(self, in_features: int, layers: int, rngs: nnx.Rngs, activation=jax.nn.relu):
        self.layer = nnx.List([])
        self.activation = activation
        curr_in = in_features
        for i in range(layers):
            if i < layers - 1:
                curr_out = max(1, curr_in // 2)
                self.layer.append(nnx.Linear(in_features=curr_in, out_features=curr_out, rngs=rngs))
                curr_in = curr_out
            else:
                self.layer.append(nnx.Linear(in_features=curr_in, out_features=1, rngs=rngs))

    def __call__(self, x):
        out = x
        for i in range(len(self.layer) - 1):
            out = self.activation(self.layer[i](out))
        return self.layer[-1](out).squeeze(-1)


class GCNNetwork(nnx.Module):
    """Deep residual GCN for molecular graph regression."""

    emb: nnx.Embed

    def __init__(self, gcn_layers: int, mlp_layers: int, num_atom_types: int, embedding_dim: int, activation=jax.nn.relu, rngs=None):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.layer = nnx.List([GCN(embedding_dim, embedding_dim, activation, rngs) for _ in range(gcn_layers)])
        self.emb = nnx.Embed(num_embeddings=num_atom_types, features=embedding_dim, rngs=rngs)
        self.mlp = MLPNetwork(in_features=embedding_dim, layers=mlp_layers, rngs=rngs)

    def __call__(self, g: Graph, x, training: bool = True):
        out = self.emb(x.squeeze(-1).astype(jnp.int32)) * g.boolean_mask[:, :, None]
        for layer in self.layer:
            out = out + vmap(layer)(g, out)
        out = jnp.sum(out, axis=1)
        return self.mlp(out)


class GATNetwork(nnx.Module):
    """Deep residual multi-head GAT with post-skip masked Batch Normalization."""

    emb: nnx.Embed

    def __init__(
        self,
        gat_layers: int,
        mlp_layers: int,
        head_layers: int,
        num_atom_types: int,
        embedding_dim: int,
        activation=jax.nn.relu,
        rngs=None,
    ):
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.layer = nnx.List(
            [GAT(embedding_dim, rngs, nonlinearity_outer=lambda x: x, head_layers=head_layers) for _ in range(gat_layers)]
        )
        self.activation = activation
        self.emb = nnx.Embed(num_embeddings=num_atom_types, features=embedding_dim, rngs=rngs)
        self.mlp = MLPNetwork(in_features=embedding_dim, layers=mlp_layers, rngs=rngs)
        self.bns = nnx.List([nnx.BatchNorm(embedding_dim, rngs=rngs) for _ in range(gat_layers)])

    def __call__(self, g: Graph, x, training: bool = True):
        out = self.emb(x.squeeze(-1).astype(jnp.int32)) * g.boolean_mask[:, :, None]
        for layer, bn in zip(self.layer, self.bns):
            h = vmap(layer)(g, out)
            out = bn(out + h, use_running_average=(not training), mask=g.boolean_mask[:, :, None])
            out = self.activation(out) * g.boolean_mask[:, :, None]
        out = jnp.sum(out, axis=1)
        return self.mlp(out)


def loss_fn(net, g, inp, labels, training: bool = False):
    preds = net(g, inp, training=training)
    return jnp.mean(jnp.abs(preds - labels))


@nnx.jit
def train_step(net, optimizer, g, inp, labels):
    loss, grads = nnx.value_and_grad(loss_fn)(net, g, inp, labels, True)
    optimizer.update(net, grads)
    return loss


@nnx.jit
def eval_step(net, g, inp, labels):
    return loss_fn(net, g, inp, labels, training=False)


def pad_features(arrays, max_nodes: int):
    return np.stack([np.pad(arr, ((0, max_nodes - arr.shape[0]), (0, 0))) for arr in arrays])


def load_data(data_path: str):
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    return (data[k] for k in ("features", "edges", "edge_weights", "solubility"))


def make_batched_graphs(graph_slice, max_nodes: int) -> Graph:
    return Graph(
        source=jnp.asarray([gr.source for gr in graph_slice]),
        target=jnp.asarray([gr.target for gr in graph_slice]),
        weights=jnp.asarray([gr.weights for gr in graph_slice]),
        boolean_mask=jnp.asarray([gr.boolean_mask for gr in graph_slice]),
        num_nodes=max_nodes,
    )


def parse_args():
    default_data = os.environ.get("ZINC_DATA_PATH", os.path.join(os.path.dirname(__file__), "data", "zinc_data.pickle"))
    parser = argparse.ArgumentParser(description="Train GCN or multi-head GAT on ZINC molecular solubility")
    parser.add_argument("--data", default=default_data, help="Path to zinc_data.pickle")
    parser.add_argument("--model", choices=["gcn", "gat"], default="gat")
    parser.add_argument("--layers", type=int, default=16, help="Number of graph message-passing layers")
    parser.add_argument("--heads", type=int, default=8, help="Number of attention heads (GAT only)")
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--mlp-layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--output", default="gnn_results.npz", help="Output .npz metrics file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    starting_time = timeit.default_timer()

    features, edges, edge_weights, solubility = load_data(args.data)
    solubility = np.asarray(solubility, dtype=np.float32).ravel()

    median_solubility = float(np.median(solubility))
    baseline_mae = float(np.mean(np.abs(solubility - median_solubility)))
    print(f"Dataset size: {len(solubility)} molecules | Median: {median_solubility:.4f} | Baseline MAE: {baseline_mae:.4f}")

    max_nodes = 0
    max_edges = 0
    num_atom_types = 0
    for feat, edge_list in zip(features, edges):
        max_nodes = max(max_nodes, feat.shape[0])
        num_atom_types = max(num_atom_types, int(np.max(feat)))
        max_edges = max(max_edges, 2 * edge_list.shape[0])
    num_atom_types += 1

    padded_graphs = [
        Graph.from_edge_list(edges[i], edge_weights[i]).pad(max_nodes, max_edges)
        for i in range(len(solubility))
    ]
    padded_x = pad_features(features, max_nodes)

    num_graphs = len(padded_x)
    num_train = int(num_graphs * 0.9)
    g_train, x_tr, y_tr = padded_graphs[:num_train], padded_x[:num_train], solubility[:num_train]
    g_test, x_te, y_te = padded_graphs[num_train:], padded_x[num_train:], solubility[num_train:]

    bs = args.batch_size
    graphs_train, x_train, y_train = [], [], []
    for i in range(0, (len(g_train) // bs) * bs, bs):
        graphs_train.append(make_batched_graphs(g_train[i : i + bs], max_nodes))
        x_train.append(jnp.asarray(x_tr[i : i + bs]))
        y_train.append(jnp.asarray(y_tr[i : i + bs]))

    graphs_test, x_test, y_test = [], [], []
    for i in range(0, len(g_test), bs):
        graphs_test.append(make_batched_graphs(g_test[i : i + bs], max_nodes))
        x_test.append(jnp.asarray(x_te[i : i + bs]))
        y_test.append(jnp.asarray(y_te[i : i + bs]))

    if args.model == "gcn":
        net = GCNNetwork(
            gcn_layers=args.layers,
            mlp_layers=args.mlp_layers,
            num_atom_types=num_atom_types,
            embedding_dim=args.embedding_dim,
            activation=jax.nn.relu,
        )
    else:
        net = GATNetwork(
            gat_layers=args.layers,
            mlp_layers=args.mlp_layers,
            head_layers=args.heads,
            num_atom_types=num_atom_types,
            embedding_dim=args.embedding_dim,
            activation=jax.nn.relu,
        )

    optimizer = nnx.Optimizer(net, optax.adam(learning_rate=args.lr), wrt=nnx.Param)
    train_loss = np.zeros(args.epochs)
    test_loss = np.zeros(args.epochs)

    for epoch in range(args.epochs):
        epoch_train = jnp.zeros(())
        for batch_idx in np.random.permutation(len(graphs_train)):
            epoch_train += train_step(net, optimizer, graphs_train[batch_idx], x_train[batch_idx], y_train[batch_idx])
        train_loss[epoch] = float(epoch_train) / len(graphs_train)

        epoch_test = jnp.zeros(())
        for batch_idx in range(len(graphs_test)):
            epoch_test += eval_step(net, graphs_test[batch_idx], x_test[batch_idx], y_test[batch_idx]) * len(y_test[batch_idx])
        test_loss[epoch] = float(epoch_test) / (num_graphs - num_train)

        print(f"Epoch {epoch + 1}/{args.epochs} - train_mae: {train_loss[epoch]:.6f}, test_mae: {test_loss[epoch]:.6f}")

    execution_time = timeit.default_timer() - starting_time
    np.savez(args.output, train_loss=train_loss, test_loss=test_loss, execution_time=execution_time)
    print(f"Saved training curves to {args.output} ({execution_time:.1f}s)")


if __name__ == "__main__":
    main()
