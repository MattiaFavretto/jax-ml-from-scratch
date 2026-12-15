"""Graph Attention Network (GAT) with graph padding, masking, and vmap batching in JAX & Flax NNX."""

from dataclasses import dataclass, field
from pathlib import Path
import pickle
from typing import Callable
from flax import nnx
import jax
from jax import Array, jit, numpy as jnp, tree, vmap
import numpy as np


@jax.tree_util.register_dataclass
@dataclass
class Graph:
    """Paddable edge-list graph PyTree with node validity mask."""

    source: jax.Array
    target: jax.Array
    weights: jax.Array
    num_nodes: int = field(metadata=dict(static=True))
    boolean_mask: jax.Array

    @classmethod
    def from_edge_list(cls, edge_list, weight_list=None):
        """Construct an undirected Graph from an edge list and optional edge weights."""
        s = jnp.array([src for (src, _) in edge_list])
        t = jnp.array([dst for (_, dst) in edge_list])
        num_nodes = int(jnp.max(jnp.concatenate([s, t]))) + 1

        if weight_list is None:
            weight_list = jnp.ones(len(s), dtype=jnp.float32)

        source = jnp.concatenate([s, t])
        target = jnp.concatenate([t, s])
        weights = jnp.array(weight_list, dtype=jnp.float32)
        weights = jnp.concatenate([weights, weights])
        boolean_mask = jnp.ones(num_nodes, dtype=bool)
        return cls(source, target, weights, num_nodes, boolean_mask)

    def pad(self, nodes: int, edges: int) -> "Graph":
        """Pad graph nodes and edges to fixed static shapes for vmap batching."""
        source = jnp.pad(self.source, (0, edges - len(self.source)))
        target = jnp.pad(self.target, (0, edges - len(self.target)))
        weights = jnp.pad(self.weights, (0, edges - len(self.weights)))
        boolean_mask = jnp.concatenate(
            [jnp.ones(self.num_nodes, dtype=bool), jnp.zeros(nodes - self.num_nodes, dtype=bool)]
        )
        return Graph(source, target, weights, nodes, boolean_mask=boolean_mask)


@jit
def gat_edge_score(a, w_mat, x, source, target):
    """Compute unnormalized attention logit for a single directed edge (source -> target)."""
    dout = a.shape[0] // 2
    return jnp.transpose(a[:dout]) @ w_mat.T @ x[target] + jnp.transpose(a[dout:]) @ w_mat.T @ x[source]


gat_layer = vmap(gat_edge_score, in_axes=(None, None, None, 0, 0))


class GAT(nnx.Module):
    """Single-head Graph Attention layer supporting padded graphs and zeroed dummy nodes."""

    a: nnx.Param
    W: nnx.Param

    def __init__(
        self,
        din: int,
        dout: int,
        *,
        rngs: nnx.Rngs,
        nonlinearity_inner: Callable[[jax.Array], jax.Array] = nnx.relu,
        nonlinearity_outer: Callable[[jax.Array], jax.Array] = lambda x: x,
    ):
        init_w = nnx.initializers.glorot_uniform()
        init_a = nnx.initializers.uniform()
        self.a = nnx.Param(init_a(rngs.params(), (2 * dout,)))
        self.W = nnx.Param(init_w(rngs.params(), (din, dout)))
        self.nonlinearity_inner = nonlinearity_inner
        self.nonlinearity_outer = nonlinearity_outer

    def __call__(self, g: Graph, x: Array):
        self_loops = jnp.arange(g.num_nodes)
        s = jnp.concatenate([g.source, self_loops])
        t = jnp.concatenate([g.target, self_loops])
        # Real self-loops have weight 1; padded self-loops have weight 0
        w = jnp.concatenate([g.weights, g.boolean_mask.astype(jnp.float32)])

        logits = self.nonlinearity_inner(gat_layer(self.a[...], self.W[...], x, s, t))
        numerator = jnp.exp(logits) * w
        denominator = jax.ops.segment_sum(numerator, t, x.shape[0])[t]
        attention = jnp.where(denominator > 0, numerator / denominator, 0.0)

        aggregated = jax.ops.segment_sum(attention[:, None] * (x[s] @ self.W[...]), t, x.shape[0])
        return self.nonlinearity_outer(aggregated) * g.boolean_mask[:, None]


def pad_features(arrays, max_nodes: int):
    """Pad variable-length node feature matrices to (batch, max_nodes, features)."""
    return jnp.stack([jnp.pad(arr, ((0, max_nodes - arr.shape[0]), (0, 0))) for arr in arrays])


def main() -> None:
    data_path = Path(__file__).resolve().parent / "data" / "gat_data.pickle"
    with open(data_path, "rb") as f:
        data = pickle.load(f)

    a = data["a"]
    w_mat = data["W"]
    triplets = data["triplets"]

    rngs = nnx.Rngs(params=2)
    layer = GAT(5, 3, nonlinearity_inner=nnx.relu, rngs=rngs)
    layer.a = nnx.Param(a)
    layer.W = nnx.Param(w_mat)

    # Single-graph forward pass verification
    graphs = []
    for inp, outp, edges in triplets:
        graph = Graph.from_edge_list(edges)
        graphs.append(graph)
        pred = layer(graph, inp)
        assert np.isclose(outp, pred, atol=1e-4).all(), f"Mismatch on single graph: {pred - outp}"

    # Pad all graphs to uniform static shapes and transpose PyTree for vmap batching
    max_nodes = max(g.num_nodes for g in graphs)
    max_edges = max(len(g.source) for g in graphs)
    graphs_padded = [g.pad(nodes=max_nodes, edges=max_edges) for g in graphs]

    graphs_batched = tree.transpose(tree.structure(["*"] * len(graphs_padded)), None, graphs_padded)
    graphs_batched = tree.map(jnp.asarray, graphs_batched, is_leaf=lambda x: isinstance(x, list))

    inputs_padded = pad_features([triplet[0] for triplet in triplets], max_nodes)
    outputs_padded = pad_features([triplet[1] for triplet in triplets], max_nodes)

    batched_result = vmap(layer)(graphs_batched, inputs_padded)
    assert np.isclose(outputs_padded, batched_result, atol=1e-4).all(), "Mismatch on batched GAT"
    print(f"Verified single-graph and vmap-batched GAT across {len(graphs)} graphs (max_nodes={max_nodes}, max_edges={max_edges}).")


if __name__ == "__main__":
    main()
