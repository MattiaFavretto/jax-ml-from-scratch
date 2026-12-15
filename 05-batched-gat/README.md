# 05 — Batched Graph Attention Network (GAT) in JAX

Graph Attention Network layer in **JAX** and **Flax NNX** supporting variable-sized graphs via static padding, boolean node masking, and `vmap` mini-batching.

## Highlights

- **Edge-Level Attention with `vmap`**: Evaluates unnormalized attention logits across directed edges (`source -> target`) and normalizes neighborhood weights using `jax.ops.segment_sum`.
- **Static Padding & Masking**: Pads graphs to `(max_nodes, max_edges)` and multiplies both self-loop weights and final node representations by `boolean_mask`, preventing dummy nodes from leaking into real attention coefficients or downstream layers.
- **PyTree Transposition for Batching**: Uses `jax.tree.transpose` to convert a list of `Graph` PyTrees into a batched structure-of-arrays `Graph` compatible with `jax.vmap`.

## Usage

```bash
python3 batched_gat.py
```
