# 04 — Semi-Supervised GCN on Zachary's Karate Club

Implementation of a Graph Convolutional Network (GCN) from scratch in **JAX** and **Flax NNX**, applied to semi-supervised node classification on Zachary's Karate Club social graph.

## Highlights

- **Custom JAX PyTree (`Graph`)**: Registered via `@jax.tree_util.register_dataclass` with sparse `source`, `target`, and `weights` arrays and static `num_nodes` metadata.
- **Symmetric Normalized Graph Convolution**: Adds self-loops and computes $\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} X \Theta$ efficiently using `jax.ops.segment_sum` without materializing dense $N \times N$ adjacency matrices.
- **Semi-Supervised Setting**: Uses 34-dimensional one-hot identity node features and computes Binary Cross-Entropy loss **exclusively on the two faction leader nodes (0 and 33)**, evaluating generalization accuracy on the remaining 32 unlabeled nodes.

## Usage

```bash
python3 gcn_karate_club.py
```
