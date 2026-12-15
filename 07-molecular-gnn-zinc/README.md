# 07 — Molecular Solubility Prediction with Deep GCN & Multi-Head GAT (ZINC)

Graph Neural Network benchmark on the **ZINC** molecular solubility dataset implemented in **JAX** and **Flax NNX**, investigating depth scaling, residual skip connections, vectorized multi-head attention, and masked Batch Normalization placement across 19 experimental configurations.

---

## Dataset & Baseline

- **Task**: Graph-level regression predicting constrained solubility from molecular graphs (90% train / 10% test split, mini-batch size 128).
- **Padding & Masking**: Molecules vary in atom and bond count, so graphs are padded in NumPy to `(max_nodes, max_edges)` before GPU transfer, pairing every graph with a `boolean_mask` so dummy nodes never contaminate message passing, attention normalization, BatchNorm statistics, or sum pooling.
- **Median Baseline**: Dataset median solubility is `0.4296`, yielding a constant-prediction baseline MAE of **`1.4931`**.

<p align="center">
  <img src="assets/group1_solubility.png" width="60%" alt="ZINC Solubility Distribution and Median Baseline" />
</p>

---

## Architectures & Engineering Optimizations

Both models embed discrete atom types into 128-dimensional node features (`nnx.Embed`), apply $L \in \{4, 8, 16\}$ message-passing layers with `ReLU` activations, aggregate via `SUM` pooling over valid nodes, and regress solubility through a 3-layer MLP (`128 -> 64 -> 32 -> 1`).

### Key Engineering Fixes & Speedups
1. **Numerical Stability in GAT Softmax**: Computing $\exp(\text{logits})$ directly caused `NaN` divergence around epoch 40. Subtracting per-target-node maximums via `jax.ops.segment_max` eliminated overflow completely.
2. **5.17x GAT Speedup via Precomputation & Head Vectorization**:
   - Naive 8 separate `GAT_head` objects: `1372.8 s` (4 layers, 60 epochs).
   - Precomputing $W h$ once per node instead of per edge: `981.0 s`.
   - Merging all 8 heads into a single vectorized `GAT` tensor operation: **`265.7 s`** (**5.17x faster**).
3. **Zero Host-Device Sync Overhead**: Building and padding graphs in NumPy before `jnp.asarray` batching and accumulating epoch loss on GPU cut data preprocessing down to a few seconds.

---

## Key Experimental Findings

### 1. Skip Connections Unlock Deep GCNs & GATs (16 Layers)
Without residual connections, scaling from 8 to 16 layers degrades performance due to oversmoothing (`0.2155 -> 0.2307` for GCN; `0.1688 -> 0.1889` for GAT). Adding residual skip connections solves depth degradation:
- **GCN (16L, skip)**: Best Test MAE **`0.1282`** (vs. `0.2307` without skip).
- **GAT (16L×8H, skip)**: Best Test MAE **`0.1326`** (vs. `0.1889` without skip).

<p align="center">
  <img src="assets/group3b_gcn_16l_skip.png" width="49%" alt="16-Layer GCN Skip Connection Ablation" />
  <img src="assets/group4c_gat_16l_skip.png" width="49%" alt="16-Layer GAT Skip Connection Ablation" />
</p>

<p align="center">
  <img src="assets/group3_gcn_depth.png" width="49%" alt="GCN Depth Scaling 4 vs 8 vs 16 Layers" />
  <img src="assets/group4b_gat_noskip_depth.png" width="49%" alt="GAT Depth without Skip Connections" />
</p>

### 2. Pre-Skip vs. Post-Skip Batch Normalization
Placing `nnx.BatchNorm` on the residual branch *before* the skip addition (`out + BN(h)`) worsened test MAE (`0.1557`, or `0.1863` masked) because BatchNorm re-normalizes `h` while the residual stream `out` grows unchecked. Moving masked BatchNorm *after* the skip addition (`BN(out + h)`) stabilized activations and dropped 16-layer GAT test MAE to **`0.1225`** in 60 epochs:

<p align="center">
  <img src="assets/bn_placement_diagram.png" width="82%" alt="Pre-Skip vs Post-Skip BatchNorm Diagram" />
</p>

<p align="center">
  <img src="assets/group5b_gat_16l_bn_evolution.png" width="90%" alt="16-Layer GAT BatchNorm Placement Comparison" />
</p>

### 3. Batch Shuffling & Lower Learning Rate (`2e-4`, 120 Epochs)
With fixed batch order and `lr = 1e-3`, BatchNorm's running statistics (default momentum `0.99`) over-weighted trailing batches, causing isolated test MAE spikes (`0.5054` at epoch 32). Shuffling mini-batches every epoch and lowering `lr` to `2e-4` over 120 epochs eliminated the spikes and achieved the overall best result: **`0.1177` Test MAE** (`0.0907` Train MAE).

<p align="center">
  <img src="assets/group6_gat_stabilization_120ep.png" width="49%" alt="120-Epoch Stabilization" />
  <img src="assets/group7a_best_models.png" width="49%" alt="Best GCN vs Best GAT Models" />
</p>

---

## Full Benchmark Summary

| Model / Configuration | Epochs | Final Train MAE | Best Test MAE (Epoch) | Final Test MAE | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Median Baseline | — | — | `1.4931` | `1.4931` | — |
| GCN 4L, no skip | 60 | 0.2035 | 0.2155 (56) | 0.2230 | — |
| GCN 4L, skip | 60 | 0.1938 | 0.2139 (55) | 0.2410 | 305.5 |
| GCN 8L, skip | 60 | 0.1659 | 0.1636 (47) | 0.1838 | 373.6 |
| GCN 16L, no skip | 60 | 0.2312 | 0.2307 (56) | 0.2527 | 418.0 |
| GCN 16L, skip | 60 | 0.1211 | 0.1282 (51) | 0.1484 | 543.3 |
| GAT 4L×8H, no skip (unstable) | 60 | NaN | 0.2440 (40) | NaN | 1313.4 |
| GAT 4L×8H, no skip (stable) | 60 | 0.1954 | 0.2110 (59) | 0.2199 | 1372.8 |
| GAT 4L×8H, no skip (`Wh` opt) | 60 | 0.1911 | 0.2113 (60) | 0.2113 | 981.0 |
| GAT 4L×8H, skip, no BN (vec) | 60 | 0.2098 | 0.2217 (57) | 0.2340 | 265.7 |
| GAT 4L×8H, skip, Pre-BN + mask | 60 | 0.2400 | 0.2530 (56) | 0.2550 | 373.8 |
| GAT 8L×8H, no skip | 60 | 0.1516 | 0.1688 (55) | 0.1727 | 484.0 |
| GAT 16L×8H, no skip | 60 | 0.1749 | 0.1889 (57) | 0.1983 | 781.5 |
| GAT 16L×8H, skip, no BN | 60 | 0.1296 | 0.1326 (59) | 0.1562 | 781.6 |
| GAT 16L×8H, skip, Pre-BN | 60 | 0.1372 | 0.1557 (60) | 0.1557 | 1336.1 |
| GAT 16L×8H, skip, Pre-BN + mask | 60 | 0.1835 | 0.1863 (60) | 0.1863 | 954.6 |
| GAT 16L×8H, Post-BN (`lr=1e-3`) | 60 | 0.1053 | 0.1225 (60) | 0.1225 | 966.3 |
| GAT 16L×8H, Post-BN + shuf (`lr=2e-4`) | 60 | 0.1229 | 0.1403 (60) | 0.1403 | 960.3 |
| **GAT 16L×8H, Post-BN + shuf (`lr=2e-4`)** | **120** | **0.0907** | **0.1177 (111)** | **0.1400** | **1821.1** |

<p align="center">
  <img src="assets/group7b_summary_dashboard.png" width="95%" alt="Summary Dashboard Across All Runs" />
</p>

---

## Usage

- [`train_gnn.py`](train_gnn.py): Train `GCNNetwork` or `GATNetwork` on ZINC (`ZINC_DATA_PATH` env var or `--data`).
- [`plot_experiments.py`](plot_experiments.py): Parse `.npz` training logs and generate summary tables and comparison figures.

```bash
# Train 16-layer 8-head Post-BN GAT for 120 epochs
ZINC_DATA_PATH=/path/to/zinc_data.pickle python3 train_gnn.py --model gat --layers 16 --heads 8 --epochs 120 --lr 2e-4 --output results/gat_16l.npz

# Train 16-layer residual GCN for 60 epochs
ZINC_DATA_PATH=/path/to/zinc_data.pickle python3 train_gnn.py --model gcn --layers 16 --epochs 60 --lr 1e-3 --output results/gcn_16l.npz

# Generate summary table and comparison plots
python3 plot_experiments.py --dir results --out-dir assets
```
