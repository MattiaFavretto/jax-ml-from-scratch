# Machine Learning from Scratch in JAX

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-Autodiff%20%26%20XLA-A855F7)](https://jax.readthedocs.io/)
[![Flax NNX](https://img.shields.io/badge/Flax-NNX-0EA5E9)](https://flax.readthedocs.io/)
[![Optax](https://img.shields.io/badge/Optax-Optimizers-10B981)](https://optax.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A collection of personal Machine Learning implementations built from first principles using **JAX**, **Flax NNX**, and **Optax**—focusing on numerical stability, vectorization (`vmap`), XLA compilation (`jit` / `lax.scan` / `lax.fori_loop`), and custom PyTree data structures.

Rather than relying on high-level black-box estimators, every algorithm in this repository—from Expectation-Maximization and log-space Viterbi decoding to sparse Graph Convolutional and Multi-Head Graph Attention layers—is implemented directly from the underlying mathematical equations.

---

## Projects Overview

| # | Project | Core Algorithms & Concepts | Key JAX / Flax Techniques | Dataset / Benchmark |
| :-: | :--- | :--- | :--- | :--- |
| 01 | [JAX Fundamentals & MLPs](01-jax-fundamentals-mlp/) | Autodiff vs. analytical gradients, 3-layer MLP, manual SGD vs. Adam | `vmap`, `grad`, `jit`, `optax.adam`, PRNG key splitting | Synthetic 2D regression |
| 02 | [GMM Expectation-Maximization](02-gmm-expectation-maximization/) | Multivariate Gaussian Mixture Model, EM updates, Cholesky confidence ellipses | `lax.fori_loop`, `vmap`, `jit` compilation benchmarking | Old Faithful geyser dataset |
| 03 | [HMM & $h$-Best Viterbi Decoding](03-hmm-viterbi-decoding/) | Classical Viterbi, log-space Viterbi, $h$-best Viterbi path decoding | `lax.scan` forward/backward passes, `lax.top_k`, `partial(jit)` | Synthetic Gaussian HMM chains |
| 04 | [GCN on Zachary's Karate Club](04-gcn-karate-club/) | Semi-supervised node classification (2 labeled nodes, 32 unlabeled) | Custom `@register_dataclass` PyTree, `jax.ops.segment_sum`, Flax NNX | Zachary's Karate Club |
| 05 | [Batched Graph Attention Network](05-batched-gat/) | Single-head GAT, static graph/node padding, masked self-loops | `tree.transpose`, `vmap` over graph batches, boolean masking | Multi-graph attention benchmark |
| 06 | [Speech Phoneme HMM (Baum-Welch)](06-speech-hmm-baum-welch/) | Left-to-Right Gaussian HMM, log-space Baum-Welch EM, KL confusion analysis, 30-best Viterbi | Batched `lax.scan` with length masking, `logsumexp`, `vmap` | LJSpeech MFCCs (42 states) |
| 07 | [Molecular Solubility GNNs (ZINC)](07-molecular-gnn-zinc/) | Deep residual GCN vs. 8-head GAT, skip connections, Pre- vs. Post-Skip BatchNorm | Vectorized `Wh` projections, `segment_max` stability, masked `nnx.BatchNorm` | ZINC constrained solubility |

---

## Featured Highlights

### 1. [Speech Phoneme Recognition with Left-to-Right Gaussian HMMs](06-speech-hmm-baum-welch/)
- Implemented log-space Baum-Welch EM from scratch with sequence padding and boolean masking to eliminate XLA recompilation across variable-length utterances.
- Validated parameter recovery on synthetic Markov chains and trained on 700 LJSpeech MFCC utterances across 42 phoneme states.
- Evaluated acoustic separability via **Symmetrised KL Divergence** (recovering linguistically intuitive confusion pairs like `ER <-> R` and `S <-> Z`) and **30-best Viterbi decoding** (achieving **56.8%** mean relative Levenshtein error vs. **81.5%** for a random baseline sampled from the learned chain).

<p align="center">
  <img src="06-speech-hmm-baum-welch/assets/ll_evolution_combined.png" width="49%" alt="HMM Log-Likelihood Evolution" />
  <img src="06-speech-hmm-baum-welch/assets/phoneme_confusion_pairs.png" width="49%" alt="Phoneme Confusion Pairs" />
</p>

### 2. [Molecular Solubility Prediction with Deep GCN & Multi-Head GAT](07-molecular-gnn-zinc/)
- Benchmarked 19 model configurations on the ZINC molecular graph dataset (median baseline MAE: `1.4931`).
- Stabilized attention scores with per-node `jax.ops.segment_max` subtraction and achieved a **5.17x runtime speedup** (1372.8s -> 265.7s for 4L×8H GAT) by precomputing node projections `Wh` and vectorizing all 8 attention heads into a single module.
- Demonstrated how **skip connections** prevent oversmoothing at 16 layers and why **Post-Skip Masked Batch Normalization** + epoch batch shuffling lowers test MAE to **0.1177**.

<p align="center">
  <img src="07-molecular-gnn-zinc/assets/group5b_gat_16l_bn_evolution.png" width="49%" alt="Pre-Skip vs Post-Skip BatchNorm on 16-layer GAT" />
  <img src="07-molecular-gnn-zinc/assets/group7b_summary_dashboard.png" width="49%" alt="ZINC GNN Summary Dashboard" />
</p>

---

## Quick Start

```bash
git clone https://github.com/<your-username>/jax-ml-from-scratch.git
cd jax-ml-from-scratch

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Each folder is self-contained with its own `README.md` and runnable scripts. For example:

```bash
python3 02-gmm-expectation-maximization/gmm_em.py
python3 03-hmm-viterbi-decoding/viterbi_decoder.py
python3 04-gcn-karate-club/gcn_karate_club.py
python3 05-batched-gat/batched_gat.py
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
