# 03 — Gaussian HMM & $h$-Best Viterbi Decoding in JAX

Exact and $h$-best Maximum A Posteriori (MAP) state sequence decoding for Gaussian Hidden Markov Models, implemented with `jax.lax.scan` and `jax.lax.top_k`.

## Contents

- [`markov_chain_generator.py`](markov_chain_generator.py):
  - Generates synthetic hidden state sequences and multivariate Gaussian emissions inside a `jit`-compiled `lax.scan` loop, along with deduplicated state transcripts.
- [`viterbi_decoder.py`](viterbi_decoder.py):
  - `viterbi`: Standard probability-space Viterbi algorithm.
  - `viterbi_log`: Numerically stable log-space Viterbi algorithm preventing underflow on long sequences.
  - `h_best_viterbi_log`: Tracks the top-$h$ partial paths per state using `lax.top_k` and performs two-index `(state, rank)` backtracking via reverse `lax.scan`.
  - Benchmarks execution time and frame-level accuracy across sequence lengths `10`, `20`, and `100`.

## Usage

```bash
python3 viterbi_decoder.py
```
