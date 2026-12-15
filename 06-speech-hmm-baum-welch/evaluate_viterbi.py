"""Evaluate trained speech HMM using n-best log-space Viterbi decoding and Levenshtein distance."""

import argparse
from itertools import islice
from jax import jit, lax, numpy as jnp
from jax.scipy.stats import multivariate_normal
import Levenshtein as lev
import numpy as np
from scipy.special import softmax

import data_loader as dl
import markov_chain_generator as mcg


@jit
def viterbi_log(observations, transition_probs, initial_probs, μ, Σ):
    """Numerically stable log-space Viterbi MAP decoder."""
    prev_step = jnp.log(initial_probs) + multivariate_normal.logpdf(observations[0], μ, Σ)
    log_trans_prob = jnp.log(transition_probs)

    def forward_step(carry, obs_t):
        transition = carry[:, None] + log_trans_prob
        max_transition = jnp.max(transition, axis=0)
        best_j = jnp.argmax(transition, axis=0)
        new_carry = max_transition + multivariate_normal.logpdf(obs_t, μ, Σ)
        return new_carry, best_j

    v_last, backpointers = lax.scan(forward_step, prev_step, observations[1:], reverse=False)
    last_state = jnp.argmax(v_last)
    log_prob = jnp.max(v_last)

    def backward_step(s_t, b_t):
        s_prev = b_t[s_t]
        return s_prev, s_prev

    _, map_seq = lax.scan(backward_step, last_state, backpointers, reverse=True)
    return jnp.append(map_seq, last_state), log_prob


def h_best_viterbi_log(observations, transition_probs, initial_probs, μ, Σ, h):
    """Log-space h-best Viterbi decoder using lax.top_k and two-index backtracking."""
    k = transition_probs.shape[0]
    v0 = jnp.log(initial_probs) + multivariate_normal.logpdf(observations[0], μ, Σ)
    prev_step = jnp.full((k, h), -jnp.inf).at[:, 0].set(v0)
    log_trans_prob = jnp.log(transition_probs)

    @jit
    def forward_step(carry, obs_t):
        transition = carry[:, :, None] + log_trans_prob[:, None, :]
        scores_for_k = transition.reshape(k * h, k).T
        top_val, top_indices = lax.top_k(scores_for_k, h)
        best_j = top_indices // h
        best_r = top_indices % h
        new_carry = top_val + multivariate_normal.logpdf(obs_t, μ, Σ)[:, None]
        return new_carry, (best_j, best_r)

    v_last, (b_j, b_r) = lax.scan(forward_step, prev_step, observations[1:], reverse=False)
    best_log_probs, final_flat_index = lax.top_k(v_last.ravel(), h)
    last_states = final_flat_index // h
    last_ranks = final_flat_index % h

    @jit
    def backward_step(carry, b_t):
        current_states, current_ranks = carry
        b_j_t, b_r_t = b_t
        prev_states = b_j_t[current_states, current_ranks]
        prev_ranks = b_r_t[current_states, current_ranks]
        return (prev_states, prev_ranks), prev_states

    _, map_seq = lax.scan(backward_step, (last_states, last_ranks), (b_j, b_r), reverse=True)
    best_sequences = jnp.vstack([map_seq, last_states[None, :]]).T
    return best_sequences, best_log_probs


def collapse_duplicates(sequence):
    """Collapse consecutive duplicate frame-level phoneme IDs into a transcription."""
    sequence = np.asarray(sequence)
    if len(sequence) == 0:
        return sequence
    mask = np.ones(len(sequence), dtype=bool)
    mask[1:] = sequence[1:] != sequence[:-1]
    return sequence[mask]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained Speech HMM with n-best Viterbi decoding")
    parser.add_argument("--params", default="trained_params.npz", help="Path to trained HMM .npz parameters")
    parser.add_argument("--output", default="viterbi_results.npz", help="Output .npz evaluation path")
    parser.add_argument("--best", type=int, default=30, help="Number of top Viterbi paths to decode")
    parser.add_argument("--n-train", type=int, default=700, help="Number of leading utterances used for training")
    parser.add_argument("--n-test", type=int, default=400, help="Number of held-out utterances to evaluate")
    parser.add_argument("--start-state", type=int, default=40, help="Index of START phoneme state")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    params = np.load(args.params)
    mean = jnp.asarray(params["mean"], dtype=jnp.float32)
    cov = jnp.asarray(params["covariance"], dtype=jnp.float32)
    transition_matrix = jnp.asarray(params["A"], dtype=jnp.float32)
    k, d = mean.shape

    init_probs = jnp.zeros(k).at[args.start_state].set(1.0)
    test_iter = islice(dl.data_iter(), args.n_train, args.n_train + args.n_test)

    viterbi_errors = []
    random_errors = []

    for x, y in test_iter:
        y = np.asarray(y)
        seqs, lls = h_best_viterbi_log(jnp.asarray(x), transition_matrix, init_probs, mean, cov, args.best)
        seqs, lls = np.asarray(seqs), np.asarray(lls)

        weights = softmax(np.where(np.isfinite(lls), lls, -np.inf))
        dists = [lev.distance(collapse_duplicates(s), y) for s in seqs]
        viterbi_errors.append(np.dot(weights, dists) / len(y))

        chain = mcg.generate_chains(
            k,
            1,
            length=len(x),
            d=d,
            μ=np.asarray(mean),
            Σ=np.asarray(cov),
            transition_probs=np.asarray(transition_matrix),
            initial_probs=np.asarray(init_probs),
        )[0]
        random_errors.append(lev.distance(np.asarray(chain[2]), y) / len(y))

    viterbi_errors = np.array(viterbi_errors)
    random_errors = np.array(random_errors)

    np.savez(
        args.output,
        viterbi_errors=viterbi_errors,
        viterbi_mean_error=float(viterbi_errors.mean()),
        random_errors=random_errors,
        random_mean_error=float(random_errors.mean()),
        h=args.best,
        n_train=args.n_train,
        n_test=args.n_test,
    )
    print(
        f"Saved evaluation to {args.output} | "
        f"Viterbi mean rel error: {viterbi_errors.mean():.4f} | "
        f"Random mean rel error: {random_errors.mean():.4f}"
    )


if __name__ == "__main__":
    main()
