"""Classical, log-space, and h-best Viterbi decoding for Gaussian HMMs in JAX."""

from functools import partial
import timeit
from jax import jit, lax, numpy as jnp
from jax.scipy.stats import multivariate_normal
import numpy as np

from markov_chain_generator import generate_chains


@jit
def viterbi(observations, transition_probs, initial_probs, μ, Σ):
    """Standard probability-space Viterbi MAP state sequence decoder."""
    prev_step = initial_probs * multivariate_normal.pdf(observations[0], μ, Σ)

    def forward_step(carry, obs_t):
        transition = carry[:, None] * transition_probs
        max_transition = jnp.max(transition, axis=0)
        best_j = jnp.argmax(transition, axis=0)
        new_carry = max_transition * multivariate_normal.pdf(obs_t, μ, Σ)
        return new_carry, best_j

    v_last, backpointers = lax.scan(forward_step, prev_step, observations[1:], reverse=False)
    last_state = jnp.argmax(v_last)
    state_prob = jnp.max(v_last)

    def backward_step(s_t, b_t):
        s_prev = b_t[s_t]
        return s_prev, s_prev

    _, map_seq = lax.scan(backward_step, last_state, backpointers, reverse=True)
    return jnp.append(map_seq, last_state), state_prob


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


@partial(jit, static_argnums=(5,))
def h_best_viterbi_log(observations, transition_probs, initial_probs, μ, Σ, h):
    """Log-space h-best Viterbi decoder using lax.top_k and two-index backtracking."""
    k = transition_probs.shape[0]
    v0 = jnp.log(initial_probs) + multivariate_normal.logpdf(observations[0], μ, Σ)
    prev_step = jnp.full((k, h), -jnp.inf).at[:, 0].set(v0)
    log_trans_prob = jnp.log(transition_probs)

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

    def backward_step(carry, b_t):
        current_states, current_ranks = carry
        b_j_t, b_r_t = b_t
        prev_states = b_j_t[current_states, current_ranks]
        prev_ranks = b_r_t[current_states, current_ranks]
        return (prev_states, prev_ranks), prev_states

    _, map_seq = lax.scan(backward_step, (last_states, last_ranks), (b_j, b_r), reverse=True)
    best_sequences = jnp.vstack([map_seq, last_states[None, :]]).T
    return best_sequences, best_log_probs


def main() -> None:
    np.random.seed(42)
    states = ["A", "B", "C", "D", "E", "F"]
    k = len(states)
    d = 3
    h = 3

    transition_probs = np.random.uniform(0, 1, size=(k, k)) + np.eye(k) * 2
    transition_probs = (transition_probs / np.sum(transition_probs, axis=0)).T
    initial_probs = np.full(k, 1.0 / k)

    μ = np.random.normal(size=(k, d))
    sigma_sqrt = np.random.normal(size=(k, d, d))
    Σ = sigma_sqrt.transpose((0, 2, 1)) @ sigma_sqrt

    for length in (10, 20, 100):
        print(f"\n--- Benchmarking 100 chains of length {length} ---")
        chains = generate_chains(
            k, 100, length=length, d=d,
            transition_probs=transition_probs,
            initial_probs=initial_probs,
            μ=μ, Σ=Σ,
        )

        # Warm up JIT on first chain before timing
        _ = viterbi(chains[0][1], transition_probs, initial_probs, μ, Σ)[0].block_until_ready()
        _ = viterbi_log(chains[0][1], transition_probs, initial_probs, μ, Σ)[0].block_until_ready()
        _ = h_best_viterbi_log(chains[0][1], transition_probs, initial_probs, μ, Σ, h)[0].block_until_ready()

        for name, fn in (
            ("Classical Viterbi", lambda obs: viterbi(obs, transition_probs, initial_probs, μ, Σ)),
            ("Log-space Viterbi", lambda obs: viterbi_log(obs, transition_probs, initial_probs, μ, Σ)),
        ):
            acc = []
            start = timeit.default_timer()
            for true_states, observations, _ in chains:
                map_seq, _ = fn(observations)
                acc.append(float(jnp.mean(map_seq == true_states)))
            elapsed = timeit.default_timer() - start
            print(f"{name:<22} | time: {elapsed:.4f}s | mean frame accuracy: {np.mean(acc):.3f}")

        top1_acc = []
        oracle_acc = []
        start = timeit.default_timer()
        for true_states, observations, _ in chains:
            top_seqs, _ = h_best_viterbi_log(observations, transition_probs, initial_probs, μ, Σ, h)
            top1_acc.append(float(jnp.mean(top_seqs[0] == true_states)))
            oracle_acc.append(max(float(jnp.mean(seq == true_states)) for seq in top_seqs))
        elapsed = timeit.default_timer() - start
        print(
            f"{h}-Best Log Viterbi    | time: {elapsed:.4f}s | "
            f"top-1 acc: {np.mean(top1_acc):.3f} | oracle@{h} acc: {np.mean(oracle_acc):.3f}"
        )


if __name__ == "__main__":
    main()
