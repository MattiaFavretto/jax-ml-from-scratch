"""Synthetic Gaussian-emission Markov chain generator in JAX."""

from functools import partial
from jax import jit, numpy as jnp, random
from jax.lax import dynamic_index_in_dim, scan
import numpy as np
from scipy.linalg import sqrtm


@partial(jit, static_argnums=(0, 1, 2))
def generate_chain(k, length, d, mu, sigma_sqrt, transition_probs, initial_probs, key):
    """Simulate a single hidden state sequence and its Gaussian observations."""
    key, key_choice, key_noise = random.split(key, 3)
    initial_state = random.choice(key_choice, k, p=initial_probs)
    initial_observation = random.normal(key_noise, d) @ sigma_sqrt[initial_state] + mu[initial_state]

    def step(key_state, _):
        cur_key, state = key_state
        cur_key, k_c, k_n = random.split(cur_key, 3)
        state = random.choice(k_c, k, p=dynamic_index_in_dim(transition_probs, state).squeeze())
        observation = random.normal(k_n, d) @ dynamic_index_in_dim(sigma_sqrt, state) + dynamic_index_in_dim(mu, state)
        return (cur_key, state), (state, observation)

    _, (rest_states, observations) = scan(step, (key, initial_state), np.arange(length - 1))
    real_chain = jnp.concatenate((jnp.array([initial_state]), rest_states))
    observations = jnp.concatenate((jnp.array([[initial_observation]]), observations))
    return real_chain, observations.squeeze()


def generate_chains(
    states: int,
    amount: int,
    length: int = 30,
    d: int = 3,
    μ: np.ndarray | None = None,
    Σ: np.ndarray | None = None,
    transition_probs: np.ndarray | None = None,
    initial_probs: np.ndarray | None = None,
):
    """Generate `amount` synthetic HMM sequences and deduplicated state transcripts."""
    k = states
    if transition_probs is None:
        transition_probs = np.random.uniform(0, 1, size=(k, k)) + np.eye(k) * 2
        transition_probs = (transition_probs / np.sum(transition_probs, axis=0)).T
    else:
        assert transition_probs.shape == (k, k)

    if initial_probs is None:
        initial_probs = np.random.uniform(0, 1, size=k)
        initial_probs /= np.sum(initial_probs)
    else:
        assert len(initial_probs) == k

    if μ is None:
        μ = np.random.normal(size=(k, d))
    if Σ is None:
        sigma_sqrt_rand = np.random.normal(size=(k, d, d))
        Σ = sigma_sqrt_rand.transpose((0, 2, 1)) @ sigma_sqrt_rand

    sigma_sqrt = np.array([sqrtm(sigma_i) for sigma_i in Σ])
    keys = random.split(random.key(0), amount)
    chains = [
        generate_chain(k, length, d, μ, sigma_sqrt, transition_probs, initial_probs, key)
        for key in keys
    ]

    def deduplicate(chain):
        mask = np.ones(len(chain), dtype=bool)
        mask[1:] = chain[1:] != chain[:-1]
        return chain[mask]

    return [chain + (deduplicate(np.array(chain[0])),) for chain in chains]
