"""Log-space Baum-Welch (EM) training for Left-to-Right Gaussian HMMs in JAX."""

import argparse
import os
import traceback
from jax import jit, lax, numpy as jnp, random as rnd, vmap
from jax.scipy.special import logsumexp
from jax.scipy.stats import multivariate_normal
import matplotlib.pyplot as plt
import numpy as np

import data_loader as dl
import markov_chain_generator as mcg


def pad_data(data_list):
    """Pad variable-length observation matrices and phoneme transcripts to static batch shapes."""
    max_t = max(x.shape[0] for x, _ in data_list)
    max_n = max(y.shape[0] for _, y in data_list)

    x_pad = jnp.stack([jnp.pad(x, ((0, max_t - x.shape[0]), (0, 0))) for x, _ in data_list])
    y_pad = jnp.stack([jnp.pad(y, (0, max_n - y.shape[0])) for _, y in data_list])

    t_true = jnp.array([x.shape[0] for x, _ in data_list])
    n_true = jnp.array([y.shape[0] for _, y in data_list])
    return x_pad, y_pad, t_true, n_true


@jit
def logpdf(x, mean, covariance):
    """Compute multivariate Gaussian emission log-densities for all states across one sequence."""
    return multivariate_normal.logpdf(x[:, None, :], mean, covariance)


logpdf_vmap = vmap(logpdf, in_axes=(0, None, None))


@jit
def step_e(pdf, x, y, t_true, n_true, transition_matrix):
    """Run log-space forward-backward E-step for a single padded utterance with left-to-right topology."""
    n = len(y)
    num_gauss = transition_matrix.shape[0]
    valid_n = jnp.arange(n) < n_true
    valid_t = jnp.arange(x.shape[0]) < t_true

    pdf = pdf[:, y]
    pdf = jnp.where(valid_n, pdf, -jnp.inf)

    # Chain starts deterministically at the first state of the transcription
    pi = jnp.log(jnp.zeros(n).at[0].set(1.0))
    initial_alpha = pi + pdf[0]
    c_0 = logsumexp(initial_alpha)
    c_0 = jnp.where(jnp.isfinite(c_0), c_0, 0.0)
    initial_alpha -= c_0

    # Restrict transitions to left-to-right (self-loop i -> i or step i -> i + 1)
    a_sub = transition_matrix[y[:, None], y[None, :]]
    mask = jnp.eye(n) + jnp.eye(n, k=1)
    a_step = (a_sub + 1e-8) * mask
    valid_pairs = valid_n[:, None] & valid_n[None, :]
    a_step = jnp.where((mask > 0) & valid_pairs, jnp.log(a_step), -jnp.inf)

    def forward_step(carry, inp):
        old_alpha = carry
        pdf_t, t_idx = inp
        new_alpha = pdf_t + logsumexp(old_alpha[:, None] + a_step, axis=0)
        new_c = logsumexp(new_alpha)
        new_c = jnp.where(jnp.isfinite(new_c), new_c, 0.0)
        new_alpha -= new_c

        # Freeze state across padded time steps
        new_alpha = jnp.where(t_idx < t_true, new_alpha, old_alpha)
        new_c = jnp.where(t_idx < t_true, new_c, 0.0)
        return new_alpha, (new_alpha, new_c)

    def backward_step(carry, inp):
        old_beta = carry
        pdf_t, c_t, t_idx = inp
        new_beta = logsumexp(a_step + (pdf_t + old_beta)[None, :], axis=1) - c_t
        new_beta = jnp.where(valid_n, new_beta, -jnp.inf)
        new_beta = jnp.where(t_idx < t_true, new_beta, old_beta)
        return new_beta, new_beta

    def compute_step_csi(c_t, pdf_t, alpha_t, beta_t):
        return jnp.exp(alpha_t[:, None] + a_step + (pdf_t + beta_t)[None, :] - c_t)

    compute_csi = vmap(compute_step_csi, in_axes=(0, 0, 0, 0))

    t_indices = jnp.arange(1, x.shape[0])
    _, (alpha_rest, c_rest) = lax.scan(forward_step, initial_alpha, (pdf[1:], t_indices), reverse=False)
    alpha = jnp.vstack([initial_alpha[None, :], alpha_rest])
    c = jnp.concatenate([jnp.array([c_0]), c_rest])

    # Chain terminates at the final transcription state
    last_alpha = alpha[-1, n_true - 1]
    last_alpha_safe = jnp.where(jnp.isfinite(last_alpha), last_alpha, 0.0)
    final_beta = jnp.full(n, -jnp.inf).at[n_true - 1].set(-last_alpha_safe)

    _, beta_rest = lax.scan(backward_step, final_beta, (pdf[1:], c[1:], t_indices), reverse=True)
    beta = jnp.vstack([beta_rest, final_beta[None, :]])

    responsibility_step = jnp.where(valid_t[:, None] & valid_n[None, :], jnp.exp(alpha + beta), 0.0)
    csi_step = compute_csi(c[1:], pdf[1:], alpha[:-1], beta[1:])
    csi_step = jnp.where(valid_t[1:, None, None] & valid_pairs[None, :, :], csi_step, 0.0)

    # Scatter local transcription statistics into global phoneme tables
    responsibility_global = jnp.zeros((x.shape[0], num_gauss)).at[:, y].add(responsibility_step)
    csi_step_sum = jnp.sum(csi_step, axis=0)
    csi_global_sum = jnp.zeros((num_gauss, num_gauss)).at[y[:, None], y[None, :]].add(csi_step_sum)

    valid_sentence = jnp.isfinite(last_alpha)
    responsibility_global = jnp.where(valid_sentence, responsibility_global, 0.0)
    csi_global_sum = jnp.where(valid_sentence, csi_global_sum, 0.0)
    ll = jnp.where(valid_sentence, jnp.sum(c) + last_alpha_safe, 0.0)
    return responsibility_global, csi_global_sum, ll


@jit
def expectation_maximization_step(i, mean, covariance, transition_matrix, total_ll_array, x, y, t_true, n_true):
    """Perform one batched Baum-Welch EM iteration across all sequences."""
    num_gauss, num_features = mean.shape
    pdf = logpdf_vmap(x, mean, covariance)

    responsibility, csi, ll = vmap(step_e, in_axes=(0, 0, 0, 0, 0, None))(
        pdf, x, y, t_true, n_true, transition_matrix
    )

    nk = jnp.sum(responsibility, axis=(0, 1)) + 1e-8
    sx = jnp.einsum("ntk,ntd->kd", responsibility, x)
    csi_sum = jnp.sum(csi, axis=0)
    total_ll_array = total_ll_array.at[i].set(jnp.sum(ll))

    mean = sx / nk[:, None]
    diff = x[:, :, None, :] - mean[None, None, :, :]
    covariance = jnp.einsum("ntk,ntkd,ntke->kde", responsibility, diff, diff) / nk[:, None, None]
    covariance += 1e-3 * jnp.eye(num_features)[None, :, :]

    transition_matrix = csi_sum / (jnp.sum(csi_sum, 1)[:, None] + 1e-8)
    transition_matrix += 1e-8 * jnp.eye(num_gauss)
    transition_matrix = transition_matrix / jnp.sum(transition_matrix, axis=1)[:, None]
    return mean, covariance, transition_matrix, total_ll_array


def run_synthetic_validation(key, epochs: int = 30, show_plot: bool = True) -> None:
    """Validate Baum-Welch parameter recovery on synthetic Gaussian Markov chains."""
    num_gauss = 4
    num_features = 3
    num_sequences = 50
    frame_length = 30

    data_mean = np.random.normal(size=(num_gauss, num_features))
    sqrt_cov = np.random.normal(size=(num_gauss, num_features, num_features))
    data_cov = sqrt_cov.transpose((0, 2, 1)) @ sqrt_cov

    data_a = np.random.uniform(0.1, 1.0, size=(num_gauss, num_gauss)) + np.eye(num_gauss) * 2.0
    data_a = data_a / np.sum(data_a, axis=1, keepdims=True)

    chains = mcg.generate_chains(
        states=num_gauss,
        amount=num_sequences,
        length=frame_length,
        d=num_features,
        μ=data_mean,
        Σ=data_cov,
        transition_probs=data_a,
    )
    train = [(jnp.array(c[1]), jnp.array(c[2], dtype=jnp.int32)) for c in chains]

    all_frames = jnp.vstack([x for x, _ in train])
    idx = rnd.choice(key, all_frames.shape[0], shape=(num_gauss,), replace=False)
    mean = all_frames[idx]
    covariance = jnp.tile(jnp.cov(all_frames, rowvar=False)[None, :, :], (num_gauss, 1, 1))
    transition_matrix = jnp.ones((num_gauss, num_gauss)) / num_gauss
    total_ll_array = jnp.zeros(epochs)

    x_pad, y_pad, t_true, n_true = pad_data(train)
    mse_mean, mse_cov, mse_a = [], [], []

    for i in range(epochs):
        mean, covariance, transition_matrix, total_ll_array = expectation_maximization_step(
            i, mean, covariance, transition_matrix, total_ll_array, x_pad, y_pad, t_true, n_true
        )
        mse_mean.append(float(np.mean((np.array(mean) - data_mean) ** 2)))
        mse_cov.append(float(np.mean((np.array(covariance) - data_cov) ** 2)))
        mse_a.append(float(np.mean((np.array(transition_matrix) - data_a) ** 2)))

    print(
        f"Synthetic validation ({epochs} epochs) -> "
        f"MSE(mean)={mse_mean[-1]:.4e}, MSE(cov)={mse_cov[-1]:.4e}, MSE(A)={mse_a[-1]:.4e}"
    )

    if show_plot:
        epochs_axis = np.arange(1, epochs + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(epochs_axis, mse_mean, marker="o", label="Mean MSE")
        plt.plot(epochs_axis, mse_cov, marker="s", label="Covariance MSE")
        plt.plot(epochs_axis, mse_a, marker="^", label="Transition Matrix MSE")
        plt.xlabel("Epoch")
        plt.ylabel("Mean Squared Error (log scale)")
        plt.title("Synthetic Parameter Recovery over EM Epochs")
        plt.yscale("log")
        plt.grid(True, alpha=0.4)
        plt.legend()
        plt.tight_layout()
        plt.show()


def train_on_speech(key, epochs: int = 30, num_training_sentences: int = 700, results_dir: str = ".") -> None:
    """Train the Left-to-Right Gaussian HMM on LJSpeech MFCC utterances."""
    os.makedirs(results_dir, exist_ok=True)
    try:
        _, phonemes_list = dl.get_phonemes()
        num_gauss = len(phonemes_list)
        phonemes2ipa = dl.get_phonemes2ipa()
        phonemes_ipa = [phonemes2ipa([p]) for p in phonemes_list]

        data = []
        for i, (sentence, transcription) in enumerate(dl.data_iter()):
            if i >= num_training_sentences:
                break
            data.append((jnp.array(sentence), jnp.array(transcription, dtype=jnp.int32)))

        all_sentences = jnp.vstack([x for x, _ in data])
        idx = rnd.choice(key, all_sentences.shape[0], shape=(num_gauss,), replace=True)
        mean = all_sentences[idx]
        covariance = jnp.tile(jnp.cov(all_sentences, rowvar=False)[None, :, :], (num_gauss, 1, 1))
        transition_matrix = jnp.ones((num_gauss, num_gauss)) / num_gauss

        x, y, t_true, n_true = pad_data(data)
        total_ll_array = jnp.zeros(epochs)

        def epoch_body(i, carry):
            m, cov, trans_a, ll_arr = carry
            return expectation_maximization_step(i, m, cov, trans_a, ll_arr, x, y, t_true, n_true)

        mean, covariance, transition_matrix, total_ll_array = lax.fori_loop(
            0, epochs, epoch_body, (mean, covariance, transition_matrix, total_ll_array)
        )
        mean.block_until_ready()

        save_path = os.path.join(results_dir, "trained_params.npz")
        np.savez(
            save_path,
            mean=np.array(mean),
            covariance=np.array(covariance),
            A=np.array(transition_matrix),
            ll=np.array(total_ll_array),
            phonemes=np.array(phonemes_list),
            phonemes_ipa=np.array(phonemes_ipa),
        )
        print(f"Saved trained HMM parameters to {save_path}")
    except Exception as exc:
        print("Training failed:", exc)
        traceback.print_exc()


def parse_args():
    parser = argparse.ArgumentParser(description="Train Left-to-Right Gaussian HMM with Baum-Welch EM in JAX")
    parser.add_argument("--mode", choices=["synthetic", "speech", "both"], default="synthetic")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--num-utterances", type=int, default=700)
    parser.add_argument("--results-dir", default=os.environ.get("RESULTS_DIR", "."))
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    key = rnd.key(args.seed)

    if args.mode in ("synthetic", "both"):
        run_synthetic_validation(key, epochs=args.epochs, show_plot=not args.no_plot)
    if args.mode in ("speech", "both"):
        train_on_speech(
            key,
            epochs=args.epochs,
            num_training_sentences=args.num_utterances,
            results_dir=args.results_dir,
        )


if __name__ == "__main__":
    main()
