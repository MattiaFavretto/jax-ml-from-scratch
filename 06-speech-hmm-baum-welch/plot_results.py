"""Analysis and visualization tool for trained Speech HMM parameters and confusion pairs."""

import argparse
import os
import re
import sys
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_SPHINX_PHONEMES = [
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH", "SIL",
    "START", "END",
]

DEFAULT_IPA_MAPPING = {
    "AA": "ɑ", "AE": "æ", "AH": "ʌ", "AO": "ɔ", "AW": "aʊ",
    "AY": "aɪ", "B": "b", "CH": "tʃ", "D": "d", "DH": "ð",
    "EH": "ɛ", "ER": "ɝ", "EY": "eɪ", "F": "f", "G": "ɡ",
    "HH": "h", "IH": "ɪ", "IY": "i", "JH": "dʒ", "K": "k",
    "L": "l", "M": "m", "N": "n", "NG": "ŋ", "OW": "oʊ",
    "OY": "ɔɪ", "P": "p", "R": "ɹ", "S": "s", "SH": "ʃ",
    "T": "t", "TH": "θ", "UH": "ʊ", "UW": "u", "V": "v",
    "W": "w", "Y": "j", "Z": "z", "ZH": "ʒ", "SIL": "sil",
    "START": "start", "END": "end",
}

PHONEME_NAMES = DEFAULT_SPHINX_PHONEMES
PHONEME_IPA = [DEFAULT_IPA_MAPPING.get(p, p) for p in DEFAULT_SPHINX_PHONEMES]


def get_phoneme_display(idx, phonemes=None, ipa=None, style="full"):
    """Format phoneme state index with ARPAbet name and optional IPA symbol."""
    if phonemes is not None and idx < len(phonemes):
        name = str(phonemes[idx])
    elif idx < len(PHONEME_NAMES):
        name = PHONEME_NAMES[idx]
    else:
        name = f"State_{idx:02d}"

    val_ipa = None
    if ipa is not None and idx < len(ipa):
        val_ipa = str(ipa[idx])
    elif idx < len(PHONEME_IPA):
        val_ipa = PHONEME_IPA[idx]
    elif name in DEFAULT_IPA_MAPPING:
        val_ipa = DEFAULT_IPA_MAPPING[name]

    if val_ipa and str(val_ipa).strip() and str(val_ipa).strip() != name:
        ipa_str = f"/{val_ipa}/"
        if style == "ipa":
            return ipa_str
        if style == "name":
            return name
        if style == "short":
            return f"{name} {ipa_str}"
        return f"'{name}' ({ipa_str})"
    return f"'{name}'" if style == "full" else name


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze and visualize trained Speech HMM results")
    parser.add_argument(
        "file",
        nargs="?",
        default="trained_params.npz",
        help="Path to trained_params.npz or a training log (.log/.txt). Default: trained_params.npz",
    )
    parser.add_argument("--output-dir", "-o", default="assets", help="Output directory for figures and text exports")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    parser.add_argument("--full", action="store_true", help="Print full NumPy arrays without truncation")
    parser.add_argument("--state", type=int, default=None, help="State index (0..41) whose covariance matrix to print")
    parser.add_argument("--top-k", type=int, default=5, help="Number of top most/least confusable phoneme pairs")
    parser.add_argument("--include-boundary", action="store_true", help="Include START and END states in KL analysis")
    parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI")
    return parser.parse_args()


def match_key(keys, candidates):
    for cand in candidates:
        for k in keys:
            if k.lower() == cand.lower():
                return k
    return None


def parse_log_file(file_path):
    """Extract Log-Likelihood values from a plain-text training log."""
    ll_list = []
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    regex = re.compile(r"Epoch\s+(\d+)(?:/\d+)?.*?LL:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
    for match in regex.finditer(content):
        ll_list.append((int(match.group(1)), float(match.group(2))))

    if not ll_list:
        raise ValueError(f"No Log-Likelihood values found in log file: {file_path}")

    ll_list.sort(key=lambda x: x[0])
    return {"ll": np.array([val for _, val in ll_list]), "mean": None, "covariance": None, "A": None}


def load_data(file_path):
    """Load model arrays from an .npz archive or Log-Likelihood history from a log file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: '{file_path}'")

    if file_path.endswith(".npz"):
        data = np.load(file_path)
        keys = list(data.files)
        k_ll = match_key(keys, ["ll", "total_ll_array", "total_ll", "log_likelihood", "lls"])
        k_mean = match_key(keys, ["mean", "means", "mu", "m"])
        k_cov = match_key(keys, ["covariance", "covariances", "cov", "sigma", "covs"])
        k_a = match_key(keys, ["A", "a", "trans_A", "trans", "transition_matrix"])
        k_ph = match_key(keys, ["phonemes", "phoneme_names", "phonemes_list", "phones", "names"])
        k_ipa = match_key(keys, ["phonemes_ipa", "ipa", "transcriptions", "ipa_transcriptions", "ipa_dict"])

        return {
            "ll": np.array(data[k_ll]) if k_ll else None,
            "mean": np.array(data[k_mean]) if k_mean else None,
            "covariance": np.array(data[k_cov]) if k_cov else None,
            "A": np.array(data[k_a]) if k_a else None,
            "phonemes": [str(x) for x in data[k_ph]] if k_ph else None,
            "phonemes_ipa": [str(x) for x in data[k_ipa]] if k_ipa else None,
        }

    parsed = parse_log_file(file_path)
    parsed["phonemes"] = None
    parsed["phonemes_ipa"] = None
    return parsed


def print_matrices_report(
    mean, covariance, transition_matrix, phonemes=None, phonemes_ipa=None, full=False, specific_state=None, output_dir=None
):
    """Print summary statistics of learned HMM parameters and export CSV/TXT summaries."""
    if full:
        np.set_printoptions(threshold=np.inf, linewidth=160, precision=4, suppress=True)
    else:
        np.set_printoptions(threshold=100, edgeitems=3, linewidth=120, precision=4, suppress=True)

    if transition_matrix is not None:
        row_sums = np.sum(transition_matrix, axis=1)
        print(
            f"Transition matrix A {transition_matrix.shape} | "
            f"row sums min={np.nanmin(row_sums):.6f}, max={np.nanmax(row_sums):.6f}"
        )
        if full:
            print(transition_matrix)

    if mean is not None:
        print(
            f"Emission means {mean.shape} | "
            f"min={np.nanmin(mean):.4f}, max={np.nanmax(mean):.4f}, global_mean={np.nanmean(mean):.4f}"
        )
        if full:
            print(mean)

    if covariance is not None:
        variances = np.array([np.diag(covariance[k]) for k in range(len(covariance))])
        print(
            f"Emission covariances {covariance.shape} | "
            f"diag variance min={np.nanmin(variances):.4e}, max={np.nanmax(variances):.4e}"
        )
        if specific_state is not None and 0 <= specific_state < len(covariance):
            label = get_phoneme_display(specific_state, phonemes, phonemes_ipa, style="full")
            print(f"\nCovariance matrix for state {specific_state} ({label}):\n{covariance[specific_state]}")
        elif full:
            for k in range(len(covariance)):
                label = get_phoneme_display(k, phonemes, phonemes_ipa, style="full")
                print(f"\n--- State {k:02d} ({label}) ---\n{covariance[k]}")

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        if transition_matrix is not None:
            np.savetxt(os.path.join(output_dir, "matrix_A.csv"), transition_matrix, delimiter=",", fmt="%.8f")
        if mean is not None:
            np.savetxt(os.path.join(output_dir, "matrix_mean.csv"), mean, delimiter=",", fmt="%.8f")
        if covariance is not None:
            variances = np.array([np.diag(covariance[k]) for k in range(len(covariance))])
            np.savetxt(os.path.join(output_dir, "covariances_diagonal_variances.csv"), variances, delimiter=",", fmt="%.8f")


def compute_symmetrized_kl_matrix(mean, covariance, eps=1e-6):
    """Compute pairwise Symmetrized Kullback-Leibler Divergence across Gaussian emissions."""
    k_states, dim = mean.shape
    eye = np.eye(dim)
    inv_covs = np.empty_like(covariance)
    for k in range(k_states):
        inv_covs[k] = np.linalg.inv(covariance[k] + eps * eye)

    kl_matrix = np.zeros((k_states, k_states), dtype=np.float64)
    for i in range(k_states):
        for j in range(i + 1, k_states):
            diff = mean[i] - mean[j]
            trace_term = np.trace(inv_covs[j] @ covariance[i]) + np.trace(inv_covs[i] @ covariance[j]) - 2.0 * dim
            quad_term = float(diff.T @ (inv_covs[i] + inv_covs[j]) @ diff)
            d_sym = 0.5 * (trace_term + quad_term)
            kl_matrix[i, j] = d_sym
            kl_matrix[j, i] = d_sym
    return kl_matrix


def plot_confusion_pairs(
    most_confusable, least_confusable, phonemes=None, phonemes_ipa=None, output_dir="assets", show=False, dpi=300
):
    """Plot dual-panel horizontal bar chart of most and least confusable phoneme pairs."""
    if not most_confusable and not least_confusable:
        return

    top_k = max(len(most_confusable), len(least_confusable))
    fig, (ax_most, ax_least) = plt.subplots(1, 2, figsize=(16.5, max(5.5, 0.75 * top_k + 2.0)))

    def format_val(v):
        if abs(v) >= 1e4 or (0 < abs(v) < 1e-2):
            return f"{v:.2e}"
        return f"{v:.1f}" if abs(v) >= 100 else f"{v:.4f}"

    if most_confusable:
        y_pos = np.arange(len(most_confusable))
        most_vals = [p[0] for p in most_confusable]
        most_labels = [
            f"#{r}  [S{p[1]:02d}-S{p[2]:02d}]  {get_phoneme_display(p[1], phonemes, phonemes_ipa, style='short')}  <->  "
            f"{get_phoneme_display(p[2], phonemes, phonemes_ipa, style='short')}"
            for r, p in enumerate(most_confusable, 1)
        ]
        colors_most = plt.cm.OrRd(np.linspace(0.85, 0.45, len(most_confusable)))
        bars_m = ax_most.barh(y_pos, most_vals, color=colors_most, edgecolor="#333333", height=0.6, alpha=0.9)
        ax_most.set_yticks(y_pos)
        ax_most.set_yticklabels(most_labels, fontsize=10)
        ax_most.invert_yaxis()
        ax_most.set_xlabel(r"Symmetrized KL Divergence $D_{\mathrm{sym}}$ (linear scale)", fontsize=11)
        ax_most.set_title(
            f"Top {len(most_confusable)} Most Confusable Phoneme Pairs\n(Min KL Divergence -> High Acoustic Overlap)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax_most.grid(True, axis="x", linestyle="--", alpha=0.5)
        ax_most.spines["top"].set_visible(False)
        ax_most.spines["right"].set_visible(False)
        max_m = max(most_vals) if most_vals else 1.0
        ax_most.set_xlim(0, max_m * 1.35 if max_m > 0 else 1.0)
        for bar, val in zip(bars_m, most_vals):
            ax_most.text(
                bar.get_width() + max_m * 0.02,
                bar.get_y() + bar.get_height() / 2,
                format_val(val),
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
                color="#800000",
            )

    if least_confusable:
        y_pos_l = np.arange(len(least_confusable))
        least_vals = [p[0] for p in least_confusable]
        least_labels = [
            f"#{r}  [S{p[1]:02d}-S{p[2]:02d}]  {get_phoneme_display(p[1], phonemes, phonemes_ipa, style='short')}  <->  "
            f"{get_phoneme_display(p[2], phonemes, phonemes_ipa, style='short')}"
            for r, p in enumerate(least_confusable, 1)
        ]
        colors_least = plt.cm.Blues(np.linspace(0.85, 0.45, len(least_confusable)))
        bars_l = ax_least.barh(y_pos_l, least_vals, color=colors_least, edgecolor="#333333", height=0.6, alpha=0.9)
        ax_least.set_yticks(y_pos_l)
        ax_least.set_yticklabels(least_labels, fontsize=10)
        ax_least.invert_yaxis()

        min_l, max_l = min(least_vals), max(least_vals)
        use_log = (max_l / max(min_l, 1e-6) >= 10.0) or (max_l > 100.0)
        if use_log:
            ax_least.set_xscale("log")
            ax_least.set_xlim(min_l * 0.5 if min_l > 0 else 1e-1, max_l * 8.0)
            scale_str = r"$\log_{10}$ scale"
        else:
            ax_least.set_xlim(0, max_l * 1.35 if max_l > 0 else 1.0)
            scale_str = "linear scale"

        ax_least.set_xlabel(f"Symmetrized KL Divergence $D_{{\\mathrm{{sym}}}}$ ({scale_str})", fontsize=11)
        ax_least.set_title(
            f"Top {len(least_confusable)} Least Confusable Phoneme Pairs\n(Max KL Divergence -> Distinct Distributions)",
            fontsize=12,
            fontweight="bold",
            pad=12,
        )
        ax_least.grid(True, axis="x", linestyle="--", alpha=0.5, which="both" if use_log else "major")
        ax_least.spines["top"].set_visible(False)
        ax_least.spines["right"].set_visible(False)
        for bar, val in zip(bars_l, least_vals):
            w = bar.get_width()
            offset = w * 1.15 if use_log else (w + max_l * 0.02)
            ax_least.text(
                offset,
                bar.get_y() + bar.get_height() / 2,
                format_val(val),
                va="center",
                ha="left",
                fontsize=9.5,
                fontweight="bold",
                color="#003366",
            )

    fig.tight_layout()
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        fig.savefig(os.path.join(output_dir, "phoneme_confusion_pairs.png"), dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_confusion_mfcc_profiles(
    most_confusable, least_confusable, mean, covariance, phonemes=None, phonemes_ipa=None, output_dir="assets", show=False, dpi=300
):
    """Plot MFCC mean +/- 1 std emission profiles for the most and least confusable phoneme pairs."""
    if mean is None or covariance is None or not most_confusable or not least_confusable:
        return

    feats = np.arange(mean.shape[1])
    variances = np.array([np.diag(covariance[k]) for k in range(len(covariance))])
    std = np.sqrt(np.maximum(variances, 0.0))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True)

    d_m, i_m, j_m = most_confusable[0]
    lbl_m_i = get_phoneme_display(i_m, phonemes, phonemes_ipa, style="short")
    lbl_m_j = get_phoneme_display(j_m, phonemes, phonemes_ipa, style="short")
    ax1.plot(feats, mean[i_m], color="#d95f02", lw=2.2, marker="o", markersize=4, label=f"State {i_m:02d}: {lbl_m_i} (Mean)")
    ax1.fill_between(feats, mean[i_m] - std[i_m], mean[i_m] + std[i_m], color="#d95f02", alpha=0.22, label=f"{lbl_m_i} (+/- 1 sigma)")
    ax1.plot(feats, mean[j_m], color="#7570b3", lw=2.2, marker="s", markersize=4, linestyle="--", label=f"State {j_m:02d}: {lbl_m_j} (Mean)")
    ax1.fill_between(feats, mean[j_m] - std[j_m], mean[j_m] + std[j_m], color="#7570b3", alpha=0.22, label=f"{lbl_m_j} (+/- 1 sigma)")
    ax1.set_title(
        f"Acoustic MFCC Comparison: Top Confusable Pair ({lbl_m_i} vs {lbl_m_j}) — $D_{{\\mathrm{{sym}}}} = {d_m:.4f}$",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("MFCC Feature Value", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", ncol=2, fontsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    d_l, i_l, j_l = least_confusable[0]
    lbl_l_i = get_phoneme_display(i_l, phonemes, phonemes_ipa, style="short")
    lbl_l_j = get_phoneme_display(j_l, phonemes, phonemes_ipa, style="short")
    ax2.plot(feats, mean[i_l], color="#1b9e77", lw=2.2, marker="o", markersize=4, label=f"State {i_l:02d}: {lbl_l_i} (Mean)")
    ax2.fill_between(feats, mean[i_l] - std[i_l], mean[i_l] + std[i_l], color="#1b9e77", alpha=0.22, label=f"{lbl_l_i} (+/- 1 sigma)")
    ax2.plot(feats, mean[j_l], color="#e7298a", lw=2.2, marker="^", markersize=4, linestyle="--", label=f"State {j_l:02d}: {lbl_l_j} (Mean)")
    ax2.fill_between(feats, mean[j_l] - std[j_l], mean[j_l] + std[j_l], color="#e7298a", alpha=0.22, label=f"{lbl_l_j} (+/- 1 sigma)")
    ax2.set_title(
        f"Acoustic MFCC Comparison: Least Confusable Pair ({lbl_l_i} vs {lbl_l_j}) — $D_{{\\mathrm{{sym}}}} = {d_l:.2e}$",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("MFCC Feature Dimension Index", fontsize=10)
    ax2.set_ylabel("MFCC Feature Value", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", ncol=2, fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        fig.savefig(os.path.join(output_dir, "phoneme_confusion_mfcc_profiles.png"), dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_confusion_submatrix(
    most_confusable, kl_matrix, phonemes=None, phonemes_ipa=None, output_dir="assets", show=False, dpi=300
):
    """Plot an annotated heatmap of symmetric KL divergences among top confusable phonemes."""
    if not most_confusable or kl_matrix is None:
        return

    involved = sorted({p[1] for p in most_confusable} | {p[2] for p in most_confusable})
    if len(involved) < 2:
        return

    sub_kl = kl_matrix[np.ix_(involved, involved)]
    labels = [get_phoneme_display(idx, phonemes, phonemes_ipa, style="short") for idx in involved]
    n = len(involved)
    fig, ax = plt.subplots(figsize=(max(7.0, 0.8 * n + 2.0), max(6.5, 0.8 * n + 1.5)))

    im = ax.imshow(sub_kl, cmap="YlOrRd_r", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(r"Symmetrized KL Divergence $D_{\mathrm{sym}}$ (lower = more confusable)")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)

    mid_val = 0.5 * (sub_kl.min() + sub_kl.max())
    for r in range(n):
        for c in range(n):
            val = sub_kl[r, c]
            txt_color = "white" if val > mid_val else "black"
            txt = f"{val:.1f}" if val >= 10 else f"{val:.2f}"
            ax.text(c, r, txt, ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")

    ax.set_title("Focused Confusion Matrix: Acoustic Proximity of Top Confusable Phonemes", fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        fig.savefig(os.path.join(output_dir, "phoneme_confusion_submatrix.png"), dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def compute_and_print_kl_confusion(
    mean, covariance, phonemes=None, phonemes_ipa=None, top_k=5, include_boundary=False, output_dir=None, show=False, dpi=300
):
    """Compute pairwise Symmetrized KL Divergence and summarize top most/least confusable pairs."""
    if mean is None or covariance is None:
        return None

    phonemes = phonemes or PHONEME_NAMES
    phonemes_ipa = phonemes_ipa or PHONEME_IPA
    k_states = len(mean)
    candidate_indices = list(range(k_states)) if (include_boundary or k_states <= 40) else list(range(40))

    kl_matrix = compute_symmetrized_kl_matrix(mean, covariance)
    pairs = [
        (kl_matrix[i, j], i, j)
        for idx_a, i in enumerate(candidate_indices)
        for j in candidate_indices[idx_a + 1 :]
    ]
    pairs.sort(key=lambda x: x[0])
    most_confusable = pairs[:top_k]
    least_confusable = pairs[-top_k:][::-1]

    print(f"\nTop {top_k} Most Confusable Phoneme Pairs (Min Symmetrized KL):")
    for rank, (d_val, i, j) in enumerate(most_confusable, 1):
        print(f"  #{rank} [{i:02d}-{j:02d}] {get_phoneme_display(i, phonemes, phonemes_ipa)} <-> {get_phoneme_display(j, phonemes, phonemes_ipa)}: {d_val:.4f}")

    print(f"\nTop {top_k} Least Confusable Phoneme Pairs (Max Symmetrized KL):")
    for rank, (d_val, i, j) in enumerate(least_confusable, 1):
        print(f"  #{rank} [{i:02d}-{j:02d}] {get_phoneme_display(i, phonemes, phonemes_ipa)} <-> {get_phoneme_display(j, phonemes, phonemes_ipa)}: {d_val:.4e}")

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        np.savetxt(os.path.join(output_dir, "kl_divergence_matrix.csv"), kl_matrix, delimiter=",", fmt="%.6f")
        plot_confusion_pairs(most_confusable, least_confusable, phonemes, phonemes_ipa, output_dir, show, dpi)
        plot_confusion_mfcc_profiles(most_confusable, least_confusable, mean, covariance, phonemes, phonemes_ipa, output_dir, show, dpi)
        plot_confusion_submatrix(most_confusable, kl_matrix, phonemes, phonemes_ipa, output_dir, show, dpi)

        fig, ax = plt.subplots(figsize=(10.5, 9))
        log_kl = np.log10(np.maximum(kl_matrix, 0.0) + 1.0)
        im = ax.imshow(log_kl, cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(r"$\log_{10}(1 + D_{\mathrm{sym}}(i, j))$")
        ax.set_title("Pairwise Symmetrized KL Divergence Between Phoneme Emissions")
        ax.set_xlabel("Phoneme / State Index j")
        ax.set_ylabel("Phoneme / State Index i")

        if k_states <= 42:
            step = 2 if k_states > 20 else 1
            ticks = list(range(0, k_states, step))
            labels = [get_phoneme_display(t, phonemes, phonemes_ipa, style="short") for t in ticks]
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=90, fontsize=8)
            ax.set_yticks(ticks)
            ax.set_yticklabels(labels, fontsize=8)

        if most_confusable:
            sx = [idx for _, i, j in most_confusable for idx in (j, i)]
            sy = [idx for _, i, j in most_confusable for idx in (i, j)]
            ax.scatter(
                sx, sy, facecolors="none", edgecolors="#ff2222", s=80, linewidths=1.8, marker="o",
                label=f"Top {len(most_confusable)} Most Confusable Pairs", zorder=5,
            )
            ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "kl_divergence_heatmap.png"), dpi=dpi, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)

    return kl_matrix


def plot_ll_evolution(ll, output_dir, show=False, dpi=300):
    """Plot Log-Likelihood evolution and per-iteration delta over EM epochs."""
    if ll is None or len(ll) == 0:
        return

    epochs = np.arange(1, len(ll) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    ax1.plot(epochs, ll, marker="o", color="#1f77b4", linewidth=2.2, markersize=6, label="Log-Likelihood")
    ax1.set_xlabel("EM Iteration (Epoch)")
    ax1.set_ylabel("Total Log-Likelihood")
    ax1.set_title("Log-Likelihood Evolution over EM Iterations")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="lower right")

    if len(ll) > 1:
        deltas = np.diff(ll)
        colors = ["#2ca02c" if d >= 0 else "#d62728" for d in deltas]
        ax2.bar(epochs[1:], deltas, color=colors, width=0.5, alpha=0.85, edgecolor="black")
        ax2.set_xlabel("EM Iteration (Epoch)")
        ax2.set_ylabel(r"$\Delta$ Log-Likelihood")
        ax2.set_title("Per-Iteration Improvement (EM Convergence)")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.axhline(0, color="black", linewidth=0.8)

    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    fig.savefig(os.path.join(output_dir, "ll_evolution.png"), dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_heatmaps(transition_matrix, mean, covariance, phonemes=None, phonemes_ipa=None, output_dir="assets", show=False, dpi=300):
    """Generate heatmaps for Transition Matrix A, emission means, and diagonal variances."""
    os.makedirs(output_dir, exist_ok=True)

    if transition_matrix is not None:
        fig, ax = plt.subplots(figsize=(10, 8.5))
        im = ax.imshow(transition_matrix, cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Transition Probability $A_{ij}$")
        ax.set_title("Transition Matrix A ($K \\times K$)")
        ax.set_xlabel("Next State j")
        ax.set_ylabel("Current State i")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "matrix_A_heatmap.png"), dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    if mean is not None:
        fig, ax = plt.subplots(figsize=(10.5, 8.5))
        im = ax.imshow(mean, cmap="coolwarm", aspect="auto", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Mean Value")
        ax.set_title("Phoneme Emission Means ($K \\times D$)")
        ax.set_xlabel("MFCC Feature Index")
        ax.set_ylabel("Phoneme / State k")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "matrix_mean_heatmap.png"), dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    if covariance is not None:
        variances = np.array([np.diag(covariance[k]) for k in range(len(covariance))])
        fig, ax = plt.subplots(figsize=(10.5, 8.5))
        im = ax.imshow(np.log10(np.maximum(variances, 1e-12)), cmap="inferno", aspect="auto", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(r"$\log_{10}(\sigma^2_{kd})$")
        ax.set_title(r"Diagonal Emission Variances ($\log_{10} \mathrm{diag}(\Sigma_k)$)")
        ax.set_xlabel("MFCC Feature Index")
        ax.set_ylabel("Phoneme / State k")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "matrix_covariance_variances_heatmap.png"), dpi=dpi, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    try:
        data = load_data(args.file)
    except Exception as exc:
        print(f"Error loading '{args.file}': {exc}", file=sys.stderr)
        sys.exit(1)

    print_matrices_report(
        mean=data.get("mean"),
        covariance=data.get("covariance"),
        transition_matrix=data.get("A"),
        phonemes=data.get("phonemes"),
        phonemes_ipa=data.get("phonemes_ipa"),
        full=args.full,
        specific_state=args.state,
        output_dir=args.output_dir,
    )
    compute_and_print_kl_confusion(
        mean=data.get("mean"),
        covariance=data.get("covariance"),
        phonemes=data.get("phonemes"),
        phonemes_ipa=data.get("phonemes_ipa"),
        top_k=args.top_k,
        include_boundary=args.include_boundary,
        output_dir=args.output_dir,
        show=args.show,
        dpi=args.dpi,
    )
    plot_ll_evolution(ll=data.get("ll"), output_dir=args.output_dir, show=args.show, dpi=args.dpi)
    plot_heatmaps(
        transition_matrix=data.get("A"),
        mean=data.get("mean"),
        covariance=data.get("covariance"),
        phonemes=data.get("phonemes"),
        phonemes_ipa=data.get("phonemes_ipa"),
        output_dir=args.output_dir,
        show=args.show,
        dpi=args.dpi,
    )
    print(f"Analysis outputs saved to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
