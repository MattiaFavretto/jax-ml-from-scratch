"""Plot relative Levenshtein error histograms for n-best Viterbi decoding vs random Markov baseline."""

import argparse
import os
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Plot relative Levenshtein error histograms for Viterbi vs random baseline")
    parser.add_argument("file", nargs="?", default="viterbi_results.npz", help="Path to evaluation .npz file")
    parser.add_argument("--output-dir", "-o", default="assets", help="Output directory for generated plots")
    parser.add_argument("--bins", type=int, default=30, help="Number of histogram bins")
    parser.add_argument("--dpi", type=int, default=300, help="PNG output DPI")
    parser.add_argument("--show", action="store_true", help="Display plots interactively")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.file)
    vit = data["viterbi_errors"]
    rnd = data["random_errors"] if "random_errors" in data.files else np.array([])
    has_rnd = len(rnd) > 0

    print("=" * 70)
    print(f"File: {args.file} | h={int(data['h'])} | test utterances={len(vit)}")
    print(f"Viterbi Mean Relative Error: {vit.mean():.4f} ({100 * vit.mean():.1f}%)")
    if has_rnd:
        print(f"Random Mean Relative Error : {rnd.mean():.4f} ({100 * rnd.mean():.1f}%)")
    print("=" * 70)

    os.makedirs(args.output_dir, exist_ok=True)
    all_vals = np.concatenate([vit, rnd]) if has_rnd else vit
    bins = np.linspace(0, max(all_vals.max(), 1e-9), args.bins + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(vit, bins=bins, weights=np.full_like(vit, 0.9), color="#1f77b4", edgecolor="black", alpha=0.85)
    ax.axvline(vit.mean(), color="k", linestyle="--", label=f"Mean = {vit.mean():.3f}")
    ax.set_xlabel("Relative error (softmax-weighted Levenshtein / true length)")
    ax.set_ylabel("Weighted count (uniform weight = 0.9)")
    ax.set_title("Relative Error of n-Best Viterbi Decoding on Test Utterances")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.output_dir, "viterbi_relative_error_hist.png"), dpi=args.dpi)

    if has_rnd:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.hist(vit, bins=bins, weights=np.full_like(vit, 0.9), color="#1f77b4", edgecolor="black", alpha=0.75, label="Viterbi (30-best)")
        ax2.hist(rnd, bins=bins, weights=np.full_like(rnd, 0.9), color="#d62728", edgecolor="black", alpha=0.55, label="Random Markov chain")
        ax2.axvline(vit.mean(), color="#1f77b4", linestyle="--", label=f"Viterbi mean = {vit.mean():.3f}")
        ax2.axvline(rnd.mean(), color="#d62728", linestyle="--", label=f"Random mean = {rnd.mean():.3f}")
        ax2.set_xlabel("Relative error")
        ax2.set_ylabel("Weighted count (uniform weight = 0.9)")
        ax2.set_title("Viterbi Decoding vs. Random Sequences from Learned HMM")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(os.path.join(args.output_dir, "viterbi_vs_random_hist.png"), dpi=args.dpi)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
