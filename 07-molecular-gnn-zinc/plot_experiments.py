"""Plot and summarize ZINC GCN & GAT experiment runs from saved .npz logs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


EXPERIMENT_LABELS: dict[str, str] = {
    "point_d_sum_10_epochs": "GCN 4L, no skip (10 ep)",
    "point_d_sum_30_epochs": "GCN 4L, no skip (30 ep)",
    "point_d_sum_60_epochs": "GCN 4L, no skip (60 ep)",
    "point_d_sum_60_epochs_skip": "GCN 4L, skip (60 ep)",
    "point_d_sum_60_epochs_skip_layers": "GCN 8L, skip (60 ep)",
    "point_d_sum_60_epochs_skip_exlayers": "GCN 16L, skip (60 ep)",
    "point_d_remaining_test": "GCN 16L, no skip (60 ep)",
    "point_e_sum_60_epochs_no_skip": "GAT 4L×8H, no skip (unstable)",
    "point_e_sum_60_epochs_no_skip_advanced": "GAT 4L×8H, no skip (stable)",
    "point_e_sum_60_epochs_no_skip_aadvanced": "GAT 4L×8H, no skip (Wh opt)",
    "point_e_sum_60_epochs_no_skip_layers": "GAT 8L×8H, no skip (vec)",
    "point_e_sum_60_epochs_no_skip_llayers": "GAT 16L×8H, no skip",
    "point_e_sum_60_epochs_skip_llayers": "GAT 16L×8H, skip",
    "point_e_sum_60_4layers_nonorm": "GAT 4L×8H, skip, no BN",
    "point_e_sum_60_4layers": "GAT 4L×8H, skip, Pre-BN+mask",
    "point_e_sum_60_normalization": "GAT 16L×8H, skip, Pre-BN",
    "point_e_sum_60_normalization_improved": "GAT 16L×8H, skip, Pre-BN+mask",
    "point_e_sum_60_final": "GAT 16L×8H, Post-BN (lr 1e-3)",
    "point_e_sum_60_final2_notcomplete": "GAT 16L×8H, Post-BN+shuf (60 ep)",
    "point_e_sum_120_final2": "GAT 16L×8H, Post-BN+shuf (120 ep)",
}


@dataclass
class RunResult:
    stem: str
    label: str
    group: str
    train_loss: np.ndarray
    test_loss: np.ndarray
    execution_time: float | None

    @property
    def num_epochs(self) -> int:
        return int(len(self.train_loss))

    @property
    def train_nans(self) -> int:
        return int(np.isnan(self.train_loss).sum())

    @property
    def test_nans(self) -> int:
        return int(np.isnan(self.test_loss).sum())

    @property
    def best_test_mae(self) -> float | None:
        valid = np.isfinite(self.test_loss)
        return float(np.min(self.test_loss[valid])) if np.any(valid) else None

    @property
    def best_test_epoch(self) -> int | None:
        valid = np.isfinite(self.test_loss)
        if not np.any(valid):
            return None
        masked = np.where(valid, self.test_loss, np.inf)
        return int(np.argmin(masked)) + 1

    @property
    def best_train_mae(self) -> float | None:
        valid = np.isfinite(self.train_loss)
        return float(np.min(self.train_loss[valid])) if np.any(valid) else None

    @property
    def final_train_mae(self) -> float | None:
        val = self.train_loss[-1]
        return float(val) if np.isfinite(val) else None

    @property
    def final_test_mae(self) -> float | None:
        val = self.test_loss[-1]
        return float(val) if np.isfinite(val) else None


def human_label(stem: str) -> str:
    return EXPERIMENT_LABELS.get(stem, stem.replace("_", " "))


def infer_group(stem: str) -> str:
    if "gcn" in stem or stem.startswith("point_d"):
        return "gcn"
    if "gat" in stem or stem.startswith("point_e"):
        return "gat"
    return "other"


def plot_solubility_baseline(npz_path: Path, output_path: Path) -> float | None:
    """Load solubility distribution and median baseline metrics, saving histogram."""
    if not npz_path.exists():
        print(f"Baseline archive {npz_path.name} not found -> skipping histogram.")
        return None

    with np.load(npz_path) as data:
        solubility = np.asarray(data["solubility"], dtype=np.float32).ravel()
        median = float(data["median"]) if "median" in data else float(np.median(solubility))
        mae = float(data["mae"]) if "mae" in data else float(np.mean(np.abs(solubility - median)))

    print(f"Solubility baseline: n={len(solubility)}, median={median:.6f}, baseline_mae={mae:.6f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(solubility, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
    ax.axvline(
        median,
        color="crimson",
        linestyle="--",
        linewidth=1.8,
        label=f"Median = {median:.4f}\nBaseline MAE = {mae:.4f}",
    )
    ax.set_xlabel("Constrained Solubility")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    return mae


def load_runs(search_dirs: list[Path], baseline_name: str = "solubility_baseline.npz") -> list[RunResult]:
    """Load all experiment .npz files containing train_loss and test_loss."""
    runs: list[RunResult] = []
    seen_stems: set[str] = set()
    for base_dir in search_dirs:
        if not base_dir.exists():
            continue
        for path in sorted(base_dir.glob("*.npz")):
            if path.name in (baseline_name, "point_a.npz") or path.stem in seen_stems:
                continue
            with np.load(path) as data:
                if "train_loss" not in data or "test_loss" not in data:
                    continue
                train_loss = np.asarray(data["train_loss"], dtype=np.float64).ravel()
                test_loss = np.asarray(data["test_loss"], dtype=np.float64).ravel()
                exec_time = float(np.asarray(data["execution_time"]).item()) if "execution_time" in data else None

            stem = path.stem
            seen_stems.add(stem)
            runs.append(
                RunResult(
                    stem=stem,
                    label=human_label(stem),
                    group=infer_group(stem),
                    train_loss=train_loss,
                    test_loss=test_loss,
                    execution_time=exec_time,
                )
            )
    return runs


def _fmt_val(val: float | None, fmt: str = ".4f") -> str:
    return format(val, fmt) if val is not None else "NaN"


def print_summary_table(runs: list[RunResult]) -> None:
    if not runs:
        print("No training/test .npz files found.")
        return

    header = (
        f"{'Experiment':<34} | {'Ep':>2} | {'Best Train':>10} | {'Final Train':>11} | "
        f"{'Best Test (Ep)':>15} | {'Final Test':>10} | {'Time (s)':>9} | {'NaNs (tr/te)':>12}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in runs:
        best_te_str = (
            f"{r.best_test_mae:.4f} (@{r.best_test_epoch})"
            if r.best_test_mae is not None and r.best_test_epoch is not None
            else "NaN"
        )
        time_str = f"{r.execution_time:.1f}" if r.execution_time is not None else "N/A"
        print(
            f"{r.label:<34} | {r.num_epochs:>2} | {_fmt_val(r.best_train_mae):>10} | "
            f"{_fmt_val(r.final_train_mae):>11} | {best_te_str:>15} | "
            f"{_fmt_val(r.final_test_mae):>10} | {time_str:>9} | {r.train_nans}/{r.test_nans:>10}"
        )
    print("=" * len(header) + "\n")


def plot_single_run(run: RunResult, output_path: Path, baseline_mae: float | None = None) -> None:
    epochs = np.arange(1, run.num_epochs + 1)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.plot(epochs, run.train_loss, label="Train MAE", color="#1f77b4", linewidth=2.0)
    ax.plot(epochs, run.test_loss, label="Test MAE", color="#d62728", linewidth=2.0)

    if run.best_test_mae is not None and run.best_test_epoch is not None:
        ax.scatter(
            [run.best_test_epoch], [run.best_test_mae], color="#d62728", zorder=5, s=55,
            label=f"Best Test = {run.best_test_mae:.4f} (ep {run.best_test_epoch})",
        )
    if baseline_mae is not None and baseline_mae <= 0.8:
        ax.axhline(baseline_mae, color="gray", linestyle=":", linewidth=1.4, label=f"Median baseline = {baseline_mae:.4f}")

    ax.set_title(f"{run.label} ({run.num_epochs} epochs)", fontsize=11)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE Loss")
    ax.set_xlim(1, max(2, run.num_epochs))
    ax.set_ylim(0.0, 0.8)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_group_comparison(runs: list[RunResult], output_path: Path, baseline_mae: float | None = None) -> None:
    if not runs:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    cmap = plt.get_cmap("tab10")

    for idx, r in enumerate(runs):
        color = cmap(idx % 10)
        epochs = np.arange(1, r.num_epochs + 1)
        best_te = f" (best {r.best_test_mae:.4f})" if r.best_test_mae is not None else " (NaN)"
        axes[0].plot(epochs, r.train_loss, label=r.label, color=color, linewidth=1.8)
        axes[1].plot(epochs, r.test_loss, label=f"{r.label}{best_te}", color=color, linewidth=1.8)

    if baseline_mae is not None and baseline_mae <= 0.8:
        for ax in axes:
            ax.axhline(baseline_mae, color="gray", linestyle=":", linewidth=1.3, label="Median baseline")

    axes[0].set_title("Train MAE")
    axes[1].set_title("Test MAE")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylim(0.0, 0.8)
        ax.grid(True, linestyle="--", alpha=0.5)
    axes[0].set_ylabel("MAE Loss")
    axes[1].legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_summary_dashboard(runs: list[RunResult], output_path: Path, baseline_mae: float | None = None) -> None:
    valid_runs = [r for r in runs if r.best_test_mae is not None]
    if not valid_runs:
        return

    sorted_runs = sorted(valid_runs, key=lambda r: r.best_test_mae or np.inf)
    labels = [r.label for r in sorted_runs]
    best_maes = [r.best_test_mae for r in sorted_runs]
    colors = ["#2ca02c" if r.group == "gcn" else ("#1f77b4" if r.group == "gat" else "#7f7f7f") for r in sorted_runs]

    fig, axes = plt.subplots(1, 2, figsize=(15, max(5, 0.52 * len(sorted_runs) + 1.5)))
    y_pos = np.arange(len(sorted_runs))

    bars = axes[0].barh(y_pos, best_maes, color=colors, edgecolor="black", alpha=0.85)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Best Test MAE")
    axes[0].set_title("Best Test MAE Comparison (Green=GCN, Blue=GAT)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, best_maes):
        axes[0].text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)
    if baseline_mae is not None:
        axes[0].axvline(baseline_mae, color="crimson", linestyle="--", label=f"Baseline={baseline_mae:.4f}")
        axes[0].legend()
    axes[0].set_xlim(0, max(best_maes) * 1.18)

    times = [r.execution_time if r.execution_time is not None else 0.0 for r in sorted_runs]
    time_bars = axes[1].barh(y_pos, times, color=colors, edgecolor="black", alpha=0.65)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(sorted_runs))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Execution Time (seconds)")
    axes[1].set_title("Training Execution Time")
    axes[1].grid(axis="x", linestyle="--", alpha=0.5)
    for bar, r in zip(time_bars, sorted_runs):
        txt = f"{r.execution_time:.1f}s" if r.execution_time is not None else "N/A"
        x_txt = (r.execution_time or 0.0) + max(times, default=1.0) * 0.015
        axes[1].text(x_txt, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.5)
    if max(times, default=0.0) > 0:
        axes[1].set_xlim(0, max(times) * 1.18)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot and summarize ZINC GCN & GAT experiment runs")
    parser.add_argument("--dir", type=Path, default=base_dir / "results", help="Directory containing .npz run logs")
    parser.add_argument("--out-dir", type=Path, default=base_dir / "assets", help="Output directory for PNG plots")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = next(
        (args.dir / name for name in ("solubility_baseline.npz", "point_a.npz") if (args.dir / name).exists()),
        args.dir / "solubility_baseline.npz",
    )
    baseline_mae = plot_solubility_baseline(baseline_path, args.out_dir / "group1_solubility.png")

    runs = load_runs([args.dir])
    print_summary_table(runs)
    for run in runs:
        plot_single_run(run, args.out_dir / f"{run.stem}.png", baseline_mae=baseline_mae)
    plot_summary_dashboard(runs, args.out_dir / "group7b_summary_dashboard.png", baseline_mae=baseline_mae)


if __name__ == "__main__":
    main()
