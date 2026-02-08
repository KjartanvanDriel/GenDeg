"""
Plot link prediction evaluation results.

Generates bar charts comparing MRR scores for different methods across tau values,
including comparison with state-of-the-art baselines from literature.

Usage:
    python reports/plot_link_prediction.py
"""

import logging
import os
import pickle
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm
from omegaconf import DictConfig

from generalized_degrees.config.paths import get_project_name


def setup_matplotlib():
    """Configure matplotlib for publication-quality plots."""
    plt.rcParams.update(
        {
            "figure.figsize": (5.5 / 3, 5.5 / 3),
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "lines.linewidth": 1,
            "lines.markersize": 4,
            "xtick.direction": "out",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        }
    )


def centered_offsets(num_bars: int, width: float) -> np.ndarray:
    """Compute x-offsets to center bars in a cluster."""
    indices = np.arange(num_bars)
    center = (num_bars - 1) / 2.0
    return (indices - center) * width


def load_results(cfg: DictConfig, dataset: str, taus: list[int]) -> dict:
    """
    Load MRR results from pickle files.

    Returns dict with keys: 'model', 'link_frequency', 'edgebank'
    Each value is a list of MRR scores for each tau.
    """
    output_dir = Path(cfg.evaluation.output_dir)

    results = {"model": [], "link_frequency": [], "edgebank": []}

    for tau in taus:
        project_name = get_project_name(dataset=dataset, tau=tau)
        result_file = output_dir / f"{project_name}_tau={tau}_mrr.pkl"

        if result_file.exists():
            with open(result_file, "rb") as f:
                data = pickle.load(f)
            for method in results:
                results[method].append(data["results"].get(method, 0.0))
        else:
            logging.warning(f"Results not found for {result_file}")
            for method in results:
                results[method].append(0.0)

    return results


def plot_mrr_comparison(
    ax,
    taus: list[int],
    results: dict,
    bar_width: float = 0.2,
):
    """
    Plot MRR comparison bar chart for gamma-deg methods.

    Args:
        ax: Matplotlib axes
        taus: List of tau values
        results: Dict with 'model', 'link_frequency', 'edgebank' keys
    """
    x = np.arange(len(taus))
    c = 0.2

    # EdgeBank
    ax.bar(
        x - bar_width,
        results["edgebank"],
        width=bar_width,
        label=r"EdgeBank$_\tau$",
        color=cm.batlow(c + 0.0),
        linewidth=0.5,
        edgecolor="black",
    )

    # Link frequency (f-Bank)
    ax.bar(
        x,
        results["link_frequency"],
        width=bar_width,
        label=r"$f$-Bank$_\tau$",
        color=cm.batlow(c + 0.2),
        linewidth=0.5,
        edgecolor="black",
    )

    # Model (gamma-deg)
    ax.bar(
        x + bar_width,
        results["model"],
        width=bar_width,
        label=r"$\gamma$-deg$_\tau$",
        color=cm.batlow(c + 0.4),
        linewidth=0.5,
        edgecolor="black",
    )

    return x


def plot_sota_baselines(
    ax,
    x_position: float,
    bar_width: float = 0.2,
):
    """
    Plot state-of-the-art baselines from literature.

    Values from TGB leaderboard for tgbl-flight dataset.
    """
    # EdgeBank variants (from TGB leaderboard)
    edgebanks = {
        r"EdgeBank$_\infty$": 0.166,
        r"EdgeBank$_\text{tw}$": 0.363,
    }

    # SotA methods (from TGB leaderboard)
    sota = {
        "DyRep": 0.573,
        "TGN": 0.731,
        "TNCN": 0.831,
        "HyperEvent": 0.885,
        "TPNet": 0.892,
    }

    # Plot EdgeBank variants
    eb_offsets = centered_offsets(len(edgebanks), bar_width)
    for i, (label, val) in enumerate(edgebanks.items()):
        ax.bar(
            x_position + eb_offsets[i],
            val,
            width=bar_width,
            label=label,
            color=cm.bamO(0.75 + i * 0.18),
            linewidth=0.5,
            edgecolor="black",
        )

    # Plot SotA methods
    x_sota = x_position + 1.9
    sota_offsets = centered_offsets(len(sota), bar_width)
    for i, (label, val) in enumerate(sota.items()):
        ax.bar(
            x_sota + sota_offsets[i],
            val,
            width=bar_width,
            label="SotA" if i == 2 else None,  # Label only middle bar
            color=cm.batlow(0.72 + i * 0.05),
            linewidth=0.5,
            edgecolor="black",
        )

    return x_sota


def plot_mrr_with_sota(
    cfg: DictConfig,
    dataset: str = "tgbl-flight",
    taus: list[int] = None,
    output_name: str = "mrr_vs_tau_plus_clusters",
):
    """
    Create full MRR comparison plot with SotA baselines.
    """
    if taus is None:
        taus = [2, 3, 4]

    setup_matplotlib()

    # Load results
    results = load_results(cfg, dataset, taus)

    # Create figure
    fig = plt.figure(figsize=(3, 2), dpi=160)
    ax = fig.add_subplot(111)

    bar_width = 0.2

    # Plot main methods
    x = plot_mrr_comparison(ax, taus, results, bar_width)

    # Plot SotA baselines
    gap = 1.9
    x_edgebank = x[-1] + gap
    x_sota = plot_sota_baselines(ax, x_edgebank, bar_width)

    # Configure axes
    xticks_positions = list(x) + [x_edgebank, x_sota]
    xticks_labels = [rf"$\tau = {t - 1}$" for t in taus] + ["EdgeBank", "SotA"]
    ax.set_xticks(xticks_positions)
    ax.set_xticklabels(xticks_labels, rotation=0)
    ax.set_ylabel("MRR")
    ax.set_ylim(0, 1)

    # Legend
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.15),
        fontsize=6.5,
        ncol=2,
        framealpha=1.0,
        handlelength=1.2,
        columnspacing=0.8,
    )

    plt.tight_layout()

    # Save
    output_dir = Path(cfg.paths.paper_figures)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_dir / f"{output_name}.pdf", dpi=300, bbox_inches="tight")
    plt.savefig(output_dir / f"{output_name}.svg", dpi=300, bbox_inches="tight")

    logging.info(f"Saved figures to {output_dir}/{output_name}.[pdf|svg]")
    # plt.show()


def plot_mrr_simple(
    cfg: DictConfig,
    dataset: str = "tgbl-flight",
    taus: list[int] = None,
    output_name: str = "mrr_vs_tau",
):
    """
    Create simple MRR comparison plot without SotA baselines.
    """
    if taus is None:
        taus = [2, 3, 4]

    setup_matplotlib()

    # Load results
    results = load_results(cfg, dataset, taus)

    # Create figure
    fig = plt.figure(figsize=(2, 2), dpi=160)
    ax = fig.add_subplot(111)

    bar_width = 0.2
    x = plot_mrr_comparison(ax, taus, results, bar_width)

    # Configure axes
    ax.set_xticks(x)
    ax.set_xticklabels([rf"$\tau = {t - 1}$" for t in taus])
    ax.set_ylabel("MRR")
    ax.set_ylim(0, 1)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.1),
        fontsize=8,
        framealpha=1.0,
    )

    plt.tight_layout()

    # Save
    output_dir = Path(cfg.paths.paper_figures)
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.savefig(output_dir / f"{output_name}.pdf", dpi=300, bbox_inches="tight")

    logging.info(f"Saved figure to {output_dir}/{output_name}.pdf")

    # plt.show()


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Generate link prediction comparison plots."""
    dataset = cfg.data.name
    taus = [2, 3, 4]

    logging.info(f"Generating MRR plots for {dataset}")

    # Generate both plot types
    plot_mrr_simple(cfg, dataset, taus, output_name="mrr_vs_tau")
    plot_mrr_with_sota(cfg, dataset, taus, output_name="mrr_vs_tau_plus_clusters")


if __name__ == "__main__":
    main()
