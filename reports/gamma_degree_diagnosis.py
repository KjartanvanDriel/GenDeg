"""
Gamma Degree Model Diagnosis Report.

Generates diagnostic visualizations for trained normalizing flow models,
comparing generated samples against true data distributions.

Usage:
    python reports/gamma_degree_diagnosis.py data=tgbl_flight
    python reports/gamma_degree_diagnosis.py data=tgbl_flight data.tau=3
"""

import os
from itertools import product

from generalized_degrees.config.hydra_resolvers import get_device, register_resolvers

register_resolvers()

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import DictConfig

from generalized_degrees.config.paths import get_data_paths, get_project_name
from generalized_degrees.gamma_degree.etns_preprocess import (
    create_train_test_datasets,
    prepare_data,
)
from generalized_degrees.gamma_degree.loss import quantizer_scaling_function
from generalized_degrees.gamma_degree.model_manager import load_nf_model
from generalized_degrees.io.etns_data_wrapper import ETNSDataWrapper_parquet
from generalized_degrees.visualisation.plotting import heatmap
from generalized_degrees.visualisation.r_heatmaps import plot_beta_heatmaps


def generate_bitstrings(n: int) -> list[str]:
    """Generate all n-bit binary strings in reverse order."""
    if n == 0:
        return [""]
    return ["".join(seq) for seq in product("01", repeat=n)][::-1]


def plot_dequantizer_samples(
    dequantizer,
    context_dim: int,
    input_dim: int,
    tau: int,
    title: str = "Dequantizer samples",
    num_samples: int = 100000,
    figsize: tuple = (4, 4),
    dpi: int = 100,
):
    """
    Plot samples from the dequantizer model.

    Args:
        dequantizer: The dequantizer model
        context_dim: Context dimension
        input_dim: Input dimension
        tau: Time window parameter
        title: Plot title
        num_samples: Number of samples to generate
        figsize: Figure size
        dpi: Plot DPI

    Returns:
        Figure and axes
    """
    total_dim = context_dim + input_dim
    device = next(dequantizer.parameters()).device
    samples = (
        dequantizer.sample(
            num_samples, context=torch.zeros(num_samples, total_dim, device=device)
        )
        .detach()
        .cpu()
        .numpy()
    )

    num_plots = 2 ** (tau - 1) - 1
    fig, axs = plt.subplots(num_plots, num_plots, figsize=figsize, dpi=dpi)
    fig.suptitle(title)
    axs = np.atleast_2d(axs)

    index_to_label = {i: s for i, s in enumerate(generate_bitstrings(tau - 1))}

    for i in range(num_plots):
        for j in range(num_plots):
            if (i, j) != (0, 0):
                axs[i, j].sharex(axs[0, 0])
                axs[i, j].sharey(axs[0, 0])

            axs[0, 0].set_ylim(0, 1)
            axs[0, 0].set_xlim(0, 1)

            _, _, cbar, _ = heatmap(
                samples[:, j + 1],
                samples[:, i],
                plot_title=" ",
                x_label=index_to_label[j + 1],
                y_label=index_to_label[i],
                path="",
                save=False,
                private=False,
                ax=axs[i, j],
            )

            if i != num_plots - 1:
                axs[i, j].set_xlabel("")
            if j != 0:
                axs[i, j].set_ylabel("")

            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            cbar.remove()

    plt.tight_layout()
    return fig, axs


def evaluate_model(
    model,
    dequantizer,
    X: torch.Tensor,
    context: torch.Tensor,
    num_classes: int,
):
    """
    Evaluate model by generating samples and comparing to true data.

    Args:
        model: Trained normalizing flow model
        dequantizer: Dequantizer model
        X: Feature tensor
        context: Context tensor
        num_classes: Number of node classes

    Returns:
        dict with generated_samples, alpha_dequantized, generated_context, indices
    """
    model.eval()
    device = next(model.parameters()).device

    indices = np.arange(len(context))
    if isinstance(context, torch.Tensor):
        gen_context = context[indices].clone().detach().float().to(device)
    else:
        gen_context = torch.tensor(context[indices], dtype=torch.float32, device=device)

    gen_samples = model.sample(len(gen_context), context=gen_context)

    if isinstance(X, torch.Tensor):
        alpha_torch = X[indices].clone().detach().float().to(device)
    else:
        alpha_torch = torch.tensor(X[indices], dtype=torch.float32, device=device)

    alpha_dequantized = dequantizer.sample(
        len(gen_context),
        context=torch.cat([gen_context, alpha_torch], dim=-1),
    )

    scaling = quantizer_scaling_function(alpha_torch, gen_context, model, num_classes)
    alpha_dequantized = alpha_torch + (alpha_dequantized * scaling).detach()

    return {
        "generated_samples": gen_samples,
        "alpha_dequantized": alpha_dequantized,
        "generated_context": gen_context,
        "indices": indices,
    }


def plot_beta_distribution(
    generated_context: torch.Tensor,
    generated_samples: torch.Tensor,
    alpha_dequantized: torch.Tensor,
    num_classes: int,
    figsize: tuple = (6, 4),
):
    """
    Plot histogram comparison of beta values for zero context vectors.

    Args:
        generated_context: Context tensor
        generated_samples: Model generated samples
        alpha_dequantized: Dequantized alpha values
        num_classes: Number of node classes
        figsize: Figure size

    Returns:
        Figure
    """
    beta_values = alpha_dequantized[:, 0].detach().numpy()

    zero_context_mask = (
        (generated_context[:, num_classes:].sum(dim=1) == 0).detach().numpy()
    )
    zero_beta_mask = ((alpha_dequantized[:, 0].exp() - 1).floor() == 0).detach().numpy()

    n_total = beta_values.shape[0]
    n_zero_ctx = sum(zero_context_mask)
    n_zero_beta = sum(zero_beta_mask)
    n_both = sum(zero_context_mask & zero_beta_mask)

    print(f"  Total nodes: {n_total}")
    print(f"  New nodes (zero historical degree): {n_zero_ctx / n_total:.1%}")
    print(f"  Inactive nodes (zero new edges): {n_zero_beta / n_total:.1%}")
    print(f"  New nodes that stay inactive: {n_both / n_zero_ctx:.1%}")

    beta_true = np.floor(np.exp(beta_values[zero_context_mask]) - 1) + 1
    beta_gen = (
        np.floor(np.exp(generated_samples[zero_context_mask, 0].detach().numpy()) - 1)
        + 1
    )

    fig = plt.figure(figsize=figsize)
    min_val = min(beta_true.min(), beta_gen.min())
    max_val = max(beta_true.max(), beta_gen.max())
    bins = np.logspace(np.log10(min_val), np.log10(max_val) + 0.1, 50)

    counts_true, _ = np.histogram(beta_true, bins=bins, density=True)
    counts_gen, _ = np.histogram(beta_gen, bins=bins, density=True)

    plt.scatter(bins[:-1], counts_true, alpha=0.5, s=10, label="True")
    plt.scatter(bins[:-1], counts_gen, alpha=0.5, s=10, label="Generated")
    plt.legend()
    plt.xlabel("Beta values")
    plt.ylabel("Density")
    plt.title("Beta Distribution (zero context)")
    plt.yscale("log")
    plt.xscale("log")
    plt.grid(True, alpha=0.3)

    print(
        f"  Mean degree (new nodes) - true: {beta_true.mean():.2f}, generated: {beta_gen.mean():.2f}"
    )
    print(
        f"  Median degree (new nodes) - true: {np.median(beta_true):.2f}, generated: {np.median(beta_gen):.2f}"
    )

    return fig


def plot_degree_distributions(
    X: torch.Tensor,
    context: torch.Tensor,
    tau: int,
    num_classes: int,
    figsize: tuple = (8, 8),
):
    """
    Plot sampled vs reference degree distributions.

    Args:
        X: Feature tensor (alpha/beta values)
        context: Context tensor
        tau: Time window parameter
        num_classes: Number of node classes
        figsize: Figure size

    Returns:
        Figure
    """
    device = X.device if isinstance(X, torch.Tensor) else torch.device("cpu")
    active_idx = torch.tensor(
        [i % 2 == 0 for i in range(2 ** (tau - 1) - 1)], device=device
    ).repeat_interleave(num_classes)

    n_context = (context[:, num_classes:] * 8).exp() - 1
    n_in_ctx = n_context[:, : (2 ** (tau - 1) - 1) * num_classes]
    n_out_ctx = n_context[:, (2 ** (tau - 1) - 1) * num_classes :]

    nonzero_mask = (n_in_ctx[:, active_idx].sum(dim=1) > 0) | (
        n_out_ctx[:, active_idx].sum(dim=1) > 0
    )

    ab = X[nonzero_mask]
    beta_in = ab[:, :num_classes]
    alpha_in = ab[:, num_classes : num_classes * 2 ** (tau - 1)]
    beta_out = ab[:, num_classes * 2 ** (tau - 1) : num_classes * (2 ** (tau - 1) + 1)]
    alpha_out = ab[:, num_classes * (2 ** (tau - 1) + 1) :]

    # Sampled values
    in_beta_samp = (beta_in.exp() - 1).floor() + 1
    in_alpha_samp = ((n_in_ctx[nonzero_mask] + 1) * alpha_in).floor() + 1
    out_beta_samp = (beta_out.exp() - 1).floor() + 1
    out_alpha_samp = ((n_out_ctx[nonzero_mask] + 1) * alpha_out).floor() + 1

    # Reference values
    n_in_X = X[:, : (2 ** (tau - 1)) * num_classes]
    n_out_X = X[:, (2 ** (tau - 1)) * num_classes :]

    in_beta_ref = n_in_X[:, :num_classes].exp().round()[nonzero_mask]
    in_alpha_ref = ((n_in_ctx + 1) * n_in_X[:, num_classes:])[nonzero_mask]
    out_beta_ref = n_out_X[:, :num_classes].exp().round()[nonzero_mask]
    out_alpha_ref = ((n_out_ctx + 1) * n_out_X[:, num_classes:])[nonzero_mask]

    fig, axs = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle("Degree Distributions: Sampled vs Reference")

    def plot_hist(ax, sampled, ref, label):
        max_val = max(sampled.max().item(), ref.max().item())
        bins = np.logspace(0, np.log10(max_val) + 0.1, 50)
        counts_s, _ = np.histogram(sampled.detach().numpy(), bins=bins)
        counts_r, _ = np.histogram(ref.detach().numpy(), bins=bins)
        ax.scatter(bins[:-1], counts_s, alpha=0.5, s=10, label="Sampled")
        ax.scatter(bins[:-1], counts_r, alpha=0.5, s=10, label="Reference")
        ax.legend()
        ax.set_xlabel("Degree")
        ax.set_ylabel("Count")
        ax.set_title(label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    plot_hist(axs[0, 0], in_alpha_samp, in_alpha_ref, "In-degree (alpha)")
    plot_hist(axs[0, 1], out_alpha_samp, out_alpha_ref, "Out-degree (alpha)")
    plot_hist(axs[1, 0], in_beta_samp, in_beta_ref, "In-degree (beta)")
    plot_hist(axs[1, 1], out_beta_samp, out_beta_ref, "Out-degree (beta)")

    plt.tight_layout()
    return fig


def plot_class_heatmaps(
    generated_context: torch.Tensor,
    generated_samples: torch.Tensor,
    alpha_dequantized: torch.Tensor,
    classes: list[str],
    tau: int,
    direction: str,
    dpi: int = 100,
):
    """
    Generate heatmap plots for each class comparing generated vs true values.

    Args:
        generated_context: Context tensor
        generated_samples: Generated samples
        alpha_dequantized: Dequantized alpha values
        classes: List of class labels
        tau: Time window parameter
        direction: "in" or "out"
        dpi: Plot DPI

    Returns:
        List of (name, figure) tuples
    """
    num_classes = len(classes)
    gen_ctx = generated_context.detach().numpy()
    gen_samp = generated_samples.detach().numpy()

    if gen_ctx.ndim == 1:
        gen_ctx = gen_ctx.reshape(1, -1)
    if gen_samp.ndim == 1:
        gen_samp = gen_samp.reshape(1, -1)

    shift_ctx = 0 if direction == "in" else (gen_ctx.shape[1] - num_classes) // 2
    shift_gen = 0 if direction == "in" else gen_samp.shape[1] // 2

    valid_mask = np.ones(len(gen_ctx), dtype=bool)
    for i in range(2 ** (tau - 1) - 1):
        valid_mask &= gen_ctx[:, i] > -1

    bitstring_0 = format(0, f"0{tau - 1}b")
    bitstring_1 = format(2 ** (tau - 1) - 1, f"0{tau - 1}b")

    figures = []
    for class_idx, class_label in enumerate(classes):
        fig, axs = plt.subplots(
            num_classes,
            2 * num_classes,
            figsize=(3 * 2 * num_classes, 3 * num_classes),
            dpi=dpi,
        )
        fig.suptitle(f"Class '{class_label}' - {direction}")
        axs = axs.reshape(num_classes, 2 * num_classes)

        indices = (gen_ctx[:, class_idx] == 1) & valid_mask

        for i in range(num_classes):
            for j in range(num_classes):
                heatmap(
                    gen_ctx[:, num_classes + i + shift_ctx][indices],
                    gen_samp[:, j + shift_gen][indices],
                    plot_title="Generated",
                    x_label=rf"$k^{{{bitstring_1},{classes[i]},{direction}}}$",
                    y_label=rf"$k^{{{bitstring_0}1,{classes[j]},{direction}}}$",
                    save=False,
                    private=False,
                    dpi=dpi,
                    ax=axs[j, 2 * i],
                )
                heatmap(
                    gen_ctx[:, num_classes + i + shift_ctx][indices],
                    alpha_dequantized[:, j + shift_gen][indices],
                    plot_title="True",
                    x_label=rf"$k^{{{bitstring_1},{classes[i]},{direction}}}$",
                    y_label=rf"$k^{{{bitstring_0}1,{classes[j]},{direction}}}$",
                    save=False,
                    private=False,
                    dpi=dpi,
                    ax=axs[j, 2 * i + 1],
                )
                axs[j, 2 * i].sharey(axs[j, 2 * i + 1])

        figures.append((f"heatmap_{direction}_{class_label}", fig))

    return figures


def save_figure(fig, output_dir: str, name: str):
    """Save figure and close it."""
    filepath = os.path.join(output_dir, f"{name}.svg")
    fig.savefig(filepath, bbox_inches="tight")
    plt.close(fig)
    return filepath


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    """Run gamma degree model diagnostics."""
    tau = cfg.data.tau
    num_classes = cfg.data.num_classes
    classes = list(cfg.data.classes)
    dataset = cfg.data.name

    date = cfg.data.date_range[1]

    print(f"Gamma Degree Diagnosis: {dataset}")
    print(f"  tau={tau}, num_classes={num_classes}, date={date}")

    # Set up device
    device = get_device(cfg.device)
    print(f"  Using device: {device}")

    # Load data
    links_pivot_path, links_path = get_data_paths(cfg)
    wrapper = ETNSDataWrapper_parquet(links_pivot_path, links_path)
    n_alpha_beta, _ = wrapper.get_training_data_ETNs(date=date, return_links=True)
    print(f"  Loaded {len(n_alpha_beta)} nodes")

    X, context = prepare_data(n_alpha_beta, tau, num_classes)
    # Move data to device
    X = X.to(device)
    context = context.to(device)

    # Load model
    project_name = get_project_name(cfg)
    model, dequantizer, model_id, saved_cfg = load_nf_model(
        cfg, project_name, device=device
    )
    print(f"  Model: {model_id}")

    train_dataset, test_dataset = create_train_test_datasets(
        X, context, train_fraction=saved_cfg.train.train_fraction
    )

    # Output directory
    output_dir = f"{cfg.paths.diagnosis}/{dataset}"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Dequantizer output visualization (samples with zero context)
    print("\n1. Plotting dequantizer noise distribution...")
    fig, _ = plot_dequantizer_samples(
        dequantizer,
        saved_cfg.model.main_model.context_dimension,
        saved_cfg.model.main_model.input_dimension,
        tau,
        title=r"Dequantizer samples ($\vec{n} = 0$)",
    )
    save_figure(fig, output_dir, "dequantizer_samples")

    # 2. Generate samples from model for full dataset
    print("\n2. Generating samples for full dataset...")
    results = evaluate_model(model, dequantizer, X, context, num_classes)

    # 3. Context vs output heatmaps per class (generated vs true)
    print("\n3. Plotting context-output heatmaps by class...")
    for direction in ["in", "out"]:
        heatmaps = plot_class_heatmaps(
            results["generated_context"],
            results["generated_samples"],
            results["alpha_dequantized"],
            classes,
            tau,
            direction,
        )
        for name, fig in heatmaps:
            save_figure(fig, output_dir, name)

    # 4. New node degree distribution (nodes entering with zero history)
    print("\n4. Analyzing new node degree distribution...")
    fig = plot_beta_distribution(
        results["generated_context"],
        results["generated_samples"],
        results["alpha_dequantized"],
        num_classes,
    )
    save_figure(fig, output_dir, "beta_distribution")

    # 5. Overall degree distributions (sampled vs reference)
    print("\n5. Comparing degree distributions...")
    fig = plot_degree_distributions(X, context, tau, num_classes)
    save_figure(fig, output_dir, "degree_distributions")

    # 6. Train set: alpha-beta correlations and context relationships
    print("\n6. Evaluating train set correlations...")
    train_results = evaluate_model(
        model,
        dequantizer,
        train_dataset.tensors[0],
        train_dataset.tensors[1],
        num_classes,
    )

    heatmaps = plot_beta_heatmaps(
        train_results["generated_context"],
        train_results["generated_samples"],
        train_results["alpha_dequantized"],
        torch.arange(len(train_results["generated_context"])),
        tau=tau,
    )
    for name, fig in heatmaps:
        save_figure(fig, output_dir, f"train_{name}")

    print(f"\nDone. Outputs saved to {output_dir}/")


if __name__ == "__main__":
    main()
