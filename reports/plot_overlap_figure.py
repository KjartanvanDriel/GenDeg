import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import torch
from cmcrameri import cm

from generalized_degrees.gamma_degree.model_manager import get_project_name
from generalized_degrees.network_generation.transition_network import get_slices


def get_modelId(project_name, folder, dataset):
    """Get the most recent run ID for a given project."""
    return (
        sorted(
            [
                f
                for f in os.listdir(f"output/{folder}/{dataset}")
                if f.startswith(project_name)
            ],
            key=lambda x: os.path.getctime(
                os.path.join(f"output/{folder}/{dataset}", x)
            ),
            reverse=True,
        )[0]
        .split("modelId=")[1]
        .split("_")[0]
    )


def plot_edge_jaccard_overlap(
    dataset="tgbl-flight",
    context_date_period=None,
    ax=None,
    color_reference=None,
    color_map_synthetic=None,
):
    """
    Plot edge Jaccard overlap similarities for different tau values.

    Parameters:
    -----------
    dataset : str
        Dataset name (e.g., "tgbl-flight")
    context_date_period : float, optional
        Context date period for the dataset
    """
    # Parameters for different tau values
    parameters = np.array([[2, 1], [3, 1]])  # tau, num_node_types
    tau_values = parameters[:, 0]
    num_node_types_values = parameters[:, 1]

    # Set up matplotlib parameters for publication-quality plots

    # Create figure and axis
    # Plot for each parameter combination
    for i, (tau_, num_node_types_) in enumerate(parameters):
        project_name = get_project_name(
            tau_,
            num_node_types_,
            dataset=dataset,
            context_date_period=context_date_period,
        )

        modelId = get_modelId(project_name, folder="jaccard_index", dataset=dataset)

        # Load Jaccard tensor data
        with open(
            f"output/jaccard_index/{dataset}/{project_name}_modelId={modelId}_r=0.pkl",
            "rb",
        ) as f:
            jaccard_tensor = pickle.load(f)

        # Extract edge Jaccard similarities
        jaccard_edge_ref = jaccard_tensor[:, 3]
        jaccard_edge_syn = jaccard_tensor[1:, 4]

        jaccard_edge_configuration = np.array(
            [1.0, 0.59405814, 0.44319044, 0.36108478, 0.30887894]
        )
        jaccard_edge_configuration = np.array(
            [1.0, 0.52135609, 0.37751493, 0.30197472, 0.25443636]
        )

        # Plot reference overlap (only once)
        if i == 0:
            ax.scatter(
                np.arange(len(jaccard_edge_ref)),
                jaccard_edge_ref,
                label=r"$|\varepsilon_0 \cap \varepsilon_t|/|\varepsilon_0|$",
                alpha=1,
                marker="*",
                color=color_reference,
                s=35,
            )
            # ax.scatter(
            #    np.arange(len(jaccard_edge_configuration)),
            #    jaccard_edge_configuration,
            #    label=r"$|\varepsilon_0 \cap \varepsilon_t|/|\varepsilon_0|$",
            #    alpha=1,
            #    marker="x",
            #    color="orange",
            #    s=35,
            # )

        # Plot synthetic overlap for each tau value
        ax.scatter(
            np.arange(len(jaccard_edge_syn)) + 1,
            jaccard_edge_syn,
            label=rf"$|\varepsilon_0 \cap\hat{{\varepsilon}}_t|/|\varepsilon_0|, \tau={tau_}$",
            alpha=1,
            marker="_",
            color=color_map_synthetic(0.6 + 0.1 * (tau_ - 3)),
            s=35,
        )

    # Customize the plot
    ax.set_xlabel(r"$t$")
    ax.set_xticks(np.arange(len(jaccard_edge_ref)))
    ax.margins(x=0.2, y=0.1)
    ax.set_ylim(-0.00, 1.15)

    # Create custom legend
    legend_elements = [
        plt.Line2D(
            [0], [0], marker="*", color=color_reference, linestyle="None", markersize=5
        ),
        plt.Line2D(
            [0],
            [0],
            marker="_",
            color=color_map_synthetic(0.6),
            linestyle="None",
            markersize=5,
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            linestyle="None",
            markersize=5,
        ),
    ] + [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color=color_map_synthetic(0.6 + 0.1 * (tau_ - 3)),
            linestyle="None",
            markersize=5,
        )
        for tau_ in tau_values
    ]

    legend_labels = [
        r"$|\mathcal{E}_0 \cap \mathcal{E}_t|/|\mathcal{E}_0|$",
        r"$|\mathcal{E}_0 \cap \hat{\mathcal{E}}_t|/|\mathcal{E}_0|$",
        " ",
    ] + [rf"$\tau={tau - 1}$" for tau in tau_values]

    ax.legend(
        legend_elements,
        legend_labels,
        loc="upper right",
        framealpha=1,
        fontsize=8,
        ncol=2,
    )

    return fig, ax


def plot_edge_jaccard_prediction(
    dataset="tgbl-flight",
    context_date_period=None,
    ax=None,
    color_reference=None,
    color_map_synthetic=None,
):
    """
    Plot edge Jaccard overlap similarities for different tau values.

    Parameters:
    -----------
    dataset : str
        Dataset name (e.g., "tgbl-flight")
    context_date_period : float, optional
        Context date period for the dataset
    """
    # Parameters for different tau values
    parameters = np.array([[2, 1], [3, 1]])  # tau, num_node_types
    tau_values = parameters[:, 0]
    num_node_types_values = parameters[:, 1]

    # Set up matplotlib parameters for publication-quality plots

    # Create figure and axis
    # Plot for each parameter combination
    for i, (tau_, num_node_types_) in enumerate(parameters):
        project_name = get_project_name(
            tau_,
            num_node_types_,
            dataset=dataset,
            context_date_period=context_date_period,
        )

        modelId = get_modelId(project_name, folder="jaccard_index", dataset=dataset)

        # Load Jaccard tensor data
        with open(
            f"output/jaccard_index/{dataset}/{project_name}_modelId={modelId}_r=0.pkl",
            "rb",
        ) as f:
            jaccard_tensor = pickle.load(f)

        # Extract edge Jaccard similarities
        jaccard_edge_ref = jaccard_tensor[:, 3]
        jaccard_edge_prediction = jaccard_tensor[1:, 5]

        jaccard_edge_configuration = np.array(
            [1.0, 0.59405814, 0.44319044, 0.36108478, 0.30887894]
        )
        jaccard_edge_configuration = np.array(
            [1.0, 0.52135609, 0.37751493, 0.30197472, 0.25443636]
        )

        # Plot reference overlap (only once)
        if i == 0:
            ax.scatter(
                np.arange(len(jaccard_edge_ref)),
                jaccard_edge_ref,
                label=r"$|\varepsilon_0 \cap \varepsilon_t|/|\varepsilon_0|$",
                alpha=1,
                marker="*",
                color=color_reference,
                s=35,
            )
            # ax.scatter(
            #    np.arange(len(jaccard_edge_prediction)),
            #    jaccard_edge_prediction,
            #    label=r"$|\varepsilon_t \cap \hat{{\varepsilon}}_t|/|\varepsilon_0|$",
            #    alpha=1,
            #    marker="x",
            #    color="orange",
            #    s=35,
            # )

        # Plot synthetic overlap for each tau value
        ax.scatter(
            np.arange(len(jaccard_edge_prediction)) + 1,
            jaccard_edge_prediction,
            label=rf"$|\varepsilon_0 \cap\hat{{\varepsilon}}_t|/|\varepsilon_0|, \tau={tau_}$",
            alpha=1,
            marker="_",
            color=color_map_synthetic(0.6 + 0.1 * (tau_ - 3)),
            s=35,
        )

    # Customize the plot
    ax.set_xlabel(r"$t$")
    ax.set_xticks(np.arange(len(jaccard_edge_ref)))
    ax.margins(x=0.2, y=0.1)
    ax.set_ylim(-0.00, 1.15)

    # Create custom legend
    legend_elements = [
        plt.Line2D(
            [0], [0], marker="*", color=color_reference, linestyle="None", markersize=5
        ),
        plt.Line2D(
            [0],
            [0],
            marker="_",
            color=color_map_synthetic(0.6),
            linestyle="None",
            markersize=5,
        ),
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            linestyle="None",
            markersize=5,
        ),
    ] + [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color=color_map_synthetic(0.6 + 0.1 * (tau_ - 3)),
            linestyle="None",
            markersize=5,
        )
        for tau_ in tau_values
    ]

    legend_labels = [
        r"$|\mathcal{E}_0 \cap \mathcal{E}_t|/|\mathcal{E}_0|$",
        r"$|\mathcal{E}_0 \cap \hat{\mathcal{E}}_t|/|\mathcal{E}_0|$",
        " ",
    ] + [rf"$\tau={tau - 1}$" for tau in tau_values]

    # ax.legend(
    #    legend_elements,
    #    legend_labels,
    #    loc="upper right",
    #    framealpha=1,
    #    fontsize=8,
    #    ncol=2,
    # )

    return fig, ax


def setup_matplotlib():
    plt.rcParams.update(
        {
            "figure.figsize": (5.5 / 3, 5.5 / 3),  # (width, height) in inches
            "figure.dpi": 300,  # High-resolution
            "savefig.dpi": 300,  # Save high-res images
            "font.size": 8,  # Base font size
            "axes.labelsize": 8,  # Axes labels
            "axes.titlesize": 8,  # Title
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "lines.linewidth": 1,  # Line thickness
            "lines.markersize": 4,
            # "axes.linewidth": 0.8,  # Axis spine width
            "xtick.direction": "in",  # Ticks pointing inward
            "ytick.direction": "in",
            "pdf.fonttype": 42,  # Embed fonts for Illustrator/LaTeX compatibility
            "ps.fonttype": 42,
            "text.latex.preamble": r"\usepackage{amsmath,amssymb}",
        }
    )


if __name__ == "__main__":
    # Example usage for edge Jaccard overlap
    setup_matplotlib()

    color_reference = cm.tokyo(0.1)

    color_map_synthetic = cm.batlow
    color_synthetic = color_map_synthetic(0.6)
    color_synthetic_realised = color_map_synthetic(0.99)

    fig, (ax_ec_overlap, ax_ec_prediction) = plt.subplots(
        1, 2, figsize=(5.5 / 2 * 3, 5.5 / 2), dpi=300
    )

    plot_edge_jaccard_overlap(
        dataset="tgbl-flight",
        ax=ax_ec_overlap,
        color_reference=color_reference,
        color_map_synthetic=color_map_synthetic,
    )

    plot_edge_jaccard_prediction(
        dataset="tgbl-flight",
        ax=ax_ec_prediction,
        color_reference=color_reference,
        color_map_synthetic=color_map_synthetic,
    )

    # Save the plot
    # os.makedirs("wfolder", exist_ok=True)
    # plt.savefig("wfolder/edge_jaccard_overlap.pdf", bbox_inches="tight")
    # plt.show()

    # Example usage for death rates

    ax_ec_overlap.set_xlabel("")
    ax_ec_overlap.set_xticklabels([])
    ax_ec_overlap.set_ylabel("overlap", fontsize=8)
    ax_ec_overlap.legend().remove()

    # Add subplot labels using zip
    axes = [
        ax_ec_overlap,
        ax_ec_prediction,
    ]
    labels = ["A", "B"]

    for ax, label in zip(axes, labels):
        ax.text(
            -0.05,
            1.08,
            label,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            fontweight="bold",
        )
        ax.tick_params(axis="both", which="major", labelsize=6)
        # ax.grid(True, which="major", linestyle="--", alpha=0.3)

    ax_ec_overlap.set_title("Overlap", fontweight="bold", fontsize=10)
    ax_ec_prediction.set_title("Prediction", fontweight="bold", fontsize=10)

    # Add vertical text labels for tgbl-flight and Flight datasets
    ax_ec_overlap.text(
        -0.5,
        0.5,
        "tgbl-flight",
        rotation=90,
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
        transform=ax_ec_overlap.transAxes,
    )

    # Move legends to bottom for each subplot
    for i, ax in enumerate(axes):
        # Get the current legend
        old_legend = ax.get_legend()
        if old_legend is not None:
            # Remove current legend
            old_legend.remove()
            # Add legend at bottom
            ax.legend(
                old_legend.legend_handles,
                [t.get_text() for t in old_legend.get_texts()],
                loc="upper center",
                bbox_to_anchor=(0.5, -0.35),
                framealpha=1.0,
                fontsize=8,
                ncol=2 if i == 3 else 1,
                columnspacing=0.3,
            )
    plt.tight_layout()

    # save the figure
    os.makedirs("output/figures", exist_ok=True)
    plt.savefig("output/figures/overlap_figure.pdf", bbox_inches="tight")

    plt.show()
