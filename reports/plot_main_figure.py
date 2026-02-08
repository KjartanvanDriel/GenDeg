import os
import pickle

import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
from cmcrameri import cm
from omegaconf import DictConfig

from generalized_degrees.config.paths import get_latest_modelId, get_project_name
from generalized_degrees.network_generation.transition_network import get_slices


def plot_edge_jaccard_overlap(
    cfg: DictConfig,
    dataset=None,
    parameters=None,
    ax=None,
    color_reference=None,
    color_map_synthetic=None,
):
    """
    Plot edge Jaccard overlap similarities for different tau values.

    Parameters:
    -----------
    dataset : str
        Dataset name ("tgbl-flight")
    """
    # Parameters for different tau values

    if dataset is None:
        dataset = cfg.data.name
    if parameters is None:
        parameters = np.array([[cfg.data.tau, cfg.data.num_classes]])

    tau_values = parameters[:, 0]
    num_node_types_values = parameters[:, 1]

    # Set up matplotlib parameters for publication-quality plots

    # Create figure and axis
    # Plot for each parameter combination
    for i, (tau_, num_node_types_) in enumerate(parameters):
        project_name = get_project_name(
            dataset=dataset,
            tau=tau_,
            num_classes=num_node_types_,
        )

        modelId = get_latest_modelId(project_name, folder=str(cfg.paths.jaccard_index))

        # Load Jaccard tensor data
        with open(
            f"{cfg.paths.jaccard_index}/{project_name}_modelId={modelId}_r=0.pkl",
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

    return ax


def plot_keeps(
    X,
    kept,
    ax,
    label="",
    use_X=True,
    color=None,
    marker="o",
    degree_label="",
    tau=3,
    num_classes=1,
    node_type=0,
    direction="in",
    return_date=False,
):
    """
    Plot death rates (survival probability) as a function of degree.

    Parameters:
    -----------
    X : numpy.ndarray or tuple
        Node features or tuple of (in_degree_prev, out_degree_prev)
    kept : numpy.ndarray
        Boolean array indicating which nodes survived
    axs : matplotlib.axes.Axes
        Array of axes for plotting
    label : str
        Label for the plot
    use_X : bool
        Whether X contains node features (True) or degree arrays (False)
    color : str
        Color for the plot
    marker : str
        Marker style
    degree_label : str
        Label for degree axis
    tau : int
        Time window parameter
    num_classes : int
        Number of node types
    return_date : bool
        Whether date information is included in X
    """
    if use_X:
        kept = kept[: X.shape[0]]
        (
            X_date,
            X_node_types,
            X_in_prev,
            X_in_now,
            X_in_now_beta,
            X_in_now_alpha,
            X_out_prev,
            X_out_now,
            X_out_now_beta,
            X_out_now_alpha,
        ) = get_slices(X, tau, num_classes, return_date)
        X_in_prev = np.exp(X_in_prev) - 1
        X_out_prev = np.exp(X_out_prev) - 1
    else:
        X_in_prev, X_out_prev = X
        kept = kept[: X_in_prev.shape[0]]

    edge_type = 2 ** (tau - 2) - 1
    num_bins = 20
    bins = np.logspace(0, 3, num_bins)
    # For each node type
    if direction == "in":
        # In-degree analysis
        digitized_in = np.minimum(
            np.digitize(X_in_prev[:, edge_type * num_classes + node_type] + 1, bins)
            - 1,
            num_bins - 2,
        )
        alive_in = np.zeros(len(bins) - 1)
        total_in = np.zeros(len(bins) - 1)

        np.add.at(alive_in, digitized_in, ~kept)
        np.add.at(total_in, digitized_in, 1)

        ax.scatter(
            bins[:-1],
            alive_in / total_in,
            alpha=0.9,
            s=10,
            label=label,
            color=color,
            marker=marker,
        )

    elif direction == "out":
        # Out-degree analysis
        digitized_out = np.minimum(
            np.digitize(X_out_prev[:, edge_type * num_classes + node_type] + 1, bins)
            - 1,
            num_bins - 2,
        )

        alive_out = np.zeros(len(bins) - 1)
        total_out = np.zeros(len(bins) - 1)

        np.add.at(alive_out, digitized_out, ~kept)
        np.add.at(total_out, digitized_out, 1)

        ax.scatter(
            bins[:-1],
            alive_out / total_out,
            alpha=0.9,
            s=10,
            label=label,
            color=color,
            marker=marker,
        )
    ax.margins(x=0.1, y=0.1)
    ax.set_xlabel(rf"$d^{{\text{{{direction}}},{degree_label}}}+1$")


def plot_death_rate_figure(
    cfg: DictConfig,
    dataset="tgbl-flight",
    num_classes=1,
    tau=3,
    node_type=0,
    direction="in",
    ax=None,
    color_reference=None,
    color_synthetic=None,
):
    """
    Plot death rates comparing reference and synthetic data.

    Parameters:
    -----------
    dataset : str
        Dataset name ("tgbl-flight")
    num_classes : int
        Number of node types
    tau : int
        Time window parameter
    """

    # Load data from pickle file using project_name (includes tau)
    project_name = get_project_name(
        dataset=dataset,
        tau=tau,
        num_classes=num_classes,
    )
    data_path = f"{cfg.paths.death_rates}/death_rates_{project_name}.pkl"
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data file not found: {data_path}. Please run the notebook first to generate the data."
        )

    with open(data_path, "rb") as f:
        data_dict = pickle.load(f)

    # Extract data
    in_degree_prev = data_dict["in_degree_prev"]
    out_degree_prev = data_dict["out_degree_prev"]
    kept_reference = data_dict["kept_reference"]
    X_t = torch.tensor(data_dict["X_t"])
    kept_t = torch.tensor(data_dict["kept_t"])

    # Define colors
    if color_reference is None or color_synthetic is None:
        raise ValueError("color_reference and color_synthetic must be provided")

    if direction == "in":
        X = in_degree_prev
        kept = kept_reference
    elif direction == "out":
        X = out_degree_prev
        kept = kept_reference
    # Plot reference data
    plot_keeps(
        (in_degree_prev, out_degree_prev),
        kept_reference,
        ax,
        label="Data",
        use_X=False,
        color=color_reference,
        marker="*",
        degree_label="10",
        tau=tau,
        num_classes=num_classes,
        return_date=False,
        direction=direction,
    )

    # Plot synthetic data
    # Determine return_date based on dataset
    plot_keeps(
        X_t,
        kept_t,
        ax,
        label=r"$\gamma$-deg",
        color=color_synthetic,
        marker="^",
        degree_label="10",
        tau=tau,
        num_classes=num_classes,
        direction=direction,
    )
    ax.legend(framealpha=1.0, fontsize=8, loc="upper right")
    ax.set_xscale("log")
    ax.set_yscale("log")

    return ax


def plot_single_degree_distribution(
    degree_data_ref,
    degree_data_syn,
    degree_data_syn_proposed,
    node_type,
    edge_type,
    num_classes,
    tau,
    ax,
    degree_type="in",
    show_proposed=True,
    color_reference=None,
    color_synthetic=None,
    color_synthetic_realised=None,
):
    """
    Plot a single degree distribution for a specific node type and edge type.

    Parameters:
    -----------
    degree_data_ref : numpy.ndarray
        Reference degree data
    degree_data_syn : numpy.ndarray
        Synthetic degree data
    degree_data_syn_proposed : numpy.ndarray
        Proposed synthetic degree data
    node_type : int
        Node type index
    edge_type : int
        Edge type index
    num_classes : int
        Number of node types
    tau : int
        Time window parameter
    ax : matplotlib.axes.Axes
        Axis to plot on
    degree_type : str
        "in" or "out" degree
    show_proposed : bool
        Whether to show proposed synthetic data
    """
    # Extract degree data for this specific type
    degree_r = degree_data_ref[:, edge_type * num_classes + node_type].round()
    degree_s = degree_data_syn[:, edge_type * num_classes + node_type].round()

    # Create logarithmic bins
    bins = np.logspace(
        0,
        np.log10(degree_r.max() + 1) + 0.1,
        20,
    )

    # Calculate histograms
    hist_ref, _ = np.histogram(degree_r + 1, bins=bins)
    hist_syn, _ = np.histogram(degree_s + 1, bins=bins)

    # Plot reference data
    ax.scatter(
        bins[:-1],
        hist_ref,
        label="Data",
        alpha=0.9,
        marker="*",
        color=color_reference,
    )

    # Plot proposed synthetic data (only for even edge types and if requested)
    if show_proposed and edge_type % 2 == 0:
        i = edge_type // 2
        hist_syn_proposed, _ = np.histogram(
            degree_data_syn_proposed[:, i * num_classes + node_type].round() + 1,
            bins=bins,
        )
        ax.scatter(
            bins[:-1],
            hist_syn_proposed,
            label=r"$\gamma$-deg Proposed",
            alpha=0.7,
            marker="^",
            color=color_synthetic,
        )

    # Plot realised synthetic data
    ax.scatter(
        bins[:-1],
        hist_syn,
        label=r"$\gamma$-deg Realised",
        alpha=0.7,
        marker="v",
        color=color_synthetic_realised,
    )

    # Set labels and scales
    pattern = format(edge_type + 1, f"0{tau - 1}b")
    ax.set_xlabel(f"$d^{{\\text{{{degree_type}}},{pattern}}}+1$")
    ax.set_xscale("log")
    ax.set_yscale("log")

    # Add legend only to first subplot
    if edge_type // 2 == 0:
        ax.legend(framealpha=1, fontsize=8, loc="upper right")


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


def plot_linking_figure(
    cfg: DictConfig,
    tau,
    num_classes,
    node_type,
    edge_type,
    dataset="tgbl-flight",
    ax=None,
    direction="in",
    color_reference=None,
    color_synthetic=None,
    color_synthetic_realised=None,
):
    project_name = get_project_name(
        dataset=dataset,
        tau=tau,
        num_classes=num_classes,
    )
    data_path = (
        f"{cfg.paths.degree_distributions}/{project_name}_degree_distributions.pkl"
    )

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data file not found: {data_path}. Please run the notebook first to generate the data."
        )

    with open(data_path, "rb") as f:
        degree_data = pickle.load(f)

    # Extract data
    in_degree_reference = degree_data["in_degree_reference"]
    out_degree_reference = degree_data["out_degree_reference"]
    in_degree_synthetic = degree_data["in_degree_synthetic"]
    out_degree_synthetic = degree_data["out_degree_synthetic"]
    in_degree_synthetic_proposed = degree_data["in_degree_synthetic_proposed"]
    out_degree_synthetic_proposed = degree_data["out_degree_synthetic_proposed"]

    plot_single_degree_distribution(
        in_degree_reference if direction == "in" else out_degree_reference,
        in_degree_synthetic if direction == "in" else out_degree_synthetic,
        (
            in_degree_synthetic_proposed
            if direction == "in"
            else out_degree_synthetic_proposed
        ),
        node_type,
        edge_type,
        num_classes,
        tau,
        ax,
        degree_type=direction,
        show_proposed=True,
        color_reference=color_reference,
        color_synthetic=color_synthetic,
        color_synthetic_realised=color_synthetic_realised,
    )


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def plot_main_figure(cfg: DictConfig):
    """
    We use the cfg config mostly for the paths.
    The parameters will be set here specifically for this plot.
    """

    setup_matplotlib()

    color_reference = cm.tokyo(0.1)

    color_map_synthetic = cm.batlow
    color_synthetic = color_map_synthetic(0.6)
    color_synthetic_realised = color_map_synthetic(0.99)

    (
        fig,
        (ax_fl_overlap, ax_fl_linking, ax_fl_death),
    ) = plt.subplots(1, 3, figsize=(5.5, 5.5 / 3 * 1.5), dpi=300)

    parameters = np.array([[2, 1], [3, 1]])  # , [4, 1]])

    plot_edge_jaccard_overlap(
        cfg=cfg,
        dataset="tgbl-flight",
        parameters=parameters,
        ax=ax_fl_overlap,
        color_reference=color_reference,
        color_map_synthetic=color_map_synthetic,
    )

    # Example usage for death rates
    try:
        plot_death_rate_figure(
            cfg=cfg,
            dataset="tgbl-flight",
            num_classes=1,
            tau=3,
            ax=ax_fl_death,
            direction="in",
            color_reference=color_reference,
            color_synthetic=color_synthetic,
        )
    except FileNotFoundError as e:
        raise
    # Example usage for degree distributions

    try:
        plot_linking_figure(
            cfg=cfg,
            tau=3,
            num_classes=1,
            node_type=0,
            edge_type=0,
            dataset="tgbl-flight",
            ax=ax_fl_linking,
            direction="out",
            color_reference=color_reference,
            color_synthetic=color_synthetic,
            color_synthetic_realised=color_synthetic_realised,
        )
    except FileNotFoundError as e:
        raise

    ax_fl_overlap.set_ylabel("overlap", fontsize=8)

    ax_fl_linking.margins(x=0.1, y=0.1)
    ax_fl_linking.set_ylabel("counts", fontsize=8)

    ax_fl_death.margins(x=0.1, y=0.1)
    ax_fl_death.set_ylabel("exit rate", fontsize=8)

    # Add subplot labels using zip
    axes = [
        ax_fl_overlap,
        ax_fl_linking,
        ax_fl_death,
    ]
    labels = ["A", "B", "C"]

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

    ax_fl_overlap.set_title("Overlap", fontweight="bold", fontsize=10)
    ax_fl_linking.set_title("New nodes", fontweight="bold", fontsize=10)
    ax_fl_death.set_title("Exit rate", fontweight="bold", fontsize=10)

    # Add vertical text label for tgbl-flight dataset
    ax_fl_overlap.text(
        -0.5,
        0.5,
        "tgbl-flight",
        rotation=90,
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=10,
        transform=ax_fl_overlap.transAxes,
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
                ncol=2 if i == 0 else 1,
                columnspacing=0.3,
            )
    plt.tight_layout()

    # save the figure
    folder = f"{cfg.paths.paper_figures}"
    os.makedirs(folder, exist_ok=True)
    plt.savefig(f"{folder}/main_figure.pdf", bbox_inches="tight")
    plt.savefig(f"{folder}/main_figure.svg", bbox_inches="tight")


if __name__ == "__main__":
    plot_main_figure()
