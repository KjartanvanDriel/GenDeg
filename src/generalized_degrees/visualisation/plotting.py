"""
This file will contain plotting utilities.
"""

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import matplotlib.patheffects as pe
import matplotlib as mpl
from cmcrameri import cm

import torch


def loglog_distribution(
    x, weights=None, x_label="x", y_label="Frequency", title="Log-log distribution"
):
    """Plot the log-log distribution of the data using a scatter plot"""
    x = np.array(x)
    if weights is not None:
        weights = np.array(weights)[x > 0]
    x = x[x > 0]

    bins = np.logspace(np.log10(min(x) * 1 / 1.1), np.log10(max(x) * 1.1), 100)

    # Compute histogram with optional weights
    hist = np.histogram(x, bins=bins, weights=weights)

    # Extract counts and bin edges
    counts = hist[0]
    bin_edges = hist[1]

    # Compute complementary cumulative counts: sum - cumulative sum
    cum_counts = np.sum(counts) - np.cumsum(counts)

    # For plotting the density, we normalize by the bin width

    fig, ax = plt.subplots(figsize=(3, 3), dpi=160)

    # Plot the cumulative distribution (navy, left y-axis)
    ax.scatter(
        bin_edges[:-1], cum_counts, marker="o", s=1, color="navy", label="Cumulative"
    )
    ax.scatter(bin_edges[:-1], counts, color="crimson", s=1, label="Counts")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel(y_label)
    ax.set_xlabel(x_label)
    ax.tick_params(axis="y")
    # We make the marker size a bit larger in the legend
    ax.legend(markerscale=3)

    plt.title(title)
    fig.tight_layout()

    return fig, ax


def get_bins(data, use_log=False, num_bins=100):
    # use_log = True
    if use_log:
        bins = np.logspace(
            np.log10(min(data[data > 0])),
            np.log10(max(data)),
            num_bins,
        )
    else:
        bins = np.arange(min(data), max(data))
        bins = np.linspace(min(data), max(data), num_bins)
    return bins


def get_bounds(log_scale, bins):
    if log_scale:
        offset_log = (np.log(bins[-1]) - np.log(bins[0])) * 0.1
        log_bounds = [np.log(bins[0]) - offset_log, np.log(bins[-1]) + offset_log]
        bounds = [np.exp(log_bounds[0]), np.exp(log_bounds[1])]
    else:
        offset = (bins[-1] - bins[0]) * 0.1
        bounds = [bins[0] - offset, bins[-1] + offset]
    return bounds


def heatmap(
    x_data,
    y_data,
    weights=None,
    colormap=cm.batlow_r,
    save=True,
    private=False,
    path="plots/heatmap/",
    plot_title=None,
    description=None,
    x_label=None,
    y_label=None,
    log_scale_x=False,
    log_scale_y=False,
    log_scale_cbar=True,
    density_x=False,
    plot_size=(3, 3),
    dpi=200,
    filter=None,
    ax=None,
    num_bins=100,
    norm=None,
):
    # Set default values for optional parameters
    plot_title = plot_title or ""
    description = description or plot_title.replace(" ", "_")
    x_label = x_label or "X Axis"
    y_label = y_label or "Y Axis"
    """
    Visualizes a 2D histogram (heatmap) scatter plot for given x and y data, with optional log scaling.

    Arguments:
    x_data (array-like): X-axis data
    y_data (array-like): Y-axis data
    weights (array-like): Weights for each data point
    colormap (str): Matplotlib colormap
    save (bool): Save the plot to disk
    private (bool): Mask data below privacy threshold
    path (str): Path to save the plot
    plot_title (str): Title of the plot
    x_label (str): Label for the x-axis
    y_label (str): Label for the y-axis
    log_scale_x (bool): Use log scaling for x-axis
    log_scale_y (bool): Use log scaling for y-axis
    plot_size (tuple): Size of the plot in inches
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=plot_size, dpi=dpi)
    else:
        fig = ax.get_figure()

    # check if the data is a tensor and convert to numpy if so
    if isinstance(x_data, torch.Tensor):
        x_data = x_data.detach().numpy()
    if isinstance(y_data, torch.Tensor):
        y_data = y_data.detach().numpy()
    if isinstance(weights, torch.Tensor):
        weights = weights.detach().numpy()

    # Set plot titles and labels from parameters or arguments
    ax.set_title(plot_title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.tick_params(axis="both", which="major", labelsize=10)

    scatter = ax.scatter(
        [], [], s=1 * (100 / num_bins) ** 2, c="#672020", alpha=1, marker="s"
    )
    scatter.set_cmap(colormap)
    ax.plot(
        [],
        [],
        color="black",
        linewidth=1,
        path_effects=[pe.Stroke(linewidth=2, foreground="white"), pe.Normal()],
    )

    if log_scale_x:
        ax.set_xscale("log")
    if log_scale_y:
        ax.set_yscale("log")

    x_data_flat = np.array(x_data).flatten()
    y_data_flat = np.array(y_data).flatten()

    if filter is not None:
        y_data_flat = y_data_flat[filter(x_data_flat)]
        x_data_flat = x_data_flat[filter(x_data_flat)]

    # We get the indices that are inf or nan
    inf_indices = np.where(np.isinf(x_data_flat) | np.isinf(y_data_flat))
    # We remove the inf and nan values
    x_data_flat = np.delete(x_data_flat, inf_indices)
    y_data_flat = np.delete(y_data_flat, inf_indices)

    nan_indices = np.where(np.isnan(x_data_flat) | np.isnan(y_data_flat))
    x_data_flat = np.delete(x_data_flat, nan_indices)
    y_data_flat = np.delete(y_data_flat, nan_indices)

    # Define bins and bounds for the plot
    bins_x = get_bins(x_data_flat, log_scale_x, num_bins)
    bins_y = get_bins(y_data_flat, log_scale_y, num_bins)
    ax.set_xlim(get_bounds(log_scale_x, bins_x))
    ax.set_ylim(get_bounds(log_scale_y, bins_y))

    # Compute the 2D histogram and mask based on privacy threshold
    histogram, x_edges, y_edges = np.histogram2d(
        x_data_flat, y_data_flat, bins=[bins_x, bins_y], weights=weights
    )
    if density_x:
        bin_counts = np.sum(histogram, axis=1, keepdims=True)
        histogram = histogram / bin_counts / np.diff(y_edges)

    indices = np.where(histogram > (10 if private else 0))
    values = histogram[indices]
    locations = np.array([x_edges[indices[0]], y_edges[indices[1]]])

    # Adding color bar
    if values.size == 0:
        return
    if norm is None:
        if log_scale_cbar:
            norm = mcolors.Normalize(
                vmin=np.log10(values.min()), vmax=np.log10(values.max())
            )
        else:
            norm = mcolors.Normalize(vmin=values.min(), vmax=values.max())
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=colormap), ax=ax)
    cbar.set_label(
        f"$\\log_{{10}}$({('density' if density_x else 'counts')})"
        if log_scale_cbar
        else ("density" if density_x else "counts")
    )

    # Set scatter plot data
    scatter.set_offsets(np.c_[locations[0], locations[1]])
    if log_scale_cbar:
        scatter.set_array(norm(np.log10(values)))
    else:
        scatter.set_array(norm(values))

    fig.tight_layout()

    # Save or display plot
    if save:
        save_path = f"{path}/{plot_title.replace(' ', '_')}.png"
        fig.savefig(save_path)
    else:
        return fig, ax, cbar, norm

    return
