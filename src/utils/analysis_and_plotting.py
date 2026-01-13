import os
import numpy as np
import matplotlib.pyplot as plt

from mlproj_manager.util import access_dict

COLOR_DICT = {  # colorblind friendly according to nature
    "black":            "#000000",
    "orange":           "#e69f00",
    "light_orange":     "#f9e7bf",
    "sky_blue":         "#56b4e9",
    "light_sky_blue":   "#b3e2f9",
    "blue_green":       "#009e73",
    "light_blue_green": "#90e0d3",
    "yellow":           "#f0e442",
    "blue":             "#0072b2",
    "light_blue":       "#8ab6d6",
    "vermilion":        "#d55e00",
    "light_vermilion":  "#eaa892",
    "pale_violet":      "#cc79a7",
    "gray":             "#808080",
    "light_gray":       "#d3d3d3"
}


def aggregate_over_bins(np_array: np.ndarray, bin_size: int, agg_func: str = "mean"):
    """
    Splits 1D-arrays into bins and aggregates over them. The array size must be divisible by bin_size.

    arguments:
        np_array (np.ndarray): 1D-array to aggregate over
        bin_size (int): size of the bins
        agg_func (str): name of aggregation function in ["mean", "max", "median", "min"]

    returns:
        1D array of size (np_array.size // bin_size)
    """

    if bin_size == 1:
        return np_array
    if (np_array.size % bin_size) != 0:
        raise ValueError(f"Size of np_array ({np_array.size}) is not divisible by bin_size ({bin_size}).")
    assert agg_func in ["mean", "max", "median", "min"]

    agg_func_dict = {"mean": np.average, "max": np.max, "min": np.min, "median": np.median}

    num_bins = np_array.size // bin_size
    reshaped_array = np_array.reshape(num_bins, bin_size)

    return agg_func_dict[agg_func](reshaped_array, axis=1)


def aggregate_over_irregular_bins(np_array, steps, bin_size=4000):
    """
    Compute average of np_array in bins of specified step size.

    Parameters:
    np_array (np.array): Array of accuracy values
    steps (np.array): Array of training steps
    bin_size (int): Size of each bin (default: 4000)

    Returns:
    np.array: Array of average accuracies for each bin (zero for empty bins)
    """
    # Create bin edges starting from 0
    max_step = np.max(steps)
    bin_edges = np.arange(0, max_step + bin_size, bin_size)

    # Assign each step to a bin
    bin_indices = np.digitize(steps, bin_edges)

    # Calculate number of bins
    num_bins = len(bin_edges) - 1

    # Initialize result array with zeros
    bin_averages = np.zeros(num_bins)

    # Calculate average for each bin
    for i in range(1, len(bin_edges)):
        mask = bin_indices == i
        if np.any(mask):
            bin_averages[i - 1] = np.sum(np_array[mask]) / bin_size
        # Empty bins remain 0 (already initialized)

    return bin_averages, bin_edges


def plot_results(results_data: dict, plot_parameters: dict, plot_dir: str, measurement_name: str,
                 save_plots: bool = True, plot_name_prefix: str = "", verbose: bool = True):
    """ Plots the data in results_data accoring to the parameters in plot_parameters """

    os.makedirs(plot_dir, exist_ok=True)

    color_order = access_dict(plot_parameters, "color_order", list(COLOR_DICT.keys()), list)
    alpha = access_dict(plot_parameters, "alpha", 0.1, float)
    x_label = access_dict(plot_parameters, "x_label", "Permutation Number", str)
    y_label = measurement_name if "y_label" not in plot_parameters.keys() else plot_parameters["y_label"]
    labels = access_dict(plot_parameters, "labels", list(results_data.keys()), list)
    linestyles = access_dict(plot_parameters, "linestyles", ["-"] * len(results_data), list)
    ylim = access_dict(plot_parameters, "ylim", None)
    yticks = access_dict(plot_parameters, "yticks", None)
    xlim = access_dict(plot_parameters, "xlim", None)
    xticks = access_dict(plot_parameters, "xticks", None)
    log_y_scale = access_dict(plot_parameters, "log_y_scale", False, val_type=bool)
    visible_grid = access_dict(plot_parameters, "visible_grid", default=True, val_type=bool)

    for i, (pc, temp_results) in enumerate(results_data.items()):

        average = np.mean(temp_results, axis=0)
        num_samples = temp_results.shape[0]
        if num_samples == 1:
            ste = np.zeros_like(average)
        else:
            ste = np.std(temp_results, axis=0, ddof=1) / np.sqrt(num_samples)
        if verbose:
            print(f"\t{pc}\n\tNumber of samples: {num_samples}")
            print(f"\tMax: {np.max(average):.5f}\n\tMin: {np.min(average):.5f}")
            print(f"\tMean: {average}")
        if num_samples < 15 and "_temp" not in measurement_name:
            measurement_name += "_temp"

        x_axis = np.arange(average.size)
        # print last average with standard error
        print(pc)
        print(f"\tFinal {measurement_name}: {average[-1]:.5f} ± {ste[-1]:.5f}\n")
        plt.plot(x_axis, average, label=labels[i], color=COLOR_DICT[color_order[i]], linestyle=linestyles[i])
        plt.fill_between(x_axis, average - ste, average + ste, color=COLOR_DICT[color_order[i]], alpha=alpha)

    plt.ylabel(y_label)
    plt.xlabel(x_label)
    plt.legend()
    plt.grid(visible=visible_grid, axis="y")
    if log_y_scale:
        plt.yscale("log")
    if ylim is not None:
        plt.ylim(ylim)
    if xlim is not None:
        plt.xlim(xlim)
    if yticks is not None:
        plt.yticks(yticks)
    if xticks is not None:
        plt.xticks(xticks)

    if save_plots:
        plot_path = os.path.join(plot_dir, f"{plot_name_prefix}_{measurement_name}.svg")
        plt.savefig(plot_path, dpi=200)
    else:
        plt.show()
    plt.close()


def plot_avg_with_shaded_region(results_data: dict = None, results_avg: dict = None, results_low: dict = None,
                                results_high: dict = None, x_axis: dict = None, plot_parameters: dict = None,
                                plot_dir: str = "", measurement_name: str = "", save_plots: bool = True,
                                plot_name_prefix: str = "", num_samples: int = None):
    """ Plots the data in results_data accoring to the parameters in plot_parameters """
    assert (results_data is not None) or ((results_avg is not None) and (results_low is not None) and (results_high is not None))
    os.makedirs(plot_dir, exist_ok=True)

    color_order = access_dict(plot_parameters, "color_order", list(COLOR_DICT.keys()), list)
    alpha = access_dict(plot_parameters, "alpha", 0.1, float)
    x_label = access_dict(plot_parameters, "x_label", "Permutation Number", str)
    y_label = measurement_name if "y_label" not in plot_parameters.keys() else plot_parameters["y_label"]
    default_labels = results_data.keys() if results_data is not None else results_avg.keys()
    labels = access_dict(plot_parameters, "labels", list(default_labels), list)
    default_linestyles = ["-"] * len(results_data) if results_data is not None else ["-"] * len(results_avg)
    linestyles = access_dict(plot_parameters, "linestyles", default_linestyles, list)
    ylim = access_dict(plot_parameters, "ylim", None)
    yticks = access_dict(plot_parameters, "yticks", None)
    xlim = access_dict(plot_parameters, "xlim", None)
    figsize = access_dict(plot_parameters, "figsize", plt.rcParamsDefault["figure.figsize"], list)     # (width, height)
    visible_grid = access_dict(plot_parameters, "visible_grid", default=True, val_type=bool)
    plt.rcParams["figure.figsize"] = tuple(figsize)

    results_dict = results_data if results_data is not None else results_avg
    for i, (pc, temp_results) in enumerate(results_dict.items()):
        if results_data is not None:
            temp_average = np.mean(temp_results, axis=0)
            num_samples = temp_results.shape[0]
            ste = np.std(temp_results, axis=0, ddof=1) / np.sqrt(num_samples)
            temp_low, temp_high = temp_average - ste, temp_average + ste
        else:
            temp_average, temp_low, temp_high = results_avg[pc], results_low[pc], results_high[pc]

        temp_x_axis = np.arange(temp_average.size) if x_axis is None else x_axis[pc]
        print(f"\t{pc}\n\tNumber of samples: {num_samples}")
        print(f"\tMax: {np.max(temp_average):.5f}\n\tMin: {np.min(temp_average):.5f}")

        plt.plot(temp_x_axis, temp_average, label=labels[i], color=COLOR_DICT[color_order[i]], linestyle=linestyles[i])
        plt.fill_between(temp_x_axis, temp_low, temp_high, color=COLOR_DICT[color_order[i]], alpha=alpha)

    plt.ylabel(y_label)
    plt.xlabel(x_label)
    plt.legend()
    plt.grid(visible=visible_grid, axis="y")

    if ylim is not None:
        plt.ylim(ylim)
    if xlim is not None:
        plt.xlim(xlim)
    if yticks is not None:
        plt.yticks(yticks)
    if save_plots:
        plot_path = os.path.join(plot_dir, f"{plot_name_prefix}_{measurement_name}.svg")
        plt.savefig(plot_path, dpi=200)
    else:
        plt.show()
    plt.close()


def plot_heatmap(accuracy_matrix: np.ndarray, row_labels: list, col_labels: list,
                 heatmap_parameters: dict = None, plot_dir: str = "",
                 save_plots: bool = True, plot_name_prefix: str = "heatmap"):
    """
    Creates a heatmap plot from a matrix with specified row and column labels.

    Arguments:
        accuracy_matrix: 2D numpy array with values to plot
        row_labels: list of labels for rows (y-axis)
        col_labels: list of labels for columns (x-axis)
        heatmap_parameters: dictionary with optional parameters:
            - figsize: tuple (width, height), default (10, 6)
            - cmap: colormap name, default "RdBu_r"
            - show_values: whether to show values in cells, default True
            - value_format: format string for values, default ".2f"
            - xlabel: x-axis label, default ""
            - ylabel: y-axis label, default ""
            - title: plot title, default ""
            - cbar_label: colorbar label, default ""
            - font_size: font size for cell values, default 10
            - vmin: minimum value for colorbar, default None (auto)
            - vmax: maximum value for colorbar, default None (auto)
            - rotation: rotation angle for x-axis labels, default 45
        plot_dir: directory to save the plot
        save_plots: whether to save or display the plot
        plot_name_prefix: prefix for the saved plot filename

    Returns:
        None, but creates and saves/displays a heatmap plot
    """

    if heatmap_parameters is None:
        heatmap_parameters = {}

    # Extract optional parameters with defaults
    figsize = access_dict(heatmap_parameters, "figsize", (10, 6), tuple)
    cmap_name = access_dict(heatmap_parameters, "cmap", "RdBu_r", str)
    show_values = access_dict(heatmap_parameters, "show_values", True, bool)
    value_format = access_dict(heatmap_parameters, "value_format", ".2f", str)
    xlabel = access_dict(heatmap_parameters, "xlabel", "", str)
    ylabel = access_dict(heatmap_parameters, "ylabel", "", str)
    title = access_dict(heatmap_parameters, "title", "", str)
    cbar_label = access_dict(heatmap_parameters, "cbar_label", "", str)
    font_size = access_dict(heatmap_parameters, "font_size", 10, int)
    vmin = access_dict(heatmap_parameters, "vmin", None)
    vmax = access_dict(heatmap_parameters, "vmax", None)
    rotation = access_dict(heatmap_parameters, "rotation", 45, int)

    # Verify dimensions
    n_rows, n_cols = accuracy_matrix.shape
    if len(row_labels) != n_rows:
        raise ValueError(f"Number of row labels ({len(row_labels)}) does not match matrix rows ({n_rows})")
    if len(col_labels) != n_cols:
        raise ValueError(f"Number of column labels ({len(col_labels)}) does not match matrix columns ({n_cols})")

    # Create figure
    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    im = ax.imshow(accuracy_matrix, cmap=cmap_name, aspect='auto', vmin=vmin, vmax=vmax)

    # Set ticks and labels
    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(col_labels, rotation=rotation, ha='right')
    ax.set_yticklabels(row_labels)

    # Add labels and title
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    if cbar_label:
        cbar.set_label(cbar_label, rotation=270, labelpad=20)

    # Add text annotations with values
    if show_values:
        for i in range(n_rows):
            for j in range(n_cols):
                text = ax.text(j, i, f"{accuracy_matrix[i, j]:{value_format}}",
                               ha="center", va="center", color="black", fontsize=font_size)

    plt.tight_layout()

    # Save or show
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)
        plot_path = os.path.join(plot_dir, f"{plot_name_prefix}.svg")
        plt.savefig(plot_path, dpi=200, bbox_inches='tight')
        print(f"Saved heatmap to: {plot_path}")
    else:
        plt.show()

    plt.close()