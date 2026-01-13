import numpy as np
import torch
from prettytable import PrettyTable
from scipy.stats import pearsonr, spearmanr, permutation_test

import os

from mlproj_manager.file_management import read_json_file
from mlproj_manager.util.experiments_util import access_dict

from src.utils import aggregate_over_bins, plot_results, parse_plots_and_analysis_terminal_arguments

DEBUG = False
LAST_TEN = False
BIN_SIZE = {"test_accuracy_per_epoch": 200,
            "average_test_accuracy_per_epoch": 200,
            "network_parameter_magnitude": 1,
            "accuracy_per_class_in_order": 1,
            "next_task_dormant_units_analysis": 1,
            "next_task_stable_rank_analysis": 1}
AGG_FUNC = {"test_accuracy_per_epoch": "max",
            "average_test_accuracy_per_epoch": "max",
            "network_parameter_magnitude": "max",
            "accuracy_per_class_in_order": "mean",
            "next_task_dormant_units_analysis": "mean",
            "next_task_stable_rank_analysis": "mean"}
WEIGHT_SUMMARY_NAMES = []


def get_average_measurement(results_dir: str, parameter_combination: str, measurement_name: str = "test_accuracy_per_epoch"):
    """ Computes the average max test accuracy per task for a given parameter combination """
    results = get_parameter_combination_results(parameter_combination, results_dir, measurement_name, max_samples=20, pc_excluded_indices=[])
    aggregated_results = np.mean(results, axis=1)

    sample_size = aggregated_results.size
    mean = np.mean(aggregated_results)
    ste = np.std(aggregated_results, ddof=1) / np.sqrt(sample_size)
    return mean, ste, sample_size

def create_parameter_combinations_and_table(name_prototype: str, table_parameters: dict, results_dir: str):
    """
    Creates a table with the results of the parameter sweep
    Arguments:
        name_prototype: the prototype for the parameter combination, for example "stepsize-placeholder1_momentum-placeholder2"
        table_parameters: dictionary with name of placeholders and values for the placeholders, for example
                          {"placeholders": ["placeholder1", "placeholder2"], "placeholders_values": [[0.1, 0.2], [0.9, 0.99]]}
                          or {"placeholders": ["placeholder1"], "placeholders_values": [[0.1, 0.2]]}
        results_dir: the directory where the results are stored
    Returns:
         table to be printed
    """

    placeholders = table_parameters["placeholders"]
    placeholders_values = table_parameters["placeholders_values"]
    assert len(placeholders) == len(placeholders_values)
    if len(placeholders) > 2: raise ValueError("Can only handle one- or two-dimensional tables.")

    if len(placeholders) == 1:
        table = PrettyTable([placeholders[0]] + [str(val) for val in placeholders_values[0]])
        sample_average_row, sample_ste_row, sample_size_row = ["Sample Avg"], ["Sample STE"], ["Sample Size"]
        for ph1 in placeholders_values[0]:
            temp_parameter_combination = name_prototype.replace(placeholders[0], ph1)
            temp_avg, temp_ste, temp_ss = get_average_measurement(results_dir, temp_parameter_combination, "test_accuracy_per_epoch")
            sample_average_row.append(f"{round(temp_avg * 100, 2)}")
            sample_ste_row.append(f"{round(temp_ste * 100, 2)}")
            sample_size_row.append(f"{temp_ss}")
        table.add_row(sample_average_row); table.add_row(sample_ste_row); table.add_row(sample_size_row)
        print(table)

    if len(placeholders) == 2:
        for ph1 in placeholders_values[0]:
            table = PrettyTable([placeholders[1]] + [str(val) for val in placeholders_values[1]],
                                title=placeholders[0] + f": {ph1}", header_style="title")
            sample_average_row, sample_ste_row, sample_size_row = ["Sample Avg"], ["Sample STE"], ["Sample Size"]
            for ph2 in placeholders_values[1]:
                temp_parameter_combination = name_prototype.replace(placeholders[0], ph1).replace(placeholders[1], ph2)
                temp_avg, temp_ste, temp_ss = get_average_measurement(results_dir, temp_parameter_combination, "test_accuracy_per_epoch")
                sample_average_row.append(f"{round(temp_avg * 100, 2)}")
                sample_ste_row.append(f"{round(temp_ste * 100, 2)}")
                sample_size_row.append(f"{temp_ss}")
            table.add_row(sample_average_row); table.add_row(sample_ste_row); table.add_row(sample_size_row)
            print(table)

def get_results_data(results_dir: str, measurement_name: str, parameter_combination: list[str],
                     excluded_indices: dict, max_samples: int = 15):
    results = {}
    for pc in parameter_combination:
        pc_excluded_indices = [] if pc not in excluded_indices.keys() else excluded_indices[pc]
        results[pc] = get_parameter_combination_results(pc, results_dir, measurement_name, pc_excluded_indices, max_samples)

    return results


def get_results_data_accuracy_diff(results_dir: str, parameter_combination: list[str], base_lines: list[str],
                                   excluded_indices: dict, max_samples: int = 15):

    results = {}
    for pc in parameter_combination:
        pc_excluded_indices = [] if pc not in excluded_indices.keys() else excluded_indices[pc]
        pc_results = get_parameter_combination_results(pc, results_dir, "test_accuracy_per_epoch", pc_excluded_indices, max_samples)
        baseline_max_samples = pc_results.shape[0]
        baseline_results = get_parameter_combination_results(base_lines[pc], results_dir, "test_accuracy_per_epoch", pc_excluded_indices, baseline_max_samples)
        results[pc] = pc_results - baseline_results

    return results


def get_parameter_combination_results(parameter_comb, results_dir, measurement_name, pc_excluded_indices: list,
                                      max_samples: int = 15):
    assert (measurement_name in BIN_SIZE.keys() and measurement_name in AGG_FUNC.keys()) or (measurement_name == "train_accuracy_per_checkpoint")
    if DEBUG: print(f"\nParameter combination: {parameter_comb}")

    temp_results_dir = os.path.join(results_dir, parameter_comb)
    indices = np.load(os.path.join(temp_results_dir, "experiment_indices.npy"))
    if len(indices.shape) == 0: indices = indices.reshape(indices.size)
    indices.sort()
    measurement_dir = os.path.join(temp_results_dir, measurement_name)

    bin_size = BIN_SIZE[measurement_name] if measurement_name != "train_accuracy_per_checkpoint" else 1
    temp_results = []
    num_epochs = 100
    num_tasks = 20

    current_sample = 0
    for idx in indices:
        if current_sample >= max_samples: break
        if idx in pc_excluded_indices: continue

        filename = f"index-{idx}.npy"
        try:
            temp_measurement_array = np.load(os.path.join(measurement_dir, filename))
        except EOFError:
            if DEBUG:
                print(f"\n{filename = }\nParameter combination = {parameter_comb}\nMeasurement = {measurement_name}")
                print(f"\n{results_dir = }\n")
            raise EOFError
        if measurement_name == "train_accuracy_per_checkpoint":
            aggregated_results = []
            last_idx = 0
            for i in range(num_tasks):
                num_checkpoints = (i + 1) * num_epochs
                if LAST_TEN:
                    aggregated_results.append(np.mean(temp_measurement_array[last_idx:last_idx + num_checkpoints][-10:]))
                else:
                    aggregated_results.append(np.mean(temp_measurement_array[last_idx:last_idx + num_checkpoints]))
                last_idx += num_checkpoints
            temp_results.append(np.array(aggregated_results))
        else:
            if LAST_TEN:
                temp_temp_measurement_array = temp_measurement_array.reshape((num_tasks, num_epochs))[:,-10:].flatten()
                temp_results.append(aggregate_over_bins(temp_temp_measurement_array, 10, agg_func=AGG_FUNC[measurement_name]))
            else:
                temp_results.append(aggregate_over_bins(temp_measurement_array, bin_size, agg_func=AGG_FUNC[measurement_name]))

        if DEBUG: print(f"index: {idx}\tLast task performance: {temp_results[-1][-1]}")
        current_sample += 1

    return np.array(temp_results)


def print_average_test_accuracy(results_dict: dict):

    for i, (pc, temp_results) in enumerate(results_dict.items()):
        average = np.mean(temp_results)
        print(f"Parameter combination: {pc}\n\tAverage test accuracy = {average:.4f}")


def compute_correlation_of_accuracy_vs_class_order(results_dict: dict, labels: list[str] = None):

    num_classes = 100
    num_tasks = 20
    num_classes_per_task = 5
    for i, (k, v) in enumerate(results_dict.items()):
        print(f"\nParameter combination: {k}")
        if labels is not None:
            print(f"\tLabel: {labels[i]}")
        num_indices = v.shape[0]
        accuracies = np.hstack(v)
        class_order = np.hstack([np.repeat(np.arange(num_tasks), num_classes_per_task) for _ in range(num_indices)])
        correlation = pearsonr(accuracies, class_order, alternative="two-sided")
        print(f"\tPearson correlation between accuracies and class order = {correlation.statistic:.4f}")
        print(f"\tp-value = {correlation.pvalue:.4f}")

        rank_accuracies = np.hstack([np.argsort(np.argsort(v[i])) for i in range(num_indices)])
        spearman_correlation = spearmanr(np.int32(rank_accuracies), np.int32(class_order), alternative="two-sided")
        statistic = lambda y: spearmanr(np.int32(y), np.int32(class_order), alternative="two-sided").statistic
        res_exact = permutation_test((rank_accuracies,), statistic, permutation_type='pairings')
        print(f"\tSpearman correlation: {spearman_correlation.statistic:.4f}")
        print(f"\tasymptotic p-value: {spearman_correlation.pvalue:.4f}")
        print(f"\texact p-value: {res_exact.pvalue:.4f}")


def analyse_results(analysis_parameters: dict, save_plots: bool = True):

    results_dir = analysis_parameters["results_dir"]
    parameter_combinations = analysis_parameters["parameter_combinations"]
    summary_names = analysis_parameters["summary_names"]
    excluded_indices = access_dict(analysis_parameters, "excluded_indices", default={}, val_type=dict)
    compute_weight_magnitude_summaries = access_dict(analysis_parameters, "compute_weight_magnitude_summaries",
                                                     default=False, val_type=bool)
    max_samples = access_dict(analysis_parameters, "max_samples", default=15, val_type=int)
    global LAST_TEN
    LAST_TEN = access_dict(analysis_parameters, "last_ten", default=False, val_type=bool)
    base_lines = access_dict(analysis_parameters, "base_lines", default={}, val_type=dict)
    plot_dir = access_dict(analysis_parameters, "plot_dir", default="")
    plot_parameters = access_dict(analysis_parameters, "plot_parameters", default={}, val_type=dict)
    plot_name_prefix = access_dict(analysis_parameters, "plot_name_prefix", default="", val_type=str)
    table_parameters = access_dict(analysis_parameters, "table_parameters", default={}, val_type=dict)

    for sn in summary_names:
        if sn in ["test_accuracy_per_epoch", "train_accuracy_per_checkpoint", "avg_test_accuracy_per_epoch",
                  "next_task_dormant_units_analysis", "next_task_stable_rank_analysis"]:
            if sn == "avg_test_accuracy_per_epoch":
                global AGG_FUNC
                sn = "test_accuracy_per_epoch"
                AGG_FUNC[sn] = "mean"
            results_data = get_results_data(results_dir, sn, parameter_combinations, excluded_indices, max_samples)
            plot_results(results_data, plot_parameters, plot_dir, sn, save_plots, plot_name_prefix)
        if sn == "accuracy_per_class_in_order":
            results_data = get_results_data(results_dir, sn, parameter_combinations, excluded_indices, max_samples)
            compute_correlation_of_accuracy_vs_class_order(results_data, None if "labels" not in plot_parameters.keys() else plot_parameters["labels"])
        elif sn == "average_test_accuracy_per_epoch":
            results_data = get_results_data(results_dir, "test_accuracy_per_epoch", parameter_combinations, excluded_indices, max_samples)
            print_average_test_accuracy(results_data)
        elif sn == "test_accuracy_with_baseline":
            results_data = get_results_data_accuracy_diff(results_dir, parameter_combinations, base_lines, excluded_indices, max_samples)
            plot_results(results_data, plot_parameters, plot_dir, sn, save_plots, plot_name_prefix)
        elif sn == "parameter_sweep":
            assert len(parameter_combinations) == 1
            create_parameter_combinations_and_table(parameter_combinations[0], table_parameters, results_dir)


if __name__ == "__main__":

    terminal_arguments = parse_plots_and_analysis_terminal_arguments()
    analysis_parameters = read_json_file(terminal_arguments.config_file)
    DEBUG = terminal_arguments.debug
    analyse_results(analysis_parameters, save_plots=terminal_arguments.save_plot)
