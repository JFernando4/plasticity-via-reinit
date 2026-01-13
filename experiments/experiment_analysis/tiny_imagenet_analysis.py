import numpy as np
import torch
import matplotlib.pyplot as plt
import os

from mlproj_manager.file_management import read_json_file
from mlproj_manager.util.experiments_util import access_dict
from prettytable import PrettyTable

from src.utils import aggregate_over_bins, plot_results, parse_plots_and_analysis_terminal_arguments, plot_avg_with_shaded_region

NUM_EPOCHS = 250
NUM_TASKS = 2000
DEBUG = False
BIN_SIZE = {"test_accuracy_per_epoch": NUM_EPOCHS, "test_loss_per_epoch": NUM_EPOCHS, "avg_train_accuracy_per_epoch": NUM_EPOCHS,
            "avg_train_loss_per_epoch": NUM_EPOCHS, "prop_dead_units_per_task": 1, "weight_magnitude_per_task": 1,
            "stable_rank_per_task": 1, "avg_grad_magnitude_per_epoch": NUM_EPOCHS, "loss_before_reinit": 1,
            "loss_after_reinit": 1, "num_weights_reinit": 1, "num_units_reinit": 1, "reinit_overlap": 1,
            "prop_dead_conv_units_per_task": 1, "prop_dead_ff_units_per_task": 1}
AGG_FUNC = {"test_accuracy_per_epoch": "mean", "test_loss_per_epoch": "mean", "avg_train_accuracy_per_epoch": "mean",
            "avg_train_loss_per_epoch": "mean", "prop_dead_units_per_task": "mean", "weight_magnitude_per_task": "mean",
            "stable_rank_per_task": "mean", "avg_grad_magnitude_per_epoch": "mean", "loss_before_reinit": "mean",
            "loss_after_reinit": "mean", "num_weights_reinit": "sum", "num_units_reinit": "sum", "reinit_overlap": "sum",
            "prop_dead_conv_units_per_task": "mean", "prop_dead_ff_units_per_task": "mean"}


def get_average_measurement(results_dir: str, parameter_combination: str, measurement_name: str = "test_accuracy_per_epoch",
                            first_task: bool = False):
    """ Computes the average test accuracy for each parameter combination """
    temp_results_dir = os.path.join(results_dir, parameter_combination)
    indices = np.load(os.path.join(temp_results_dir, "experiment_indices.npy"))
    if len(indices.shape) == 0: indices = indices.reshape(indices.size) # if only one index, reshape to 1D so it's iterable
    test_accuracy = []
    for idx in indices:
        filename = f"index-{idx}.npy"
        if DEBUG: print(f"\tParameter combination = {parameter_combination}\t{filename = }")
        temp_measurement_array = np.load(os.path.join(temp_results_dir, measurement_name, filename))
        temp_measurement_array = temp_measurement_array[:NUM_EPOCHS] if first_task else temp_measurement_array
        test_accuracy.append(np.mean(temp_measurement_array))
    sample_size = len(test_accuracy)
    mean_measurement = np.mean(test_accuracy)
    ste_measurement = np.std(test_accuracy, ddof=1) / np.sqrt(sample_size) if sample_size > 1 else np.inf
    return mean_measurement, ste_measurement, sample_size

def create_parameter_combinations_and_table(name_prototype: str, table_parameters: dict, results_dir: str,
                                            first_task: bool = False):
    """
    Creates a table with the results of the parameter sweep
    Arguments:
        name_prototype: the prototype for the parameter combination, for example "stepsize-placeholder1_momentum-placeholder2"
        table_parameters: dictionary with name of placeholders and values for the placeholders, for example
                          {"placeholders": ["placeholder1", "placeholder2"], "placeholders_values": [[0.1, 0.2], [0.9, 0.99]]}
                          or {"placeholders": ["placeholder1"], "placeholders_values": [[0.1, 0.2]]}
        results_dir: the directory where the results are stored
        first_task: bool indicating whether to use the AUC for the first task only
    Returns:
         table to be printed
    """

    placeholders = table_parameters["placeholders"]
    placeholders_values = table_parameters["placeholders_values"]
    precision = 2 if "precision" not in table_parameters.keys() else table_parameters["precision"]
    assert len(placeholders) == len(placeholders_values)
    if len(placeholders) > 2: raise ValueError("Can only handle one- or two-dimensional tables.")

    if len(placeholders) == 1:
        table = PrettyTable([placeholders[0]] + [str(val) for val in placeholders_values[0]])
        sample_average_row, sample_ste_row, sample_size_row = ["Sample Avg"], ["Sample STE"], ["Sample Size"]
        for ph1 in placeholders_values[0]:
            temp_parameter_combination = name_prototype.replace(placeholders[0], ph1)
            temp_avg, temp_ste, temp_ss = get_average_measurement(results_dir, temp_parameter_combination, "test_accuracy_per_epoch", first_task)
            sample_average_row.append(f"{round(temp_avg * 100, precision)}")
            sample_ste_row.append(f"{round(temp_ste * 100, precision)}")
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
                temp_avg, temp_ste, temp_ss = get_average_measurement(results_dir, temp_parameter_combination, "test_accuracy_per_epoch", first_task)
                sample_average_row.append(f"{round(temp_avg * 100, precision)}")
                sample_ste_row.append(f"{round(temp_ste * 100, precision)}")
                sample_size_row.append(f"{temp_ss}")
            table.add_row(sample_average_row); table.add_row(sample_ste_row); table.add_row(sample_size_row)
            print(table)

def get_results_data(results_dir: str, measurement_name: str, parameter_combination: list[str],
                     excluded_indices: dict = None, max_samples: int = 15, convert_to_np_array: bool = True, bin_size_factor: float = 1,
                     bins_of_bins: int = 1):
    if excluded_indices is None: excluded_indices = {}
    results = {}
    x_axis = {}
    for pc in parameter_combination:
        pc_excluded_indices = [] if pc not in excluded_indices.keys() else excluded_indices[pc]
        results[pc], x_axis[pc] = get_parameter_combination_results(pc, results_dir, measurement_name, pc_excluded_indices, max_samples, convert_to_np_array,
                                                                    bin_size_factor=bin_size_factor, bins_of_bins=bins_of_bins)

    return results, x_axis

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
                                      max_samples: int = 15, convert_to_np_array: bool = True, bin_size_factor: float = 1,
                                      bins_of_bins: int = 1):
    assert measurement_name in BIN_SIZE.keys() and measurement_name in AGG_FUNC.keys()
    if DEBUG: print(f"\nParameter combination: {parameter_comb}")

    temp_results_dir = os.path.join(results_dir, parameter_comb)
    indices = np.load(os.path.join(temp_results_dir, "experiment_indices.npy"))
    if len(indices.shape) == 0: indices = indices.reshape(indices.size)
    indices.sort()
    measurement_dir = os.path.join(temp_results_dir, measurement_name)

    bin_size = int(BIN_SIZE[measurement_name] * bin_size_factor)
    temp_results = []

    array_len = 0
    current_sample = 0
    for idx in indices:
        if current_sample >= max_samples: break
        if idx in pc_excluded_indices: continue

        filename = f"index-{idx}.npy"
        try:
            temp_measurement_array = np.load(os.path.join(measurement_dir, filename))
            array_len = temp_measurement_array.shape[0]
        except EOFError:
            if DEBUG:
                print(f"\n{filename = }\nParameter combination = {parameter_comb}\nMeasurement = {measurement_name}")
                print(f"\n{results_dir = }\n")
            raise EOFError
        temp_aggregated_results = aggregate_over_bins(temp_measurement_array, bin_size, agg_func=AGG_FUNC[measurement_name])
        if bins_of_bins > 1:
            temp_aggregated_results = aggregate_over_bins(temp_aggregated_results, bins_of_bins, agg_func="mean")
        temp_results.append(temp_aggregated_results)

        if DEBUG: print(f"index: {idx}\tLast task performance: {temp_results[-1][-1]}")
        current_sample += 1

    x_axis = np.arange(1, (array_len // (bin_size * bins_of_bins)) + 1) * bin_size_factor * bins_of_bins
    if convert_to_np_array:
        return np.array(temp_results), x_axis
    return temp_results, x_axis

def print_average_test_accuracy(results_dict: dict):

    for i, (pc, temp_results) in enumerate(results_dict.items()):
        average = np.mean(temp_results)
        print(f"Parameter combination: {pc}\n\tAverage test accuracy = {average:.4f}")

def print_divergence_summaries(results_dir: str, parameter_combination: list[str], plot_parameters: dict = None,
                               plot_dir: str = None):

    number_of_weights = 408898
    number_of_units = 480
    running_avg_window = 10
    num_reinit = []
    train_loss = []
    names = []

    for pc in parameter_combination:
        print(f"Parameter combination: {pc}")
        temp_results_dir = os.path.join(results_dir, pc)
        indices = np.load(os.path.join(temp_results_dir, "experiment_indices.npy")).reshape(-1)
        test_accuracy_dir = os.path.join(temp_results_dir, "test_accuracy_per_epoch")
        reinit_step_dir = os.path.join(temp_results_dir, "reinit_step")
        num_weights_reinit_dir = os.path.join(temp_results_dir, "num_weights_reinit")
        num_units_reinit_dir = os.path.join(temp_results_dir, "num_units_reinit")
        train_loss_dir = os.path.join(temp_results_dir, "avg_train_loss_per_epoch")

        for idx in indices:
            filename = f"index-{idx}.npy"
            try:
                temp_accuracy = np.load(os.path.join(test_accuracy_dir, filename))
                if np.average(temp_accuracy[-250:]) == 0.5:
                    is_redo, is_swr = "redo" in pc, "reinit_factor" in pc
                    temp_name= "redo" if is_redo else "swr" if is_swr else "other"
                    temp_reinit_step = np.load(os.path.join(reinit_step_dir, filename))
                    if is_swr:
                        temp_num_reinit = np.load(os.path.join(num_weights_reinit_dir, filename)) / number_of_weights
                    else:
                        temp_num_reinit = np.load(os.path.join(num_units_reinit_dir, filename)) / number_of_units
                    temp_train_loss = np.load(os.path.join(train_loss_dir, filename))
                    temp_train_loss[temp_train_loss == 0.0] = 1e8
                    last_reinit_step = temp_reinit_step[-1]//running_avg_window
                    print(f"\tRun {idx} diverged.")
                    print(f"\t\tLast reinit step: {temp_reinit_step[-1]}")
                    print(f"\t\tTrain loss after reinit: {temp_train_loss[last_reinit_step - 3:last_reinit_step + 3]}")
                    print(f"\t\tNumber of weights or units reinit: {temp_num_reinit[-11:]}")
                    num_reinit.append(temp_num_reinit[-11:])
                    train_loss.append(temp_train_loss[last_reinit_step - 3:last_reinit_step + 4])
                    names.append(f"{temp_name}_{idx}")
            except EOFError:
                if DEBUG:
                    print(f"\n{filename = }\nParameter combination = {pc}")
                    print(f"\n{results_dir = }\n")
                raise EOFError

    os.makedirs(plot_dir, exist_ok=True)
    num_reinit_x_axis = np.arange(-10,1,1)
    colors = plot_parameters["colors"]
    num_reinit_ylim = plot_parameters["num_reinit_xlim"]
    for i in range(len(num_reinit)):
        plt.plot(num_reinit_x_axis, num_reinit[i], color=colors[i], label=names[i])
    plt.ylim(num_reinit_ylim)
    plt.legend()
    plt.grid(visible=True, axis="y")
    plt.savefig(os.path.join(plot_dir, f"num_reinit_diverged_runs.svg"), dpi=300)
    plt.close()

    train_loss_x_axis = np.arange(-3, 4, 1)
    train_loss_ylim = plot_parameters["train_loss_ylim"]
    for i in range(len(train_loss)):
        plt.plot(train_loss_x_axis, train_loss[i], color=colors[i], label=names[i])
    plt.ylim(train_loss_ylim)
    plt.legend()
    plt.grid(visible=True, axis="y")
    plt.savefig(os.path.join(plot_dir, f"train_loss_diverged_runs.svg"), dpi=300)
    plt.close()

def print_reinit_summaries(results_dir: str, parameter_combination: list[str]):

    for pc in parameter_combination:
        temp_results_dir = os.path.join(results_dir, pc)
        indices = np.load(os.path.join(temp_results_dir, "experiment_indices.npy")).reshape(-1)
        num_weights_reinit_dir = os.path.join(temp_results_dir, "num_weights_reinit")
        overlap_dir = os.path.join(temp_results_dir, "reinit_overlap")
        train_accuracy_dir = os.path.join(temp_results_dir, "test_accuracy_per_epoch")
        is_unit_reinit = "maturity_threshold" in pc or "redo" in pc
        num_units_reinit_dir = os.path.join(temp_results_dir, "num_units_reinit")

        overlap_per_run = []
        prop_reinit_per_run = []
        accuracy_per_run = []
        for idx in indices:
            filename = f"index-{idx}.npy"
            try:
                temp_num_weights_reinit = np.load(os.path.join(num_weights_reinit_dir, filename))
                temp_overlap = np.load(os.path.join(overlap_dir, filename))
                temp_accuracy = np.average(np.load(os.path.join(train_accuracy_dir, filename))) * 100
                num_reinit_per_task = temp_num_weights_reinit.sum() / NUM_TASKS
                if is_unit_reinit:
                    temp_num_units_reinit = np.load(os.path.join(num_units_reinit_dir, filename))
                    avg_prop_overlap = np.average(100 * temp_overlap / temp_num_units_reinit)
                else:
                    avg_prop_overlap = np.average(100 * temp_overlap / temp_num_weights_reinit)
                prop_reinit_per_run.append(num_reinit_per_task); overlap_per_run.append(avg_prop_overlap)
                accuracy_per_run.append(temp_accuracy)
            except EOFError:
                if DEBUG:
                    print(f"\n{filename = }\nParameter combination = {pc}")
                    print(f"\n{results_dir = }\n")
                raise EOFError

        print(f"Parameter combination: {pc}")
        sample_size = len(prop_reinit_per_run)
        avg_overlap = np.average(overlap_per_run)
        ste_overlap = np.std(overlap_per_run, ddof=1) / np.sqrt(sample_size)
        avg_num_reinit = np.average(prop_reinit_per_run)
        ste_num_reinit = np.std(prop_reinit_per_run, ddof=1) / np.sqrt(sample_size)
        avg_accuracy = np.average(accuracy_per_run)
        ste_accuracy = np.std([np.mean(acc) for acc in accuracy_per_run], ddof=1) / np.sqrt(sample_size)
        print(f"\tAverage Number of Weights Reinitialized per Task: {avg_num_reinit:.4f} +/- {ste_num_reinit:.4f}")
        print(f"\tAverage Overlap: {avg_overlap:.4f} +/- {ste_overlap:.4f}")
        print(f"\tAverage Train Accuracy: {avg_accuracy:.4f} +/- {ste_accuracy:.4f}")


def compute_difference_in_loss_after_reinitialization(results_dir: str, parameter_combinations: list[str], num_units: int = 100):
    """ Computes the difference in loss before and after reinitialization """

    loss_before, _= get_results_data(results_dir, "loss_before_reinit", parameter_combinations,
                                   convert_to_np_array=False)
    loss_after, _ = get_results_data(results_dir, "loss_after_reinit", parameter_combinations,
                                  convert_to_np_array=False)
    num_reinit, _ = get_results_data(results_dir, "num_weights_reinit", parameter_combinations,
                                  convert_to_np_array=False)
    train_accuracy, _ = get_results_data(results_dir, "test_accuracy_per_epoch", parameter_combinations)

    for pc in parameter_combinations:
        print(f"\t{pc}")

        num_samples = len(loss_before[pc])
        average_difference = []
        avg_num_reinit_per_step = []
        avg_accuracy_per_run = []
        avg_num_reinit_per_task = []
        for i in range(num_samples):
            min_length = min(len(loss_before[pc][i]), len(loss_after[pc][i]))
            diff_in_loss = loss_after[pc][i][:min_length] - loss_before[pc][i][:min_length]
            num_reinit_per_task = num_reinit[pc][i].sum() / NUM_TASKS

            average_difference.append(np.average(diff_in_loss))
            avg_num_reinit_per_step.append(np.average(num_reinit[pc][i]))
            avg_num_reinit_per_task.append(num_reinit_per_task)
            avg_accuracy_per_run.append(np.average(train_accuracy[pc][i] * 100))
        # print average difference per initialization step
        total_avg_diff = np.average(average_difference)
        ste_avg_diff = np.std(average_difference, ddof=1) / np.sqrt(num_samples)
        print(f"\t\tAverage Difference in Loss: {total_avg_diff:.6f} +/- {ste_avg_diff:.6f}")
        # print average number of weights reinitialized per task
        total_avg_num_reinit_per_task = np.average(avg_num_reinit_per_task)
        ste_avg_num_reinit_per_task = np.std(avg_num_reinit_per_task, ddof=1) / np.sqrt(num_samples)
        print(f"\t\tAverage Number of Weights Reinitialized per Task: {total_avg_num_reinit_per_task:.4f} +/- {ste_avg_num_reinit_per_task:.4f}")
        # print average number of weights reinitialized per reinitialization step
        total_avg_num_reinit_per_step = np.average(avg_num_reinit_per_step)
        ste_avg_num_reinit_per_step = np.std(avg_num_reinit_per_step, ddof=1) / np.sqrt(num_samples)
        print(f"\t\tAverage Number of Weights Reinitialized per Step: {total_avg_num_reinit_per_step:.2f} +/- {ste_avg_num_reinit_per_step:.2f}")
        # print average train accuracy
        total_avg_accuracy = np.average(avg_accuracy_per_run)
        ste_avg_accuracy = np.std(avg_accuracy_per_run, ddof=1) / np.sqrt(num_samples)
        print(f"\t\tAverage Train Accuracy: {total_avg_accuracy:.4f} +/- {ste_avg_accuracy:.4f}")


def analyse_results(analysis_parameters: dict, save_plots: bool = True):

    results_dir = analysis_parameters["results_dir"]
    parameter_combinations = analysis_parameters["parameter_combinations"]
    summary_names = analysis_parameters["summary_names"]
    excluded_indices = access_dict(analysis_parameters, "excluded_indices", default={}, val_type=dict)
    max_samples = access_dict(analysis_parameters, "max_samples", default=15, val_type=int)
    bin_size_factor = access_dict(analysis_parameters, "bin_size_factor", default=1.0, val_type=float)
    bins_of_bins = access_dict(analysis_parameters, "bins_of_bins", default=1, val_type=int)
    plot_dir = access_dict(analysis_parameters, "plot_dir", default="")
    plot_parameters = access_dict(analysis_parameters, "plot_parameters", default={}, val_type=dict)
    plot_name_prefix = access_dict(analysis_parameters, "plot_name_prefix", default="", val_type=str)
    table_parameters = access_dict(analysis_parameters, "table_parameters", default={}, val_type=dict)

    for sn in summary_names:

        if sn in ["test_accuracy_per_epoch", "test_loss_per_epoch", "avg_train_accuracy_per_epoch", "prop_dead_units_per_task",
                  "weight_magnitude_per_task", "stable_rank_per_task", "avg_grad_magnitude_per_epoch",
                  "avg_train_loss_per_epoch", "test_accuracy_max", "prop_dead_conv_units_per_task", "prop_dead_ff_units_per_task"]:

            if sn == "test_accuracy_max":
                global AGG_FUNC
                AGG_FUNC["test_accuracy_per_epoch"] = "max"
                sn = "test_accuracy_per_epoch"

            results_data, x_axis = get_results_data(results_dir, sn, parameter_combinations, excluded_indices, max_samples,
                                                    bin_size_factor=bin_size_factor, bins_of_bins=bins_of_bins)
            plot_avg_with_shaded_region(results_data=results_data,
                                        plot_parameters=plot_parameters,
                                        plot_dir=plot_dir,
                                        measurement_name=sn,
                                        save_plots=save_plots,
                                        plot_name_prefix=plot_name_prefix,
                                        x_axis=x_axis)

        if sn == "test_accuracy_individual_tasks":
            tasks_indices = access_dict(analysis_parameters, "tasks_indices", default=[1], val_type=list)
            results_data, _ = get_results_data(results_dir, "test_accuracy_per_epoch", parameter_combinations, excluded_indices, max_samples, bin_size_factor=1/NUM_EPOCHS)

            for pc in results_data.keys():
                name = "cbp" if "maturity_threshold" in pc else "base_system"
                results_per_task = {}
                x_axis = {}
                for i in tasks_indices:
                    key = f"task_{i}"
                    results_per_task[key] = results_data[pc][:, (i - 1) * NUM_EPOCHS: i * NUM_EPOCHS]
                    x_axis[key] = np.arange(1, NUM_EPOCHS + 1)
                plot_avg_with_shaded_region(results_data=results_per_task,
                                            plot_parameters=plot_parameters,
                                            plot_dir=plot_dir,
                                            measurement_name=sn,
                                            save_plots=save_plots,
                                            plot_name_prefix=f"{plot_name_prefix}_{name}",
                                            x_axis=x_axis)

        elif sn in  ["test_accuracy_auc_parameter_sweep", "test_accuracy_first_task_parameter_sweep"]:     # creates a table with the results of the parameter sweep
            assert len(parameter_combinations) == 1
            first_task = sn == "test_accuracy_first_task_parameter_sweep"
            create_parameter_combinations_and_table(parameter_combinations[0], table_parameters, results_dir, first_task)

        elif sn == "num_reinit_summaries":
            print_reinit_summaries(results_dir, parameter_combinations)

        elif sn == "difference_in_loss_after_reinitialization":
            compute_difference_in_loss_after_reinitialization(results_dir, parameter_combinations)

        elif sn == "divergence_summaries":
            print_divergence_summaries(results_dir, parameter_combinations, plot_parameters, plot_dir)


if __name__ == "__main__":

    terminal_arguments = parse_plots_and_analysis_terminal_arguments()
    analysis_parameters = read_json_file(terminal_arguments.config_file)
    DEBUG = terminal_arguments.debug
    analyse_results(analysis_parameters, save_plots=terminal_arguments.save_plot)
