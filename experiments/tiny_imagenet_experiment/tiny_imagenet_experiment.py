# built-in libraries
import sys
import time
import os
# third party libraries
import torch
import numpy as np
from tqdm import tqdm
# from ml project manager
from mlproj_manager.util import turn_off_debugging_processes, access_dict
from mlproj_manager.experiments import Experiment
from mlproj_manager.problems.supervised_learning.tiny_imagenet.tiny_imagenet_dataloader import TinyImageNetDataSet

# project files
from src.utils import get_tiny_imagenet_data, set_tiny_imagenet_shape_and_normalization_transforms, set_tiny_imagenet_data_augmentation_transforms
from src import (parse_terminal_arguments, compute_accuracy_from_batch, compute_average_gradient_magnitude,
                 compute_prop_dead_units, compute_matrix_rank_summaries, compute_average_weight_magnitude,
                 perturb_weights)
from src.optimizers import SGDW
from src.utils import set_random_seed
from src.networks.tiny_imagenet_network import ConvNet, init_conv_net
from src.swr_functions import get_network_init_parameters, SelectiveWeightReinitialization

class BinaryClassificationTinyImageNetExperiment(Experiment):

    def __init__(self, exp_params: dict, results_dir: str, run_index: int, verbose=True, gpu_index: int = 0):
        super().__init__(exp_params, results_dir, run_index, verbose)

        # set debugging options for pytorch
        debug = access_dict(exp_params, key="debug", default=True, val_type=bool)
        turn_off_debugging_processes(debug)
        if debug and torch.cuda.is_available(): # makes results reproducible, but slower
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        # define torch device
        gpu_index = access_dict(exp_params, "gpu_index", default=gpu_index, val_type=int)
        self.device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")

        """ For reproducibility """
        set_random_seed(self.run_index)

        """ Experiment parameters """
        self.data_path = exp_params["data_path"]
        # optimization parameters
        self.stepsize = exp_params["stepsize"]
        self.weight_decay = exp_params["weight_decay"]
        self.momentum = exp_params["momentum"]
        # network parameters
        self.use_feedforward_layers = access_dict(exp_params, "use_feedforward_layers", default=False, val_type=bool)
        self.use_average_pooling = access_dict(exp_params, "use_average_pooling", default=False, val_type=bool)
        self.reset_output_layer = access_dict(exp_params, "reset_output_layer", default=False, val_type=bool)   # whether to reset the output layer after each task
        # SWR parameters
        self.reinit_freq = access_dict(exp_params, "reinit_freq", default=0, val_type=int)
        self.reinit_factor = access_dict(exp_params, "reinit_factor", default=0.0, val_type=float)
        self.utility_function = access_dict(exp_params, "utility_function", default="none", val_type=str, choices=["none", "random", "magnitude", "gradient"])
        self.pruning_method = access_dict(exp_params, "pruning_method", default="none", val_type=str, choices=["none", "proportional", "threshold"])
        self.reinit_strat = access_dict(exp_params, "reinit_strat", default="none", val_type=str, choices=["none", "resample", "mean"])
        self.use_swr = (self.pruning_method != "none") and (self.reinit_strat != "none") and (self.reinit_freq > 0) and (self.reinit_factor > 0.0)
        # cbp parameters
        self.maturity_threshold = access_dict(exp_params, "maturity_threshold", default=None, val_type=int)
        self.replacement_rate = access_dict(exp_params, "replacement_rate", default=None, val_type=float)
        self.cbp_utility = access_dict(exp_params, "cbp_utility", default="none", val_type=str,choices=["none", "contribution"])
        self.use_cbp = (self.maturity_threshold is not None) and (self.replacement_rate is not None) and (self.cbp_utility != "none")
        # redo parameters
        self.redo_reinit_freq = access_dict(exp_params, "redo_reinit_freq", default=None, val_type=int)
        self.redo_reinit_threshold = access_dict(exp_params, "redo_reinit_threshold", default=None, val_type=float)
        self.redo_utility = access_dict(exp_params, "redo_utility", default=None, val_type=str)
        self.use_redo = (self.redo_reinit_freq is not None) and (self.redo_reinit_threshold is not None) and (self.redo_utility is not None)
        self.reinit_before_pool = access_dict(exp_params, "reinit_before_pool", default=False, val_type=bool)
        # Shrink and Perturb parameters
        self.parameter_noise_var = access_dict(exp_params, "parameter_noise_var", default=0.0, val_type=float)
        self.use_parameter_noise = self.parameter_noise_var > 0.0

        """ Problem formulation """
        self.num_tasks = access_dict(exp_params, "num_tasks", default=1, val_type=int)
        self.epochs_per_task = access_dict(exp_params, "epochs_per_task", default=100, val_type=int)
        self.use_data_augmentation = access_dict(exp_params, "use_data_augmentation", default=False, val_type=bool)
        self.extended_summaries = access_dict(exp_params, "extended_summaries", default=False, val_type=bool)
        self.num_classes = 200
        self.classes_per_task = 2
        max_num_tasks = 5000
        assert self.num_tasks <= max_num_tasks, f"Number of tasks {self.num_tasks} exceeds maximum number of tasks {max_num_tasks}!"
        self.num_repeat = int(np.ceil(max_num_tasks / (self.num_classes / self.classes_per_task)))
        randomized_classes = [np.random.permutation(self.num_classes).reshape(-1, self.classes_per_task) for _ in range(self.num_repeat)]
        self.all_classes = np.concatenate(randomized_classes)

        """ Training constants """
        self.batch_size = 100
        self.image_dims = (3, 64, 64)
        self.num_images_per_class = 500
        self.num_test_images_per_class = 50
        self.num_images_per_epoch = self.num_images_per_class * self.classes_per_task

        """ Network set up """
        # initialize network
        self.net = ConvNet(use_feedforward_layers=self.use_feedforward_layers,
                           use_average_pooling=self.use_average_pooling,
                           use_cbp=self.use_cbp,
                           replacement_rate=self.replacement_rate,
                           maturity_threshold=self.maturity_threshold,
                           cbp_util=self.cbp_utility,
                           use_redo=self.use_redo,
                           reinit_frequency=self.redo_reinit_freq,
                           reinit_threshold=self.redo_reinit_threshold,
                           redo_util=self.redo_utility,
                           reinit_before_pool=self.reinit_before_pool,
                           track_summaries=self.extended_summaries)
        init_conv_net(self.net)
        self.net.to(self.device)
        # initialize optimizer and loss function
        self.optimizer = SGDW(self.net.parameters(), lr=self.stepsize, weight_decay=self.weight_decay/self.stepsize, momentum=self.momentum)
        self.loss = torch.nn.CrossEntropyLoss(reduction="mean")
        # initialize selective weight reinitialization
        self.swr_optim = None
        if self.use_swr:
            means, std, normal_reinit = get_network_init_parameters(self.net, self.reinit_strat)
            self.swr_optim = SelectiveWeightReinitialization(self.net.parameters(),
                                                             utility_function=self.utility_function,
                                                             pruning_method=self.pruning_method,
                                                             param_means=means,
                                                             param_stds=std,
                                                             normal_reinit=normal_reinit,
                                                             reinit_freq=self.reinit_freq,
                                                             reinit_factor=self.reinit_factor,
                                                             decay_rate=0.0,
                                                             track_summaries=self.extended_summaries)
        # initialize training counters
        self.current_task, self.current_epoch, self.current_timestep = 0, 0, 0
        self.current_test_set, self.current_train_set = None, None

        """ For summaries """
        self.running_avg_window = 10
        self.current_running_avg_step, self.running_loss, self.running_accuracy, self.running_grad_magnitude = (0, 0.0, 0.0, 0.0)
        self.current_max_weight = 0.0
        self.store_next_loss = False
        self.initialize_summaries()

        """ For creating experiment checkpoints """
        self.experiment_checkpoints_dir_path = os.path.join(self.results_dir, "experiment_checkpoints")
        self.checkpoint_identifier_name = "current_task"
        self.checkpoint_save_frequency = self.num_tasks
        self.delete_old_checkpoints = True

    def get_experiment_checkpoint(self) -> dict:
        """ Creates a dictionary with all the necessary information to pause and resume the experiment """
        # create partial results
        partial_results = {}
        for k, v in self.results_dict.items():
            partial_results[k] = v if not isinstance(v, torch.Tensor) else v.cpu()
        # create experiment checkpoint
        checkpoint = {
            "model_weights": self.net.state_dict(),
            "optim_state": self.optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "current_epoch": self.current_epoch,
            "current_task": self.current_task,
            "all_classes": self.all_classes,
            "current_running_avg_step": self.current_running_avg_step,
            "running_loss": self.running_loss,
            "running_accuracy": self.running_accuracy,
            "running_grad_magnitude": self.running_grad_magnitude,
            "partial_results": partial_results
        }
        if torch.cuda.is_available():
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state()
        if self.use_swr:
            checkpoint["swr_state"] = self.swr_optim.state_dict()
        return checkpoint

    def load_checkpoint_data_and_update_experiment_variables(self, file_path):
        """
        Loads the checkpoint and assigns the experiment variables the recovered values
        :param file_path: path to the experiment checkpoint
        :return: (bool) if the variables were succesfully loaded
        """
        import pickle
        # load checkpoint
        with open(file_path, mode="rb") as experiment_checkpoint_file:
            checkpoint = pickle.load(experiment_checkpoint_file)
        # update internal variables
        self.net.load_state_dict(checkpoint["model_weights"])
        self.optimizer.load_state_dict(checkpoint["optim_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])
        self.current_epoch = checkpoint["current_epoch"]
        self.current_task = checkpoint["current_task"]
        self.all_classes = checkpoint["all_classes"]
        self.current_running_avg_step = checkpoint["current_running_avg_step"]
        self.running_loss = checkpoint["running_loss"]
        self.running_accuracy = checkpoint["running_accuracy"]
        self.running_grad_magnitude = checkpoint["running_grad_magnitude"]
        if self.use_swr:
            self.swr_optim.load_state_dict(checkpoint["swr_state"])
        # load partial results
        partial_results = checkpoint["partial_results"]
        for k, v in self.results_dict.items():
            if k not in partial_results.keys():
                print(f"Warning! {k} is not a partial result stored in the checkpoint!")
                continue
            if isinstance(partial_results[k], torch.Tensor):
                self.results_dict[k][:partial_results[k].shape[0]] = partial_results[k].to(self.device)
            else:
                self.results_dict[k] = partial_results[k]

    def run(self):
        # load checkpoint if available
        self.load_experiment_checkpoint()
        # load data
        imagenet_data = get_tiny_imagenet_data(self.data_path, train=True, classes=[0])
        # train network
        self.train(imagenet_data)
        # save checkpoint
        self.save_experiment_checkpoint()

    def train(self, imagenet_dataset: TinyImageNetDataSet):
        """ Trains the model for self.num_tasks, each task for 100 epochs """
        has_diverged = False
        while self.current_task < self.num_tasks:
            # reset output layer
            if self.reset_output_layer: torch.nn.init.zeros_(self.net.out.weight); torch.nn.init.zeros_(self.net.out.bias)
            # load current classes
            imagenet_dataset.load_new_classes(self.all_classes[self.current_task].tolist())
            self.current_test_set = self.load_data_set_to_device(imagenet_dataset, test=True)
            self.current_train_set = self.load_data_set_to_device(imagenet_dataset, test=False)
            self.compute_extended_results()
            # initialize progress bar
            current_test_accuracy = 0.0
            pbar = tqdm(range(self.epochs_per_task), desc=f"Task {self.current_task + 1}", disable=not self.verbose,
                        postfix=f"Test Accuracy: {current_test_accuracy * 100:.2f}", dynamic_ncols=True)
            current_epoch = 0
            for _ in pbar:
                current_epoch += 1
                current_minibatch = 0
                training_indices = np.random.permutation(self.num_images_per_epoch).reshape(-1, self.batch_size)
                for current_indices in training_indices:
                    # compute max weight magnitude
                    if self.extended_summaries and (self.use_swr or self.use_cbp or self.use_redo): self.compute_max_weight_magnitude()
                    # update counters
                    self.current_timestep += 1
                    current_minibatch += 1
                    # load data
                    images = self.current_train_set["image"][current_indices]
                    labels = self.current_train_set["label"][current_indices]
                    # zero the parameter gradients
                    self.optimizer.zero_grad()
                    # forward + backward + optimize
                    predictions = self.net(images)
                    loss = self.loss(predictions, labels)
                    # check if the network has diverged
                    has_diverged = torch.isnan(loss).item()
                    if has_diverged: break
                    # performed optimization step
                    loss.backward()
                    self.optimizer.step()
                    # do swr and shrink and perturb
                    if self.swr_optim is not None: self.swr_optim.step()
                    if self.use_parameter_noise: perturb_weights(self.net, self.parameter_noise_var)
                    # store reinitialization summaries
                    self.store_reinit_summaries(loss)
                    # compute training summaries
                    current_accuracy = compute_accuracy_from_batch(predictions, labels)
                    self.running_loss += loss.detach().item()
                    self.running_accuracy += current_accuracy.item()
                    if self.extended_summaries:
                        self.running_grad_magnitude += compute_average_gradient_magnitude(self.net)
                if has_diverged: break
                # store summaries
                self.store_train_summaries()
                self.store_test_summaries()
                current_test_accuracy = self.results_dict["test_accuracy_per_epoch"][self.current_epoch].item()
                pbar.set_postfix_str(f"Test Accuracy: {current_test_accuracy * 100:.2f}")
                # update epoch
                self.current_epoch += 1
            if has_diverged:
                self.handle_divergence()
                print("Training has diverged. Stopping experiment.")
                break
            # update task and reset train and test set
            self.current_task += 1
            self.current_test_set, self.current_train_set = None, None
            # handle divergence

    def load_data_set_to_device(self, imagenet_dataset: TinyImageNetDataSet, test: bool = False):
        """ Loads the current test or train set for the current task """
        self.set_data_set_state(imagenet_dataset, test=test)
        # format data set
        num_images_per_class = self.num_test_images_per_class if test else self.num_images_per_class
        num_samples = num_images_per_class * self.classes_per_task
        defaults = {"dtype": torch.float32, "device": self.device}
        data_set = {
            "image": torch.zeros((num_samples, ) + self.image_dims, **defaults),
            "label": torch.zeros((num_samples, self.classes_per_task), **defaults),
        }
        # load samples
        for i in range(len(imagenet_dataset)):
            sample = imagenet_dataset[i]
            data_set["image"][i] = sample["image"].to(self.device)
            data_set["label"][i] = sample["label"].to(self.device)
        return data_set

    def store_train_summaries(self):
        self.results_dict["avg_train_loss_per_epoch"][self.current_epoch] += self.running_loss / self.running_avg_window
        self.results_dict["avg_train_accuracy_per_epoch"][self.current_epoch] += self.running_accuracy / self.running_avg_window
        if self.extended_summaries:
            self.results_dict["avg_grad_magnitude_per_epoch"][self.current_epoch] += self.running_grad_magnitude / self.running_avg_window
        self.running_loss, self.running_accuracy, self.running_grad_magnitude = (0.0, 0.0, 0.0)

    @torch.no_grad()
    def compute_extended_results(self):
        """
        Computes the number of dead neurons, stable rank of representation, weight magnitude
        :return:
        """
        if self.current_test_set is None: raise ValueError("No test set for current task!")
        if not self.extended_summaries: return
        self.net.eval()
        # get network activations based on the current test set
        activations = []
        self.net.forward(self.current_test_set["image"], activations)
        # compute proportion of dead units
        prop_dead_units, prop_dead_conv, prop_dead_ff = compute_prop_dead_units(activations)
        # compute stable rank
        last_activations = activations[-1]
        if len(last_activations.shape) == 4:                        # convolutional layer activations
            last_activations = last_activations.mean(dim=(2, 3))    # average over kernel dimensions
        _, _, _, stable_rank = compute_matrix_rank_summaries(last_activations, use_scipy=True, return_rank=False,
                                                             return_effective_rank=False, return_approximate_rank=False,
                                                             return_abs_approximate_rank=True)
        # compute weight magnitude
        net_weight_magnitude, _ = compute_average_weight_magnitude(self.net)
        # store results
        self.results_dict["stable_rank_per_task"][self.current_task] += stable_rank
        self.results_dict["weight_magnitude_per_task"][self.current_task] += net_weight_magnitude
        self.results_dict["prop_dead_units_per_task"][self.current_task] += prop_dead_units
        if self.use_feedforward_layers:
            self.results_dict["prop_dead_conv_units_per_task"][self.current_task] += prop_dead_conv
            self.results_dict["prop_dead_ff_units_per_task"][self.current_task] += prop_dead_ff
        self.net.train()

    @torch.no_grad()
    def store_test_summaries(self):
        """ Computes test accuracy and loss and stores them in the results dictionary """
        if self.current_test_set is None: raise ValueError("No test set for current task!")
        self.net.eval()
        # get labels and predictions
        labels = self.current_test_set["label"]
        predictions = self.net.forward(self.current_test_set["image"])
        # compute loss and accuracy
        loss = self.loss(predictions, labels).item()
        accuracy = compute_accuracy_from_batch(predictions, labels).item()
        # store results
        self.results_dict["test_loss_per_epoch"][self.current_epoch] += loss
        self.results_dict["test_accuracy_per_epoch"][self.current_epoch] += accuracy
        self.net.train()

    def store_reinit_summaries(self, loss: torch.Tensor):
        """ Stores reinitialization summaries if SWR, CBP or REDO are used """
        if not (self.use_swr or self.use_cbp or self.use_redo): return
        if not self.extended_summaries: return

        if self.store_next_loss:
            self.results_dict["loss_after_reinit"].append(loss.item())
            self.store_next_loss = False

        # determine if reinitialization was performed
        swr_reinit = self.use_swr and self.swr_optim.reinit_indicator
        unit_reinit = (self.use_redo or self.use_cbp) and self.net.get_reinit_indicator()
        if not (swr_reinit or unit_reinit): return

        # store relevant summaries if reinitialization was performed
        if self.use_swr:
            num_weights_reinit = self.swr_optim.num_weights_reset
            num_units_reinit = 0
            reinit_overlap = self.swr_optim.compute_weight_reset_overlap()
            self.swr_optim.reset_reinit_indicator()
        else:   # it's using cbp or redo
            num_units_reinit, num_weights_reinit, reinit_overlap = self.net.get_reinit_summaries()
            self.net.reset_reinit_indicators()
        # sanity check
        # print(f"{num_units_reinit = }, {num_weights_reinit = }, {reinit_overlap = }")

        self.results_dict["num_weights_reinit"].append(num_weights_reinit)
        self.results_dict["reinit_overlap"].append(reinit_overlap)
        self.results_dict["reinit_step"].append(self.current_timestep)
        self.results_dict["loss_before_reinit"].append(loss.item())
        self.results_dict["max_weight_magnitude_before_reinit"].append(self.current_max_weight)
        if unit_reinit:
            self.results_dict["num_units_reinit"].append(num_units_reinit)

        self.store_next_loss = True

    def compute_max_weight_magnitude(self):
        """ Computes the maximum weight magnitude in the network """
        max_weight_magnitude = 0.0
        for p in self.net.parameters():
            if p.requires_grad:
                max_weight_magnitude = max(max_weight_magnitude, p.abs().max().item())
        self.current_max_weight = max_weight_magnitude

    def initialize_summaries(self):

        defaults = {"dtype": torch.float32, "device": self.device}
        total_num_epochs = self.num_tasks * self.epochs_per_task

        self.results_dict["all_classes"] = self.all_classes
        self.results_dict["test_loss_per_epoch"] = torch.zeros(total_num_epochs, **defaults)
        self.results_dict["test_accuracy_per_epoch"] = torch.zeros(total_num_epochs, **defaults)
        self.results_dict["avg_train_loss_per_epoch"] = torch.zeros(total_num_epochs, **defaults)
        self.results_dict["avg_train_accuracy_per_epoch"] = torch.zeros(total_num_epochs, **defaults)

        if self.extended_summaries:
            self.results_dict["avg_grad_magnitude_per_epoch"] = torch.zeros(total_num_epochs, **defaults)
            self.results_dict["stable_rank_per_task"] = torch.zeros(self.num_tasks, ** defaults)
            self.results_dict["weight_magnitude_per_task"] = torch.zeros(self.num_tasks, **defaults)
            self.results_dict["prop_dead_units_per_task"] = torch.zeros(self.num_tasks, **defaults)
            if self.use_feedforward_layers:
                self.results_dict["prop_dead_conv_units_per_task"] = torch.zeros(self.num_tasks, **defaults)
                self.results_dict["prop_dead_ff_units_per_task"] = torch.zeros(self.num_tasks, **defaults)
            if self.use_swr or self.use_cbp or self.use_redo:
                self.results_dict["num_weights_reinit"] = []
                self.results_dict["reinit_overlap"] = []
                self.results_dict["reinit_step"] = []
                self.results_dict["loss_before_reinit"] = []
                self.results_dict["loss_after_reinit"] = []
                self.results_dict["max_weight_magnitude_before_reinit"] = []
                if self.use_cbp or self.use_redo:
                    self.results_dict["num_units_reinit"] = []

    def post_process_extended_results(self):
        """ Converts results stored as lists to numpy arrays """
        for k in self.results_dict.keys():
            if torch.is_tensor(self.results_dict[k]): continue
            if isinstance(self.results_dict[k], list):
                self.results_dict[k] = np.array(self.results_dict[k], dtype=np.float32)

    def set_data_set_state(self, imagenet_dataset: TinyImageNetDataSet, test: bool = False):
        """
        Sets the experiment state to either training or testing
           test == True: dataset is set to testing and data augmentation is removed
           test == False: dataset are set to training and data augmentation is added
        """
        if test:
            imagenet_dataset.set_to_testing()
            if self.use_data_augmentation: set_tiny_imagenet_shape_and_normalization_transforms(imagenet_dataset)
        else:
            imagenet_dataset.set_to_training()
            if self.use_data_augmentation: set_tiny_imagenet_data_augmentation_transforms(imagenet_dataset)

    def handle_divergence(self):
        """ Function to handle divergence during training """
        self.results_dict["test_loss_per_epoch"][self.current_epoch:] += 1000.0
        self.results_dict["test_accuracy_per_epoch"][self.current_epoch:] += 0.5

def main():
    """
    Function for running the experiment from command line given a path to a json config file
    """
    from mlproj_manager.file_management.file_and_directory_management import read_json_file
    terminal_arguments = parse_terminal_arguments()
    experiment_parameters = read_json_file(terminal_arguments.config_file)
    file_path = os.path.dirname(os.path.abspath(__file__))

    experiment_parameters["data_path"] = file_path
    print(experiment_parameters)
    relevant_parameters = experiment_parameters["relevant_parameters"]
    results_dir_name = "{0}-{1}".format(relevant_parameters[0], experiment_parameters[relevant_parameters[0]])
    for relevant_param in relevant_parameters[1:]:
        results_dir_name += "_" + relevant_param + "-" + str(experiment_parameters[relevant_param])

    results_path = os.path.join(file_path, "results") if "results_path" not in experiment_parameters.keys() else experiment_parameters["results_path"]

    initial_time = time.perf_counter()
    exp = BinaryClassificationTinyImageNetExperiment(experiment_parameters,
                                                     results_dir=os.path.join(results_path, results_dir_name),
                                                     run_index=terminal_arguments.run_index,
                                                     verbose=terminal_arguments.verbose,
                                                     gpu_index=terminal_arguments.gpu_index)
    exp.run()
    exp.store_results()
    final_time = time.perf_counter()
    print("The running time in minutes is: {0:.2f}".format((final_time - initial_time) / 60))


if __name__ == "__main__":
    main()