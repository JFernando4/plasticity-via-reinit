# built-in libraries
import time
import os
import pickle

# third party libraries
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# from ml project manager
from mlproj_manager.problems import CifarDataSet
from mlproj_manager.util import access_dict, turn_off_debugging_processes

from src import kaiming_init_resnet_module, build_resnet18, ResGnT, ResGnTReDo, init_batch_norm_module
from src.swr_functions import SelectiveWeightReinitialization, get_network_init_parameters
from src.networks import perturb_weights
from src.utils import get_cifar_data, compute_accuracy_from_batch, parse_terminal_arguments
from src.utils import IncrementalCIFARExperimentBase
from src.utils import save_model_parameters, set_random_seed


class ResNetIncrementalCIFARExperiment(IncrementalCIFARExperimentBase):

    def __init__(self, exp_params: dict, results_dir: str, run_index: int, verbose=True, gpu_index=0):
        super().__init__(exp_params, results_dir, run_index, verbose)

        # set debugging options for pytorch
        turn_off_debugging_processes(access_dict(exp_params, key="debug", default=True, val_type=bool))
        # define torch device
        gpu_index = access_dict(exp_params, "gpu_index", default=gpu_index, val_type=int)
        self.device = torch.device(f"cuda:{gpu_index}" if torch.cuda.is_available() else "cpu")

        """ For reproducibility """
        set_random_seed(self.run_index)

        """ Experiment parameters """
        self.data_path = exp_params["data_path"]

        # problem definition parameters
        self.num_epochs = access_dict(exp_params, "num_epochs", default=1, val_type=int)
        self.current_num_classes = access_dict(exp_params, "initial_num_classes", default=5, val_type=int)
        self.fixed_classes = access_dict(exp_params, "fixed_classes", default=True, val_type=bool)
        self.use_best_network = access_dict(exp_params, "use_best_network", default=False, val_type=bool)
        self.compare_loss = access_dict(exp_params, "compare_loss", default=False, val_type=bool)

        # optimization parameters
        self.stepsize = exp_params["stepsize"]
        self.weight_decay = exp_params["weight_decay"]
        self.momentum = exp_params["momentum"]
        self.use_lr_schedule = access_dict(exp_params, "use_lr_schedule", default=False, val_type=bool)

        # network resetting parameters
        self.reset_head = access_dict(exp_params, "reset_head", default=False, val_type=bool)
        self.reset_network = access_dict(exp_params, "reset_network", default=False, val_type=bool)
        self.reset_bn = access_dict(exp_params, "reset_bn", default=False, val_type=bool)

        # SWR parameters
        self.reinit_freq = access_dict(exp_params, "reinit_freq", default=0, val_type=int)
        self.reinit_factor = access_dict(exp_params, "reinit_factor", default=0.0, val_type=float)
        self.utility_function = access_dict(exp_params, "utility_function", default="none", val_type=str, choices=["none", "magnitude", "gradient"])
        self.pruning_method = access_dict(exp_params, "pruning_method", default="none", val_type=str, choices=["none", "proportional", "threshold"])
        self.reinit_strat = access_dict(exp_params, "reinit_strat", default="none", val_type=str, choices=["none", "mean", "resample"])
        self.use_swr = (self.pruning_method != "none") and (self.reinit_strat != "none") and (self.reinit_freq > 0) and (self.reinit_factor > 0.0)

        # cbp parameters
        self.replacement_rate = access_dict(exp_params, "replacement_rate", default=None, val_type=float)
        self.maturity_threshold = access_dict(exp_params, "maturity_threshold", default=None, val_type=int)
        self.use_cbp = (self.replacement_rate is not None) and (self.maturity_threshold is not None)

        # ReDo parameters
        self.redo_reinit_frequency = access_dict(exp_params, "redo_reinit_frequency", default=None, val_type=int)
        self.redo_reinit_threshold = access_dict(exp_params, "redo_reinit_threshold", default=None, val_type=float)
        self.redo_utility = access_dict(exp_params, "redo_utility", default="activation", val_type=str)
        self.use_redo = (self.redo_reinit_frequency is not None) and (self.redo_reinit_threshold is not None)

        # for ReDo and CBP
        self.decay_rate = access_dict(exp_params, "decay_rate", default=0.99, val_type=float)

        # shrink and perturb parameters
        self.parameter_noise_var = access_dict(exp_params, "parameter_noise_var", default=0.0, val_type=float)
        self.use_parameter_noise = self.parameter_noise_var > 0.0

        """ Training constants """
        self.batch_sizes = {"train": 90, "test": 100, "validation": 50}
        self.num_classes = 100
        self.image_dims = (32, 32, 3)
        self.num_images_per_epoch = 50000
        self.num_images_per_class = 450
        self.num_workers = 1 if self.device.type == "cpu" else 12  # for the data loader, change this to number of available cpus

        """ Network set up """
        # initialize network
        self.net = build_resnet18(num_classes=self.num_classes, norm_layer=torch.nn.BatchNorm2d)
        self.net.apply(kaiming_init_resnet_module)
        self.net.to(self.device)

        # initialize optimizer and loss function
        self.optim = torch.optim.SGD(self.net.parameters(), lr=self.stepsize, momentum=self.momentum, weight_decay=self.weight_decay)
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
                                                             decay_rate=0.0)

        # initialize cbp or redo
        self.resgnt = None
        if self.use_cbp:
            self.resgnt = ResGnT(net=self.net,
                                 hidden_activation="relu",
                                 replacement_rate=self.replacement_rate,
                                 decay_rate=self.decay_rate,
                                 util_type="contribution",
                                 maturity_threshold=self.maturity_threshold,
                                 device=self.device)

        self.resgnt_redo = None
        if self.use_redo:
            self.resgnt_redo = ResGnTReDo(net=self.net,
                                          hidden_activation="relu",
                                          decay_rate=self.decay_rate,
                                          util_type=self.redo_utility,
                                          reset_frequency=self.redo_reinit_frequency,
                                          reset_threshold=self.redo_reinit_threshold,
                                          device=self.device)

        # initialize training counters
        self.current_epoch = 0
        self.current_minibatch = 0

        """ For data partitioning """
        self.class_increase = 5
        self.class_increase_frequency = 200
        self.all_classes = np.random.permutation(self.num_classes)
        self.best_accuracy = torch.tensor(0.0, device=self.device, dtype=torch.float32)
        self.best_loss = torch.ones_like(self.best_accuracy) * torch.inf
        self.best_model_parameters = {}

        """ For creating experiment checkpoints """
        self.checkpoint_save_frequency = self.class_increase_frequency  # save every time a new class is added
        self.experiment_checkpoints_dir_path = os.path.join(self.results_dir, "experiment_checkpoints")
        self.checkpoint_identifier_name = "current_epoch"
        self.delete_old_checkpoints = True

        """ For summaries """
        self.running_avg_window = 25
        self.current_running_avg_step, self.running_loss, self.running_accuracy = (0, 0.0, 0.0)
        self._initialize_summaries()

    # ----------------------------- For saving and loading experiment checkpoints ----------------------------- #
    def get_experiment_checkpoint(self):
        """ Creates a dictionary with all the necessary information to pause and resume the experiment """

        partial_results = {}
        for k, v in self.results_dict.items():
            partial_results[k] = v if not isinstance(v, torch.Tensor) else v.cpu()

        checkpoint = {
            "model_weights": self.net.state_dict(),
            "optim_state": self.optim.state_dict(),
            "swr_optim_state": self.swr_optim.state_dict() if self.use_swr else None,
            "resgnt": self.resgnt if self.use_cbp else None,
            "resgnt_redo": self.resgnt_redo if self.use_redo else None,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(),
            "epoch_number": self.current_epoch,
            "current_minibatch": self.current_minibatch,
            "current_num_classes": self.current_num_classes,
            "all_classes": self.all_classes,
            "current_running_avg_step": self.current_running_avg_step,
            "partial_results": partial_results
        }

        return checkpoint

    def load_checkpoint_data_and_update_experiment_variables(self, file_path):
        """
        Loads the checkpoint and assigns the experiment variables the recovered values
        :param file_path: path to the experiment checkpoint
        :return: (bool) if the variables were succesfully loaded
        """

        with open(file_path, mode="rb") as experiment_checkpoint_file:
            checkpoint = pickle.load(experiment_checkpoint_file)

        self.net.load_state_dict(checkpoint["model_weights"])
        self.optim.load_state_dict(checkpoint["optim_state"])
        if self.use_swr:
            self.swr_optim.load_state_dict(checkpoint["swr_optim_state"])
        if self.use_cbp:
            self.resgnt = checkpoint["resgnt"]
        if self.use_redo:
            self.resgnt_redo = checkpoint["resgnt_redo"]
        torch.set_rng_state(checkpoint["torch_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng_state"])
        self.current_epoch = checkpoint["epoch_number"]
        self.current_minibatch = checkpoint["current_minibatch"]
        self.current_num_classes = checkpoint["current_num_classes"]
        self.all_classes = checkpoint["all_classes"]
        self.current_running_avg_step = checkpoint["current_running_avg_step"]

        partial_results = checkpoint["partial_results"]
        for k, v in self.results_dict.items():
            self.results_dict[k] = partial_results[k] if not isinstance(partial_results[k], torch.Tensor) else partial_results[k].to(self.device)

        if self.reset_bn:
            self.net.apply(init_batch_norm_module)

    # ------------------------------------- For running the experiment ------------------------------------- #
    def run(self):
        # load data
        training_data, training_dl = get_cifar_data(self.data_path, train=True, validation=False,
                                                    batch_size=self.batch_sizes["train"], num_workers=self.num_workers)
        val_data, val_dl = get_cifar_data(self.data_path, train=True, validation=True,
                                          batch_size=self.batch_sizes["validation"], num_workers=self.num_workers)
        test_data, test_dl = get_cifar_data(self.data_path, train=False, batch_size=self.batch_sizes["test"],
                                            num_workers=self.num_workers)
        # load checkpoint if available
        self.load_experiment_checkpoint()
        # train network
        self.train(train_dataloader=training_dl, test_dataloader=test_dl, val_dataloader=val_dl, test_data=test_data,
                   training_data=training_data, val_data=val_data)

        self.post_process_results()
        # summaries stored in memory automatically if using mlproj_manager

    def train(self, train_dataloader: DataLoader, test_dataloader: DataLoader, val_dataloader: DataLoader,
              test_data: CifarDataSet, training_data: CifarDataSet, val_data: CifarDataSet):

        # partition data
        training_data.select_new_partition(self.all_classes[:self.current_num_classes])
        test_data.select_new_partition(self.all_classes[:self.current_num_classes])
        val_data.select_new_partition(self.all_classes[:self.current_num_classes])

        save_model_parameters(self.results_dir, self.run_index, self.current_epoch, self.net)

        # start training
        for e in range(self.current_epoch, self.num_epochs):
            self._print("\tEpoch number: {0}".format(e + 1))
            self.set_lr()

            epoch_start = time.perf_counter()
            for step_number, sample in enumerate(tqdm(train_dataloader)):
                # sample observationa and target
                image = sample["image"].to(self.device)
                label = sample["label"].to(self.device)

                # reset gradients
                for param in self.net.parameters(): param.grad = None   # apparently faster than optim.zero_grad()

                # compute prediction and loss
                current_features = [] if (self.use_cbp or self.use_redo) else None
                predictions = self.net.forward(image, current_features)[:, self.all_classes[:self.current_num_classes]]
                current_loss = self.loss(predictions, label)
                detached_loss = current_loss.detach().clone()

                # backpropagate and update weights
                current_loss.backward()
                self.optim.step()
                # use swr
                if self.swr_optim is not None:
                    self.swr_optim.step()
                    self.store_num_replaced()
                # use cbp
                if self.use_cbp: self.resgnt.gen_and_test(current_features)
                # use redo
                if self.use_redo: self.resgnt_redo.gen_and_test(current_features)
                # use shrink and perturb
                if self.use_parameter_noise: perturb_weights(self.net, self.parameter_noise_var)

                # store summaries
                current_accuracy = compute_accuracy_from_batch(predictions, label)
                self.running_loss += detached_loss
                self.running_accuracy += current_accuracy.detach()
                if (step_number + 1) % self.running_avg_window == 0:
                    self._store_training_summaries()

                self.current_minibatch += 1

            epoch_end = time.perf_counter()
            self._store_test_summaries(test_dataloader,
                                       val_dataloader, epoch_number=e, epoch_runtime=epoch_end - epoch_start)
            self.current_epoch += 1

            self.extend_classes(training_data, test_data, val_data)

            if self.current_epoch % self.checkpoint_save_frequency == 0:
                self.save_experiment_checkpoint()

    def set_lr(self):
        """ Changes the learning rate of the optimizer according to the current epoch of the task """
        if not self.use_lr_schedule: return

        current_stepsize = None
        if (self.current_epoch % self.class_increase_frequency) == 0:
            current_stepsize = self.stepsize
        elif (self.current_epoch % self.class_increase_frequency) == 60:
            current_stepsize = round(self.stepsize * 0.2, 5)
        elif (self.current_epoch % self.class_increase_frequency) == 120:
            current_stepsize = round(self.stepsize * (0.2 ** 2), 5)
        elif (self.current_epoch % self.class_increase_frequency) == 160:
            current_stepsize = round(self.stepsize * (0.2 ** 3), 5)

        if current_stepsize is not None:
            for g in self.optim.param_groups:
                g['lr'] = current_stepsize
            self._print("\tCurrent stepsize: {0:.5f}".format(current_stepsize))

    def extend_classes(self, training_data: CifarDataSet, test_data: CifarDataSet, val_data: CifarDataSet):
        """
        Adds one new class to the data set with certain frequency
        """
        if (self.current_epoch % self.class_increase_frequency) == 0 and (not self.fixed_classes):
            self._print("Best accuracy in the task: {0:.4f}".format(self.best_accuracy))
            if self.use_best_network:
                self.net.load_state_dict(self.best_model_parameters)
            self.best_accuracy = torch.zeros_like(self.best_accuracy)
            self.best_loss = torch.ones_like(self.best_accuracy) * torch.inf
            self.best_model_parameters = {}
            save_model_parameters(self.results_dir, self.run_index, self.current_epoch, self.net)

            if self.current_num_classes == self.num_classes: return

            self.current_num_classes += self.class_increase
            training_data.select_new_partition(self.all_classes[:self.current_num_classes])
            test_data.select_new_partition(self.all_classes[:self.current_num_classes])
            val_data.select_new_partition(self.all_classes[:self.current_num_classes])

            self._print("\tNew class added...")
            if self.reset_head:
                kaiming_init_resnet_module(self.net.fc)
            if self.reset_network:
                self.net.apply(kaiming_init_resnet_module)
            if self.reset_bn:
                self.net.apply(init_batch_norm_module)
            return True
        return False


def main():
    """
    Function for running the experiment from command line given a path to a json config file
    """
    from mlproj_manager.file_management.file_and_directory_management import read_json_file
    terminal_arguments = parse_terminal_arguments()
    experiment_parameters = read_json_file(terminal_arguments.config_file)
    file_path = os.path.dirname(os.path.abspath(__file__))
    experiment_parameters["data_path"] = os.path.join(file_path, "data")
    print(experiment_parameters)

    relevant_parameters = experiment_parameters["relevant_parameters"]
    results_dir_name = "{0}-{1}".format(relevant_parameters[0], experiment_parameters[relevant_parameters[0]])
    for relevant_param in relevant_parameters[1:]:
        results_dir_name += "_" + relevant_param + "-" + str(experiment_parameters[relevant_param])

    results_path = os.path.join(file_path, "results") if "results_path" not in experiment_parameters.keys() else experiment_parameters["results_path"]

    initial_time = time.perf_counter()
    exp = ResNetIncrementalCIFARExperiment(experiment_parameters,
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
