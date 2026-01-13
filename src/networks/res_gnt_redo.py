from torch.nn import Conv2d, Linear, BatchNorm2d
from torch import where, rand, topk, long, empty, zeros, no_grad, tensor
from math import sqrt
import torch
import sys
from torch.nn.init import calculate_gain


def get_layer_bound(layer, init, gain):
    if isinstance(layer, Conv2d):
        return sqrt(1 / (layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]))
    elif isinstance(layer, Linear):
        if init == 'default':
            bound = sqrt(1 / layer.in_features)
        elif init == 'xavier':
            bound = gain * sqrt(6 / (layer.in_features + layer.out_features))
        elif init == 'lecun':
            bound = sqrt(3 / layer.in_features)
        else:
            bound = gain * sqrt(3 / layer.in_features)
        return bound


def get_layer_std(layer, gain):
    if isinstance(layer, Conv2d):
        return gain * sqrt(1 / (layer.in_channels * layer.kernel_size[0] * layer.kernel_size[1]))
    elif isinstance(layer, Linear):
        return gain * sqrt(1 / layer.in_features)


class ResGnTReDo(object):
    """
    Generate-and-Test algorithm for a simple resnet, assuming only one fully connected layer at the top and that
    there is no pooling at the end
    """
    def __init__(self, net, hidden_activation, decay_rate=0.99, reset_threshold=1e-4, util_type='weight',
                 reset_frequency=1000, device=torch.device("cpu")):
        super(ResGnTReDo, self).__init__()

        self.net = net
        self.bn_layers = []
        self.weight_layers = []
        self.get_weight_layers(nn_module=self.net)
        self.num_hidden_layers = len(self.weight_layers) - 1
        self.device = device

        """
        Define the hyper-parameters of the algorithm
        """
        self.reset_threshold = reset_threshold
        self.decay_rate = decay_rate
        self.reset_freq = reset_frequency
        self.util_type = util_type

        """
        Utility of all features/neurons
        """
        self.step_number = 0
        self.util, self.mean_feature_mag = [], []

        for i in range(self.num_hidden_layers):
            self.util.append(zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device))
            self.mean_feature_mag.append(zeros(self.weight_layers[i].out_channels, dtype=torch.float32, device=self.device))

        """
        Calculate uniform distribution's bound for random feature initialization
        """
        self.stds = self.compute_std(hidden_activation=hidden_activation)

    def get_weight_layers(self, nn_module: torch.nn.Module):
        if isinstance(nn_module, Conv2d) or isinstance(nn_module, Linear):
            self.weight_layers.append(nn_module)
        elif isinstance(nn_module, BatchNorm2d):
            self.bn_layers.append(nn_module)
        else:
            for m in nn_module.children():
                if hasattr(nn_module, 'downsample'):
                    if nn_module.downsample == m:   continue
                self.get_weight_layers(nn_module=m)

    def compute_std(self, hidden_activation):
        stds = []
        gain = calculate_gain(nonlinearity=hidden_activation)
        for i in range(self.num_hidden_layers):
            stds.append(get_layer_std(layer=self.weight_layers[i], gain=gain))
        stds.append(get_layer_std(layer=self.weight_layers[-1], gain=1))
        return stds

    def test_features(self, features):
        """
        Args:
            features: Activation values in the neural network
        Returns:
            Features to replace in each layer, Number of features to replace in each layer
        """
        features_to_replace = [empty(0, dtype=long) for _ in range(self.num_hidden_layers)]
        num_features_to_replace = [0 for _ in range(self.num_hidden_layers)]

        for i in range(self.num_hidden_layers):
            """
            Update feature stats
            """
            with torch.no_grad():
                if features[i].size().__len__() == 2:
                    self.mean_feature_mag[i] += (1 - self.decay_rate) * features[i].abs().mean(dim=0)
                elif features[i].size().__len__() == 4:
                    self.mean_feature_mag[i] += (1 - self.decay_rate) * features[i].abs().mean(dim=(0, 2, 3))
            """
            Find the no. of features to replace
            """
            if (self.step_number % self.reset_freq) != 0:
                continue

            """
            Calculate utility
            """
            with torch.no_grad():
                next_layer = self.weight_layers[i + 1]
                if isinstance(next_layer, Linear):
                    output_wight_mag = next_layer.weight.data.abs().mean(dim=0)
                elif isinstance(next_layer, Conv2d):
                    output_wight_mag = next_layer.weight.data.abs().mean(dim=(0, 2, 3))

                if self.util_type == 'weight':
                    self.util[i] = output_wight_mag
                elif self.util_type in ['contribution']:
                    self.util[i] = output_wight_mag * self.mean_feature_mag[i]
                elif self.util_type == "activation":
                    self.util[i] = self.mean_feature_mag[i]

            """
            Get average utility and determine threshold
            """
            average_utility = self.util[i].mean().item()
            threshold = average_utility * self.reset_threshold

            """
            Find features to replace in the current layer
            """
            new_features_to_replace = torch.where(self.util[i].data <= threshold)[0]
            num_new_features_to_replace = new_features_to_replace.size()[0]

            """
            Initialize utility for new features
            """
            self.util[i][new_features_to_replace] = 0

            num_features_to_replace[i] = num_new_features_to_replace
            features_to_replace[i] = new_features_to_replace

        return features_to_replace, num_features_to_replace

    def gen_new_features(self, features_to_replace, num_features_to_replace):
        """
        Generate new features: Reset input and output weights for low utility features
        """
        with torch.no_grad():
            for i in range(self.num_hidden_layers):
                if num_features_to_replace[i] == 0:
                    continue
                print(f"Layer {i}: Replacing {num_features_to_replace[i]} features out of {self.weight_layers[i].out_channels}")
                print(f"Features: {features_to_replace[i]}")
                current_layer, next_layer = self.weight_layers[i], self.weight_layers[i+1]

                current_layer.weight.data[features_to_replace[i], :] *= 0.0
                current_layer.weight.data[features_to_replace[i], :] += \
                    empty([num_features_to_replace[i]] + list(current_layer.weight.shape[1:]), device=self.device).normal_(std=self.stds[i])

                current_layer.bias.data[features_to_replace[i]] *= 0.0
                """
                Set the outgoing weights to zero
                """
                next_layer.weight.data[:, features_to_replace[i]] = 0
                """
                Reset the corresponding batchnorm layers
                """
                self.bn_layers[i].bias[features_to_replace[i]] *= 0.0
                self.bn_layers[i].weight[features_to_replace[i]] *= 0.0
                self.bn_layers[i].weight[features_to_replace[i]] += 1.0
                self.bn_layers[i].running_mean[features_to_replace[i]] *= 0.0
                self.bn_layers[i].running_var[features_to_replace[i]] *= 0.0
                self.bn_layers[i].running_var[features_to_replace[i]] += 1.0

    def gen_and_test(self, features):
        """
        Perform generate-and-test
        :param features: activation of hidden units in the neural network
        """
        if not isinstance(features, list):
            print('features passed to generate-and-test should be a list')
            sys.exit()
        self.step_number += 1
        features_to_replace, num_features_to_replace = self.test_features(features=features)
        self.gen_new_features(features_to_replace, num_features_to_replace)