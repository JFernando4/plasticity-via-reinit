import torch
from torch import nn
from math import sqrt
from torch.nn.init import calculate_gain
from .reinitialization_layers import call_reinit, log_features


def get_conv_layer_bound(layer: torch.nn.Conv2d, init: str, gain: float):
    if isinstance(layer, nn.Conv2d):
        fan_in, fan_out = torch.nn.init._calculate_fan_in_and_fan_out(layer.weight)
        if init == 'xavier':
            bound = gain * sqrt(6 / (fan_in + fan_out))
        else:   # kaiming
            bound = gain * sqrt(3 / fan_in)
        return bound
    else:
        raise ValueError("Only Conv2d layers are supported.")


def get_conv_layer_std(layer: torch.nn.Conv2d, init: str, gain: float):
    if isinstance(layer, nn.Conv2d):
        fan_in, fan_out = torch.nn.init._calculate_fan_in_and_fan_out(layer.weight)
        if init == 'xavier':
            bound = gain * sqrt(2 / (fan_in + fan_out))
        else:   # kaiming
            bound = gain * sqrt(1 / fan_in)
        return bound
    else:
        raise ValueError("Only Conv2d layers are supported.")


class ReinitializationConvLayer(nn.Module):

    def __init__(self,
                 in_layer: nn.Conv2d,
                 out_layer: [nn.Conv2d, nn.Linear],
                 ln_layer: nn.LayerNorm = None,
                 use_reparam_ln: bool = False,
                 bn_layer: nn.BatchNorm2d = None,
                 num_last_filter_outputs: int = 1,
                 init: str ='kaiming',
                 normal_init: bool = False,
                 act_type: str ='relu',
                 decay_rate: float =0.0,
                 track_summaries: bool = False
                 ):

        super().__init__()
        if type(in_layer) is not nn.Conv2d:
            raise Warning("Make sure in_layer is a convolutional layer")
        if type(out_layer) not in [nn.Linear, nn.Conv2d]:
            raise Warning("Make sure out_layer is a convolutional or linear layer")

        self.in_layer = in_layer
        self.out_layer = out_layer
        self.ln_layer = ln_layer
        self.bn_layer = bn_layer
        self.num_last_filter_outputs = num_last_filter_outputs  # only used when out_layer is linear, size filters in in_layer, e.g., 9 for a 3x3 filter
        self.use_reparam_ln = use_reparam_ln
        self.normal_init = normal_init
        self.decay_rate = decay_rate
        self.ages = None        # should be initialized by the user
        self.features = None    # should be initialized by the user
        self.util_type = None   # should be initialized by the user
        self.util = None        # should be initialized by the user

        """
        Indicators for different events
        """
        self.track_summaries = track_summaries
        self.replace_feature_event_indicator = False
        self.num_units_reset = 0
        self.previous_mask = None
        self.current_mask = None

        """
        Calculate uniform distribution's bound or normal distribution std for random feature initialization
        """
        self.bound = get_conv_layer_bound(layer=self.in_layer, init=init, gain=calculate_gain(nonlinearity=act_type))
        self.std = get_conv_layer_std(layer=self.in_layer, init=init, gain=calculate_gain(nonlinearity=act_type))


    def forward(self, _input):
        return _input

    def reinit(self):
        """
        Perform selective reinitialization
        """
        features_to_replace_input_indices, features_to_replace_output_indices = self.get_features_to_reinit()
        self.reinit_features(features_to_replace_input_indices, features_to_replace_output_indices)

    def reinit_features(self, features_to_replace_input_indices, features_to_replace_output_indices):
        """
        Reset input and output weights for low utility features
        """
        with torch.no_grad():
            num_features_to_replace = features_to_replace_input_indices.shape[0]
            if num_features_to_replace == 0: return
            self.in_layer.weight.data[features_to_replace_input_indices, :] *= 0.0
            if self.normal_init:
                self.in_layer.weight.data[features_to_replace_input_indices, :] += \
                    torch.empty([num_features_to_replace] + list(self.in_layer.weight.shape[1:]), device=self.util.device).normal_(0, self.std)
            else:
                self.in_layer.weight.data[features_to_replace_input_indices, :] += \
                    torch.empty([num_features_to_replace] + list(self.in_layer.weight.shape[1:]), device=self.util.device).uniform_(-self.bound, self.bound)
            self.in_layer.bias.data[features_to_replace_input_indices] *= 0

            self.out_layer.weight.data[:, features_to_replace_output_indices] = 0
            if self.ages is not None:
                self.ages[features_to_replace_input_indices] = 0

            """
            Reset the corresponding batchnorm/layernorm layers
            """
            if self.bn_layer is not None:
                self.bn_layer.bias.data[features_to_replace_input_indices] = 0.0
                self.bn_layer.weight.data[features_to_replace_input_indices] = 1.0
                self.bn_layer.running_mean.data[features_to_replace_input_indices] = 0.0
                self.bn_layer.running_var.data[features_to_replace_input_indices] = 1.0
            if self.ln_layer is not None:
                self.ln_layer.bias.data[features_to_replace_input_indices] = 0.0
                new_ln_val = 0.0 if self.use_reparam_ln else 1.0
                self.ln_layer.weight.data[features_to_replace_input_indices] = new_ln_val

            # for summaries
            self.replace_feature_event_indicator = True
            self.num_units_reset = num_features_to_replace
            # sanity checks
            # weights_reinitialized = self.in_layer.bias.data[features_to_replace_input_indices].numel() + self.in_layer.weight.data[features_to_replace_input_indices, :].numel() + self.out_layer.weight.data[:, features_to_replace_output_indices].numel()
            # print(f"Reinitialized {num_features_to_replace} features ({weights_reinitialized} weights) in layer with {self.in_layer.out_channels} features.")
            if self.track_summaries:
                self.previous_mask = self.current_mask
                self.current_mask = torch.zeros(self.in_layer.out_channels, dtype=torch.float32, device=self.util.device)
                self.current_mask[features_to_replace_input_indices] = 1.0

    def compute_unit_reset_overlap(self):
        """ Returns the overlap between the current and previous reset masks """
        if self.previous_mask is None:
            return 0.0
        else:
            return (self.previous_mask * self.current_mask).sum().item()

    def reset_indicators(self):
        self.replace_feature_event_indicator = False
        self.num_units_reset = 0

    def compute_instantaneous_utility(self):
        if self.features is None:
            raise AttributeError("The features should be computed before calling this function! "
                                 "Something went wrong during the forward pass.")

        if self.util_type == "contribution":
            if isinstance(self.out_layer, torch.nn.Linear):
                # mean(dim=0) computes the mean across the output of the linear layer
                # view(-1, self.num_last_filter_outputs) flattens the filter dimensions, the resulting
                # tensor has dims (num_in_layer_input_filters, filter_height x filter_width)
                output_weight_mag = self.out_layer.weight.data.abs().mean(dim=0).view(-1, self.num_last_filter_outputs)
                # mean(dim=0) computes the mean across the mini-batch
                # view(-1, self.num_last_filter_outputs) flattens the filter dimensions, the resulting
                # tensor has dims (num_in_layer_input_filters, filter_height x filter_width)
                # mean(dim=1) computes the mean across filter size, filter size = filter_height * filter_width
                return (output_weight_mag * self.features.abs().mean(dim=0).view(-1, self.num_last_filter_outputs)).mean(dim=1)
            else:  # conv layer
                # 0 = output channels, 2 = filter height, 3 = filter width
                output_weight_mag = self.out_layer.weight.data.abs().mean(dim=(0, 2, 3))
                # 0 = mini-batch size, 2 = filter height, 3 = filter width
                return output_weight_mag * self.features.abs().mean(dim=(0, 2, 3))

        elif self.util_type == "magnitude":
            if isinstance(self.out_layer, torch.nn.Linear):
                # 0 = output channels, 1 = filter size
                return self.out_layer.weight.data.abs().mean(dim=0).view(-1, self.num_last_filter_outputs).mean(dim=1)
            else:
                # 0 = output channels, 1 = filter height, 2 = filter width
                return self.out_layer.weight.data.abs().mean(dim=(0, 2, 3))

        elif self.util_type == "gradient":
            output_weights_times_grad = self.out_layer.weight.data * self.out_layer.weight.grad.data
            if isinstance(self.out_layer, torch.nn.Linear):
                # 0 = output channels, 1 = filter size
                return output_weights_times_grad.abs().mean(dim=0).view(-1,self.num_last_filter_outputs).mean(dim=1)
            else:
                # 0 = output channels, 2 = filter height, 3 = filter width
                return output_weights_times_grad.abs().mean(dim=(0,2,3))

        elif self.util_type == "activation":
            if isinstance(self.out_layer, torch.nn.Linear):
                # 0 = mini-batch size, 1 = filter size
                return self.features.abs().mean(dim=0).view(-1, self.num_last_filter_outputs).mean(dim=1)
            else:
                # 0 = mini-batch size, 2 = filter height, 3 = filter width
                return self.features.abs().mean(dim=(0, 2, 3))
        else:
            raise ValueError(f"Unknown util type: {self.util_type}")


class CBPConv(ReinitializationConvLayer):
    def __init__(
            self,
            in_layer: nn.Conv2d,
            out_layer: [nn.Conv2d, nn.Linear],
            ln_layer: nn.LayerNorm = None,
            use_reparam_ln: bool = False,
            bn_layer: nn.BatchNorm2d = None,
            num_last_filter_outputs: int = 1,
            init: str = 'kaiming',
            normal_init: bool = False,
            act_type: str ='relu',
            decay_rate: int = 0,
            replacement_rate: float = 1e-5,
            maturity_threshold: int = 1000,
            util_type: str = 'contribution',
            track_summaries: bool = False,
            **kwargs
    ):
        super().__init__(in_layer, out_layer, ln_layer, use_reparam_ln, bn_layer, num_last_filter_outputs, init,
                         normal_init, act_type, decay_rate, track_summaries)
        if type(in_layer) is not nn.Conv2d:
            raise Warning("Make sure in_layer is a convolutional layer")
        if type(out_layer) not in [nn.Linear, nn.Conv2d]:
            raise Warning("Make sure out_layer is a convolutional or linear layer")

        """
        Define the hyper-parameters of Continual Backpropagation
        """
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.util_type = util_type
        """
        Register hooks
        """
        if self.replacement_rate > 0.0:
            self.register_full_backward_hook(call_reinit)
            self.register_forward_hook(log_features)
        """
        Utility of all features/neurons
        """
        self.util = nn.Parameter(torch.zeros(self.in_layer.out_channels), requires_grad=False)
        self.ages = nn.Parameter(torch.zeros(self.in_layer.out_channels), requires_grad=False)
        self.accumulated_num_features_to_replace = nn.Parameter(torch.zeros(1), requires_grad=False)

    def get_features_to_reinit(self):
        """
        Returns: Features to replace
        """
        features_to_replace_input_indices = torch.empty(0, dtype=torch.long, device=self.util.device)
        features_to_replace_output_indices = torch.empty(0, dtype=torch.long, device=self.util.device)
        self.ages += 1
        """
        Calculate number of features to replace
        """
        eligible_feature_indices = torch.where(self.ages > self.maturity_threshold)[0]
        if eligible_feature_indices.shape[0] == 0:  return features_to_replace_input_indices, features_to_replace_output_indices

        num_new_features_to_replace = self.replacement_rate * eligible_feature_indices.shape[0]
        self.accumulated_num_features_to_replace += num_new_features_to_replace
        if self.accumulated_num_features_to_replace < 1:    return features_to_replace_input_indices, features_to_replace_output_indices

        num_new_features_to_replace = int(self.accumulated_num_features_to_replace)
        self.accumulated_num_features_to_replace -= num_new_features_to_replace
        """
        Calculate feature utility
        """
        self.util.data = self.compute_instantaneous_utility()
        """
        Find features with smallest utility
        """
        new_features_to_replace = torch.topk(-self.util[eligible_feature_indices], num_new_features_to_replace)[1]
        new_features_to_replace = eligible_feature_indices[new_features_to_replace]
        features_to_replace_input_indices, features_to_replace_output_indices = new_features_to_replace, new_features_to_replace

        if isinstance(self.in_layer, torch.nn.Conv2d) and isinstance(self.out_layer, torch.nn.Linear):
            features_to_replace_output_indices = (
                    (new_features_to_replace * self.num_last_filter_outputs).repeat_interleave(self.num_last_filter_outputs) +
                    torch.tensor([i for i in range(self.num_last_filter_outputs)], device=new_features_to_replace.device).repeat(new_features_to_replace.size()[0]))
        return features_to_replace_input_indices, features_to_replace_output_indices


class ReDoConv(ReinitializationConvLayer):

    def __init__(
            self,
            in_layer: nn.Conv2d,
            out_layer: [nn.Conv2d, nn.Linear],
            ln_layer: nn.LayerNorm = None,
            use_reparam_ln: bool = False,
            bn_layer: nn.BatchNorm2d = None,
            num_last_filter_outputs: int = 1,
            init: str = 'kaiming',
            normal_init: bool = False,
            act_type: str ='relu',
            decay_rate: int = 0,
            reinit_frequency: int = 128,
            reinit_threshold: float = 0.1,
            util_type: str = 'original',
            track_summaries: bool = False,
            **kwargs
    ):
        super().__init__(in_layer, out_layer, ln_layer, use_reparam_ln, bn_layer, num_last_filter_outputs, init,
                         normal_init, act_type, decay_rate, track_summaries)
        if type(in_layer) is not nn.Conv2d:
            raise Warning("Make sure in_layer is a convolutional layer")
        if type(out_layer) not in [nn.Linear, nn.Conv2d]:
            raise Warning("Make sure out_layer is a convolutional or linear layer")
        """
        Define the hyper-parameters of ReDo
        """
        self.reinit_frequency = reinit_frequency
        self.reinit_threshold = reinit_threshold
        self.util_type = util_type
        """
        Register hooks
        """
        if self.reinit_threshold > 0.0:
            self.register_full_backward_hook(call_reinit)
            self.register_forward_hook(log_features)
        """
        Utility of all features/neurons
        """
        self.step_count = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.util = nn.Parameter(torch.zeros(self.in_layer.out_channels), requires_grad=False)

    def get_features_to_reinit(self):
        """
        Returns: Features to replace
        """
        features_to_replace_input_indices = torch.empty(0, dtype=torch.long, device=self.util.device)
        features_to_replace_output_indices = torch.empty(0, dtype=torch.long, device=self.util.device)
        self.step_count += 1
        """
        Determine whether to replace features
        """
        if self.step_count % self.reinit_frequency != 0: return features_to_replace_input_indices, features_to_replace_output_indices
        """
        Calculate feature utility
        """
        self.util.data = self.compute_instantaneous_utility()
        """
        Get average utility and determine threshold
        """
        average_utility = self.util.data.mean()
        threshold = average_utility * self.reinit_threshold
        new_features_to_replace = torch.where(self.util.data <= threshold)[0]
        features_to_replace_input_indices, features_to_replace_output_indices = new_features_to_replace, new_features_to_replace

        if isinstance(self.in_layer, torch.nn.Conv2d) and isinstance(self.out_layer, torch.nn.Linear):
            features_to_replace_output_indices = (
                    (new_features_to_replace * self.num_last_filter_outputs).repeat_interleave(self.num_last_filter_outputs) +
                    torch.tensor([i for i in range(self.num_last_filter_outputs)], device=new_features_to_replace.device).repeat(new_features_to_replace.size()[0]))
        return features_to_replace_input_indices, features_to_replace_output_indices


