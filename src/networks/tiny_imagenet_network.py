from .reinitialization_layers import CBPLinear, ReDoLinear
from .reinitialization_conv_layers import CBPConv, ReDoConv

import torch

INPUT_DIMS = (3, 64, 64)
NUM_CLASSES = 2

class ConvNet(torch.nn.Module):
    """
    Convolutional neural network with ReLu activations for Tiny ImageNet
    """

    def __init__(self,
                 use_feedforward_layers: bool = False,
                 use_average_pooling: bool = False,
                 use_cbp: bool = False,
                 replacement_rate: float = 0.0,
                 maturity_threshold: float = 0.0,
                 cbp_util: str = "contribution",
                 use_redo: bool = False,
                 reinit_frequency: int = 0,
                 reinit_threshold: float = 0.0,
                 redo_util: str = "original",
                 reinit_before_pool: bool = False,
                 track_summaries: bool = False
                 ):
        super().__init__()

        self.use_feedforward_layers = use_feedforward_layers
        # average pooling: last pooling layer is adaptive average pooling to (1,1), it reduces (4,4) channels into (1,1)
        self.use_average_pooling = use_average_pooling
        self.use_reinit = (use_redo or use_cbp)
        self.reinit_before_pool = reinit_before_pool and self.use_reinit
        self.reinit_after_pool = (not reinit_before_pool) and self.use_reinit
        if use_redo and use_cbp: raise ValueError("Cannot use ReDo and CBP at the same time!")


        conv_reinit_class = CBPConv if use_cbp else ReDoConv
        linear_reinit_class = CBPLinear if use_cbp else ReDoLinear
        reinit_arguments = {"replacement_rate": replacement_rate, "maturity_threshold": maturity_threshold,
                            "reinit_frequency": reinit_frequency, "reinit_threshold": reinit_threshold,
                            "util_type": cbp_util if use_cbp else redo_util, "normal_init": True,
                            "track_summaries": track_summaries}

        out_channels = (32, 64, 128)
        fc_hidden_dims = 128
        conv_params = {"kernel_size": 3, "stride": 2, "padding": 1}
        pool_params = {"kernel_size": 3, "stride": 1, "padding": 1}
        num_conv_layers = 3

        # first layer
        # the order in which this is written is also the order of operations, except for reinit layers
        conv1_stride = 4
        self.conv1 = torch.nn.Conv2d(INPUT_DIMS[0], out_channels=out_channels[0], kernel_size=7, stride=conv1_stride, padding=3)
        self.relu1 = torch.nn.ReLU()
        self.max_pool1 = torch.nn.MaxPool2d(**pool_params)

        # second layer
        self.conv2 = torch.nn.Conv2d(out_channels[0], out_channels=out_channels[1], kernel_size=5, stride=conv_params["stride"], padding=2)
        # reinit layers have to wait until the corresponding input and output layers are instantiated, but they're
        # applied immediately after pooling, e.g., after self.max_pool1 for the layer in the line below
        self.reinit_conv1_to_conv2 = conv_reinit_class(self.conv1, self.conv2, **reinit_arguments) if self.use_reinit else None
        self.relu2 = torch.nn.ReLU()
        self.max_pool2 = torch.nn.MaxPool2d(**pool_params)

        # third layer
        self.conv3 = torch.nn.Conv2d(out_channels[1], out_channels=out_channels[2], **conv_params)
        self.reinit_conv2_to_conv3 = conv_reinit_class(self.conv2, self.conv3, **reinit_arguments) if self.use_reinit else None
        self.relu3 = torch.nn.ReLU()
        self.last_pool = torch.nn.MaxPool2d(**pool_params) if not self.use_average_pooling else torch.nn.AdaptiveAvgPool2d((1,1))

        # compute shape after flattening
        shrink_factor = conv1_stride * (conv_params["stride"] ** (num_conv_layers - 1))
        last_channel_size = (INPUT_DIMS[1] // shrink_factor) * (INPUT_DIMS[2] // shrink_factor) if not self.use_average_pooling else 1
        fc_input_dims = int(out_channels[2] * last_channel_size)

        # feed-forward layers
        self.ff1, self.ff1_relu, self.ff2, self.ff2_relu = None, None, None, None,
        self.reinit_conv3_to_ff1, self.reinit_ff1_to_ff2, self.last_reinit = None, None, None
        if self.use_feedforward_layers:
            # feed-forward layer 1
            self.ff1 = torch.nn.Linear(fc_input_dims, fc_hidden_dims)
            self.reinit_conv3_to_ff1 = conv_reinit_class(self.conv3, self.ff1, num_last_filter_outputs=last_channel_size, **reinit_arguments) if self.use_reinit else None
            self.ff1_relu = torch.nn.ReLU()
            # feed-forward layer 2
            self.ff2 = torch.nn.Linear(fc_hidden_dims, fc_hidden_dims)
            self.reinit_ff1_to_ff2 = linear_reinit_class(self.ff1, self.ff2, **reinit_arguments) if self.use_reinit else None
            self.ff2_relu = torch.nn.ReLU()
            fc_input_dims = fc_hidden_dims

        # output layer
        self.out = torch.nn.Linear(in_features=fc_input_dims, out_features=NUM_CLASSES)
        if self.use_reinit:
            # last reinit is either from ff2 to out if feedforward layers are used, or from conv3 to out otherwise
            if self.use_feedforward_layers:
                self.last_reinit = linear_reinit_class(self.ff2, self.out, **reinit_arguments)
            else:
                self.last_reinit = conv_reinit_class(self.conv3, self.out, num_last_filter_outputs=last_channel_size,**reinit_arguments)

        # compute number of weights replaced per unit
        self.num_weights_replaced_per_unit = {
            "conv1_input_weights": self.conv1.weight[0].numel() + 1,  # + 1 because of the bias term
            "conv1_output_weights": self.conv2.weight[0,0].numel(),
            "conv2_input_weights": self.conv2.weight[0].numel() + 1,
            "conv2_output_weights": self.conv3.weight[0, 0].numel(),
            "conv3_input_weights": self.conv3.weight[0].numel() + 1,
            "conv3_output_weights": last_channel_size,
            "ff1_input_weights": self.ff1.in_features + 1 if self.use_feedforward_layers else 0,
            "ff1_output_weights": 1,
            "ff2_input_weights": self.ff2.in_features + 1 if self.use_feedforward_layers else 0,
            "ff2_output_weights": 1,
        }

    def forward(self, x, activations: list = None):
        # first conv layer
        x = self.conv1(x)                                                       # conv layer
        x = self.relu1(x)                                                       # activation
        if activations is not None: activations.append(x)                       # store activations
        x = self.reinit_conv1_to_conv2(x) if self.reinit_before_pool else x     # redo or cbp before pooling
        x = self.max_pool1(x)                                                   # max pooling
        x = self.reinit_conv1_to_conv2(x) if self.reinit_after_pool else x      # redo or cbp

        # second conv layer
        x = self.conv2(x)
        x = self.relu2(x)
        if activations is not None: activations.append(x)
        x = self.reinit_conv2_to_conv3(x) if self.reinit_before_pool else x
        x = self.max_pool2(x)
        x = self.reinit_conv2_to_conv3(x) if self.reinit_after_pool else x

        # third conv layer
        x = self.conv3(x)
        x = self.relu3(x)
        if activations is not None: activations.append(x)

        # feedforward layers
        if self.use_feedforward_layers:
            x = self.reinit_conv3_to_ff1(x) if self.reinit_before_pool else x
            x = self.last_pool(x)
            x = self.reinit_conv3_to_ff1(x) if self.reinit_after_pool else x
            x = x.flatten(1)
            # first linear layer
            x = self.ff1(x)                                             # linear
            x = self.ff1_relu(x)                                        # activation
            if activations is not None: activations.append(x)           # store activations
            x = self.reinit_ff1_to_ff2(x) if self.use_reinit else x     # reinit from first linear layer
            # second linear layer
            x = self.ff2(x)
            x = self.ff2_relu(x)
            if activations is not None: activations.append(x)
            x = self.last_reinit(x) if self.use_reinit else x
        else:
            x = self.last_reinit(x) if self.reinit_before_pool else x
            x = self.last_pool(x)
            x = self.last_reinit(x) if self.reinit_after_pool else x
            x = x.flatten(1)
        # output layer
        x = self.out(x)
        return x

    def get_reinit_indicator(self):
        """ Returns true if cbp or redo reinitialized any units in the last forward pass """
        if not self.use_reinit: return False
        reinit_indicators = []
        reinit_indicators.append(self.reinit_conv1_to_conv2.replace_feature_event_indicator)
        reinit_indicators.append(self.reinit_conv2_to_conv3.replace_feature_event_indicator)
        if self.reinit_conv3_to_ff1 is not None:
            reinit_indicators.append(self.reinit_conv3_to_ff1.replace_feature_event_indicator)
        if self.reinit_ff1_to_ff2 is not None:
            reinit_indicators.append(self.reinit_ff1_to_ff2.replace_feature_event_indicator)
        reinit_indicators.append(self.last_reinit.replace_feature_event_indicator)
        return any(reinit_indicators)

    def get_reinit_summaries(self):
        """ Returns the number of units reinitialized in the last forward pass """
        if not self.use_reinit: return 0
        num_units_reinit = 0
        reinit_overlap = 0
        # conv1 reinit layer
        num_units_reinit += self.reinit_conv1_to_conv2.num_units_reset
        reinit_overlap += self.reinit_conv1_to_conv2.compute_unit_reset_overlap()
        # conv 2 reinit layer
        num_units_reinit += self.reinit_conv2_to_conv3.num_units_reset
        reinit_overlap += self.reinit_conv2_to_conv3.compute_unit_reset_overlap()
        # conv3 reinit layer
        if self.reinit_conv3_to_ff1 is not None:
            num_units_reinit += self.reinit_conv3_to_ff1.num_units_reset
            reinit_overlap += self.reinit_conv3_to_ff1.compute_unit_reset_overlap()
        # ff1 reinit layer
        if self.reinit_ff1_to_ff2 is not None:
            num_units_reinit += self.reinit_ff1_to_ff2.num_units_reset
            reinit_overlap += self.reinit_ff1_to_ff2.compute_unit_reset_overlap()
        # last reinit layer
        num_units_reinit += self.last_reinit.num_units_reset
        reinit_overlap += self.last_reinit.compute_unit_reset_overlap()
        num_weights_reinit = self.get_num_weights_reinit()
        return num_units_reinit, num_weights_reinit, reinit_overlap

    def get_num_weights_reinit(self):
        """ Returns the total number of weights reinitialized by ReDo or CBP in the last reinitialization step """
        num_weights_reinit = 0

        num_reinit_conv1 = self.reinit_conv1_to_conv2.num_units_reset
        num_reinit_conv2 = self.reinit_conv2_to_conv3.num_units_reset
        conv_2_total_units = self.conv2.out_channels
        num_reinit_conv3 = self.reinit_conv3_to_ff1.num_units_reset if self.use_feedforward_layers else self.last_reinit.num_units_reset
        conv3_total_units = self.conv3.out_channels
        num_reinit_ff1 = self.reinit_ff1_to_ff2.num_units_reset if self.use_feedforward_layers else 0
        ff1_total_units = self.ff1.out_features if self.use_feedforward_layers else 0
        num_reinit_ff2 = self.last_reinit.num_units_reset if self.use_feedforward_layers else 0
        ff2_total_units = self.ff2.out_features if self.use_feedforward_layers else 0
        last_layer_total_units = self.out.out_features

        # in isolation, number of weights reinitialized is num_input_weights * num_unints_reinitialized + num_output_weights * num_units_in_next_layer
        # however, the next layer may also reinitialize units, so doing the calculation above would double count the weights associated with those units
        # that why instead of num_output_weights * num_units_in_next_layer we use num_output_weights * (num_units_in_next_layer - num_reinit_next_layer)
        ff1_input_weights_reinit = num_reinit_conv1 * self.num_weights_replaced_per_unit["conv1_input_weights"]
        ff1_output_weights_reinit = num_reinit_conv1 * (conv_2_total_units - num_reinit_conv2) * self.num_weights_replaced_per_unit["conv1_output_weights"]
        num_weights_reinit += ff1_input_weights_reinit + ff1_output_weights_reinit

        conv2_input_weights_reinit = num_reinit_conv2 * self.num_weights_replaced_per_unit["conv2_input_weights"]
        conv2_output_weights_reinit = num_reinit_conv2 * (conv3_total_units - num_reinit_conv3) * self.num_weights_replaced_per_unit["conv2_output_weights"]
        num_weights_reinit += conv2_input_weights_reinit + conv2_output_weights_reinit

        conv3_input_weights_reinit = num_reinit_conv3 * self.num_weights_replaced_per_unit["conv3_input_weights"]
        if not self.use_feedforward_layers:
            conv3_output_weights_reinit = num_reinit_conv3 * last_layer_total_units * self.num_weights_replaced_per_unit["conv3_output_weights"]
        else:
            conv3_output_weights_reinit = num_reinit_conv3 * (ff1_total_units - num_reinit_ff1) * self.num_weights_replaced_per_unit["conv3_output_weights"]
        num_weights_reinit += conv3_input_weights_reinit + conv3_output_weights_reinit

        if self.use_feedforward_layers:
            ff1_input_weights_reinit = num_reinit_ff1 * self.num_weights_replaced_per_unit["ff1_input_weights"]
            ff1_output_weights_reinit = num_reinit_ff1 * (ff2_total_units - num_reinit_ff2) * self.num_weights_replaced_per_unit["ff1_output_weights"]
            num_weights_reinit += ff1_input_weights_reinit + ff1_output_weights_reinit

            ff2_input_weights_reinit = num_reinit_ff2 * self.num_weights_replaced_per_unit["ff2_input_weights"]
            ff2_output_weights_reinit = num_reinit_ff2 * last_layer_total_units
            num_weights_reinit += ff2_input_weights_reinit + ff2_output_weights_reinit

        return num_weights_reinit

    def reset_reinit_indicators(self):
        """ Resets all reinit indicators to False """
        if not self.use_reinit: return
        self.reinit_conv1_to_conv2.reset_indicators()
        self.reinit_conv2_to_conv3.reset_indicators()
        if self.reinit_conv3_to_ff1 is not None:
            self.reinit_conv3_to_ff1.reset_indicators()
        if self.reinit_ff1_to_ff2 is not None:
            self.reinit_ff1_to_ff2.reset_indicators()
        self.last_reinit.reset_indicators()

def init_conv_net(net: ConvNet):

    conv_and_linear_modules = [net.conv1, net.conv2, net.conv3]
    if net.use_feedforward_layers:
        conv_and_linear_modules.extend([net.ff1, net.ff2])

    # initialize conv layers and intermediate feed-forward layers
    for temp_module in conv_and_linear_modules:
        torch.nn.init.kaiming_normal_(temp_module.weight, nonlinearity="relu", a=0.0)
        torch.nn.init.zeros_(temp_module.bias)

    # initialize output layer
    torch.nn.init.zeros_(net.out.weight)
    torch.nn.init.zeros_(net.out.bias)
