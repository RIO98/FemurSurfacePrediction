import torch.nn as nn


class CustomDense(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 activation_fn=nn.ReLU,
                 instance_norm=False,
                 in_decay=0.1):
        super(CustomDense, self).__init__()

        layers = []

        dense = nn.Linear(in_channels, out_channels)
        layers.append(dense)

        if instance_norm:
            layers.append(nn.InstanceNorm1d(out_channels, momentum=in_decay))

        # activation layer
        if activation_fn is not None:
            layers.append(activation_fn())

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


def dense_layer(in_features, out_features, use_instance_norm=False, dropout=0.0, activation_fn=nn.ReLU):
    layers = [nn.Linear(in_features, out_features)]
    if use_instance_norm:
        layers.append(nn.InstanceNorm1d(out_features))

    layers.append(activation_fn())

    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))

    return nn.Sequential(*layers)
