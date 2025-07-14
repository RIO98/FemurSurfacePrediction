import torch.nn as nn


class CustomConv1d(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding='same',
                 use_xavier=True,
                 activation_fn=nn.ReLU,
                 bn=False,
                 bn_decay=0.1):
        super(CustomConv1d, self).__init__()
        if padding.lower() == 'same':
            padding = kernel_size // 2
        else:  # 'valid'
            padding = 0

        layers = []
        # conv layer
        conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        if use_xavier:
            nn.init.xavier_uniform_(conv.weight, gain=nn.init.calculate_gain('relu'))
        layers.append(conv)

        if bn:
            layers.append(nn.InstanceNorm2d(out_channels, momentum=bn_decay))

        # activation layer
        if activation_fn is not None:
            layers.append(activation_fn())

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)


class CustomConv2d(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=(1, 1),
                 padding='same',
                 use_xavier=True,
                 activation_fn=nn.ReLU,
                 instance_norm=False,
                 in_decay=0.1):
        super(CustomConv2d, self).__init__()
        if padding.lower() == 'same':
            padding = kernel_size[0] // 2, kernel_size[1] // 2
        else:  # 'valid'
            padding = 0

        layers = []
        # conv layer
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        if use_xavier:
            nn.init.xavier_uniform_(conv.weight, gain=nn.init.calculate_gain('relu'))
        layers.append(conv)

        if instance_norm:
            layers.append(nn.InstanceNorm2d(out_channels, momentum=in_decay))

        # activation layer
        if activation_fn is not None:
            layers.append(activation_fn())

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)
