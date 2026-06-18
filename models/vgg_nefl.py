import math

import torch
import torch.nn as nn
import torch.nn.functional as F


VGG16_CHANNELS = (64, 64, 128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 512)
POOL_AFTER_CONV = {2, 4, 7, 10, 13}


def _ceil_channels(value):
    return max(1, int(math.ceil(value)))


class VGGBlockWD(nn.Module):
    def __init__(self, in_channels, out_channels, step_size=1, learnable_step=True, pool=False):
        super().__init__()
        self.skip_block = (step_size == 0)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if pool else None
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if step_size:
            self.step_size = nn.Parameter(torch.ones(1, requires_grad=True) * step_size)
            if not learnable_step:
                self.step_size.requires_grad = False
        else:
            self.step_size = nn.Parameter(torch.zeros(1, requires_grad=False))
            self.step_size.requires_grad = False

    def forward(self, x):
        if self.pool is not None:
            x = self.pool(x)
        if self.skip_block:
            return x
        return self.relu(self.step_size * self.bn(self.conv(x)))


class VGG16WD(nn.Module):
    def __init__(
        self,
        step_size_list,
        width_ratio,
        learnable_step=True,
        num_classes=10,
        num_channels=3,
        tiny=False,
    ):
        super().__init__()
        if len(step_size_list) != len(VGG16_CHANNELS):
            raise ValueError(f"VGG16WD expects {len(VGG16_CHANNELS)} step values, got {len(step_size_list)}")
        self.step_size_list = list(step_size_list)
        self.width_ratio = width_ratio
        self.num_channels = num_channels
        self.num_classes = num_classes
        self.channels = [_ceil_channels(ch * width_ratio) for ch in VGG16_CHANNELS]

        layers = []
        in_channels = num_channels
        for conv_idx, (base_out, step_size) in enumerate(zip(VGG16_CHANNELS, step_size_list), start=1):
            out_channels = _ceil_channels(base_out * width_ratio)
            layers.append(
                VGGBlockWD(
                    in_channels,
                    out_channels,
                    step_size=step_size,
                    learnable_step=learnable_step,
                    pool=conv_idx in POOL_AFTER_CONV,
                )
            )
            if step_size:
                in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) if tiny else nn.Identity()
        self.flatten = nn.Flatten()
        hidden_dim = 4096 if num_channels == 3 else 256
        classifier_in = self._active_out_channels()
        hidden1 = _ceil_channels(hidden_dim * width_ratio)
        hidden2 = _ceil_channels(hidden_dim * width_ratio)
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(hidden2, num_classes),
        )
        self._initialize_weights()

    def _active_out_channels(self):
        for step_size, channels in reversed(list(zip(self.step_size_list, self.channels))):
            if step_size:
                return channels
        return self.num_channels

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        out = self.features(x)
        out = self.avgpool(out)
        out = self.flatten(out)
        logits = self.classifier(out)
        probas = F.softmax(logits, dim=1)
        return logits, probas


def vgg16wd(step_size_list, p, learnable_step, num_classes, num_channels=3, tiny=False):
    return VGG16WD(
        step_size_list=step_size_list,
        width_ratio=p,
        learnable_step=learnable_step,
        num_classes=num_classes,
        num_channels=num_channels,
        tiny=tiny,
    )
