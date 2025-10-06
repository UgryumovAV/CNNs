import torch.nn as nn
from torch import Tensor


class MBConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, expansion_ratio=4,
                 kernel_size=3, stride=1, se_ratio=0.25):
        super().__init__()

        expanded_channels = in_channels * expansion_ratio
        reduced_channels = max(1, int(in_channels * se_ratio))

        # Expansion phase
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True)
        ) if expansion_ratio != 1 else nn.Identity()

        # Depthwise convolution
        self.depthwise = nn.Sequential(
            nn.Conv2d(expanded_channels, expanded_channels, kernel_size,
                      stride=stride, padding=kernel_size // 2,
                      groups=expanded_channels, bias=False),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True)
        )

        # Squeeze and Excitation
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(expanded_channels, reduced_channels, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced_channels, expanded_channels, 1),
            nn.Sigmoid()
        )

        # Output phase
        self.project = nn.Sequential(
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        residual = x

        x = self.expand(x)
        x = self.depthwise(x)

        # Squeeze and Excitation
        se_weights = self.se(x)
        x = x * se_weights

        x = self.project(x)

        if self.use_residual:
            x = x + residual

        return x


class EfficientNet(nn.Module):
    def __init__(self, num_classes=1000, width_mult=1.0, depth_mult=1.0):
        super().__init__()

        # Configuration for EfficientNet-B0
        base_config = [
            # expansion, out_channels, repeats, stride, kernel_size
            [1, 16, 1, 1, 3],
            [6, 24, 2, 2, 3],
            [6, 40, 2, 2, 5],
            [6, 80, 3, 2, 3],
            [6, 112, 3, 1, 5],
            [6, 192, 4, 2, 5],
            [6, 320, 1, 1, 3],
        ]

        # Apply width and depth scaling
        scaled_config = []
        for expansion, out_channels, repeats, stride, kernel_size in base_config:
            out_channels = self._round_channels(out_channels * width_mult)
            repeats = self._round_repeats(repeats * depth_mult)
            scaled_config.append([expansion, out_channels, repeats, stride, kernel_size])

        # Build stem
        in_channels = 3
        out_channels = self._round_channels(32 * width_mult)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        in_channels = out_channels

        # Build blocks
        self.blocks = nn.ModuleList([])
        for expansion, out_channels, repeats, stride, kernel_size in scaled_config:
            for i in range(repeats):
                current_stride = stride if i == 0 else 1
                self.blocks.append(
                    MBConvBlock(in_channels, out_channels, expansion,
                                kernel_size, current_stride)
                )
                in_channels = out_channels

        # Build head
        in_channels = scaled_config[-1][1]  # Last out_channels
        out_channels = self._round_channels(1280 * width_mult)
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(out_channels, num_classes)
        )

    @staticmethod
    def _round_channels(channels, divisor=8):
        return max(divisor, int(channels + divisor / 2) // divisor * divisor)

    @staticmethod
    def _round_repeats(repeats):
        return int(repeats)

    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        x = self.head(x)
        return x
