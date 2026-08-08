"""SCALE image/feature enhancement module.

This is a dependency-light port of the module published with SFCHD-SCALE.
It keeps the original three-channel input/output contract so it can be placed
in front of an Ultralytics YOLO detector.
"""

from __future__ import annotations

import torch
from torch import nn


class SpatialAttention(nn.Module):
    """Spatial attention computed from channel-wise average and max maps."""

    def __init__(self, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size not in (3, 5, 7):
            raise ValueError("kernel_size must be 3, 5, or 7")
        self.conv = nn.Conv2d(
            2,
            1,
            kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avgout = torch.mean(x, dim=1, keepdim=True)
        maxout, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avgout, maxout], dim=1)
        attention = self.conv(attention)
        return self.sigmoid(attention) * x


class ParallelConv(nn.Module):
    """Encode RGB input and extract features with three receptive fields."""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(16, in_channels, 3, padding=1),
            nn.LeakyReLU(inplace=True),
        )
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return torch.cat((self.conv1(x), self.conv2(x), self.conv3(x)), dim=1)


class SADoubleAttention(nn.Module):
    """Parallel convolution followed by two spatial attention paths."""

    def __init__(self, in_channels: int = 32) -> None:
        super().__init__()
        self.parallel_conv = ParallelConv(in_channels)
        self.attention1 = SpatialAttention(3)
        self.attention2 = SpatialAttention(5)
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels * 6, in_channels * 3, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels * 3, in_channels, 3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(in_channels, 3, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.parallel_conv(x)
        attention1 = self.attention1(x)
        attention2 = self.attention2(x)
        return self.decoder(torch.cat((attention1, attention2), dim=1))


class SEBlock(nn.Module):
    """Squeeze-and-excitation channel attention."""

    def __init__(self, channel: int, reduction: int = 16) -> None:
        super().__init__()
        reduced = max(channel // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, _, _ = x.size()
        y = self.avg_pool(x).view(batch, channels)
        y = self.fc(y)
        return x * y.view(batch, channels, 1, 1)


class CBL(nn.Module):
    """Convolution, batch normalization, and leaky-ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            kernel_size // 2,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Residual convolution block used by the channel-attention branch."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
        self.block = nn.Sequential(
            CBL(in_channels, in_channels, kernel_size=1),
            CBL(in_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.block(x)


class ChannelAttention(nn.Module):
    """Residual channel-attention branch."""

    def __init__(self, in_channels: int = 32) -> None:
        super().__init__()
        self.res1 = ResBlock(3, in_channels)
        self.se_block = SEBlock(in_channels)
        self.res2 = ResBlock(in_channels, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res2(self.se_block(self.res1(x)))


class PArallel_Attention_double_SA(nn.Module):
    """Original SCALE top-level module with spatial and channel branches.

    The unusual capitalization is retained for compatibility with the
    published source. The module accepts RGB tensors and returns RGB tensors
    with the same spatial dimensions.
    """

    def __init__(self, in_channels: int = 32) -> None:
        super().__init__()
        self.sa = SADoubleAttention(in_channels=in_channels)
        self.ca = ChannelAttention(in_channels=in_channels)

    def forward(self, img_low: torch.Tensor) -> torch.Tensor:
        if img_low.ndim != 4 or img_low.shape[1] != 3:
            raise ValueError("SCALE expects an input tensor shaped [B, 3, H, W]")
        return self.sa(img_low) + self.ca(img_low)


__all__ = ["PArallel_Attention_double_SA"]
