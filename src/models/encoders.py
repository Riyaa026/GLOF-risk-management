import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class OpticalEncoder(nn.Module):
    def __init__(self, in_channels=6, base_c=64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block0 = ConvBlock(in_channels, base_c)
        self.block1 = ConvBlock(base_c, base_c * 2)
        self.block2 = ConvBlock(base_c * 2, base_c * 4)
        self.block3 = ConvBlock(base_c * 4, base_c * 8)
        self.bottleneck = ConvBlock(base_c * 8, base_c * 16)

    def forward(self, x):
        f0 = self.block0(x)
        f1 = self.block1(self.pool(f0))
        f2 = self.block2(self.pool(f1))
        f3 = self.block3(self.pool(f2))
        bn = self.bottleneck(self.pool(f3))
        return [f0, f1, f2, f3, bn]

class SAREncoder(nn.Module):
    def __init__(self, in_channels=2, base_c=64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block0 = ConvBlock(in_channels, base_c)
        self.block1 = ConvBlock(base_c, base_c * 2)
        self.block2 = ConvBlock(base_c * 2, base_c * 4)
        self.block3 = ConvBlock(base_c * 4, base_c * 8)
        self.bottleneck = ConvBlock(base_c * 8, base_c * 16)

    def forward(self, x):
        f0 = self.block0(x)
        f1 = self.block1(self.pool(f0))
        f2 = self.block2(self.pool(f1))
        f3 = self.block3(self.pool(f2))
        bn = self.bottleneck(self.pool(f3))
        return [f0, f1, f2, f3, bn]

class DEMEncoder(nn.Module):
    def __init__(self, in_channels=2, base_c=64):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block0 = ConvBlock(in_channels, base_c)
        self.block1 = ConvBlock(base_c, base_c * 2)
        self.bottleneck = ConvBlock(base_c * 2, base_c * 4)

    def forward(self, x):
        f0 = self.block0(x)
        f1 = self.block1(self.pool(f0))
        bn = self.bottleneck(self.pool(f1))
        return [f0, f1, bn]
