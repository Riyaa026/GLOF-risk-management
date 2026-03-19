import torch
import torch.nn as nn
from .encoders import ConvBlock

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels // 2 + skip_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # Handle slightly different sizes if needed
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]
        if diffX > 0 or diffY > 0:
            import torch.nn.functional as F
            x = F.pad(x, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class Decoder(nn.Module):
    def __init__(self, channels_list=[64, 128, 256, 512, 1024]):
        super().__init__()
        # channels_list: [64, 128, 256, 512, 1024] meaning [L0, L1, L2, L3, Bottleneck]
        
        # Level 3: 1024 up to 512 + 512_skip -> 512
        self.up3 = DecoderBlock(channels_list[4], channels_list[3], channels_list[3])
        # Level 2: 512 up to 256 + 256_skip -> 256
        self.up2 = DecoderBlock(channels_list[3], channels_list[2], channels_list[2])
        # Level 1: 256 up to 128 + 128_skip -> 128
        self.up1 = DecoderBlock(channels_list[2], channels_list[1], channels_list[1])
        # Level 0: 128 up to 64  + 64_skip  -> 64
        self.up0 = DecoderBlock(channels_list[1], channels_list[0], channels_list[0])

    def forward(self, fused_feats):
        # fused_feats: [fused_0, fused_1, fused_2, fused_3, fused_bn]
        d3 = self.up3(fused_feats[4], fused_feats[3])
        d2 = self.up2(d3, fused_feats[2])
        d1 = self.up1(d2, fused_feats[1])
        d0 = self.up0(d1, fused_feats[0])
        return d0
