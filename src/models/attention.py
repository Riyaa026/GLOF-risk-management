import torch
import torch.nn as nn
import torch.nn.functional as F

class GatingUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, channels)

    def forward(self, x, m_flag=None):
        B, C, _, _ = x.size()
        pooled = self.gap(x).view(B, C)
        gate = torch.sigmoid(self.fc(pooled)) # (B, C)
        if m_flag is not None:
            gate = gate * m_flag # m_flag is (B, 1)
        return gate.unsqueeze(-1).unsqueeze(-1) * x, gate

class GatedAttentionFusion(nn.Module):
    def __init__(self, channels_list, dem_bottleneck_ch=256):
        super().__init__()
        self.channels_list = channels_list
        
        self.opt_gates = nn.ModuleList([GatingUnit(c) for c in channels_list])
        self.sar_gates = nn.ModuleList([GatingUnit(c) for c in channels_list])
        
        # DEM applies to levels 0, 1, and its bottleneck is merged at level 2
        self.dem_gates = nn.ModuleList([
            GatingUnit(channels_list[0]),
            GatingUnit(channels_list[1]),
            GatingUnit(dem_bottleneck_ch)
        ])
        
        self.dem_bottleneck_proj = nn.Conv2d(dem_bottleneck_ch, channels_list[2], 1)
        self._c_sar = None

    def forward(self, opt_feats, sar_feats, dem_feats, m_flag):
        fused_feats = []
        c_sar_gates = []
        
        for i in range(len(self.channels_list)):
            f_opt, _ = self.opt_gates[i](opt_feats[i], m_flag)
            f_sar, g_sar = self.sar_gates[i](sar_feats[i])
            c_sar_gates.append(g_sar.mean(dim=1)) # Mean across channels
            
            f_fused = f_opt + f_sar
            
            if i < 2:
                f_dem, _ = self.dem_gates[i](dem_feats[i])
                f_fused = f_fused + f_dem
            elif i == 2:
                # Project DEM bottleneck (256ch) to match level 2 (256ch) and fuse
                f_dem_bn, _ = self.dem_gates[2](dem_feats[2])
                f_fused = f_fused + self.dem_bottleneck_proj(f_dem_bn)
                
            fused_feats.append(f_fused)
            
        # Store confident SAR scalar from bottleneck level (index 4)
        self._c_sar = c_sar_gates[-1]
        
        return fused_feats

    def get_sar_confidence(self):
        return self._c_sar
