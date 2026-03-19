import torch
import torch.nn as nn
from .encoders import OpticalEncoder, SAREncoder, DEMEncoder
from .attention import GatedAttentionFusion
from .decoder import Decoder

class TopographicPrior(nn.Module):
    def __init__(self, s_c=20.0, k=0.5):
        super().__init__()
        self.register_buffer('s_c', torch.tensor(s_c))
        self.register_buffer('k', torch.tensor(k))
    
    def forward(self, slope_degrees):
        Wp = torch.sigmoid(self.k * (self.s_c - slope_degrees))
        return Wp

class ModalityDropout(nn.Module):
    def __init__(self, p_keep=0.5):
        super().__init__()
        self.p_keep = p_keep
    
    def forward(self, x_opt):
        if self.training:
            keep = torch.bernoulli(torch.full((x_opt.size(0), 1, 1, 1), 
                                              self.p_keep, device=x_opt.device))
            x_opt_out = x_opt * keep
            m_flag = keep.view(-1, 1)
        else:
            x_opt_out = x_opt
            m_flag = torch.ones(x_opt.size(0), 1, device=x_opt.device)
        return x_opt_out, m_flag

class TGUNet(nn.Module):
    def __init__(self, opt_channels=6, sar_channels=2, dem_channels=2,
                 base_c=64, channel_multiplier=2):
        super().__init__()
        
        # Build dynamic channels list based on base_c and multiplier
        channels_list = [base_c * (channel_multiplier ** i) for i in range(5)]
        
        self.modality_dropout = ModalityDropout(p_keep=0.5)
        self.topo_prior = TopographicPrior(s_c=20.0, k=0.5)
        
        self.optical_encoder = OpticalEncoder(in_channels=opt_channels, base_c=base_c)
        self.sar_encoder = SAREncoder(in_channels=sar_channels, base_c=base_c)
        self.dem_encoder = DEMEncoder(in_channels=dem_channels, base_c=base_c)
        
        dem_bottleneck_ch = channels_list[2] # 256 default
        self.fusion = GatedAttentionFusion(channels_list=channels_list, dem_bottleneck_ch=dem_bottleneck_ch)
        
        self.decoder = Decoder(channels_list=channels_list)
        
        # Output layer
        self.out_conv = nn.Conv2d(channels_list[0], 1, kernel_size=1)
        self._c_sar = None
        self._c_sar_map = None
        
    def forward(self, x_opt, x_sar, x_dem):
        x_opt, m_flag = self.modality_dropout(x_opt)
        
        slope = x_dem[:, 1:2, :, :]
        Wp = self.topo_prior(slope)
        x_dem_w = x_dem * Wp
        
        opt_feats = self.optical_encoder(x_opt)
        sar_feats = self.sar_encoder(x_sar)
        dem_feats = self.dem_encoder(x_dem_w)
        
        fused_feats = self.fusion(opt_feats, sar_feats, dem_feats, m_flag)
        self._c_sar = self.fusion.get_sar_confidence()
        
        d0 = self.decoder(fused_feats)
        y_logits = self.out_conv(d0)
        
        # Spatial SAR confidence map from SAR level 0 decoder features
        # Assuming SAR level 0 feature maps encode fine details needed for map
        # Not explicitly defined, defaulting to broadcasting the scalar for simplicity
        B, _, H, W = y_logits.size()
        self._c_sar_map = self._c_sar.view(B, 1, 1, 1).expand(-1, 1, H, W)
        
        return y_logits
