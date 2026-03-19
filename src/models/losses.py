import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftIoULoss(nn.Module):
    def forward(self, y_logits, y_true, smooth=1e-6):
        """
        y_logits: (B, 1, H, W) - raw logits
        y_true: (B, 1, H, W) - binary ground truth
        """
        y_pred = torch.sigmoid(y_logits).clamp(1e-6, 1.0 - 1e-6)
        intersection = (y_pred * y_true).sum(dim=(2, 3))
        union = y_pred.sum(dim=(2, 3)) + y_true.sum(dim=(2, 3)) - intersection
        iou = (intersection + smooth) / (union + smooth)
        return 1.0 - iou.mean()

class TopographicPenalty(nn.Module):
    def forward(self, y_logits, Wp, C_sar_map):
        """
        Penalizes water predictions on steep slopes, UNLESS SAR confidence is high.
        """
        y_pred = torch.sigmoid(y_logits).clamp(1e-6, 1.0 - 1e-6)
        steep_penalty = 1.0 - Wp.clamp(1e-6, 1.0 - 1e-6)
        gated_penalty = steep_penalty * (1.0 - C_sar_map.clamp(1e-6, 1.0 - 1e-6))
        loss = (y_pred * gated_penalty).mean()
        return loss

class BCEDiceLoss(nn.Module):
    def forward(self, y_logits, y_true):
        bce = F.binary_cross_entropy_with_logits(y_logits, y_true, reduction='mean')
        
        y_pred = torch.sigmoid(y_logits).clamp(1e-6, 1.0 - 1e-6)
        intersection = (y_pred * y_true).sum(dim=(2, 3))
        dice = (2.0 * intersection + 1e-6) / (y_pred.sum(dim=(2, 3)) + y_true.sum(dim=(2, 3)) + 1e-6)
        dice_loss = 1.0 - dice.mean()
        
        return bce + dice_loss

class PhysicsInformedLoss(nn.Module):
    def __init__(self, lambda_topo=0.1, alpha_bce_dice=0.5):
        super().__init__()
        self.lambda_topo = lambda_topo
        self.alpha_bce_dice = alpha_bce_dice
        self.iou_loss = SoftIoULoss()
        self.topo_penalty = TopographicPenalty()
        self.bce_dice = BCEDiceLoss()
    
    def forward(self, y_pred, y_true, Wp, C_sar_map):
        L_iou = self.iou_loss(y_pred, y_true)
        L_topo = self.topo_penalty(y_pred, Wp, C_sar_map)
        L_bce_dice = self.bce_dice(y_pred, y_true)
        
        L_total = L_iou + self.lambda_topo * L_topo + self.alpha_bce_dice * L_bce_dice
        return L_total, {'iou': L_iou, 'topo': L_topo, 'bce_dice': L_bce_dice}
