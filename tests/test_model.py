import torch
from src.models import TGUNet

def test_tg_unet_shapes():
    batch_size = 2
    x_opt = torch.randn(batch_size, 6, 256, 256)
    x_sar = torch.randn(batch_size, 2, 256, 256)
    
    # x_dem requires values representing elevation and slope reasonably
    x_dem = torch.randn(batch_size, 2, 256, 256)
    x_dem[:, 1:2, :, :] = torch.rand(batch_size, 1, 256, 256) * 45.0  # Slope 0-45 degrees

    model = TGUNet()
    
    # Forward pass
    y_pred = model(x_opt, x_sar, x_dem)
    
    assert y_pred.shape == (batch_size, 1, 256, 256), f"Expected shape {(batch_size, 1, 256, 256)}, got {y_pred.shape}"

    # Test dropout logic (validation passthrough)
    model.eval()
    y_pred_eval = model(x_opt, x_sar, x_dem)
    assert y_pred_eval.shape == (batch_size, 1, 256, 256)
    
    print("All TG-U-Net shape tests passed!")

if __name__ == "__main__":
    test_tg_unet_shapes()
