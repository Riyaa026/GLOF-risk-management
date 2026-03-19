import os
import json
import torch
import numpy as np
import rasterio
from pathlib import Path

from src.models import TGUNet
from src.training.dataset import create_dataloaders
import yaml

class Evaluator:
    def __init__(self, config_path, checkpoint_path):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
            
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # We only need the test split. We'll reuse the create_dataloaders logic slightly modified
        # Real pipeline would have a dedicated test loader without shuffle
        _, self.test_loader = create_dataloaders(
            data_dir="data/chips", 
            batch_size=self.cfg['training']['batch_size'],
            num_workers=0
        )
        
        # Load Model
        self.model = TGUNet(
            opt_channels=self.cfg['data']['num_channels_optical'],
            sar_channels=self.cfg['data']['num_channels_sar'],
            dem_channels=self.cfg['data']['num_channels_dem'],
            base_c=self.cfg['model']['base_channels']
        ).to(self.device)
        
        if os.path.exists(checkpoint_path):
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
            print(f"Loaded checkpoint from {checkpoint_path}")
        else:
            print(f"WARNING: Checkpoint {checkpoint_path} not found. Evaluating randomly initialized model.")
            
        self.model.eval()
        
        self.metrics = {
            "IoU": [],
            "Precision": [],
            "Recall": [],
            "TFAR": [],
            "Monsoon_IoU": []
        }
        
        self.results_dir = Path("results/metrics")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_dir = Path("results/predictions")
        self.predictions_dir.mkdir(parents=True, exist_ok=True)

    def calculate_metrics(self, y_pred_bin, y_true, Wp):
        metric = {}
        
        tp = (y_pred_bin * y_true).sum().item()
        fp = (y_pred_bin * (1 - y_true)).sum().item()
        fn = ((1 - y_pred_bin) * y_true).sum().item()
        
        metric['IoU'] = tp / (tp + fp + fn + 1e-6)
        metric['Precision'] = tp / (tp + fp + 1e-6)
        metric['Recall'] = tp / (tp + fn + 1e-6)
        
        steep_mask = (Wp < 0.3)
        fp_steep = ((y_pred_bin == 1) & (y_true == 0) & steep_mask).sum().item()
        total_pred_pos = y_pred_bin.sum().item()
        
        metric['TFAR'] = fp_steep / (total_pred_pos + 1e-6) if total_pred_pos > 0 else 0.0
        
        return metric

    def run_evaluation(self):
        print("Starting evaluation on test set...")
        
        batch_idx = 0
        with torch.no_grad():
            for x_opt, x_sar, x_dem, y in self.test_loader:
                x_opt, x_sar, x_dem, y = x_opt.to(self.device), x_sar.to(self.device), x_dem.to(self.device), y.to(self.device)
                
                # Standard Evaluation (Clear Conditions)
                y_logits = self.model(x_opt, x_sar, x_dem)
                y_pred_bin = (torch.sigmoid(y_logits) > 0.5).float()
                
                slope = x_dem[:, 1:2, :, :]
                Wp = self.model.topo_prior(slope)
                
                batch_metrics = self.calculate_metrics(y_pred_bin, y, Wp)
                self.metrics["IoU"].append(batch_metrics["IoU"])
                self.metrics["Precision"].append(batch_metrics["Precision"])
                self.metrics["Recall"].append(batch_metrics["Recall"])
                self.metrics["TFAR"].append(batch_metrics["TFAR"])
                
                # Monsoon Evaluation (Optical Occluded)
                x_opt_zero = torch.zeros_like(x_opt)
                y_logits_monsoon = self.model(x_opt_zero, x_sar, x_dem)
                y_pred_bin_monsoon = (torch.sigmoid(y_logits_monsoon) > 0.5).float()
                
                monsoon_metrics = self.calculate_metrics(y_pred_bin_monsoon, y, Wp)
                self.metrics["Monsoon_IoU"].append(monsoon_metrics["IoU"])
                
                # Save first batch predictions for VolumeEstimator Mock
                if batch_idx == 0:
                    pred_np = y_pred_bin[0, 0].cpu().numpy().astype(np.uint8)
                    
                    # Dump a dummy tiff so VolumeEstimator has a structural mapping target
                    transform = rasterio.transform.from_origin(88.30, 28.10, 0.0001, 0.0001)
                    with rasterio.open(
                        self.predictions_dir / "pred_chip_0.tif", 'w',
                        driver='GTiff', height=pred_np.shape[0], width=pred_np.shape[1],
                        count=1, dtype=pred_np.dtype, crs='EPSG:4326', transform=transform
                    ) as dst:
                        dst.write(pred_np, 1)
                
                batch_idx += 1
                
        # Aggregate
        summary = {k: np.mean(v) for k, v in self.metrics.items()}
        print("\nEvaluation Results:")
        for k, v in summary.items():
            print(f"{k}: {v:.4f}")
            
        with open(self.results_dir / "table2_comparison.json", "w") as f:
            json.dump({"TG-U-Net": summary}, f, indent=4)
            
        print("Evaluator complete!")

if __name__ == "__main__":
    evaluator = Evaluator("configs/train_config.yaml", "checkpoints/best.pt")
    evaluator.run_evaluation()
