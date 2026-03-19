import os
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from pathlib import Path
import csv

from src.models import TGUNet, PhysicsInformedLoss
from src.training.dataset import create_dataloaders
import yaml

class Trainer:
    def __init__(self, config_path):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
            
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Training on: {self.device}")
        
        # Setup Dataloaders
        self.train_loader, self.val_loader = create_dataloaders(
            data_dir="data/chips", 
            batch_size=self.cfg['training']['batch_size'],
            num_workers=4 if torch.cuda.is_available() else 0
        )
        
        # Model
        self.model = TGUNet(
            opt_channels=self.cfg['data']['num_channels_optical'],
            sar_channels=self.cfg['data']['num_channels_sar'],
            dem_channels=self.cfg['data']['num_channels_dem'],
            base_c=self.cfg['model']['base_channels']
        ).to(self.device)
        
        # Loss & Optimizer
        self.criterion = PhysicsInformedLoss(
            lambda_topo=self.cfg['loss']['lambda_topo'],
            alpha_bce_dice=self.cfg['loss']['alpha_bce_dice']
        ).to(self.device)
        
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=float(self.cfg['training']['learning_rate']),
            weight_decay=float(self.cfg['training']['weight_decay'])
        )
        
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=5
        )
        
        self.scaler = GradScaler()
        self.max_norm = self.cfg['training']['gradient_clip_max_norm']
        self.early_stop_patience = self.cfg['training']['early_stopping_patience']
        self.epochs = self.cfg['training']['max_epochs']
        
        # Logging setup
        self.checkpoint_dir = Path("checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir = Path("logs")
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_file = self.log_dir / "training_log.csv"
        with open(self.log_file, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_iou", "val_tfar", "lr"])

    def get_tfar(self, y_pred, y_true, Wp):
        """Compute TFAR: FP pixels where slope > 24° (Wp < 0.3) / Total predicted positive"""
        y_pred_bin = (y_pred > 0.5).float()
        
        fp = (y_pred_bin == 1) & (y_true == 0)
        steep_mask = (Wp < 0.3) # Approximate threshold for slope > 24 deg
        
        fp_steep = fp & steep_mask
        
        total_pred_pos = y_pred_bin.sum()
        if total_pred_pos == 0:
            return torch.tensor(0.0).to(self.device)
            
        return fp_steep.sum().float() / total_pred_pos

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        
        # Optical Dropout is handled seamlessly internally by ModelArchitect via ModalityDropout module
        # initialized with p_keep = 0.5
        
        pbar = tqdm(self.train_loader, desc="Training")
        for x_opt, x_sar, x_dem, y in pbar:
            x_opt, x_sar, x_dem, y = x_opt.to(self.device), x_sar.to(self.device), x_dem.to(self.device), y.to(self.device)
            
            self.optimizer.zero_grad()
            
            y_pred = self.model(x_opt, x_sar, x_dem)
            # Wp generated dynamically in model forward pass
            # Let's extract slope from x_dem to compute Wp explicitly for TFAR testing
            slope = x_dem[:, 1:2, :, :]
            # For loss computation, we need the internal representations:
            Wp = self.model.topo_prior(slope)
            C_sar_map = self.model._c_sar_map
            
            loss, components = self.criterion(y_pred, y, Wp, C_sar_map)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        return total_loss / len(self.train_loader)

    def validate_epoch(self):
        self.model.eval()
        total_loss = 0.0
        total_iou = 0.0
        total_tfar = 0.0
        
        with torch.no_grad():
            for x_opt, x_sar, x_dem, y in self.val_loader:
                x_opt, x_sar, x_dem, y = x_opt.to(self.device), x_sar.to(self.device), x_dem.to(self.device), y.to(self.device)
                
                y_pred = self.model(x_opt, x_sar, x_dem)
                slope = x_dem[:, 1:2, :, :]
                Wp = self.model.topo_prior(slope)
                C_sar_map = self.model._c_sar_map
                
                loss, components = self.criterion(y_pred, y, Wp, C_sar_map)
                
                total_loss += loss.item()
                
                # Compute IoU
                y_pred_bin = (y_pred > 0.5).float()
                intersection = (y_pred_bin * y).sum()
                union = y_pred_bin.sum() + y.sum() - intersection
                iou = (intersection + 1e-6) / (union + 1e-6)
                total_iou += iou.item()
                
                # Compute TFAR
                total_tfar += self.get_tfar(y_pred, y, Wp).item()
                
        num_batches = len(self.val_loader)
        return total_loss / num_batches, total_iou / num_batches, total_tfar / num_batches

    def fit(self):
        best_iou = 0.0
        patience_counter = 0
        
        for epoch in range(1, self.epochs + 1):
            print(f"\nEpoch {epoch}/{self.epochs}")
            
            train_loss = self.train_epoch()
            val_loss, val_iou, val_tfar = self.validate_epoch()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f} | Val TFAR: {val_tfar:.4f}")
            
            # Log
            with open(self.log_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([epoch, train_loss, val_loss, val_iou, val_tfar, current_lr])
                
            self.scheduler.step(val_iou)
            
            # Checkpoints
            torch.save(self.model.state_dict(), self.checkpoint_dir / "latest.pt")
            
            if epoch % self.cfg['checkpointing']['save_every_n_epochs'] == 0:
                torch.save(self.model.state_dict(), self.checkpoint_dir / f"epoch_{epoch}.pt")
                
            if val_iou > best_iou:
                best_iou = val_iou
                patience_counter = 0
                torch.save(self.model.state_dict(), self.checkpoint_dir / "best.pt")
                print(f"--> Saved new best model with IoU: {best_iou:.4f}")
            else:
                patience_counter += 1
                
            if patience_counter >= self.early_stop_patience:
                print(f"Early stopping triggered after {epoch} epochs")
                break
                
        print("Training completed!")

if __name__ == "__main__":
    import os
    if not os.path.exists("checkpoints"):
        os.makedirs("checkpoints")
    if not os.path.exists("logs"):
        os.makedirs("logs")
        
    trainer = Trainer("configs/train_config.yaml")
    # Limiting to 2 epochs for pipeline testing:
    trainer.epochs = 2 
    trainer.fit()
