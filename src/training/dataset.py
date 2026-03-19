import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

class GLOFDataset(Dataset):
    def __init__(self, split_dir, stats_path, augment=False):
        self.split_dir = Path(split_dir)
        self.augment = augment
        
        with open(stats_path) as f:
            self.stats = json.load(f)
            
        # Collect all chip bases (e.g. chip_0001)
        self.chips = []
        for f in sorted(self.split_dir.glob("*_opt.pt")):
            self.chips.append(f.name.replace("_opt.pt", ""))
            
    def _normalize(self, x, modality):
        mean = torch.tensor(self.stats[modality]["mean"]).view(-1, 1, 1)
        std = torch.tensor(self.stats[modality]["std"]).view(-1, 1, 1)
        return (x - mean) / (std + 1e-6)

    def __len__(self):
        return len(self.chips)

    def __getitem__(self, idx):
        base = self.chips[idx]
        
        # Load raw tensors
        x_opt = torch.load(self.split_dir / f"{base}_opt.pt")
        x_sar = torch.load(self.split_dir / f"{base}_sar.pt")
        x_dem = torch.load(self.split_dir / f"{base}_dem.pt")
        y_mask = torch.load(self.split_dir / f"{base}_label.pt")
        
        # Normalize
        x_opt = self._normalize(x_opt, "optical")
        x_sar = self._normalize(x_sar, "sar")
        x_dem = self._normalize(x_dem, "dem")
        
        if self.augment:
            # Random horizontal flip
            if torch.rand(1).item() > 0.5:
                x_opt = torch.flip(x_opt, dims=[2])
                x_sar = torch.flip(x_sar, dims=[2])
                x_dem = torch.flip(x_dem, dims=[2])
                y_mask = torch.flip(y_mask, dims=[2])
                
            # Random rotation (90 deg increments)
            rot = torch.randint(0, 4, (1,)).item()
            if rot > 0:
                x_opt = torch.rot90(x_opt, k=rot, dims=[1, 2])
                x_sar = torch.rot90(x_sar, k=rot, dims=[1, 2])
                x_dem = torch.rot90(x_dem, k=rot, dims=[1, 2])
                y_mask = torch.rot90(y_mask, k=rot, dims=[1, 2])
                
            # Gamma speckle noise for SAR (simulating L=4 looks)
            if torch.rand(1).item() > 0.5:
                L = 4.0
                gamma_noise = torch.distributions.Gamma(L, L).sample(x_sar.shape)
                x_sar = x_sar * gamma_noise
                
        return x_opt, x_sar, x_dem, y_mask.float()

def create_dataloaders(data_dir, batch_size=16, num_workers=4):
    data_dir = Path(data_dir)
    stats_path = data_dir / "stats.json"
    
    train_ds = GLOFDataset(data_dir / "train", stats_path, augment=True)
    val_ds = GLOFDataset(data_dir / "val", stats_path, augment=False)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader

# For testing functionality
if __name__ == "__main__":
    tl, vl = create_dataloaders("data/chips", batch_size=2, num_workers=0)
    for o, s, d, y in tl:
        print(f"Optical: {o.shape}, SAR: {s.shape}, DEM: {d.shape}, Label: {y.shape}")
        break
