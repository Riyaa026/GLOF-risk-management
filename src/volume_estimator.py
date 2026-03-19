import os
import json
import numpy as np
import rasterio
from pathlib import Path
import yaml

class VolumeEstimator:
    def __init__(self, config_path):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
            
        self.predictions_dir = Path("results/predictions")
        self.volume_dir = Path("results/volume")
        self.volume_dir.mkdir(parents=True, exist_ok=True)
        
        self.resolution = self.cfg['data']['resolution_m']
        self.n_sims = self.cfg['volume_estimation']['n_monte_carlo']
        self.c_mean = self.cfg['volume_estimation']['c_mean']
        self.c_std = self.cfg['volume_estimation']['c_std']
        self.gamma_mean = self.cfg['volume_estimation']['gamma_mean']
        self.gamma_std = self.cfg['volume_estimation']['gamma_std']

    def estimate_volume(self):
        print(f"Running Monte Carlo Volume Estimation ({self.n_sims} simulations)...")
        results = {}
        
        for pred_file in self.predictions_dir.glob("*.tif"):
            with rasterio.open(pred_file) as src:
                mask = src.read(1)
                
                # Area calculation
                n_pixels = np.sum(mask > 0)
                area_m2 = n_pixels * (self.resolution ** 2)
                area_km2 = area_m2 / 1e6
                
                if area_km2 == 0:
                    continue
                
                # Assume a 10% area extraction uncertainty derived from boundary variance
                sigma_a = area_km2 * 0.10
                
                volumes = []
                for _ in range(self.n_sims):
                    # Sample A, c, and gamma
                    # Clamp A to > 0 to maintain physical realism
                    A_i = max(0.001, np.random.normal(area_km2, sigma_a))
                    c_i = max(0.001, np.random.normal(self.c_mean, self.c_std))
                    gamma_i = max(0.1, np.random.normal(self.gamma_mean, self.gamma_std))
                    
                    # Volume formula: V = c * A^gamma
                    V_i = c_i * (A_i ** gamma_i)
                    volumes.append(V_i)
                    
                volumes = np.array(volumes)
                v_5th, v_mean, v_95th = np.percentile(volumes, [5, 50, 95])
                
                lake_id = pred_file.stem
                results[lake_id] = {
                    "area_km2": float(area_km2),
                    "volume_million_m3": {
                        "p5": float(v_5th),
                        "mean": float(v_mean),
                        "p95": float(v_95th)
                    }
                }
                
                print(f"{lake_id} | Area: {area_km2:.3f} km2 | Vol (Mean): {v_mean:.3f} x10^6 m3")

        out_file = self.volume_dir / "volume_estimates.json"
        with open(out_file, "w") as f:
            json.dump(results, f, indent=4)
            
        print(f"Volume estimation saved to {out_file}")

if __name__ == "__main__":
    estimator = VolumeEstimator("configs/train_config.yaml")
    estimator.estimate_volume()
