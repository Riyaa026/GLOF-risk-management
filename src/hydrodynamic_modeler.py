import os
import json
import numpy as np
from pathlib import Path
import yaml

class HydrodynamicModeler:
    def __init__(self, config_path):
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)
            
        self.volume_estimates_path = Path("results/volume/volume_estimates.json")
        self.hydro_dir = Path("results/hydro")
        self.hydro_dir.mkdir(parents=True, exist_ok=True)
        self.hecras_dir = self.hydro_dir / "hecras_inputs"
        self.hecras_dir.mkdir(parents=True, exist_ok=True)
        
    def calculate_breach_parameters(self, volume_m3, h_w):
        """
        Froehlich equations for moraine dam breach modeling.
        V_w in m3. h_w in m. t_f in hours. Q_p in m3/s.
        """
        if volume_m3 <= 0 or h_w <= 0:
            return 0, 0, 0
            
        K_o = 1.3 # Overtopping mode assumption reference
        
        # Formation time: t_f = 0.00254 * V_w^0.53 * h_b^(-0.9)
        t_f = 0.00254 * (volume_m3 ** 0.53) * (h_w ** -0.9)
        
        # Average breach width: B_avg = 0.27 * K_o * V_w^0.32 * h_b^0.04
        B_avg = 0.27 * K_o * (volume_m3 ** 0.32) * (h_w ** 0.04)
        
        # Peak discharge: Q_p = 0.607 * V_w^0.295 * h_w^1.24
        Q_p = 0.607 * (volume_m3 ** 0.295) * (h_w ** 1.24)
        
        return t_f, B_avg, Q_p

    def generate_models(self):
        print("Executing Hydrodynamic Modeling parameter generation...")
        if not self.volume_estimates_path.exists():
            print(f"File not found: {self.volume_estimates_path}")
            return
            
        with open(self.volume_estimates_path) as f:
            volumes = json.load(f)
            
        breach_params = {}
        
        for lake_id, data in volumes.items():
            print(f"Processing Lake: {lake_id}")
            breach_params[lake_id] = {}
            
            # Assume constant breach depth (h_w) of 40 meters for large glacial lakes (South Lhonak proxy)
            h_w = 40.0
            
            scenarios = ["p5", "mean", "p95"]
            for scenario in scenarios:
                v_million_m3 = data["volume_million_m3"][scenario]
                v_m3 = v_million_m3 * 1e6
                
                t_f, B_avg, Q_p = self.calculate_breach_parameters(v_m3, h_w)
                
                breach_params[lake_id][scenario] = {
                    "t_f_hours": t_f,
                    "t_f_mins": t_f * 60,
                    "B_avg_m": B_avg,
                    "Q_p_m3_s": Q_p
                }
                
                print(f"  {scenario.upper()}: Q_p = {Q_p:.1f} m3/s, t_f = {t_f*60:.1f} min")
                
        out_file = self.hydro_dir / "breach_params.json"
        with open(out_file, "w") as f:
            json.dump(breach_params, f, indent=4)
            
        print(f"Breach parameters saved to {out_file}")
        
        # In a full run, we would trigger LISFLOOD-FP via Python subprocess here.
        # But this mock script simulates configuring the Rheological profiles for GLOF
        self.export_rheological_config()
        
    def export_rheological_config(self):
        config = {
            "model": "Bingham-Voellmy Hybrid",
            "bingham_params": {
                "yield_stress_pa": 500, # Variable baseline for rocky suspended loads
                "viscosity_pa_s": 50    # Approximation based on high sediment count 
            },
            "voellmy_params": {
                "dry_friction_mu": 0.1,  # Based on bedrock slopes
                "turbulent_friction_xi": 500 # Smooth valley scaling
            }
        }
        with open(self.hydro_dir / "rheology.json", "w") as f:
            json.dump(config, f, indent=4)

if __name__ == "__main__":
    modeler = HydrodynamicModeler("configs/train_config.yaml")
    modeler.generate_models()
