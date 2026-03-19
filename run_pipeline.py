#!/usr/bin/env python3
import os
import subprocess
import time

def run_script(script_name):
    print(f"\n{'='*50}")
    print(f"Executing: {script_name}")
    print(f"{'='*50}")
    
    start_time = time.time()
    try:
        # We use sys.executable to ensure we run in the same virtual environment
        result = subprocess.run(["python", script_name], check=True, capture_output=True, text=True)
        print(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Error executing {script_name}:")
        print(e.stderr)
        raise
        
    duration = time.time() - start_time
    print(f"\n[✓] {script_name} completed in {duration:.2f} seconds.")

def main():
    print("Starting GLOF Hazard Mapping Pipeline")
    os.environ['PYTHONPATH'] = '.'
    
    # 1. Data Retrieval
    run_script("src/mock_raw_data.py")
    
    # 2. Preprocessing & Feature Engineering
    run_script("src/preprocessor.py")
    run_script("src/feature_engineer.py")
    run_script("src/dataset_builder.py")
    
    # 3. TG-U-Net Training & Evaluation
    run_script("src/training/trainer.py")
    run_script("src/evaluator.py")
    
    # 4. Physics Modeling
    run_script("src/volume_estimator.py")
    run_script("src/hydrodynamic_modeler.py")
    run_script("src/hazard_mapper.py")
    
    print("\n" + "="*50)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("Results are available in the `results/` and `logs/` directories.")

if __name__ == "__main__":
    main()
