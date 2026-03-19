# GLOF: Glacier Lake Outburst Flood Prediction & Mapping Pipeline

An end-to-end machine learning and geospatial pipeline designed to predict, model, and map the hazard risks of Glacier Lake Outburst Floods (GLOFs). By combining advanced Computer Vision (Deep Learning) with physical simulation models (Hydrodynamic modeling), this system automates the identification of high-risk glacial lakes and maps their potential downstream flood trajectories.

---

## Key Features

- **Automated Data Retrieval & Preprocessing**: Ingests multi-spectral satellite imagery and topographical data to build comprehensive geospatial datasets.
- **Deep Learning Lake Segmentation**: Uses a custom TG-U-Net (Temporal Geospatial U-Net) built on PyTorch to accurately segment and identify glacial lakes from satellite imagery over time.
- **Physics-Informed Modeling**: Includes a volume estimation module and a hydrodynamic flow modeler to simulate the amount of water and its path in the event of an outburst.
- **Hazard Mapping Generation**: Outputs clear, actionable hazard maps highlighting high-risk zones, integrating directly with geospatial packages like QGIS/Geopandas.
- **End-to-End Orchestration**: A single pipeline script that handles everything from data mocking/retrieval to final hazard map generation.

---

## Technical Stack

- **Machine Learning**: PyTorch, TorchVision, Segmentation-Models-PyTorch, Scikit-learn
- **Geospatial Processing**: Rasterio, GeoPandas, Shapely, PyProj, EarthEngine API (Google Earth Engine), GDAL
- **Data Engineering & Computing**: NumPy, Pandas, SciPy, OpenCV, Scikit-Image, H5py
- **Visualization & Logging**: TensorBoard, Matplotlib, Seaborn, TQDM

---

## Project Architecture

The pipeline executes through a sequence of dedicated modules:

1. **Data Retrieval** (`mock_raw_data.py` / `data_downloader.py`)
   - Interfaces with geospatial APIs (e.g., ASF, Earthengine) to fetch satellite imagery.
   - Handles mocking test data for CI/CD or rapid testing.

2. **Data Preparation** (`preprocessor.py`, `feature_engineer.py`, `dataset_builder.py`)
   - Normalizes satellite bands, extracts temporal shifts, and compiles analysis-ready geodatasets.

3. **Computer Vision Model** (`training/trainer.py`, `evaluator.py`)
   - Trains the TG-U-Net to perform semantic segmentation of glacial lakes.
   - Evaluates IOU, Dice Coefficient, and related metrics for temporal accuracy.

4. **Physics & Hydraulic Modeling**
   - **Volume Estimation** (`volume_estimator.py`): Estimates the retained volume of water utilizing estimated bathymetry and surface area.
   - **Hydrodynamic Modeler** (`hydrodynamic_modeler.py`): Simulates breach events, calculating flow rate and discharge paths downstream.
   - **Hazard Mapper** (`hazard_mapper.py`): Generates final risk maps outlining vulnerable communities and infrastructure.

---

## Installation

### Prerequisites
- Python 3.10+
- GDAL installed on your system.
- NVIDIA GPU (Optional but recommended for PyTorch).

### 1. Clone the repository
```bash
git clone https://github.com/siddhantharsh/GLOF.git
cd GLOF
```

### 2. Set up Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Execution Guide

The entire pipeline can be monitored and executed using the central orchestration script.

```bash
python run_pipeline.py
```

**Execution Flow Output**:
1. Generates/Retrieves mock raw data.
2. Preprocesses imagery & builds engineered features.
3. Initializes the PyTorch Datasets.
4. Executes TG-U-Net Training (Monitor metrics on TensorBoard: `tensorboard --logdir=logs/`).
5. Evaluates Model Checkpoints.
6. Estimates Lake Volumes.
7. Simulates Hydrodynamic Flow.
8. Creates Hazard Risk Maps in the `results/` directory.

---

## Monitoring and Results
- Completed artifacts and resulting geospatial files (e.g., GeoTIFFs, Shapefiles) are stored in the `results/` directory.
- Model weights and checkpoints are located in the `models/` directory.
- Tensorboard events for tracking loss curves and evaluation metrics sit in the `logs/` directory.

## License
This project is licensed under the MIT License.
