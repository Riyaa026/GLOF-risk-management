import rasterio
import numpy as np
import scipy.ndimage
from osgeo import gdal
import os
from pathlib import Path

# Since DataDownloader skipped heavy geo-datasets due to architecture limits, 
# we mock the base files so the Preprocessor can actually run and be validated.

DATA_RAW_DIR = Path("data/raw")
S1_DIR = DATA_RAW_DIR / "sentinel1"
S2_DIR = DATA_RAW_DIR / "sentinel2"
ALOS_DIR = DATA_RAW_DIR / "alos_dem"

def create_mock_geotiff(path, shape=(500, 500), count=1, dtype=rasterio.float32, is_mask=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    
    # Fake transform based on AOI: (88.30, 27.70, 88.80, 28.10)
    # Approx 12.5m resolution ~ 0.0001 degrees
    transform = rasterio.transform.from_origin(88.30, 28.10, 0.0001, 0.0001)
    
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        height=shape[0],
        width=shape[1],
        count=count,
        dtype=dtype,
        crs='EPSG:4326',
        transform=transform,
    ) as dst:
        for i in range(1, count + 1):
            if is_mask:
                data = np.random.randint(0, 11, shape).astype(dtype) # simulate SCL masked values
            else:
                data = (np.random.rand(*shape) * 100).astype(dtype)
            dst.write(data, i)

def generate_mock_data():
    print("Generating mock raw data...")
    # Sentinel-1 (VV, VH)
    create_mock_geotiff(S1_DIR / "S1A_IW_GRDH_mock_VV.tif", count=1)
    create_mock_geotiff(S1_DIR / "S1A_IW_GRDH_mock_VH.tif", count=1)
    
    # Sentinel-2 L2A (B2, B3, B4, B8, B11, B12, SCL)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_B02.tif", count=1)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_B03.tif", count=1)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_B04.tif", count=1)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_B08.tif", count=1)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_B11.tif", count=1)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_B12.tif", count=1)
    create_mock_geotiff(S2_DIR / "S2A_MSIL2A_mock_SCL.tif", count=1, dtype=rasterio.uint8, is_mask=True)
    
    # ALOS DEM (Elevation)
    create_mock_geotiff(ALOS_DIR / "elevation.tif", count=1, dtype=rasterio.float32)
    print("Mock data generation complete.")

if __name__ == "__main__":
    generate_mock_data()
