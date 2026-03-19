import rasterio
import numpy as np
from scipy import ndimage
import os
import json
from pathlib import Path

# Paths
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
S1_RAW = RAW_DIR / "sentinel1"
S2_RAW = RAW_DIR / "sentinel2"
ALOS_RAW = RAW_DIR / "alos_dem"

S1_PROCESSED = PROCESSED_DIR / "sentinel1"
S2_PROCESSED = PROCESSED_DIR / "sentinel2"
ALOS_PROCESSED = PROCESSED_DIR / "alos_dem"
CLOUD_MASK_DIR = PROCESSED_DIR / "cloud_masks"

def ensure_dirs():
    S1_PROCESSED.mkdir(parents=True, exist_ok=True)
    S2_PROCESSED.mkdir(parents=True, exist_ok=True)
    ALOS_PROCESSED.mkdir(parents=True, exist_ok=True)
    CLOUD_MASK_DIR.mkdir(parents=True, exist_ok=True)

def lee_filter(img, size=5):
    """Speckle filtering for SAR."""
    img_mean = ndimage.uniform_filter(img, (size, size))
    img_sqr_mean = ndimage.uniform_filter(img**2, (size, size))
    img_variance = img_sqr_mean - img_mean**2
    
    overall_variance = np.var(img)
    img_weights = img_variance / (img_variance + overall_variance + 1e-6)
    img_output = img_mean + img_weights * (img - img_mean)
    return img_output

def process_sar():
    print("Processing Sentinel-1 SAR...")
    for f in S1_RAW.glob("*.tif"):
        with rasterio.open(f) as src:
            data = src.read(1)
            # 1. Calibration (mocked conversion to dB)
            data_db = 10 * np.log10(data + 1e-6)
            # 2. Speckle filter (Lee 5x5)
            filtered = lee_filter(data_db, size=5)
            
            out_path = S1_PROCESSED / f.name
            with rasterio.open(
                out_path, 'w',
                driver='GTiff', height=filtered.shape[0], width=filtered.shape[1],
                count=1, dtype=filtered.dtype, crs=src.crs, transform=src.transform
            ) as dst:
                dst.write(filtered, 1)

def process_optical():
    print("Processing Sentinel-2 Optical...")
    # Cloud mask using SCL band (classes 3,8,9,10 = cloud/shadow)
    scl_files = list(S2_RAW.glob("*_SCL.tif"))
    if not scl_files:
        return
        
    for scl_file in scl_files:
        with rasterio.open(scl_file) as src:
            scl = src.read(1)
            # 1 = Cloud-free, 0 = Cloud
            cloud_mask = ~np.isin(scl, [3, 8, 9, 10]).astype(np.uint8)
            
            mask_path = CLOUD_MASK_DIR / "cloud_mask.tif"
            with rasterio.open(
                mask_path, 'w', driver='GTiff', height=cloud_mask.shape[0], width=cloud_mask.shape[1],
                count=1, dtype=cloud_mask.dtype, crs=src.crs, transform=src.transform
            ) as dst:
                dst.write(cloud_mask, 1)

        # Apply mask to other bands
        for band in ['B02', 'B03', 'B04', 'B08', 'B11', 'B12']:
            band_file = S2_RAW / scl_file.name.replace("SCL", band)
            if band_file.exists():
                with rasterio.open(band_file) as src:
                    data = src.read(1)
                    masked_data = np.where(cloud_mask == 1, data, 0)
                    
                    out_path = S2_PROCESSED / band_file.name
                    with rasterio.open(
                        out_path, 'w', driver='GTiff', height=masked_data.shape[0], width=masked_data.shape[1],
                        count=1, dtype=masked_data.dtype, crs=src.crs, transform=src.transform
                    ) as dst:
                        dst.write(masked_data, 1)

def process_dem():
    print("Processing ALOS DEM...")
    dem_file = ALOS_RAW / "elevation.tif"
    if not dem_file.exists():
        return
        
    with rasterio.open(dem_file) as src:
        elevation = src.read(1)
        
        # Calculate slope: S_p = |grad(Z)|
        dy, dx = np.gradient(elevation, 12.5, 12.5) # Assuming 12.5m resolution
        slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
        slope_deg = np.degrees(slope_rad).astype(np.float32)
        
        # Save elevation (coregistration master)
        out_elev = ALOS_PROCESSED / "elevation.tif"
        with rasterio.open(
            out_elev, 'w', driver='GTiff', height=elevation.shape[0], width=elevation.shape[1],
            count=1, dtype=elevation.dtype, crs=src.crs, transform=src.transform
        ) as dst:
            dst.write(elevation, 1)
            
        # Save slope
        out_slope = ALOS_PROCESSED / "slope.tif"
        with rasterio.open(
            out_slope, 'w', driver='GTiff', height=slope_deg.shape[0], width=slope_deg.shape[1],
            count=1, dtype=slope_deg.dtype, crs=src.crs, transform=src.transform
        ) as dst:
            dst.write(slope_deg, 1)

def generate_report():
    report = {
        "status": "success",
        "processed_files": {
            "sar": len(list(S1_PROCESSED.glob("*.tif"))),
            "optical": len(list(S2_PROCESSED.glob("*.tif"))),
            "dem_layers": len(list(ALOS_PROCESSED.glob("*.tif"))),
            "cloud_masks": len(list(CLOUD_MASK_DIR.glob("*.tif")))
        }
    }
    with open(PROCESSED_DIR / "preprocessing_report.json", "w") as f:
        json.dump(report, f, indent=4)
        
def main():
    ensure_dirs()
    process_sar()
    process_optical()
    process_dem()
    generate_report()
    print("Preprocessing complete!")

if __name__ == "__main__":
    main()
