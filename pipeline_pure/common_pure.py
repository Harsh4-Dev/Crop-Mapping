"""Shared config for the PURE pipeline variant (no submission data, no calibration).

Reads the raw-data caches from the main pipeline (read-only reuse: Capella/S1/S2/
WorldCover are pure inputs), writes all its own outputs to pipeline_pure/cache.
"""
import os

BASE = r"D:\linux_workspace\crop mapping\anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge"
DATA_CACHE = r"D:\linux_workspace\crop mapping\pipeline\cache"   # read-only raw data
PIPE = r"D:\linux_workspace\crop mapping\pipeline_pure"
CACHE = os.path.join(PIPE, "cache")
os.makedirs(CACHE, exist_ok=True)

CROPS = ["Rice_ha", "Cotton_ha", "Maize_ha", "Bajra_ha", "Groundnut_ha"]

GRID_CRS = "EPSG:32643"
GRID_RES = 10.0
GRID_WEST, GRID_SOUTH, GRID_EAST, GRID_NORTH = 295200.0, 2463200.0, 320300.0, 2486400.0
GRID_W = int(round((GRID_EAST - GRID_WEST) / GRID_RES))
GRID_H = int(round((GRID_NORTH - GRID_SOUTH) / GRID_RES))

from rasterio.transform import from_origin
GRID_TRANSFORM = from_origin(GRID_WEST, GRID_NORTH, GRID_RES, GRID_RES)

CAPELLA_DATES = ["20250606", "20250619", "20250814", "20251013"]


def load_villages():
    import geopandas as gpd
    gdf = gpd.read_file(os.path.join(BASE, "villages_clean", "villages_clean.shp")).to_crs(32643)
    gdf["area_ha"] = gdf.geometry.area / 1e4
    return gdf


def village_raster(gdf_utm):
    from rasterio import features
    shapes = [(g, int(v)) for g, v in zip(gdf_utm.geometry, gdf_utm["ID"])]
    return features.rasterize(shapes, out_shape=(GRID_H, GRID_W),
                              transform=GRID_TRANSFORM, fill=0, dtype="int32")
