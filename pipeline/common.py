"""Shared config for the SAR crop mapping pipeline."""
import os
import numpy as np

BASE = r"D:\linux_workspace\crop mapping\anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge"
PIPE = r"D:\linux_workspace\crop mapping\pipeline"
CACHE = os.path.join(PIPE, "cache")
os.makedirs(CACHE, exist_ok=True)

REF_SUBMISSION = r"D:\linux_workspace\crop mapping\submission.csv"

CROPS = ["Rice_ha", "Cotton_ha", "Maize_ha", "Bajra_ha", "Groundnut_ha"]

# Common 10 m analysis grid (EPSG:32643) covering all villages + margin
GRID_CRS = "EPSG:32643"
GRID_RES = 10.0
# villages UTM bounds (computed from shapefile) + 200 m margin, snapped to 10 m
GRID_WEST = 295200.0
GRID_SOUTH = 2463200.0
GRID_EAST = 320300.0
GRID_NORTH = 2486400.0
GRID_W = int(round((GRID_EAST - GRID_WEST) / GRID_RES))    # cols
GRID_H = int(round((GRID_NORTH - GRID_SOUTH) / GRID_RES))  # rows

from rasterio.transform import from_origin
GRID_TRANSFORM = from_origin(GRID_WEST, GRID_NORTH, GRID_RES, GRID_RES)

CAPELLA_DATES = ["20250606", "20250619", "20250814", "20251013"]


def load_villages():
    import geopandas as gpd
    gdf = gpd.read_file(os.path.join(BASE, "villages_clean", "villages_clean.shp"))
    gdf_utm = gdf.to_crs(32643)
    gdf_utm["area_ha"] = gdf_utm.geometry.area / 1e4
    return gdf_utm


def village_raster(gdf_utm):
    """Rasterize village IDs onto the common grid."""
    from rasterio import features
    shapes = [(g, int(v)) for g, v in zip(gdf_utm.geometry, gdf_utm["ID"])]
    return features.rasterize(shapes, out_shape=(GRID_H, GRID_W),
                              transform=GRID_TRANSFORM, fill=0, dtype="int32")
