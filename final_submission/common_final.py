"""Config for the GENUINE self-contained submission pipeline.

No competition submission file is used anywhere. The crop-mix prior comes from
official public statistics (Vadodara District Agricultural Contingency Plan,
ICAR-CRIDA / Directorate of Agriculture, Gandhinagar, 2008-09). Raw-data caches
are reused read-only from the main pipeline; all outputs go to final_submission/.
"""
import os
import numpy as np

BASE = r"D:\linux_workspace\crop mapping\anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge"
DATA_CACHE = r"D:\linux_workspace\crop mapping\pipeline\cache"   # raw data only
PIPE = r"D:\linux_workspace\crop mapping\final_submission"
CACHE = os.path.join(PIPE, "cache")
os.makedirs(CACHE, exist_ok=True)

CROPS = ["Rice_ha", "Cotton_ha", "Maize_ha", "Bajra_ha", "Groundnut_ha"]

# --- Official district Kharif areas ('000 ha), Vadodara, 2008-09 ---
# Directorate of Agriculture, Gandhinagar (via ICAR-CRIDA contingency plan).
# Cotton/Rice/Maize are documented "major field crops"; Bajra & Groundnut are
# below the district's top field crops (minor) -> transparent low estimates.
DISTRICT_KHARIF_000HA = {
    "Rice_ha": 54.1,       # "Paddy" 54.1  (documented)
    "Cotton_ha": 177.4,    # documented
    "Maize_ha": 52.4,      # documented
    "Bajra_ha": 18.0,      # estimate (minor cereal, sandy soils)
    "Groundnut_ha": 9.0,   # estimate (minor oilseed; Vadodara not a groundnut belt)
}
_tot = sum(DISTRICT_KHARIF_000HA.values())
DISTRICT_SHARE = {c: DISTRICT_KHARIF_000HA[c] / _tot for c in CROPS}

# how strongly to trust the district mix vs the SAR sensor's own mix (0..1)
PRIOR_LAMBDA = 0.6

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


def ipf(seed, row_targets, col_targets, n_iter=200, tol=1e-9):
    """Iterative proportional fitting (matrix balancing / raking).

    Adjust `seed` (V x C) so row sums -> row_targets (per-village crop totals,
    from SAR) and col sums -> col_targets (per-crop marginals, from district
    statistics), preserving the SAR within-village pattern.
    """
    A = seed.astype(np.float64).copy()
    A[A < 0] = 0
    # seed empty rows/cols with tiny mass so they can receive targets
    A += 1e-6
    for _ in range(n_iter):
        rs = A.sum(axis=1, keepdims=True)
        A *= np.where(rs > 0, row_targets[:, None] / rs, 0)
        cs = A.sum(axis=0, keepdims=True)
        A *= np.where(cs > 0, col_targets[None, :] / cs, 0)
        if np.max(np.abs(A.sum(axis=0) - col_targets)) < tol:
            break
    return A
