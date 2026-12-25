"""Step 1: Resample the 4 Capella GEO preview images onto the common 10 m grid.

The GEO previews are geocoded (EPSG:32643, ~0.735 m) uint8 amplitude products
derived from the SLC acquisitions. We aggregate DN -> mean at 10 m (average
resampling), plus a local-texture band (std of DN at 10 m computed from a
finer 2.94 m read), and convert mean DN to relative dB.
"""
import glob, os, time
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from common import BASE, CACHE, GRID_CRS, GRID_TRANSFORM, GRID_W, GRID_H, CAPELLA_DATES

t00 = time.time()
out = {}
for date in CAPELLA_DATES:
    folder = glob.glob(os.path.join(BASE, f"CAPELLA_C14_SM_SLC_HH_{date}*"))[0]
    tif = glob.glob(os.path.join(folder, "*_preview.tif"))[0]
    t0 = time.time()
    with rasterio.open(tif) as src:
        # mean DN at 10 m
        with WarpedVRT(src, crs=GRID_CRS, transform=GRID_TRANSFORM,
                       width=GRID_W, height=GRID_H, resampling=Resampling.average,
                       src_nodata=0, nodata=0) as vrt:
            mean_dn = vrt.read(1).astype(np.float32)
        # finer read for texture: 2.5x grid res
        f = 4
        from rasterio.transform import from_origin
        fine_tr = from_origin(GRID_TRANSFORM.c, GRID_TRANSFORM.f, 10.0 / f, 10.0 / f)
        with WarpedVRT(src, crs=GRID_CRS, transform=fine_tr,
                       width=GRID_W * f, height=GRID_H * f, resampling=Resampling.average,
                       src_nodata=0, nodata=0) as vrt:
            fine = vrt.read(1).astype(np.float32)
    fine[fine == 0] = np.nan
    blocks = fine.reshape(GRID_H, f, GRID_W, f)
    std_dn = np.nanstd(blocks, axis=(1, 3)).astype(np.float32)
    valid = mean_dn > 0
    db = np.full_like(mean_dn, np.nan)
    db[valid] = 20.0 * np.log10(mean_dn[valid])
    cv = np.full_like(mean_dn, np.nan)
    cv[valid] = std_dn[valid] / mean_dn[valid]
    out[f"db_{date}"] = db
    out[f"cv_{date}"] = cv
    print(date, "done in", round(time.time() - t0, 1), "s | valid:",
          round(float(valid.mean()), 3), "| dB p5/p50/p95:",
          [round(float(np.nanpercentile(db[valid], p)), 1) for p in (5, 50, 95)])

np.savez_compressed(os.path.join(CACHE, "capella_10m.npz"), **out)
print("saved capella_10m.npz | total", round(time.time() - t00, 1), "s")
