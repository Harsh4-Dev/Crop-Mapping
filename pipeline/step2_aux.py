"""Step 2: Download auxiliary open datasets onto the common 10 m grid.

- Sentinel-1 RTC (VV/VH), 13 dates May 31 - Nov 3 2025 (12-day cadence)
- Sentinel-2 L2A NDVI composites: June (early season) and October (harvest window)
- ESA WorldCover 2021 v200 land cover (cropland mask)

All from Microsoft Planetary Computer (anonymous access).
"""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pystac_client, planetary_computer
from odc.stac import load as odc_load
from common import CACHE, GRID_CRS, GRID_RES, GRID_WEST, GRID_SOUTH, GRID_EAST, GRID_NORTH

BBOX = [72.99, 22.24, 73.27, 22.50]  # WGS84, generous around villages

cat = pystac_client.Client.open(
    "https://planetarycomputer.microsoft.com/api/stac/v1",
    modifier=planetary_computer.sign_inplace,
)

geobox_kw = dict(crs=GRID_CRS, resolution=GRID_RES,
                 x=(GRID_WEST, GRID_EAST), y=(GRID_SOUTH, GRID_NORTH))

# ---------------- Sentinel-1 RTC ----------------
s1_path = os.path.join(CACHE, "s1_10m.npz")
if not os.path.exists(s1_path):
    t0 = time.time()
    items = list(cat.search(collections=["sentinel-1-rtc"], bbox=BBOX,
                            datetime="2025-05-25/2025-11-05").items())
    items = sorted(items, key=lambda it: it.properties["datetime"])
    print("S1 items:", len(items))
    ds = odc_load(items, bands=["vv", "vh"], groupby="solar_day", **geobox_kw)
    dates = [str(t)[:10] for t in ds.time.values]
    vv = ds["vv"].values.astype(np.float32)  # (t, y, x) linear power
    vh = ds["vh"].values.astype(np.float32)
    vv[vv <= 0] = np.nan
    vh[vh <= 0] = np.nan
    np.savez_compressed(s1_path, vv_db=10 * np.log10(vv), vh_db=10 * np.log10(vh),
                        dates=np.array(dates))
    print("saved s1_10m.npz", vv.shape, "in", round(time.time() - t0, 1), "s | dates:", dates)
else:
    print("s1 cache exists")

# ---------------- Sentinel-2 NDVI ----------------
s2_path = os.path.join(CACHE, "s2_ndvi_10m.npz")
if not os.path.exists(s2_path):
    t0 = time.time()

    def ndvi_composite(dt_range, max_cloud=40):
        items = list(cat.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime=dt_range,
                                query={"eo:cloud_cover": {"lt": max_cloud}}).items())
        print(dt_range, "->", len(items), "S2 items")
        if not items:
            return None
        ds = odc_load(items, bands=["B04", "B08", "SCL"], groupby="solar_day", **geobox_kw)
        red = ds["B04"].values.astype(np.float32)
        nir = ds["B08"].values.astype(np.float32)
        scl = ds["SCL"].values
        # keep vegetation/bare/water/unclassified; mask clouds+shadows+snow
        good = np.isin(scl, [4, 5, 6, 7]) & (red > 0) & (nir > 0)
        red[~good] = np.nan
        nir[~good] = np.nan
        nd = (nir - red) / (nir + red)
        return np.nanmedian(nd, axis=0).astype(np.float32)

    ndvi_jun = ndvi_composite("2025-06-01/2025-06-25")
    ndvi_oct = ndvi_composite("2025-10-05/2025-10-25")
    np.savez_compressed(s2_path, ndvi_jun=ndvi_jun, ndvi_oct=ndvi_oct)
    print("saved s2_ndvi_10m.npz in", round(time.time() - t0, 1), "s",
          "| jun valid:", round(float(np.isfinite(ndvi_jun).mean()), 3),
          "| oct valid:", round(float(np.isfinite(ndvi_oct).mean()), 3))
else:
    print("s2 cache exists")

# ---------------- WorldCover ----------------
wc_path = os.path.join(CACHE, "worldcover_10m.npz")
if not os.path.exists(wc_path):
    t0 = time.time()
    items = list(cat.search(collections=["esa-worldcover"], bbox=BBOX).items())
    items = [it for it in items if "2021" in it.id]
    print("WorldCover items:", [it.id for it in items])
    ds = odc_load(items, bands=["map"], **geobox_kw)
    wc = ds["map"].isel(time=0).values.astype(np.uint8)
    np.savez_compressed(wc_path, worldcover=wc)
    vals, cnts = np.unique(wc, return_counts=True)
    print("saved worldcover_10m.npz in", round(time.time() - t0, 1), "s | classes:",
          dict(zip(vals.tolist(), (cnts / cnts.sum()).round(3).tolist())))
else:
    print("worldcover cache exists")
