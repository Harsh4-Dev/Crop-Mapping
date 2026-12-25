"""Fetch Copernicus DEM (elevation/slope) + fuller Sentinel-2 monthly composites
(NDVI, NDWI, EVI Jun-Oct 2025) onto the common 10 m grid. Cache to refined/cache."""
import os, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pystac_client, planetary_computer
from odc.stac import load as odc_load
from scipy.ndimage import uniform_filter

CACHE = r"D:\linux_workspace\crop mapping\refined\cache"
GRID_CRS="EPSG:32643"; GRID_RES=10.0
GW,GS,GE,GN = 295200.0,2463200.0,320300.0,2486400.0
BBOX=[72.99,22.24,73.27,22.50]
cat=pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                              modifier=planetary_computer.sign_inplace)
gk=dict(crs=GRID_CRS,resolution=GRID_RES,x=(GW,GE),y=(GS,GN))

# ---------------- Copernicus DEM 30 m ----------------
dem_path=os.path.join(CACHE,"dem_10m.npz")
if not os.path.exists(dem_path):
    t0=time.time()
    it=list(cat.search(collections=["cop-dem-glo-30"],bbox=BBOX).items())
    print("DEM items:",[x.id for x in it])
    ds=odc_load(it,bands=["data"],**gk)
    elev=np.asarray(ds["data"].isel(time=0).values,dtype=np.float32) if "time" in ds["data"].dims else np.asarray(ds["data"].values,dtype=np.float32)
    elev=np.squeeze(elev).astype(np.float32)
    elev[~np.isfinite(elev)]=np.nanmedian(elev)
    # slope (deg) from gradient at 10 m
    gy,gx=np.gradient(elev,GRID_RES,GRID_RES)
    slope=np.degrees(np.arctan(np.sqrt(gx**2+gy**2))).astype(np.float32)
    # relative elevation: elevation minus broad local mean (floodplain lows -> negative)
    rel=(elev-uniform_filter(elev,size=101)).astype(np.float32)
    np.savez_compressed(dem_path,elev=elev,slope=slope,rel=rel)
    print("saved dem_10m.npz",elev.shape,"in",round(time.time()-t0,1),"s | elev p5/50/95:",
          [round(float(np.percentile(elev,p)),1) for p in (5,50,95)],
          "| rel p5/95:",[round(float(np.percentile(rel,p)),1) for p in (5,95)])
else:
    print("dem cache exists")

# ---------------- Sentinel-2 monthly composites ----------------
s2_path=os.path.join(CACHE,"s2_monthly_10m.npz")
if not os.path.exists(s2_path):
    t0=time.time()
    months={"jun":"2025-06-01/2025-06-30","jul":"2025-07-01/2025-07-31",
            "aug":"2025-08-01/2025-08-31","sep":"2025-09-01/2025-09-30",
            "oct":"2025-10-01/2025-10-31"}
    out={}
    for mo,rng in months.items():
        it=list(cat.search(collections=["sentinel-2-l2a"],bbox=BBOX,datetime=rng,
                           query={"eo:cloud_cover":{"lt":60}}).items())
        if not it:
            print(f"  {mo}: no scenes");
            for k in ("ndvi","ndwi","evi"): out[f"{k}_{mo}"]=np.full((1,1),np.nan,np.float32)
            continue
        ds=odc_load(it,bands=["B03","B04","B08","B11","SCL"],groupby="solar_day",**gk)
        g=ds["B03"].values.astype(np.float32); r=ds["B04"].values.astype(np.float32)
        n=ds["B08"].values.astype(np.float32); s=ds["B11"].values.astype(np.float32)
        scl=ds["SCL"].values
        good=np.isin(scl,[4,5,6,7])&(r>0)&(n>0)
        for a in (g,r,n,s): a[~good]=np.nan
        ndvi=np.nanmedian((n-r)/(n+r),axis=0).astype(np.float32)
        ndwi=np.nanmedian((g-n)/(g+n),axis=0).astype(np.float32)          # McFeeters water index
        evi=np.nanmedian(2.5*(n-r)/(n+6*r-7.5*g+1e4),axis=0).astype(np.float32)
        out[f"ndvi_{mo}"]=ndvi; out[f"ndwi_{mo}"]=ndwi; out[f"evi_{mo}"]=evi
        print(f"  {mo}: {len(it)} scenes | ndvi valid {np.isfinite(ndvi).mean():.2f} med {np.nanmedian(ndvi):.2f}")
    np.savez_compressed(s2_path,**out)
    print("saved s2_monthly_10m.npz in",round(time.time()-t0,1),"s")
else:
    print("s2 monthly cache exists")
print("DONE")
