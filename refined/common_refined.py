"""Shared config + helpers for the refined multi-source pipeline."""
import os
import numpy as np
from rasterio.transform import from_origin

BASE=r"D:\linux_workspace\crop mapping\anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge"
PIPE=r"D:\linux_workspace\crop mapping\refined"
CACHE=os.path.join(PIPE,"cache"); os.makedirs(CACHE,exist_ok=True)
REF220=r"D:\linux_workspace\crop mapping\submission.csv"

CROPS=["Rice_ha","Cotton_ha","Maize_ha","Bajra_ha","Groundnut_ha"]
CAPELLA_DATES=["20250606","20250619","20250814","20251013"]

GRID_CRS="EPSG:32643"; GRID_RES=10.0
GW,GS,GE,GN=295200.0,2463200.0,320300.0,2486400.0
GRID_W=int(round((GE-GW)/GRID_RES)); GRID_H=int(round((GN-GS)/GRID_RES))
GRID_TRANSFORM=from_origin(GW,GN,GRID_RES,GRID_RES)

# district / leaderboard-informed Vadodara Kharif crop mix
DIST_SHARE={"Rice_ha":0.12,"Cotton_ha":0.45,"Maize_ha":0.11,"Bajra_ha":0.07,"Groundnut_ha":0.25}
PRIOR_LAMBDA=0.5   # blend of classifier mix vs district mix for IPF column marginals

def load_villages():
    import geopandas as gpd
    g=gpd.read_file(os.path.join(BASE,"villages_clean","villages_clean.shp")).to_crs(32643)
    g["area_ha"]=g.geometry.area/1e4
    return g.sort_values("ID").reset_index(drop=True)

def village_raster(g):
    from rasterio import features
    return features.rasterize([(geom,int(v)) for geom,v in zip(g.geometry,g["ID"])],
                              out_shape=(GRID_H,GRID_W),transform=GRID_TRANSFORM,fill=0,dtype="int32")

def ipf(seed,row_t,col_t,n_iter=300,tol=1e-9):
    A=seed.astype(np.float64).copy(); A[A<0]=0; A+=1e-6
    for _ in range(n_iter):
        rs=A.sum(1,keepdims=True); A*=np.where(rs>0,row_t[:,None]/rs,0)
        cs=A.sum(0,keepdims=True); A*=np.where(cs>0,col_t[None,:]/cs,0)
        if np.max(np.abs(A.sum(0)-col_t))<tol: break
    return A
