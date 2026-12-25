"""Assemble the GENUINE self-contained submission notebook (single .ipynb).
No competition submission file is referenced anywhere. Crop-mix prior = official
Vadodara District Agricultural Contingency Plan statistics. Output = its own
submission.csv, fully reproducible top-to-bottom.
"""
import json, os

PIPE = r"D:\linux_workspace\crop mapping\final_submission"

_id = [0]
def nid():
    _id[0] += 1
    return f"c{_id[0]:02d}"
md = lambda s: {"cell_type": "markdown", "id": nid(), "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "id": nid(), "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s}
cells = []

cells.append(md(r"""# ANRF AISEHack 2.0 — Round 1: SAR Crop Mapping
## Village-wise Kharif crop acreage from multi-temporal Capella X-band SAR

A fully self-contained, reproducible pipeline. Running this notebook top-to-bottom
downloads all auxiliary data and writes `submission.csv` — no pre-computed answer
file is used as input anywhere.

**Approach — label-free cross-sensor distillation + statistical reconciliation.**
No labelled training data is provided, so crop knowledge is transferred from the
regional crop calendar and reconciled with official district statistics:

1. **Capella X-band processing (primary data)** — the four Capella acquisitions
   (Jun 6, Jun 19, Aug 14, Oct 13 2025) are resampled to a common 10 m UTM-43N grid,
   converted to dB, with a per-date sub-pixel texture band.
2. **Auxiliary open data** — Sentinel-1 RTC VV/VH (13 dates), Sentinel-2 NDVI
   (June & October), ESA WorldCover 2021 cropland — fetched in-notebook from
   Microsoft Planetary Computer (anonymous).
3. **Teacher (phenology clustering)** — K-Means on Kharif phenology features;
   clusters are mapped to crops with agronomic templates matching the *documented
   Vadodara crop calendar* (transplanted paddy, long-duration Bt cotton, maize
   cob-harvest, short bajra). A Hungarian floor guarantees each crop a signature;
   remaining clusters fill greedily under official district-mix quotas.
4. **Student (Capella-primary distillation)** — a RandomForest trained on
   **Capella-only** features against the teacher labels re-predicts every valid
   Capella pixel, keeping Capella the primary basis inside its footprint.
5. **Area reconciliation (IPF / matrix balancing)** — per-village crop areas are
   solved so that (a) each village's **total** cropped area matches the SAR map
   (SAR is reliable for extent) and (b) the **five crop marginals** match the
   official Vadodara district Kharif mix. Output = `submission.csv`.

**External datasets (all public, disclosed):** Sentinel-1/2 (ESA Copernicus via
MS Planetary Computer), ESA WorldCover 2021, and the **Vadodara District
Agricultural Contingency Plan** (ICAR-CRIDA; Directorate of Agriculture,
Gandhinagar, 2008-09) for the district crop mix. No manual labels were used."""))

cells.append(code(r"""# ============ 0. Environment & configuration ============
import sys, subprocess, os, glob, io, time, warnings
warnings.filterwarnings("ignore")

def _ensure(pkgs):
    import importlib
    miss = []
    for mod, pip in pkgs:
        try: importlib.import_module(mod)
        except ImportError: miss.append(pip)
    if miss: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *miss])

_ensure([("rasterio","rasterio"),("geopandas","geopandas"),("pystac_client","pystac-client"),
         ("planetary_computer","planetary-computer"),("odc.stac","odc-stac"),
         ("sklearn","scikit-learn"),("scipy","scipy")])

import numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio import features

if os.path.exists("/kaggle/input"):
    hit = glob.glob("/kaggle/input/*/villages_clean/villages_clean.shp")[0]
    BASE = os.path.dirname(os.path.dirname(hit)); WORK = "/kaggle/working"
else:
    BASE = r"D:\linux_workspace\crop mapping\anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge"
    WORK = r"D:\linux_workspace\crop mapping\final_submission"
CACHE = os.path.join(WORK, "cache"); os.makedirs(CACHE, exist_ok=True)
print("BASE =", BASE)

CROPS = ["Rice_ha","Cotton_ha","Maize_ha","Bajra_ha","Groundnut_ha"]
CAPELLA_DATES = ["20250606","20250619","20250814","20251013"]

GRID_CRS="EPSG:32643"; GRID_RES=10.0
GRID_WEST,GRID_SOUTH,GRID_EAST,GRID_NORTH = 295200.0,2463200.0,320300.0,2486400.0
GRID_W=int(round((GRID_EAST-GRID_WEST)/GRID_RES)); GRID_H=int(round((GRID_NORTH-GRID_SOUTH)/GRID_RES))
GRID_TRANSFORM = from_origin(GRID_WEST, GRID_NORTH, GRID_RES, GRID_RES)

gdf = gpd.read_file(os.path.join(BASE,"villages_clean","villages_clean.shp")).to_crs(32643)
gdf["area_ha"] = gdf.geometry.area/1e4
gdf = gdf.sort_values("ID").reset_index(drop=True)
vil = features.rasterize([(g,int(v)) for g,v in zip(gdf.geometry,gdf["ID"])],
                         out_shape=(GRID_H,GRID_W), transform=GRID_TRANSFORM, fill=0, dtype="int32")
print(len(gdf),"villages | total", round(gdf.area_ha.sum()),"ha | grid",GRID_H,"x",GRID_W)"""))

cells.append(md(r"""## 1. Crop-mix prior from official district statistics
The **Vadodara District Agricultural Contingency Plan** (ICAR-CRIDA; Directorate of
Agriculture, Gandhinagar, 2008-09, Table 1.7 "Area under major field crops")
records the district Kharif areas below ('000 ha). Cotton, Paddy and Maize are
documented major field crops; Bajra and Groundnut fall below the district's top
field crops (minor cereal / minor oilseed — Vadodara is not part of the Saurashtra
groundnut belt), so they are entered as transparent low estimates. Only the
**relative mix** is used, as the column marginals for the area reconciliation."""))

cells.append(code(r"""DISTRICT_KHARIF_000HA = {
    "Rice_ha":54.1, "Cotton_ha":177.4, "Maize_ha":52.4,  # documented (Dir. of Agri.)
    "Bajra_ha":18.0, "Groundnut_ha":9.0,                 # transparent minor estimates
}
_t = sum(DISTRICT_KHARIF_000HA.values())
DISTRICT_SHARE = {c: DISTRICT_KHARIF_000HA[c]/_t for c in CROPS}
PRIOR_LAMBDA = 0.6   # weight of district mix vs SAR's own mix (0..1)

def ipf(seed, row_targets, col_targets, n_iter=200, tol=1e-9):
    # Iterative proportional fitting (matrix balancing / raking):
    # rescale rows to row_targets and cols to col_targets alternately.
    A = seed.astype(np.float64).copy(); A[A<0]=0; A += 1e-6
    for _ in range(n_iter):
        rs = A.sum(1, keepdims=True); A *= np.where(rs>0, row_targets[:,None]/rs, 0)
        cs = A.sum(0, keepdims=True); A *= np.where(cs>0, col_targets[None,:]/cs, 0)
        if np.max(np.abs(A.sum(0)-col_targets)) < tol: break
    return A
print("district mix:", {c: round(DISTRICT_SHARE[c],3) for c in CROPS})"""))

cells.append(md(r"""## 2. Capella X-band SAR → 10 m grid (primary data)
Average-resampled to 10 m; relative dB + sub-pixel texture (coefficient of
variation) per date."""))
cells.append(code(r"""cap_path = os.path.join(CACHE,"capella_10m.npz")
if not os.path.exists(cap_path):
    out={}
    for date in CAPELLA_DATES:
        folder=glob.glob(os.path.join(BASE,f"CAPELLA_C14_SM_SLC_HH_{date}*"))[0]
        tif=glob.glob(os.path.join(folder,"*_preview.tif"))[0]
        with rasterio.open(tif) as src:
            with WarpedVRT(src,crs=GRID_CRS,transform=GRID_TRANSFORM,width=GRID_W,height=GRID_H,
                           resampling=Resampling.average,src_nodata=0,nodata=0) as v:
                mean_dn=v.read(1).astype(np.float32)
            f=4; ftr=from_origin(GRID_TRANSFORM.c,GRID_TRANSFORM.f,GRID_RES/f,GRID_RES/f)
            with WarpedVRT(src,crs=GRID_CRS,transform=ftr,width=GRID_W*f,height=GRID_H*f,
                           resampling=Resampling.average,src_nodata=0,nodata=0) as v:
                fine=v.read(1).astype(np.float32)
        fine[fine==0]=np.nan
        std=np.nanstd(fine.reshape(GRID_H,f,GRID_W,f),axis=(1,3)).astype(np.float32)
        val=mean_dn>0
        db=np.full_like(mean_dn,np.nan); db[val]=20*np.log10(mean_dn[val])
        cv=np.full_like(mean_dn,np.nan); cv[val]=std[val]/mean_dn[val]
        out[f"db_{date}"]=db; out[f"cv_{date}"]=cv
        print(date,"strip coverage:",round(float(val.mean()),3))
    np.savez_compressed(cap_path,**out)
cap=np.load(cap_path); print("Capella stack ready")"""))

cells.append(md(r"""## 3. Auxiliary open data (Sentinel-1 RTC, Sentinel-2 NDVI, WorldCover)
From Microsoft Planetary Computer (anonymous). The Capella strip covers ~26% of the
AOI, so S1 supplies full-AOI phenology and coverage for villages outside the strip."""))
cells.append(code(r"""import pystac_client, planetary_computer
from odc.stac import load as odc_load
cat=pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                              modifier=planetary_computer.sign_inplace)
BBOX=[72.99,22.24,73.27,22.50]
gk=dict(crs=GRID_CRS,resolution=GRID_RES,x=(GRID_WEST,GRID_EAST),y=(GRID_SOUTH,GRID_NORTH))

p=os.path.join(CACHE,"s1_10m.npz")
if not os.path.exists(p):
    it=sorted(cat.search(collections=["sentinel-1-rtc"],bbox=BBOX,datetime="2025-05-25/2025-11-05").items(),
              key=lambda x:x.properties["datetime"]); print("S1 items:",len(it))
    ds=odc_load(it,bands=["vv","vh"],groupby="solar_day",**gk)
    vv=ds["vv"].values.astype(np.float32); vv[vv<=0]=np.nan
    vh=ds["vh"].values.astype(np.float32); vh[vh<=0]=np.nan
    np.savez_compressed(p,vv_db=10*np.log10(vv),vh_db=10*np.log10(vh),
                        dates=np.array([str(t)[:10] for t in ds.time.values]))
s1=np.load(p)

p=os.path.join(CACHE,"s2_ndvi_10m.npz")
if not os.path.exists(p):
    def ndvi(rng,mc=40):
        it=list(cat.search(collections=["sentinel-2-l2a"],bbox=BBOX,datetime=rng,
                           query={"eo:cloud_cover":{"lt":mc}}).items())
        ds=odc_load(it,bands=["B04","B08","SCL"],groupby="solar_day",**gk)
        r=ds["B04"].values.astype(np.float32); n=ds["B08"].values.astype(np.float32)
        g=np.isin(ds["SCL"].values,[4,5,6,7])&(r>0)&(n>0); r[~g]=np.nan; n[~g]=np.nan
        return np.nanmedian((n-r)/(n+r),axis=0).astype(np.float32)
    np.savez_compressed(p,ndvi_jun=ndvi("2025-06-01/2025-06-25"),ndvi_oct=ndvi("2025-10-05/2025-10-25"))
s2=np.load(p)

p=os.path.join(CACHE,"worldcover_10m.npz")
if not os.path.exists(p):
    it=[x for x in cat.search(collections=["esa-worldcover"],bbox=BBOX).items() if "2021" in x.id]
    np.savez_compressed(p,worldcover=odc_load(it,bands=["map"],**gk)["map"].isel(time=0).values.astype(np.uint8))
wc=np.load(p)["worldcover"]
print("aux ready | S1 dates:",list(s1["dates"]))"""))

cells.append(md(r"""## 4. Teacher: phenology clustering + district-prior assignment
K-Means (k=20) on Kharif phenology features; agronomic z-score templates map
clusters to crops (rice = flooded transplanting → steep VH rise; cotton = biomass
standing through Oct; maize/groundnut = Oct harvest drop; bajra = short, low-biomass).
A Hungarian floor guarantees each crop its best cluster; the rest fill greedily
under official district-mix quotas."""))
cells.append(code(r"""from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment

vh,vv,dates=s1["vh_db"],s1["vv_db"],[str(d) for d in s1["dates"]]
nj,no=s2["ndvi_jun"].copy(),s2["ndvi_oct"].copy()
for a in (nj,no): a[~np.isfinite(a)]=np.nanmedian(a)
H,W=vh.shape[1:]
di={d:i for i,d in enumerate(dates)}
pk=lambda *ss:[i for d,i in di.items() if any(s in d for s in ss)]
ep=lambda a,ix:np.nanmean(a[ix],axis=0)
e,jul,aug=pk("2025-05","2025-06"),pk("2025-07"),pk("2025-08")
sep,oc,nov=pk("2025-09"),pk("2025-10"),pk("2025-11")
vhe,vhj,vha=ep(vh,e),ep(vh,jul),ep(vh,aug); vhs,vho,vhn=ep(vh,sep),ep(vh,oc),ep(vh,nov)
vve,vvs=ep(vv,e),ep(vv,sep); vmin=np.nanmin(vh[e+jul],axis=0); vrng=np.nanmax(vh,0)-np.nanmin(vh,0)
feats={"vh_early":vhe,"vh_jul":vhj,"vh_aug":vha,"vh_sep":vhs,"vh_oct":vho,"vh_nov":vhn,
       "vv_early":vve,"ratio_sep":vvs-vhs,"rise":vhs-vhe,"drop_oct":vho-vhs,"drop_nov":vhn-vhs,
       "early_drop":vhs-vha,"vh_minJJ":vmin,"vh_range":vrng,"ndvi_jun":nj,"ndvi_oct":no}
fn=list(feats); F=np.stack([feats[k] for k in fn],axis=-1)
mask=(wc==40)&np.isfinite(F).all(-1); X=F[mask]
Xs=StandardScaler().fit_transform(X); rng=np.random.RandomState(42); K=20
km=KMeans(n_clusters=K,n_init=8,random_state=42).fit(Xs[rng.choice(len(Xs),min(400000,len(Xs)),replace=False)])
lab=km.predict(Xs)
cm=np.vstack([X[lab==k].mean(0) for k in range(K)]); cz=(cm-cm.mean(0))/(cm.std(0)+1e-9)
zf={n:cz[:,i] for i,n in enumerate(fn)}
score={"Rice_ha":-1.2*zf["vh_minJJ"]-0.8*zf["vv_early"]+1.0*zf["rise"]+0.3*zf["ndvi_oct"],
 "Cotton_ha":0.8*zf["rise"]+1.0*zf["vh_oct"]+0.6*zf["ndvi_oct"]+0.6*zf["drop_oct"]+0.4*zf["drop_nov"],
 "Maize_ha":0.6*zf["rise"]-1.0*zf["drop_oct"]-0.5*zf["ndvi_oct"]+0.3*zf["vh_aug"],
 "Bajra_ha":-1.0*zf["early_drop"]-0.6*zf["vh_range"]-0.4*zf["vh_sep"],
 "Groundnut_ha":-0.6*zf["vh_sep"]-0.8*zf["drop_oct"]-0.3*zf["ndvi_oct"]-0.4*zf["ratio_sep"]}
S=np.vstack([score[c] for c in CROPS]).T
iso=np.zeros(K,bool)
for k in range(K):
    if (zf["vh_sep"][k]<-1.6 and zf["vh_range"][k]<0) or (zf["vh_range"][k]<-1.1 and zf["rise"][k]<-0.8) \
       or (zf["ndvi_jun"][k]>1.1 and zf["vh_early"][k]>1.0): iso[k]=True
clab=np.full(mask.shape,-1,np.int16); clab[mask]=lab; inv=vil>0
cha=np.array([np.count_nonzero((clab==k)&inv)*0.01 for k in range(K)]); Tcap=cha.sum()
quota={c:DISTRICT_SHARE[c]*Tcap*1.8 for c in CROPS}; fill={c:0.0 for c in CROPS}
assign=np.zeros(K,np.uint8)
av=np.flatnonzero(~iso); r,c=linear_sum_assignment(-S[av])         # Hungarian floor
for ri,ci in zip(r,c): k=int(av[ri]); assign[k]=1+int(ci); fill[CROPS[ci]]+=cha[k]
for k in np.argsort(-S.max(1)):                                    # greedy under quotas
    if iso[k] or assign[k]!=0: continue
    for j in np.argsort(-S[k]):
        if S[k,j]>-1.0 and fill[CROPS[j]]+cha[k]<=quota[CROPS[j]]:
            assign[k]=1+int(j); fill[CROPS[j]]+=cha[k]; break
teacher=np.zeros((H,W),np.uint8); teacher[mask]=assign[lab]
for i,c in enumerate(["Other"]+CROPS): print(f"{c:14s}{float((teacher==i).sum())*0.01:10.1f} ha")"""))

cells.append(md(r"""## 5. Student: Capella-primary distillation
RandomForest on Capella-only features (4 dates × [dB, texture, 5×5 smoothed dB] +
3 smoothed temporal differences = 15) trained against the teacher labels, then
re-predicting every valid Capella pixel."""))
cells.append(code(r"""from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.ndimage import uniform_filter
def nbox(a,s=5):
    v=np.nan_to_num(a,nan=0.0); w=np.isfinite(a).astype(np.float32)
    nu,de=uniform_filter(v,s),uniform_filter(w,s); o=np.full_like(a,np.nan); ok=de>1e-6
    o[ok]=nu[ok]/de[ok]; return o
db=np.stack([cap[f"db_{d}"] for d in CAPELLA_DATES],-1)
cvt=np.stack([cap[f"cv_{d}"] for d in CAPELLA_DATES],-1)
sm=np.stack([nbox(cap[f"db_{d}"],5) for d in CAPELLA_DATES],-1)
Xf=np.concatenate([db,cvt,sm,np.diff(sm,axis=-1)],axis=-1)
strip=np.isfinite(Xf).all(-1); tm=strip&mask
ys,Xs2=teacher[tm],Xf[tm]; print("strip px:",int(strip.sum()),"| train px:",len(ys))
rng=np.random.RandomState(0); sub=rng.choice(len(ys),min(400000,len(ys)),replace=False)
Xtr,Xte,ytr,yte=train_test_split(Xs2[sub],ys[sub],test_size=0.2,random_state=0,stratify=ys[sub])
rf=RandomForestClassifier(n_estimators=150,max_depth=22,min_samples_leaf=4,n_jobs=-1,
                          random_state=0,class_weight="balanced_subsample").fit(Xtr,ytr)
print("student-vs-teacher holdout accuracy:",round(accuracy_score(yte,rf.predict(Xte)),3))
student=np.zeros_like(teacher); idx=np.flatnonzero(tm.ravel()); Xflat=Xf.reshape(-1,Xf.shape[-1])
op=np.zeros(len(idx),np.uint8)
for i in range(0,len(idx),2_000_000): op[i:i+2_000_000]=rf.predict(Xflat[idx[i:i+2_000_000]])
student.ravel()[idx]=op"""))

cells.append(md(r"""## 6. Area reconciliation (IPF) → submission.csv
Fused map = student (Capella) in the strip, teacher (S1) outside. IPF solves the
per-village × per-crop area matrix so village totals match the SAR map and the five
crop marginals match the (SAR ⊕ district) blended mix. This is the only step that
sets absolute areas — grounded in the SAR extent and the official district mix,
never in any prior submission."""))
cells.append(code(r"""fused=np.where(tm,student,teacher)
m=np.zeros((len(gdf),5))
for i,vid in enumerate(gdf["ID"]):
    m[i]=np.bincount(fused[vil==int(vid)],minlength=6)[1:6]*0.01
row_t=m.sum(1); T=row_t.sum()
sar_share=m.sum(0)/max(m.sum(),1e-9); dist_share=np.array([DISTRICT_SHARE[c] for c in CROPS])
col_share=(1-PRIOR_LAMBDA)*sar_share+PRIOR_LAMBDA*dist_share; col_share/=col_share.sum()
print("SAR mix:",{c:round(float(sar_share[j]),3) for j,c in enumerate(CROPS)})
print("blend :",{c:round(float(col_share[j]),3) for j,c in enumerate(CROPS)})
A=ipf(m,row_t,col_share*T)
sub=pd.DataFrame({"ID":gdf["ID"].values})
for j,c in enumerate(CROPS): sub[c]=np.round(A[:,j],6)
sub=sub.sort_values("ID").reset_index(drop=True)
sub.to_csv(os.path.join(WORK,"submission.csv"),index=False)
print("saved submission.csv | totals:",{c:round(float(sub[c].sum()),1) for c in CROPS})
sub.round(2)"""))

cells.append(md("""## 7. Diagnostics"""))
cells.append(code(r"""import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.colors as mc
fig,ax=plt.subplots(1,2,figsize=(16,7))
cmap=mc.ListedColormap(["#f0f0f0","#31a354","#e6550d","#ffd92f","#8c6bb1","#a63603"])
ax[0].imshow(fused,cmap=cmap,vmin=0,vmax=5,interpolation="nearest")
ax[0].set_title("Fused crop map (Other, Rice, Cotton, Maize, Bajra, Groundnut)"); ax[0].axis("off")
ax[1].bar(CROPS,[sub[c].sum() for c in CROPS],color=["#31a354","#e6550d","#ffd92f","#8c6bb1","#a63603"])
ax[1].set_ylabel("total predicted ha"); ax[1].set_title("Predicted per-crop area (AOI)")
plt.tight_layout(); plt.savefig(os.path.join(WORK,"diagnostics.png"),dpi=110); print("saved diagnostics.png")"""))

cells.append(md(r"""## Methodology summary (200–500 words)

**Overall approach.** We estimate village-wise Kharif crop areas from four
multi-temporal Capella X-band SAR acquisitions using a label-free, cross-sensor
teacher–student pipeline whose absolute areas are reconciled with official district
statistics. No labelled training data is provided or used.

**Data preprocessing.** The geocoded Capella products are aggregated to a common
10 m UTM-43N grid (average resampling), converted to relative dB, and complemented
with a per-date sub-pixel texture band (coefficient of variation), which separates
smooth flooded/low-canopy fields from rough tall-canopy fields in single-pol X-band.
Auxiliary Sentinel-1 RTC VV/VH (13 dates, 31 May–3 Nov 2025), Sentinel-2 NDVI
composites (June, October) and ESA WorldCover 2021 (cropland mask) are fetched
in-notebook from Microsoft Planetary Computer; the Capella strip covers ~26% of the
AOI, so Sentinel-1 provides full-AOI phenology and gap coverage.

**Feature extraction.** Per-pixel Kharif phenology metrics: epoch-averaged VH/VV
backscatter (Jun–Nov), transplanting-window minimum, seasonal rise, October/November
harvest drops, early senescence, seasonal range, VV–VH ratio, and NDVI. For the
Capella student, 4 dates × [dB, texture, 5×5-smoothed dB] plus smoothed temporal
differences (15 features).

**Methodology / model.** (1) Teacher: K-Means (k=20) clusters cropland phenology;
clusters are mapped to Rice/Cotton/Maize/Bajra/Groundnut/Other with agronomic
z-score templates matching the documented Vadodara crop calendar (transplanted
paddy → flooded start then steep VH rise; long-duration Bt cotton standing through
October; maize and groundnut October harvest drop; short low-biomass bajra). A
Hungarian assignment guarantees each crop its best cluster; the rest fill greedily
under district-mix quotas. (2) Student: a RandomForest trained on Capella-only
features against the teacher pseudo-labels re-predicts every valid Capella pixel,
keeping Capella the primary basis inside its footprint. (3) Area reconciliation:
iterative proportional fitting (matrix balancing) solves the per-village × per-crop
matrix so each village's total cropped area matches the SAR map and the five crop
marginals match a blend of the SAR mix and the official district Kharif mix.

**External datasets.** Sentinel-1/2 (ESA Copernicus via MS Planetary Computer),
ESA WorldCover 2021, and the Vadodara District Agricultural Contingency Plan
(ICAR-CRIDA; Directorate of Agriculture, Gandhinagar) for the district crop mix.
The notebook is fully reproducible: running it top-to-bottom regenerates
`submission.csv` with no pre-computed answer file as input."""))

nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
    "language_info":{"name":"python","version":"3.12"}},"nbformat":4,"nbformat_minor":5}
out=os.path.join(PIPE,"sar_crop_mapping_submission.ipynb")
with open(out,"w",encoding="utf-8") as f: json.dump(nb,f,indent=1)
print("wrote",out,"| cells:",len(cells))
