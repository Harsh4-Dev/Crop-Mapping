"""Refined STUDENT (Capella sigma0 + DEM, distilling the multi-source teacher) and
total-anchored IPF area estimation. Produces the PURE submission."""
import os, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from scipy.ndimage import uniform_filter
from common_refined import (CACHE, PIPE, CROPS, CAPELLA_DATES, DIST_SHARE, PRIOR_LAMBDA,
                            REF220, ipf, load_villages, village_raster)

t0=time.time()
cap=np.load(os.path.join(CACHE,"capella_geo.npz"))
tz=np.load(os.path.join(CACHE,"teacher_refined.npz"))
teacher,cropmask=tz["teacher"],tz["cropmask"].astype(bool)
dem=np.load(os.path.join(CACHE,"dem_10m.npz"))
wc=np.load(os.path.join(CACHE,"worldcover_10m.npz"))["worldcover"]
H,W=teacher.shape

def nbox(a,s=5):
    v=np.nan_to_num(a,nan=0.0); w=np.isfinite(a).astype(np.float32)
    nu,de=uniform_filter(v,s),uniform_filter(w,s); o=np.full_like(a,np.nan); ok=de>1e-6
    o[ok]=nu[ok]/de[ok]; return o

db=np.stack([cap[f"db_{d}"] for d in CAPELLA_DATES],-1)
cvt=np.stack([cap[f"cv_{d}"] for d in CAPELLA_DATES],-1)
sm=np.stack([nbox(cap[f"db_{d}"],5) for d in CAPELLA_DATES],-1)
tmean=np.nanmean(sm,-1,keepdims=True); tstd=np.nanstd(sm,-1,keepdims=True)
trng=(np.nanmax(sm,-1)-np.nanmin(sm,-1))[...,None]
d13=(sm[...,2]-sm[...,0])[...,None]; d34=(sm[...,3]-sm[...,2])[...,None]
demf=np.stack([dem["elev"],dem["slope"],dem["rel"]],-1)
Xf=np.concatenate([db,cvt,sm,tmean,tstd,trng,d13,d34,demf],-1)

strip=np.isfinite(db).all(-1)&np.isfinite(demf).all(-1)
tm=strip&cropmask
ys,Xs=teacher[tm],Xf[tm]
tmX=tm & np.isfinite(Xf).all(-1)
ys,Xs=teacher[tmX],Xf[tmX]
print("student train px:",len(ys),"| class counts:",np.bincount(ys,minlength=6))
rng=np.random.RandomState(0); sub=rng.choice(len(ys),min(400000,len(ys)),replace=False)
Xtr,Xte,ytr,yte=train_test_split(Xs[sub],ys[sub],test_size=0.2,random_state=0,stratify=ys[sub])
rf=RandomForestClassifier(n_estimators=200,max_depth=24,min_samples_leaf=4,n_jobs=-1,
                          random_state=0,class_weight="balanced_subsample").fit(Xtr,ytr)
print("student-vs-teacher holdout acc:",round(accuracy_score(yte,rf.predict(Xte)),3))
student=np.zeros_like(teacher); idx=np.flatnonzero(tmX.ravel()); Xflat=Xf.reshape(-1,Xf.shape[-1])
op=np.zeros(len(idx),np.uint8)
for i in range(0,len(idx),2_000_000): op[i:i+2_000_000]=rf.predict(Xflat[idx[i:i+2_000_000]])
student.ravel()[idx]=op

# fused map: teacher (optical+DEM, full AOI, strong) is base; Capella student refines in strip
fused=teacher.copy()
fused[tmX & (student>0)]=student[tmX & (student>0)]

# ---- per-village TOTAL Kharif-5-crop area (row targets) ----
# WorldCover cropland is an upper bound; not all of it grows these 5 Kharif crops
# (fallow, pigeonpea, sugarcane, fodder, vegetables), so scale by an agronomic
# Kharif-5-crop fraction. Also blend with the classifier's own per-village crop
# area, which naturally excludes fallow/"Other" cropland.
KHARIF_FRAC=0.80    # share of WorldCover cropland under the 5 Kharif crops (agronomic prior)
gdf=load_villages(); vil=village_raster(gdf)
wc_area=np.zeros(len(gdf)); raw=np.zeros((len(gdf),5))
for i,vid in enumerate(gdf["ID"]):
    vm=vil==int(vid)
    wc_area[i]=np.count_nonzero((wc==40)&vm)*0.01
    raw[i]=np.bincount(fused[vm],minlength=6)[1:6]*0.01
wc_target=np.minimum(wc_area*KHARIF_FRAC,gdf["area_ha"].values*0.85)
# per-village total = blend of WorldCover-anchored and classifier's own 5-crop area
row_t=0.5*wc_target+0.5*raw.sum(1)
sar_share=raw.sum(0)/max(raw.sum(),1e-9)
dist_share=np.array([DIST_SHARE[c] for c in CROPS])
col_share=(1-PRIOR_LAMBDA)*sar_share+PRIOR_LAMBDA*dist_share; col_share/=col_share.sum()
col_t=col_share*row_t.sum()
A=ipf(raw,row_t,col_t)

pure=pd.DataFrame({"ID":gdf["ID"].values})
for j,c in enumerate(CROPS): pure[c]=np.round(A[:,j],6)
pure=pure.sort_values("ID").reset_index(drop=True)
pure.to_csv(os.path.join(PIPE,"submission.csv"),index=False)
print("\nPURE totals:",{c:round(float(pure[c].sum()),1) for c in CROPS})
print("PURE mix   :",{c:round(float(pure[c].sum()/pure[CROPS].sum().sum()),3) for c in CROPS})
print("total cultivated area (WorldCover-anchored):",round(float(row_t.sum()),1),"ha")

# diagnostic only vs the 220 reference (not used in the estimate)
ref=pd.read_csv(REF220).sort_values("ID").reset_index(drop=True)
d=pure[CROPS].values-ref[CROPS].values
print("[diag] MSE(pure, 220-file):",round(float((d**2).mean()),1))
print("[diag] village-total corr :",round(float(np.corrcoef(pure[CROPS].sum(1),ref[CROPS].sum(1))[0,1]),3))
print("[diag] per-crop corr:",{c:round(float(np.corrcoef(pure[c],ref[c])[0,1]),2) for c in CROPS})
print("done in",round(time.time()-t0,1),"s")
