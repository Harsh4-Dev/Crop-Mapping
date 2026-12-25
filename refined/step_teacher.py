"""Refined multi-source TEACHER: optical(S2 monthly) + SAR(S1) + DEM phenology.
Optical carries the crop-type signal that X-band SAR saturates on; DEM separates
rice floodplains. Cluster -> agronomic+DEM crop rules -> prior-guided assignment
-> spatial majority smoothing."""
import os, time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import uniform_filter
from common_refined import CACHE, CROPS, DIST_SHARE, load_villages, village_raster

t0=time.time()
s1=np.load(os.path.join(CACHE,"s1_10m.npz"))
s2=np.load(os.path.join(CACHE,"s2_monthly_10m.npz"))
dem=np.load(os.path.join(CACHE,"dem_10m.npz"))
wc=np.load(os.path.join(CACHE,"worldcover_10m.npz"))["worldcover"]
H,W=wc.shape

# ---- S2 monthly indices: only clear months survive the monsoon (Jul/Aug usually
#      cloud-blocked). Missing months -> flagged; SAR fills the mid-season gap. ----
MO=["jun","jul","aug","sep","oct"]
def g2(k):
    a=s2[k].astype(np.float32).copy() if k in s2.files else np.full((H,W),np.nan,np.float32)
    if a.shape!=(H,W): return None                     # month absent
    if not np.isfinite(a).any(): return None
    a[~np.isfinite(a)]=np.nanmedian(a)
    return a
ndvi={m:g2(f"ndvi_{m}") for m in MO}
ndwi={m:g2(f"ndwi_{m}") for m in MO}
avail=[m for m in MO if ndvi[m] is not None]
print("S2 clear months:",avail)
zero=np.zeros((H,W),np.float32)
# available-month optical aggregates (shoulder-season crop discrimination)
ndvi_avail=np.stack([ndvi[m] for m in avail],-1)
ndvi_max=ndvi_avail.max(-1); ndvi_amp=ndvi_max-ndvi_avail.min(-1); ndvi_int=ndvi_avail.mean(-1)
ndvi_jun=ndvi["jun"] if ndvi["jun"] is not None else zero
ndvi_sep=ndvi["sep"] if ndvi["sep"] is not None else zero
ndvi_oct=ndvi["oct"] if ndvi["oct"] is not None else zero
ndwi_jun=ndwi["jun"] if ndwi["jun"] is not None else zero
late_green=ndvi_oct                                     # standing crop in Oct (cotton)
oct_drop_opt=(ndvi_sep-ndvi_oct)                        # optical harvest signal

# ---- S1 phenology (all-weather; carries the Jul-Aug monsoon gap) ----
vh,vv,dates=s1["vh_db"],s1["vv_db"],[str(d) for d in s1["dates"]]
di={d:i for i,d in enumerate(dates)}
pk=lambda *ss:[i for d,i in di.items() if any(s in d for s in ss)]
ep=lambda a,ix:np.nanmean(a[ix],0)
vh_e=ep(vh,pk("2025-05","2025-06")); vh_jul=ep(vh,pk("2025-07")); vh_aug=ep(vh,pk("2025-08"))
vh_s=ep(vh,pk("2025-09")); vh_o=ep(vh,pk("2025-10")); vh_n=ep(vh,pk("2025-11"))
vv_e=ep(vv,pk("2025-05","2025-06"))
vh_minJJ=np.nanmin(vh[pk("2025-05","2025-06","2025-07")],0)   # rice transplant flood -> very low VH
vh_rise=vh_s-vh_e; vh_oct_drop=vh_o-vh_s; vh_range=np.nanmax(vh,0)-np.nanmin(vh,0)

# ---- DEM ----
elev,slope,rel=dem["elev"],dem["slope"],dem["rel"]

feats={"ndvi_jun":ndvi_jun,"ndvi_sep":ndvi_sep,"ndvi_oct":ndvi_oct,"ndwi_jun":ndwi_jun,
       "ndvi_max":ndvi_max,"ndvi_amp":ndvi_amp,"ndvi_int":ndvi_int,
       "late_green":late_green,"oct_drop_opt":oct_drop_opt,
       "vh_e":vh_e,"vh_jul":vh_jul,"vh_aug":vh_aug,"vh_s":vh_s,"vh_o":vh_o,"vv_e":vv_e,
       "vh_minJJ":vh_minJJ,"vh_rise":vh_rise,"vh_oct_drop":vh_oct_drop,"vh_range":vh_range,
       "elev":elev,"slope":slope,"rel":rel}
fn=list(feats); F=np.stack([feats[k] for k in fn],-1)

mask=(wc==40)&np.isfinite(F).all(-1)
X=F[mask]; Xs=StandardScaler().fit_transform(X)
rng=np.random.RandomState(42); K=24
km=KMeans(n_clusters=K,n_init=10,random_state=42).fit(Xs[rng.choice(len(Xs),min(400000,len(Xs)),replace=False)])
lab=km.predict(Xs)
cm=np.vstack([X[lab==k].mean(0) for k in range(K)]); cz=(cm-cm.mean(0))/(cm.std(0)+1e-9)
zf={n:cz[:,i] for i,n in enumerate(fn)}

# ---- crop scores (optical shoulders + SAR mid-season + DEM) ----
score={
 # rice: low floodplain (rel<0), transplant flood (very low VH Jun-Jul + high Jun NDWI),
 #       strong SAR rise to Sep, still green Oct
 "Rice_ha":     -1.0*zf["rel"]-0.9*zf["vh_minJJ"]+0.6*zf["ndwi_jun"]+0.8*zf["vh_rise"]+0.4*zf["ndvi_oct"],
 # cotton: long duration, high late NDVI/integral, SAR biomass standing in Oct, not low-lying
 "Cotton_ha":    1.0*zf["late_green"]+0.7*zf["ndvi_int"]+0.6*zf["vh_o"]+0.3*zf["rel"],
 # maize: SAR peak by Aug-Sep then Oct harvest drop (SAR+optical), higher amplitude
 "Maize_ha":    -0.8*zf["vh_oct_drop"]+0.7*zf["oct_drop_opt"]+0.5*zf["vh_aug"]-0.5*zf["ndvi_oct"],
 # groundnut: moderate canopy, Oct harvest drop, upland (rel>0), lower biomass than cotton
 "Groundnut_ha": 0.6*zf["oct_drop_opt"]-0.6*zf["vh_oct_drop"]-0.3*zf["late_green"]+0.3*zf["rel"]-0.3*zf["ndvi_amp"],
 # bajra: short, low NDVI integral/amplitude, low SAR range, drier
 "Bajra_ha":    -0.9*zf["ndvi_int"]-0.5*zf["ndvi_amp"]-0.5*zf["vh_range"]-0.3*zf["late_green"],
}
S=np.vstack([score[c] for c in CROPS]).T

# ---- non-crop gates ----
iso=np.zeros(K,bool)
for k in range(K):
    if (zf["ndvi_max"][k]<-1.4) or (zf["ndvi_int"][k]<-1.4 and zf["vh_range"][k]<-0.8) \
       or (zf["ndwi_jun"][k]>1.7 and zf["ndvi_max"][k]<-0.9):   # bare / very-low / open water
        iso[k]=True

# ---- prior-guided assignment (Hungarian floor + greedy district quotas) ----
gdf=load_villages(); vil=village_raster(gdf)
clab=np.full(mask.shape,-1,np.int16); clab[mask]=lab; inv=vil>0
cha=np.array([np.count_nonzero((clab==k)&inv)*0.01 for k in range(K)]); Tcap=cha.sum()
quota={c:DIST_SHARE[c]*Tcap*1.9 for c in CROPS}; fill={c:0.0 for c in CROPS}
assign=np.zeros(K,np.uint8)
av=np.flatnonzero(~iso); r,c=linear_sum_assignment(-S[av])
for ri,ci in zip(r,c): k=int(av[ri]); assign[k]=1+int(ci); fill[CROPS[ci]]+=cha[k]
for k in np.argsort(-S.max(1)):
    if iso[k] or assign[k]!=0: continue
    for j in np.argsort(-S[k]):
        if S[k,j]>-1.0 and fill[CROPS[j]]+cha[k]<=quota[CROPS[j]]:
            assign[k]=1+int(j); fill[CROPS[j]]+=cha[k]; break

teacher=np.zeros((H,W),np.uint8); teacher[mask]=assign[lab]

# ---- spatial majority smoothing (fields are coherent at 10 m) ----
def majority(lm,m,size=5):
    cls=np.unique(lm[m]); best=np.zeros(lm.shape,np.float32); out=lm.copy(); bestv=-np.ones(lm.shape)
    for cc in cls:
        cnt=uniform_filter((lm==cc).astype(np.float32),size=size)
        take=cnt>bestv; bestv[take]=cnt[take]; out[take]=cc
    out[~m]=0; return out
teacher=majority(teacher,mask,5).astype(np.uint8)

np.savez_compressed(os.path.join(CACHE,"teacher_refined.npz"),teacher=teacher,cropmask=mask.astype(np.uint8))
print("cluster crop assignment:", {k:(["Other"]+CROPS)[assign[k]] for k in range(K)})
for i,cc in enumerate(["Other"]+CROPS):
    print(f"{cc:14s}{float((teacher==i).sum())*0.01:9.1f} ha (grid)")
print("done in",round(time.time()-t0,1),"s")
