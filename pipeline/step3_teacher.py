"""Step 3: "Teacher" crop map from Sentinel-1 phenology (label-free).

Method (cross-sensor label transfer, stage 1):
1. Build per-pixel Kharif phenology features from the S1 VH/VV dB time series
   (12-day cadence) + S2 NDVI (June, October) on cropland (WorldCover 40).
2. KMeans clustering of standardized features (k=14).
3. Assign each cluster to one of {Rice, Cotton, Maize, Bajra, Groundnut, Other}
   using agronomic phenology rules for the central-Gujarat Kharif calendar
   expressed as z-score templates:
     - Rice: flooded/puddled fields in Jun-Jul (very low VH + low VV early),
       steep VH rise to Sep, canopy still present mid-Oct.
     - Cotton: steady biomass build-up, tall crop standing through Oct-Nov
       (no Oct drop), high NDVI in Oct.
     - Maize: rise to Aug-Sep then harvested by early Oct (clear Oct VH drop,
       low Oct NDVI).
     - Bajra: short low-biomass cycle, senesces/harvested around Sep
       (early drop, small seasonal range).
     - Groundnut: low bunch canopy (moderate VH), harvested Oct
       (Oct drop + soil disturbance, low Oct NDVI).
     - Other: water/flat-low (fallow), constant-high woody/orchard,
       full-season very high VH + high NDVI both dates (sugarcane/plantation).
Outputs teacher label map (uint8) on the 10 m grid.
"""
import os, time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from common import CACHE, CROPS, REF_SUBMISSION, load_villages, village_raster

t0 = time.time()
s1 = np.load(os.path.join(CACHE, "s1_10m.npz"))
s2 = np.load(os.path.join(CACHE, "s2_ndvi_10m.npz"))
wc = np.load(os.path.join(CACHE, "worldcover_10m.npz"))["worldcover"]

vh, vv, dates = s1["vh_db"], s1["vv_db"], [str(d) for d in s1["dates"]]
print("S1 dates:", dates)
ndvi_jun, ndvi_oct = s2["ndvi_jun"].copy(), s2["ndvi_oct"].copy()
# impute cloud gaps with scene median so cloudy patches keep S1 information
for a in (ndvi_jun, ndvi_oct):
    a[~np.isfinite(a)] = np.nanmedian(a)
H, W = vh.shape[1:]

def epoch(arr, idxs):
    return np.nanmean(arr[idxs], axis=0)

di = {d: i for i, d in enumerate(dates)}
def pick(*substr):
    return [i for d, i in di.items() if any(s in d for s in substr)]

idx_early = pick("2025-05", "2025-06")
idx_jul   = pick("2025-07")
idx_aug   = pick("2025-08")
idx_sep   = pick("2025-09")
idx_oct   = pick("2025-10")
idx_nov   = pick("2025-11")

vh_early, vh_jul, vh_aug = epoch(vh, idx_early), epoch(vh, idx_jul), epoch(vh, idx_aug)
vh_sep, vh_oct, vh_nov = epoch(vh, idx_sep), epoch(vh, idx_oct), epoch(vh, idx_nov)
vv_early, vv_sep = epoch(vv, idx_early), epoch(vv, idx_sep)
vh_minJJ = np.nanmin(vh[idx_early + idx_jul], axis=0)   # transplant-flood window
vh_all_max = np.nanmax(vh, axis=0)
vh_all_min = np.nanmin(vh, axis=0)

feats = {
    "vh_early": vh_early, "vh_jul": vh_jul, "vh_aug": vh_aug,
    "vh_sep": vh_sep, "vh_oct": vh_oct, "vh_nov": vh_nov,
    "vv_early": vv_early, "ratio_sep": vv_sep - vh_sep,
    "rise": vh_sep - vh_early, "drop_oct": vh_oct - vh_sep,
    "drop_nov": vh_nov - vh_sep, "early_drop": vh_sep - vh_aug,
    "vh_minJJ": vh_minJJ, "vh_range": vh_all_max - vh_all_min,
    "ndvi_jun": ndvi_jun, "ndvi_oct": ndvi_oct,
}
fnames = list(feats)
F = np.stack([feats[k] for k in fnames], axis=-1)  # (H, W, nf)

cropland = (wc == 40)
finite = np.isfinite(F).all(axis=-1)
mask = cropland & finite
print("cropland px:", int(cropland.sum()), "| usable:", int(mask.sum()))

X = F[mask]
scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)

K = 20
rng = np.random.RandomState(42)
sub = rng.choice(len(Xs), size=min(400_000, len(Xs)), replace=False)
km = KMeans(n_clusters=K, n_init=8, random_state=42).fit(Xs[sub])
labels = km.predict(Xs)

# ---- cluster stats & z-scores across clusters ----
cmeans = np.vstack([X[labels == k].mean(axis=0) for k in range(K)])
cz = (cmeans - cmeans.mean(axis=0)) / (cmeans.std(axis=0) + 1e-9)
zf = {n: cz[:, i] for i, n in enumerate(fnames)}

print("\nCluster feature means:")
hdr = ["k", "n%"] + fnames
rows = []
for k in range(K):
    rows.append([k, round(100 * float((labels == k).mean()), 1)] +
                [round(float(cmeans[k, i]), 2) for i in range(len(fnames))])
colw = max(len(h) for h in hdr) + 1
print(" ".join(h.rjust(colw) for h in hdr))
for r in rows:
    print(" ".join(str(v).rjust(colw) for v in r))

# ---- crop scores per cluster ----
score = {
    # flooded early (low vh_minJJ, low vv_early), strong rise, still green Oct
    "Rice_ha":      -1.2 * zf["vh_minJJ"] - 0.8 * zf["vv_early"] + 1.0 * zf["rise"]
                    + 0.3 * zf["ndvi_oct"],
    # biomass keeps building, standing in Oct/Nov, green Oct
    "Cotton_ha":     0.8 * zf["rise"] + 1.0 * zf["vh_oct"] + 0.6 * zf["ndvi_oct"]
                    + 0.6 * zf["drop_oct"] + 0.4 * zf["drop_nov"],
    # rise then clear harvest drop by Oct, brown in Oct
    "Maize_ha":      0.6 * zf["rise"] - 1.0 * zf["drop_oct"] - 0.5 * zf["ndvi_oct"]
                    + 0.3 * zf["vh_aug"],
    # short, low biomass, early (Sep) senescence, small range
    "Bajra_ha":     -1.0 * zf["early_drop"] - 0.6 * zf["vh_range"]
                    - 0.4 * zf["vh_sep"],
    # moderate low canopy, Oct harvest drop, brown Oct
    "Groundnut_ha": -0.6 * zf["vh_sep"] - 0.8 * zf["drop_oct"] - 0.3 * zf["ndvi_oct"]
                    - 0.4 * zf["ratio_sep"],
}
CROP_ORDER = ["Rice_ha", "Cotton_ha", "Maize_ha", "Bajra_ha", "Groundnut_ha"]
S = np.vstack([score[c] for c in CROP_ORDER]).T  # (K, 5)

# ---- gates for non-crop clusters ----
is_other = np.zeros(K, dtype=bool)
reasons = [""] * K
for k in range(K):
    if zf["vh_sep"][k] < -1.6 and zf["vh_range"][k] < 0:
        is_other[k] = True; reasons[k] = "water/very-low"
    elif zf["vh_range"][k] < -1.1 and zf["rise"][k] < -0.8:
        is_other[k] = True; reasons[k] = "fallow/flat"
    elif zf["ndvi_jun"][k] > 1.1 and zf["vh_early"][k] > 1.0:
        is_other[k] = True; reasons[k] = "orchard/sugarcane"

# ---- prior-guided assignment: greedy max-score under Phase-1 mix quotas ----
# cluster areas *within villages* (that is where predictions are scored)
gdf = load_villages()
vil = village_raster(gdf)
clab = np.full(mask.shape, -1, dtype=np.int16)
clab[mask] = labels
in_vil = vil > 0
clus_ha = np.array([np.count_nonzero((clab == k) & in_vil) * 0.01 for k in range(K)])

ref = pd.read_csv(REF_SUBMISSION)
quota = {c: float(ref[c].sum()) * 1.5 for c in CROP_ORDER}  # 50% headroom
filled = {c: 0.0 for c in CROP_ORDER}

order = np.argsort(-S.max(axis=1))  # most confident clusters first
assign = {}
for k in order:
    if is_other[k]:
        assign[k] = 0
        continue
    ranked = np.argsort(-S[k])
    assign[k] = 0
    for j in ranked:
        c = CROP_ORDER[j]
        if S[k, j] > -1.0 and filled[c] + clus_ha[k] <= quota[c]:
            assign[k] = 1 + int(j)
            filled[c] += clus_ha[k]
            break

print("\nCluster assignment (0=Other), prior-guided:")
for k in range(K):
    nm = "Other(" + reasons[k] + ")" if assign[k] == 0 else CROP_ORDER[assign[k] - 1]
    print(f"  k={k:2d} in-vil={clus_ha[k]:7.1f} ha -> {nm:24s} | scores:",
          [round(float(S[k, j]), 2) for j in range(5)])
print("\nfilled vs Phase-1 totals:")
for c in CROP_ORDER:
    print(f"  {c:14s} filled={filled[c]:8.1f}  phase1={float(ref[c].sum()):8.1f}")

# ---- build teacher map ----
teacher = np.zeros((H, W), dtype=np.uint8)  # 0 = not cropland / other
lab_map = np.array([assign[k] for k in range(K)], dtype=np.uint8)
teacher[mask] = lab_map[labels]

np.savez_compressed(os.path.join(CACHE, "teacher_10m.npz"), teacher=teacher,
                    cropmask=mask.astype(np.uint8), fnames=np.array(fnames))
np.save(os.path.join(CACHE, "teacher_features.npy"), F.astype(np.float32))

vals, cnts = np.unique(teacher, return_counts=True)
name = {0: "Other/bg"}
name.update({i + 1: c for i, c in enumerate(CROP_ORDER)})
tot_crop = teacher > 0
print("\nTeacher map class shares (whole grid):")
for v, c in zip(vals, cnts):
    print(f"  {name.get(int(v), v):14s}: {c*0.01:10.1f} ha")
print("done in", round(time.time() - t0, 1), "s")
