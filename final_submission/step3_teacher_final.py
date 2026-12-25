"""GENUINE teacher: phenology clustering, district-prior-guided assignment.
Prior = official Vadodara district Kharif crop shares (NOT the competition file).
"""
import os, time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from common_final import (DATA_CACHE, CACHE, CROPS, DISTRICT_SHARE,
                          load_villages, village_raster)

t0 = time.time()
s1 = np.load(os.path.join(DATA_CACHE, "s1_10m.npz"))
s2 = np.load(os.path.join(DATA_CACHE, "s2_ndvi_10m.npz"))
wc = np.load(os.path.join(DATA_CACHE, "worldcover_10m.npz"))["worldcover"]

vh, vv, dates = s1["vh_db"], s1["vv_db"], [str(d) for d in s1["dates"]]
ndvi_jun, ndvi_oct = s2["ndvi_jun"].copy(), s2["ndvi_oct"].copy()
for a in (ndvi_jun, ndvi_oct):
    a[~np.isfinite(a)] = np.nanmedian(a)
H, W = vh.shape[1:]

di = {d: i for i, d in enumerate(dates)}
pick = lambda *ss: [i for d, i in di.items() if any(s in d for s in ss)]
epoch = lambda arr, idxs: np.nanmean(arr[idxs], axis=0)
idx_early, idx_jul, idx_aug = pick("2025-05", "2025-06"), pick("2025-07"), pick("2025-08")
idx_sep, idx_oct, idx_nov = pick("2025-09"), pick("2025-10"), pick("2025-11")

vh_early, vh_jul, vh_aug = epoch(vh, idx_early), epoch(vh, idx_jul), epoch(vh, idx_aug)
vh_sep, vh_oct, vh_nov = epoch(vh, idx_sep), epoch(vh, idx_oct), epoch(vh, idx_nov)
vv_early, vv_sep = epoch(vv, idx_early), epoch(vv, idx_sep)
vh_minJJ = np.nanmin(vh[idx_early + idx_jul], axis=0)
vh_rng = np.nanmax(vh, axis=0) - np.nanmin(vh, axis=0)

feats = {"vh_early": vh_early, "vh_jul": vh_jul, "vh_aug": vh_aug, "vh_sep": vh_sep,
         "vh_oct": vh_oct, "vh_nov": vh_nov, "vv_early": vv_early,
         "ratio_sep": vv_sep - vh_sep, "rise": vh_sep - vh_early,
         "drop_oct": vh_oct - vh_sep, "drop_nov": vh_nov - vh_sep,
         "early_drop": vh_sep - vh_aug, "vh_minJJ": vh_minJJ, "vh_range": vh_rng,
         "ndvi_jun": ndvi_jun, "ndvi_oct": ndvi_oct}
fnames = list(feats)
F = np.stack([feats[k] for k in fnames], axis=-1)

mask = (wc == 40) & np.isfinite(F).all(axis=-1)
X = F[mask]
Xs = StandardScaler().fit_transform(X)
rng = np.random.RandomState(42)
K = 20
km = KMeans(n_clusters=K, n_init=8, random_state=42).fit(
    Xs[rng.choice(len(Xs), min(400_000, len(Xs)), replace=False)])
labels = km.predict(Xs)
cmeans = np.vstack([X[labels == k].mean(axis=0) for k in range(K)])
cz = (cmeans - cmeans.mean(axis=0)) / (cmeans.std(axis=0) + 1e-9)
zf = {n: cz[:, i] for i, n in enumerate(fnames)}

score = {
    "Rice_ha":      -1.2*zf["vh_minJJ"] - 0.8*zf["vv_early"] + 1.0*zf["rise"] + 0.3*zf["ndvi_oct"],
    "Cotton_ha":     0.8*zf["rise"] + 1.0*zf["vh_oct"] + 0.6*zf["ndvi_oct"] + 0.6*zf["drop_oct"] + 0.4*zf["drop_nov"],
    "Maize_ha":      0.6*zf["rise"] - 1.0*zf["drop_oct"] - 0.5*zf["ndvi_oct"] + 0.3*zf["vh_aug"],
    "Bajra_ha":     -1.0*zf["early_drop"] - 0.6*zf["vh_range"] - 0.4*zf["vh_sep"],
    "Groundnut_ha": -0.6*zf["vh_sep"] - 0.8*zf["drop_oct"] - 0.3*zf["ndvi_oct"] - 0.4*zf["ratio_sep"],
}
S = np.vstack([score[c] for c in CROPS]).T

is_other = np.zeros(K, dtype=bool)
reasons = [""] * K
for k in range(K):
    if zf["vh_sep"][k] < -1.6 and zf["vh_range"][k] < 0:
        is_other[k] = True; reasons[k] = "water/very-low"
    elif zf["vh_range"][k] < -1.1 and zf["rise"][k] < -0.8:
        is_other[k] = True; reasons[k] = "fallow/flat"
    elif zf["ndvi_jun"][k] > 1.1 and zf["vh_early"][k] > 1.0:
        is_other[k] = True; reasons[k] = "orchard/sugarcane"

# ---- district-prior-guided assignment (quotas from official district shares) ----
gdf = load_villages()
vil = village_raster(gdf)
clab = np.full(mask.shape, -1, dtype=np.int16)
clab[mask] = labels
in_vil = vil > 0
clus_ha = np.array([np.count_nonzero((clab == k) & in_vil) * 0.01 for k in range(K)])
T_cap = clus_ha.sum()  # total in-village cropland ha (generous cap basis)
quota = {c: DISTRICT_SHARE[c] * T_cap * 1.8 for c in CROPS}  # headroom
filled = {c: 0.0 for c in CROPS}
assign = np.zeros(K, dtype=np.uint8)

# (1) Hungarian floor: guarantee each of the 5 crops its single best cluster,
#     so every crop keeps a real spatial signature (IPF later sets the totals).
avail = np.flatnonzero(~is_other)
rows, cols = linear_sum_assignment(-S[avail])
for r, c in zip(rows, cols):
    k = int(avail[r])
    assign[k] = 1 + int(c); filled[CROPS[c]] += clus_ha[k]

# (2) greedy-fill remaining clusters by score under district quotas
for k in np.argsort(-S.max(axis=1)):
    if is_other[k] or assign[k] != 0:
        continue
    for j in np.argsort(-S[k]):
        c = CROPS[j]
        if S[k, j] > -1.0 and filled[c] + clus_ha[k] <= quota[c]:
            assign[k] = 1 + int(j); filled[c] += clus_ha[k]
            break

print("District Kharif shares (prior):", {c: round(DISTRICT_SHARE[c], 3) for c in CROPS})
print("\nCluster assignment (0=Other), district-prior-guided:")
for k in range(K):
    nm = "Other(" + reasons[k] + ")" if assign[k] == 0 else CROPS[assign[k] - 1]
    print(f"  k={k:2d} in-vil={clus_ha[k]:7.1f} ha -> {nm:24s}")

teacher = np.zeros((H, W), dtype=np.uint8)
teacher[mask] = assign[labels]
np.savez_compressed(os.path.join(CACHE, "teacher_10m.npz"), teacher=teacher,
                    cropmask=mask.astype(np.uint8))
for i, c in enumerate(["Other"] + CROPS):
    print(f"{c:14s} {float((teacher == i).sum()) * 0.01:10.1f} ha (whole grid)")
print("done in", round(time.time() - t0, 1), "s")
