"""PURE teacher: phenology clustering + crop assignment WITHOUT any use of the
Phase-1 submission (no quotas, no calibration targets).

Assignment strategy:
1. Hard gates remove clearly non-crop clusters (water/flat-low, fallow,
   orchard/sugarcane) — same agronomic gates as before.
2. Hungarian assignment guarantees each of the 5 crops its single best-matching
   cluster (avoids degenerate solutions where a crop captures nothing).
3. Remaining clusters: argmax over crop scores if the best score clears a
   threshold, else Other.
"""
import os, time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
from common_pure import DATA_CACHE, CACHE, CROPS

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
S = np.vstack([score[c] for c in CROPS]).T   # (K, 5)

# gates
is_other = np.zeros(K, dtype=bool)
reasons = [""] * K
for k in range(K):
    if zf["vh_sep"][k] < -1.6 and zf["vh_range"][k] < 0:
        is_other[k] = True; reasons[k] = "water/very-low"
    elif zf["vh_range"][k] < -1.1 and zf["rise"][k] < -0.8:
        is_other[k] = True; reasons[k] = "fallow/flat"
    elif zf["ndvi_jun"][k] > 1.1 and zf["vh_early"][k] > 1.0:
        is_other[k] = True; reasons[k] = "orchard/sugarcane"

# 1) Hungarian: each crop gets its best distinctive cluster
avail = np.flatnonzero(~is_other)
cost = -S[avail]                                  # (n_avail, 5)
rows, cols = linear_sum_assignment(cost)
assign = np.zeros(K, dtype=np.uint8)
for r, c in zip(rows, cols):
    assign[avail[r]] = 1 + int(c)

# 2) remaining clusters: argmax if it clears threshold
for k in avail:
    if assign[k] == 0:
        j = int(np.argmax(S[k]))
        if S[k, j] > -1.0:
            assign[k] = 1 + j

print("Cluster assignment (0=Other), PURE (Hungarian + argmax):")
for k in range(K):
    nm = "Other(" + reasons[k] + ")" if assign[k] == 0 else CROPS[assign[k] - 1]
    star = " *hungarian*" if k in avail[rows] and assign[k] == 1 + int(cols[list(avail[rows]).index(k)]) else ""
    print(f"  k={k:2d} share={100*float((labels==k).mean()):5.1f}% -> {nm:26s} | scores:",
          [round(float(S[k, j]), 2) for j in range(5)])

teacher = np.zeros((H, W), dtype=np.uint8)
teacher[mask] = assign[labels]
np.savez_compressed(os.path.join(CACHE, "teacher_10m.npz"), teacher=teacher,
                    cropmask=mask.astype(np.uint8))
for i, c in enumerate(["Other"] + CROPS):
    print(f"{c:14s} {float((teacher == i).sum()) * 0.01:10.1f} ha (whole grid)")
print("done in", round(time.time() - t0, 1), "s")
