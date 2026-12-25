"""Step 4: "Student" classifier on Capella X-band features (cross-sensor distillation).

The teacher (S1+S2 phenology clustering) provides pseudo-labels. We train a
RandomForest on Capella-derived multi-temporal features (4 dates: relative dB,
local texture cv, temporal differences) inside the Capella strip, then predict
the crop class for every valid Capella pixel. This keeps the Capella X-band
imagery the primary basis of the final crop map wherever it has coverage.
"""
import os, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from common import CACHE, CAPELLA_DATES

t0 = time.time()
cap = np.load(os.path.join(CACHE, "capella_10m.npz"))
tz = np.load(os.path.join(CACHE, "teacher_10m.npz"))
teacher, cropmask = tz["teacher"], tz["cropmask"].astype(bool)

from scipy.ndimage import uniform_filter

def nan_boxfilter(a, size=5):
    """NaN-aware box mean."""
    v = np.nan_to_num(a, nan=0.0)
    w = np.isfinite(a).astype(np.float32)
    num = uniform_filter(v, size=size)
    den = uniform_filter(w, size=size)
    out = np.full_like(a, np.nan)
    ok = den > 1e-6
    out[ok] = num[ok] / den[ok]
    return out

db = np.stack([cap[f"db_{d}"] for d in CAPELLA_DATES], axis=-1)   # (H,W,4)
cv = np.stack([cap[f"cv_{d}"] for d in CAPELLA_DATES], axis=-1)
sm = np.stack([nan_boxfilter(cap[f"db_{d}"], 5) for d in CAPELLA_DATES], axis=-1)
diffs = np.diff(sm, axis=-1)                                       # smoothed temporal diffs
X_full = np.concatenate([db, cv, sm, diffs], axis=-1)              # (H,W,15)

strip = np.isfinite(X_full).all(axis=-1)
print("Capella strip usable px:", int(strip.sum()))

# training set: strip pixels on teacher-usable cropland; labels 0..5
# (0 = other cropland: fallow / orchard / sugarcane / water-flat)
train_mask = strip & cropmask
ys = teacher[train_mask]
Xs = X_full[train_mask]
print("train px:", len(ys), "| class counts:", np.bincount(ys))

rng = np.random.RandomState(0)
n_sub = min(400_000, len(ys))
sub = rng.choice(len(ys), n_sub, replace=False)
Xtr, Xte, ytr, yte = train_test_split(Xs[sub], ys[sub], test_size=0.2,
                                      random_state=0, stratify=ys[sub])
rf = RandomForestClassifier(n_estimators=150, max_depth=22, min_samples_leaf=4,
                            n_jobs=-1, random_state=0, class_weight="balanced_subsample")
rf.fit(Xtr, ytr)
pred_te = rf.predict(Xte)
print("student-vs-teacher holdout accuracy:", round(accuracy_score(yte, pred_te), 3))
print(confusion_matrix(yte, pred_te))

# predict every strip pixel on teacher-usable cropland (labels 0..5)
student = np.zeros_like(teacher)
chunk = 2_000_000
idx = np.flatnonzero(train_mask.ravel())
Xflat = X_full.reshape(-1, X_full.shape[-1])
out = np.zeros(len(idx), dtype=np.uint8)
for i in range(0, len(idx), chunk):
    out[i:i + chunk] = rf.predict(Xflat[idx[i:i + chunk]])
student.ravel()[idx] = out

np.savez_compressed(os.path.join(CACHE, "student_10m.npz"), student=student,
                    student_valid=train_mask.astype(np.uint8))
print("saved student_10m.npz | done in", round(time.time() - t0, 1), "s")
