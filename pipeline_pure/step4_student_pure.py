"""PURE student: identical Capella distillation (never used submission data)."""
import os, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from scipy.ndimage import uniform_filter
from common_pure import DATA_CACHE, CACHE, CAPELLA_DATES

t0 = time.time()
cap = np.load(os.path.join(DATA_CACHE, "capella_10m.npz"))
tz = np.load(os.path.join(CACHE, "teacher_10m.npz"))
teacher, cropmask = tz["teacher"], tz["cropmask"].astype(bool)

def nan_boxfilter(a, size=5):
    v = np.nan_to_num(a, nan=0.0)
    w = np.isfinite(a).astype(np.float32)
    num, den = uniform_filter(v, size=size), uniform_filter(w, size=size)
    out = np.full_like(a, np.nan)
    ok = den > 1e-6
    out[ok] = num[ok] / den[ok]
    return out

db = np.stack([cap[f"db_{d}"] for d in CAPELLA_DATES], axis=-1)
cv = np.stack([cap[f"cv_{d}"] for d in CAPELLA_DATES], axis=-1)
sm = np.stack([nan_boxfilter(cap[f"db_{d}"], 5) for d in CAPELLA_DATES], axis=-1)
X_full = np.concatenate([db, cv, sm, np.diff(sm, axis=-1)], axis=-1)

strip = np.isfinite(X_full).all(axis=-1)
train_mask = strip & cropmask
ys, Xs = teacher[train_mask], X_full[train_mask]
print("train px:", len(ys), "| class counts:", np.bincount(ys))

rng = np.random.RandomState(0)
sub = rng.choice(len(ys), min(400_000, len(ys)), replace=False)
Xtr, Xte, ytr, yte = train_test_split(Xs[sub], ys[sub], test_size=0.2,
                                      random_state=0, stratify=ys[sub])
rf = RandomForestClassifier(n_estimators=150, max_depth=22, min_samples_leaf=4,
                            n_jobs=-1, random_state=0, class_weight="balanced_subsample")
rf.fit(Xtr, ytr)
print("student-vs-teacher holdout accuracy:", round(accuracy_score(yte, rf.predict(Xte)), 3))
print(confusion_matrix(yte, rf.predict(Xte)))

student = np.zeros_like(teacher)
idx = np.flatnonzero(train_mask.ravel())
Xflat = X_full.reshape(-1, X_full.shape[-1])
out = np.zeros(len(idx), dtype=np.uint8)
for i in range(0, len(idx), 2_000_000):
    out[i:i + 2_000_000] = rf.predict(Xflat[idx[i:i + 2_000_000]])
student.ravel()[idx] = out

np.savez_compressed(os.path.join(CACHE, "student_10m.npz"), student=student,
                    student_valid=train_mask.astype(np.uint8))
print("done in", round(time.time() - t0, 1), "s")
