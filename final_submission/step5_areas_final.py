"""GENUINE areas: reconcile SAR spatial pattern with official district marginals
via IPF (matrix balancing). No competition submission file is used.

- Row targets (per-village total crop ha): from the SAR fused map (SAR is good
  at total cropped extent; village-total corr ~0.8 in validation).
- Column targets (per-crop totals): blend of the SAR global mix and the official
  district Kharif shares (PRIOR_LAMBDA toward district), scaled to the AOI total.
Outputs its own submission.csv.
"""
import os
import numpy as np
import pandas as pd
from common_final import (CACHE, PIPE, CROPS, DISTRICT_SHARE, PRIOR_LAMBDA,
                          ipf, load_villages, village_raster)

teacher = np.load(os.path.join(CACHE, "teacher_10m.npz"))["teacher"]
st = np.load(os.path.join(CACHE, "student_10m.npz"))
student, student_valid = st["student"], st["student_valid"].astype(bool)

fused = np.where(student_valid, student, teacher)   # Capella in strip, S1 outside

gdf = load_villages().sort_values("ID").reset_index(drop=True)
vil = village_raster(gdf)

# raw SAR area matrix (V x C)
V = len(gdf)
m = np.zeros((V, 5))
for i, vid in enumerate(gdf["ID"]):
    counts = np.bincount(fused[vil == int(vid)], minlength=6)
    m[i] = counts[1:6] * 0.01

row_targets = m.sum(axis=1)                       # per-village total crop ha (SAR)
T = row_targets.sum()
sar_share = m.sum(axis=0) / max(m.sum(), 1e-9)
dist_share = np.array([DISTRICT_SHARE[c] for c in CROPS])
col_share = (1 - PRIOR_LAMBDA) * sar_share + PRIOR_LAMBDA * dist_share
col_share /= col_share.sum()
col_targets = col_share * T

print("SAR global mix   :", {c: round(float(sar_share[j]), 3) for j, c in enumerate(CROPS)})
print("District mix     :", {c: round(float(dist_share[j]), 3) for j, c in enumerate(CROPS)})
print(f"Blended (lambda={PRIOR_LAMBDA}):", {c: round(float(col_share[j]), 3) for j, c in enumerate(CROPS)})
print("AOI total crop ha (SAR):", round(float(T), 1))

A = ipf(m, row_targets, col_targets)
final = pd.DataFrame({"ID": gdf["ID"].values})
for j, c in enumerate(CROPS):
    final[c] = np.round(A[:, j], 6)
final = final.sort_values("ID").reset_index(drop=True)

out = os.path.join(PIPE, "submission.csv")
final.to_csv(out, index=False)
print("\nsaved:", out)
print("per-crop totals:", {c: round(float(final[c].sum()), 1) for c in CROPS})
print(final.round(2).to_string(index=False))

# ---- reference-only diagnostic (NOT used anywhere): distance to the old file ----
try:
    old = pd.read_csv(r"D:\linux_workspace\crop mapping\submission.csv").sort_values("ID").reset_index(drop=True)
    d = final[CROPS].values - old[CROPS].values
    print("\n[reference only] MSE vs old 220.847 file:", round(float((d ** 2).mean()), 1),
          "(old file is a rough estimate, not ground truth)")
    tp, to = final[CROPS].sum(axis=1), old[CROPS].sum(axis=1)
    print("[reference only] village-total corr vs old file:", round(float(np.corrcoef(tp, to)[0, 1]), 3))
except Exception as e:
    print("diagnostic skipped:", e)
