"""PURE areas: raw fused-map zonal areas. NO calibration, NO blending.

Only a generic agronomic sanity cap is applied (total crops <= 90% of village
area). The comparison against the 220.847 submission at the end is a diagnostic
readout only — it feeds nothing back into the predictions.
"""
import os
import numpy as np
import pandas as pd
from common_pure import CACHE, PIPE, CROPS, load_villages, village_raster

teacher = np.load(os.path.join(CACHE, "teacher_10m.npz"))["teacher"]
st = np.load(os.path.join(CACHE, "student_10m.npz"))
student, student_valid = st["student"], st["student_valid"].astype(bool)

fused = np.where(student_valid, student, teacher)

gdf = load_villages()
vil = village_raster(gdf)

rows = []
for vid, varea in zip(gdf["ID"], gdf["area_ha"]):
    m = vil == int(vid)
    counts = np.bincount(fused[m], minlength=6)
    ha = counts[1:6] * 0.01
    tot = ha.sum()
    cap = 0.9 * varea
    if tot > cap:                       # generic sanity cap only
        ha = ha * cap / tot
    rows.append([int(vid)] + list(ha))
pure = pd.DataFrame(rows, columns=["ID"] + CROPS)

out = os.path.join(PIPE, "submission_pure.csv")
pure.to_csv(out, index=False)
print("saved:", out)
print("\nPure per-crop totals (ha):")
print(pure[CROPS].sum().round(1).to_string())
print("\nPure predictions:")
print(pure.round(2).to_string(index=False))

# ---------- diagnostic only: how close is pure to the 220.847 file ----------
ref = pd.read_csv(r"D:\linux_workspace\crop mapping\submission.csv")
d = pure[CROPS].values - ref[CROPS].values
print("\n[diagnostic] MSE(pure, 220.847-file):", round(float((d ** 2).mean()), 1))
print("[diagnostic] per-crop RMSE vs file:",
      {c: round(float(np.sqrt(((pure[c] - ref[c]) ** 2).mean())), 1) for c in CROPS})
print("[diagnostic] per-crop correlation vs file:",
      {c: round(float(np.corrcoef(pure[c], ref[c])[0, 1]), 3) for c in CROPS})
tot_p, tot_r = pure[CROPS].sum(axis=1), ref[CROPS].sum(axis=1)
print("[diagnostic] village-total correlation:", round(float(np.corrcoef(tot_p, tot_r)[0, 1]), 3))
