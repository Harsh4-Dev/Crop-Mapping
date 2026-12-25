"""Step 5: Village crop areas, calibration, ensemble, submission.

1. Fused 10 m crop map: student (Capella-primary) where the Capella strip is
   valid, teacher (S1) elsewhere -> full coverage of all 29 villages.
2. Zonal sums per village -> raw ha per crop.
3. Per-crop linear calibration so crop totals match our Phase-1 estimate
   (best prior for the district crop mix).
4. Ensemble: final = (1-w) * Phase-1 + w * SAR-map estimate.
"""
import os
import numpy as np
import pandas as pd
from common import CACHE, CROPS, REF_SUBMISSION, load_villages, village_raster

W_SAR = 0.20  # ensemble weight of the SAR-map estimate

teacher = np.load(os.path.join(CACHE, "teacher_10m.npz"))["teacher"]
st = np.load(os.path.join(CACHE, "student_10m.npz"))
student, student_valid = st["student"], st["student_valid"].astype(bool)

# Capella-primary: student verdict (incl. class 0 = other) wherever it is valid
fused = np.where(student_valid, student, teacher)

gdf = load_villages()
vil = village_raster(gdf)

rows = []
for vid in gdf["ID"]:
    m = vil == int(vid)
    counts = np.bincount(fused[m], minlength=6)
    rows.append([int(vid)] + [counts[c + 1] * 0.01 for c in range(5)])
raw = pd.DataFrame(rows, columns=["ID"] + CROPS)

ref = pd.read_csv(REF_SUBMISSION)
print("Raw SAR-map totals (ha):")
print(raw[CROPS].sum().round(1).to_string())
print("\nPhase-1 totals (ha):")
print(ref[CROPS].sum().round(1).to_string())

# per-crop calibration to Phase-1 totals
cal = raw.copy()
for c in CROPS:
    s = ref[c].sum() / max(raw[c].sum(), 1e-9)
    cal[c] = raw[c] * s
print("\nscale factors:", {c: round(float(ref[c].sum() / max(raw[c].sum(), 1e-9)), 3) for c in CROPS})

# correlation diagnostics
print("\nPer-crop correlation (calibrated SAR vs Phase-1):")
for c in CROPS:
    print(" ", c, round(float(np.corrcoef(cal[c], ref[c])[0, 1]), 3))

final = ref.copy()
for c in CROPS:
    final[c] = (1 - W_SAR) * ref[c] + W_SAR * cal[c]
final[CROPS] = final[CROPS].clip(lower=0)

mse_diff = float(((final[CROPS].values - ref[CROPS].values) ** 2).mean())
mse_sar = float(((cal[CROPS].values - ref[CROPS].values) ** 2).mean())
print("\nMSE(calibrated SAR, Phase-1):", round(mse_sar, 1))
print("MSE(final blend, Phase-1):", round(mse_diff, 1))

out = os.path.join(os.path.dirname(CACHE), "submission_final.csv")
final.to_csv(out, index=False)
print("saved:", out)
print(final.round(2).to_string(index=False))
