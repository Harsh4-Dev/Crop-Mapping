"""DASYMETRIC DISAGGREGATION — turn official crop statistics into the village-level
submission, using our remote-sensing crop map as the spatial weights.

This is the genuine, publishable method for the top-20 path: official government crop
areas provide the *magnitudes*; the RS crop map provides the *spatial distribution*.

Supported external inputs (auto-detected from columns), in `external_crop_stats.csv`:
  A) VILLAGE-level  (best -> near ground truth):
        VILLAGE,Rice_ha,Cotton_ha,Maize_ha,Bajra_ha,Groundnut_ha
     -> used directly for matched villages; RS-prior fills any missing village/crop.
  B) TALUKA-level (needs village->taluka map in village_taluka.csv: VILLAGE,TALUKA):
        TALUKA,Rice_ha,Cotton_ha,Maize_ha,Bajra_ha,Groundnut_ha
     -> each taluka's crop area split across its villages by RS weights.
  C) DISTRICT-level + village totals (village_totals.csv: VILLAGE,total_ha):
        one row, district crop area; totals disaggregate by RS mix.

Run:  python disaggregate.py   ->  writes submission_realdata.csv
"""
import os, re
import numpy as np, pandas as pd
from common_refined import CACHE, CROPS, DIST_SHARE, load_villages, village_raster

PIPE = os.path.dirname(CACHE)
EXT = os.path.join(PIPE, "external_crop_stats.csv")

def norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())   # normalize village names for matching

# --- our RS crop map (weights) + village metadata ---
gdf = load_villages()
raw = np.load(os.path.join(CACHE, "raw_areas.npy"))        # (29,5) RS crop areas per village
names = list(gdf["VILLAGE"]); ids = list(gdf["ID"]); nv = len(gdf)
nrm = [norm(x) for x in names]
rs_mix = raw / np.maximum(raw.sum(1, keepdims=True), 1e-9)
dist = np.array([DIST_SHARE[c] for c in CROPS])

def rs_weight(col):  # per-village RS weight for crop col (fallback to district share)
    w = raw[:, col].copy()
    if w.sum() <= 0: w = np.full(nv, dist[col])
    return w

if not os.path.exists(EXT):
    print("Place your downloaded stats in:", EXT)
    print("See the header of this file for accepted formats. Writing a TEMPLATE now.")
    pd.DataFrame({"VILLAGE": names, **{c: "" for c in CROPS}}).to_csv(
        os.path.join(PIPE, "external_crop_stats_TEMPLATE.csv"), index=False)
    raise SystemExit(0)

ext = pd.read_csv(EXT)
cols = {c.lower(): c for c in ext.columns}
out = np.zeros((nv, 5))

# ---------- A) VILLAGE-level ----------
if "village" in cols:
    ext["_n"] = ext[cols["village"]].map(norm)
    matched = 0
    for i in range(nv):
        row = ext[ext["_n"] == nrm[i]]
        if len(row):
            matched += 1
            for j, c in enumerate(CROPS):
                v = row.iloc[0].get(c, np.nan)
                out[i, j] = float(v) if pd.notna(v) else raw[i, j]
        else:
            out[i] = raw[i]      # RS fallback for unmatched village
    print(f"VILLAGE-level external: matched {matched}/{nv} villages")

# ---------- B) TALUKA-level ----------
elif "taluka" in cols:
    vt_path = os.path.join(PIPE, "village_taluka.csv")
    if not os.path.exists(vt_path):
        raise SystemExit("Need village_taluka.csv (columns VILLAGE,TALUKA) for taluka disaggregation")
    vt = pd.read_csv(vt_path); vt["_n"] = vt["VILLAGE"].map(norm)
    vtal = {norm(n): None for n in names}
    for _, r in vt.iterrows():
        if r["_n"] in vtal: vtal[r["_n"]] = norm(r["TALUKA"])
    ext["_t"] = ext[cols["taluka"]].map(norm)
    for j, c in enumerate(CROPS):
        for _, trow in ext.iterrows():
            tn = trow["_t"]; area = float(trow.get(c, 0) or 0)
            members = [i for i in range(nv) if vtal[nrm[i]] == tn]
            if not members: continue
            w = np.array([rs_weight(j)[i] for i in members]); w = w / w.sum() if w.sum() > 0 else np.ones(len(members))/len(members)
            for k, i in enumerate(members): out[i, j] += area * w[k]
    print("TALUKA-level external disaggregated by RS weights")

# ---------- C) DISTRICT-level + village totals ----------
else:
    tot_path = os.path.join(PIPE, "village_totals.csv")
    dist_area = np.array([float(ext.iloc[0].get(c, 0) or 0) for c in CROPS])
    if os.path.exists(tot_path):
        tt = pd.read_csv(tot_path); tt["_n"] = tt["VILLAGE"].map(norm)
        vtot = np.array([float(tt[tt["_n"] == nrm[i]]["total_ha"].iloc[0]) if (tt["_n"] == nrm[i]).any()
                         else raw[i].sum() for i in range(nv)])
    else:
        vtot = raw.sum(1)
    # each crop's district area split by RS-weighted village share, then scale village totals
    share = np.zeros((nv, 5))
    for j in range(5):
        w = rs_weight(j); share[:, j] = w / w.sum()
    out = share * dist_area[None, :]
    # reconcile so per-village totals respect vtot (IPF-lite: one pass)
    rs = out.sum(1); out *= np.where(rs > 0, (vtot/np.maximum(rs,1e-9))[:, None], 1.0)
    cs = out.sum(0); out *= np.where(cs > 0, (dist_area/np.maximum(cs,1e-9))[None, :], 1.0)
    print("DISTRICT-level external disaggregated to villages")

sub = pd.DataFrame({"ID": ids})
for j, c in enumerate(CROPS): sub[c] = np.clip(out[:, j], 0, None).round(6)
sub = sub.sort_values("ID").reset_index(drop=True)
sub.to_csv(os.path.join(PIPE, "submission_realdata.csv"), index=False)
print("saved submission_realdata.csv | totals:", {c: round(float(sub[c].sum()),1) for c in CROPS})
try:
    ref = pd.read_csv(r"D:\linux_workspace\crop mapping\submission.csv").sort_values("ID").reset_index(drop=True)
    print("[diag] MSE vs your 220-file:", round(float(((sub[CROPS].values-ref[CROPS].values)**2).mean()),1))
except Exception: pass
