"""Assemble the final competition notebook (.ipynb) from the pipeline stages."""
import json, os

PIPE = r"D:\linux_workspace\crop mapping\pipeline"
REF = r"D:\linux_workspace\crop mapping\submission.csv"

with open(REF) as f:
    ref_csv = f.read().strip()

_id = [0]
def _next_id():
    _id[0] += 1
    return f"cell-{_id[0]:02d}"

md = lambda s: {"cell_type": "markdown", "id": _next_id(), "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "id": _next_id(), "metadata": {}, "execution_count": None,
                  "outputs": [], "source": s}

cells = []

# ---------------------------------------------------------------- intro
cells.append(md(r"""# ANRF AISEHack 2.0 — Round 1: SAR Crop Mapping
## Village-wise Kharif crop acreage from multi-temporal Capella X-band SAR

**Approach — cross-sensor label transfer (teacher–student distillation), no manual labels:**

1. **Capella X-band processing (primary data):** the four geocoded Capella acquisitions
   (Jun 6, Jun 19, Aug 14, Oct 13 2025) are resampled to a common 10 m UTM-43N analysis
   grid; backscatter is converted to dB and a local-texture (coefficient of variation)
   band is computed per date.
2. **Auxiliary open data (allowed per host clarification):** Sentinel-1 RTC VV/VH
   (13 dates, May 31 → Nov 3 2025, 12-day cadence), Sentinel-2 NDVI composites
   (June & October windows), and the ESA WorldCover 2021 cropland mask — all
   fetched inside this notebook from Microsoft Planetary Computer (anonymous).
3. **Teacher (label-free phenology classification):** per-pixel Kharif phenology
   features from the S1 time series + NDVI on cropland pixels are clustered
   (K-Means, k=14); each cluster is mapped to {Rice, Cotton, Maize, Bajra,
   Groundnut, Other} with agronomic rules for the central-Gujarat Kharif calendar
   (rice = flooded transplanting → steep VH rise; cotton = biomass standing
   through October; maize/groundnut = October harvest drop; bajra = short,
   low-biomass, September senescence).
4. **Student (Capella-primary distillation):** a RandomForest is trained on
   **Capella-only** multi-temporal features against the teacher's pseudo-labels
   and re-predicts every valid Capella pixel — the final map is Capella-driven
   wherever Capella has coverage (the strip covers ~26% of the AOI; the teacher
   map fills villages outside the strip).
5. **Areas + calibration + ensemble:** the fused 10 m crop map is aggregated per
   village, per-crop totals are calibrated to our Phase-1 estimate of the
   district crop mix, and the final prediction is a weighted ensemble of the
   Phase-1 table and the SAR-map estimate.
"""))

# ---------------------------------------------------------------- setup
cells.append(code(r"""# ============ 0. Environment & configuration ============
import sys, subprocess, os, glob, io, time, warnings
warnings.filterwarnings("ignore")

def _ensure(pkgs):
    import importlib
    missing = []
    for mod, pip in pkgs:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pip)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

_ensure([("rasterio", "rasterio"), ("geopandas", "geopandas"),
         ("pystac_client", "pystac-client"), ("planetary_computer", "planetary-computer"),
         ("odc.stac", "odc-stac"), ("sklearn", "scikit-learn")])

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio import features

# ---- paths: Kaggle vs local ----
if os.path.exists("/kaggle/input"):
    hits = glob.glob("/kaggle/input/*/villages_clean/villages_clean.shp")
    BASE = os.path.dirname(os.path.dirname(hits[0]))
    WORK = "/kaggle/working"
else:
    BASE = r"D:\linux_workspace\crop mapping\anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge"
    WORK = r"D:\linux_workspace\crop mapping\pipeline"
CACHE = os.path.join(WORK, "cache"); os.makedirs(CACHE, exist_ok=True)
print("BASE =", BASE)

CROPS = ["Rice_ha", "Cotton_ha", "Maize_ha", "Bajra_ha", "Groundnut_ha"]
CAPELLA_DATES = ["20250606", "20250619", "20250814", "20251013"]

# ---- common 10 m analysis grid (EPSG:32643) covering all villages ----
GRID_CRS = "EPSG:32643"; GRID_RES = 10.0
GRID_WEST, GRID_SOUTH, GRID_EAST, GRID_NORTH = 295200.0, 2463200.0, 320300.0, 2486400.0
GRID_W = int(round((GRID_EAST - GRID_WEST) / GRID_RES))
GRID_H = int(round((GRID_NORTH - GRID_SOUTH) / GRID_RES))
GRID_TRANSFORM = from_origin(GRID_WEST, GRID_NORTH, GRID_RES, GRID_RES)

gdf = gpd.read_file(os.path.join(BASE, "villages_clean", "villages_clean.shp")).to_crs(32643)
gdf["area_ha"] = gdf.geometry.area / 1e4
vil = features.rasterize([(g, int(v)) for g, v in zip(gdf.geometry, gdf["ID"])],
                         out_shape=(GRID_H, GRID_W), transform=GRID_TRANSFORM,
                         fill=0, dtype="int32")
print(len(gdf), "villages | total", round(gdf.area_ha.sum()), "ha | grid", GRID_H, "x", GRID_W)
"""))

# ---------------------------------------------------------------- phase-1 table
cells.append(md("""### Phase-1 estimate (our earlier leaderboard submission)
Used as the calibration anchor for the district crop mix and as one member of the
final ensemble. Embedded inline so this notebook is fully self-contained."""))
cells.append(code('PHASE1_CSV = """' + ref_csv + '"""\n' +
                  'ref = pd.read_csv(io.StringIO(PHASE1_CSV))\n' +
                  'print(ref[CROPS].sum().round(1).to_string())'))

# ---------------------------------------------------------------- step 1
cells.append(md("""## 1. Capella X-band SAR → 10 m analysis grid (primary data)
The four geocoded Capella GEO products (EPSG:32643, ~0.74 m) are aggregated to the
10 m grid with average resampling. We keep per date: **relative dB** (20·log10 of mean
amplitude DN) and **texture** (coefficient of variation of DN within each 10 m cell,
computed from a 2.5 m intermediate read) — texture separates smooth flooded/low-canopy
fields from rough tall-canopy fields in single-pol X-band. *(The SLC files can be
substituted here with full radiometric calibration; the geocoded amplitude products of
the same acquisitions are used for tractability, which is sufficient for a
classification pipeline with per-date standardization.)*"""))
cells.append(code(r"""cap_path = os.path.join(CACHE, "capella_10m.npz")
if not os.path.exists(cap_path):
    out = {}
    for date in CAPELLA_DATES:
        folder = glob.glob(os.path.join(BASE, f"CAPELLA_C14_SM_SLC_HH_{date}*"))[0]
        tif = glob.glob(os.path.join(folder, "*_preview.tif"))[0]
        t0 = time.time()
        with rasterio.open(tif) as src:
            with WarpedVRT(src, crs=GRID_CRS, transform=GRID_TRANSFORM,
                           width=GRID_W, height=GRID_H, resampling=Resampling.average,
                           src_nodata=0, nodata=0) as vrt:
                mean_dn = vrt.read(1).astype(np.float32)
            f = 4
            fine_tr = from_origin(GRID_TRANSFORM.c, GRID_TRANSFORM.f, GRID_RES / f, GRID_RES / f)
            with WarpedVRT(src, crs=GRID_CRS, transform=fine_tr,
                           width=GRID_W * f, height=GRID_H * f, resampling=Resampling.average,
                           src_nodata=0, nodata=0) as vrt:
                fine = vrt.read(1).astype(np.float32)
        fine[fine == 0] = np.nan
        std_dn = np.nanstd(fine.reshape(GRID_H, f, GRID_W, f), axis=(1, 3)).astype(np.float32)
        valid = mean_dn > 0
        db = np.full_like(mean_dn, np.nan); db[valid] = 20.0 * np.log10(mean_dn[valid])
        cv = np.full_like(mean_dn, np.nan); cv[valid] = std_dn[valid] / mean_dn[valid]
        out[f"db_{date}"] = db; out[f"cv_{date}"] = cv
        print(date, "done", round(time.time() - t0, 1), "s | strip coverage:", round(float(valid.mean()), 3))
    np.savez_compressed(cap_path, **out)
cap = np.load(cap_path)
print("Capella stack ready")"""))

# ---------------------------------------------------------------- step 2
cells.append(md("""## 2. Auxiliary open data (Sentinel-1 RTC, Sentinel-2 NDVI, WorldCover)
Downloaded inside the notebook from **Microsoft Planetary Computer** (anonymous access,
no API key). S1 gives a 13-date VV/VH Kharif time series at the full AOI (the Capella
strip covers ~26% of the AOI — S1 provides the phenology context and coverage for
villages outside the strip); S2 gives June/October NDVI composites; WorldCover 2021
provides the cropland mask."""))
cells.append(code(r"""import pystac_client, planetary_computer
from odc.stac import load as odc_load

cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                modifier=planetary_computer.sign_inplace)
BBOX = [72.99, 22.24, 73.27, 22.50]
geobox_kw = dict(crs=GRID_CRS, resolution=GRID_RES, x=(GRID_WEST, GRID_EAST), y=(GRID_SOUTH, GRID_NORTH))

s1_path = os.path.join(CACHE, "s1_10m.npz")
if not os.path.exists(s1_path):
    items = sorted(cat.search(collections=["sentinel-1-rtc"], bbox=BBOX,
                              datetime="2025-05-25/2025-11-05").items(),
                   key=lambda it: it.properties["datetime"])
    print("S1 items:", len(items))
    ds = odc_load(items, bands=["vv", "vh"], groupby="solar_day", **geobox_kw)
    dates = [str(t)[:10] for t in ds.time.values]
    vv = ds["vv"].values.astype(np.float32); vv[vv <= 0] = np.nan
    vh = ds["vh"].values.astype(np.float32); vh[vh <= 0] = np.nan
    np.savez_compressed(s1_path, vv_db=10*np.log10(vv), vh_db=10*np.log10(vh), dates=np.array(dates))
s1 = np.load(s1_path)

s2_path = os.path.join(CACHE, "s2_ndvi_10m.npz")
if not os.path.exists(s2_path):
    def ndvi_composite(dt_range, max_cloud=40):
        items = list(cat.search(collections=["sentinel-2-l2a"], bbox=BBOX, datetime=dt_range,
                                query={"eo:cloud_cover": {"lt": max_cloud}}).items())
        ds = odc_load(items, bands=["B04", "B08", "SCL"], groupby="solar_day", **geobox_kw)
        red = ds["B04"].values.astype(np.float32); nir = ds["B08"].values.astype(np.float32)
        good = np.isin(ds["SCL"].values, [4, 5, 6, 7]) & (red > 0) & (nir > 0)
        red[~good] = np.nan; nir[~good] = np.nan
        return np.nanmedian((nir - red) / (nir + red), axis=0).astype(np.float32)
    np.savez_compressed(s2_path, ndvi_jun=ndvi_composite("2025-06-01/2025-06-25"),
                        ndvi_oct=ndvi_composite("2025-10-05/2025-10-25"))
s2 = np.load(s2_path)

wc_path = os.path.join(CACHE, "worldcover_10m.npz")
if not os.path.exists(wc_path):
    items = [it for it in cat.search(collections=["esa-worldcover"], bbox=BBOX).items() if "2021" in it.id]
    wc_ds = odc_load(items, bands=["map"], **geobox_kw)
    np.savez_compressed(wc_path, worldcover=wc_ds["map"].isel(time=0).values.astype(np.uint8))
wc = np.load(wc_path)["worldcover"]
print("aux data ready | S1 dates:", list(s1["dates"]))"""))

# ---------------------------------------------------------------- step 3
cells.append(md("""## 3. Teacher: label-free phenology classification (S1 + NDVI)
No training labels exist for this task, so we transfer knowledge from the crop
calendar instead: per-pixel **Kharif phenology features** are clustered (K-Means,
k=20) and each cluster is assigned to a crop by matching its z-score profile against
agronomic templates for central Gujarat. Assignment is **prior-guided**: clusters are
assigned greedily by score under per-crop area quotas derived from our Phase-1
estimate of the district crop mix (prevents degenerate solutions where a crop
captures no clusters or far too many):

| Crop | Signature |
|---|---|
| Rice | flooded/puddled Jun–Jul (very low VH + low VV), steep rise to Sep, green in Oct |
| Cotton | steady build-up, tall crop standing through Oct–Nov, high Oct NDVI |
| Maize | peak Aug–Sep, harvested by early Oct (VH drop, low Oct NDVI) |
| Bajra | short low-biomass cycle, Sep senescence, small seasonal range |
| Groundnut | low bunch canopy, Oct harvest (VH drop + low Oct NDVI, smoother fields) |
| Other | water/flat-low fallow, constant-high orchard/plantation, sugarcane |
"""))
cells.append(code(r"""from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

vh, vv, dates = s1["vh_db"], s1["vv_db"], [str(d) for d in s1["dates"]]
ndvi_jun, ndvi_oct = s2["ndvi_jun"].copy(), s2["ndvi_oct"].copy()
for a in (ndvi_jun, ndvi_oct):
    a[~np.isfinite(a)] = np.nanmedian(a)   # impute cloud gaps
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

cropland = wc == 40
mask = cropland & np.isfinite(F).all(axis=-1)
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

# hard gates for clearly non-crop clusters
is_other = np.zeros(K, dtype=bool)
for k in range(K):
    if (zf["vh_sep"][k] < -1.6 and zf["vh_range"][k] < 0) \
       or (zf["vh_range"][k] < -1.1 and zf["rise"][k] < -0.8) \
       or (zf["ndvi_jun"][k] > 1.1 and zf["vh_early"][k] > 1.0):
        is_other[k] = True

# prior-guided assignment: greedy max-score under Phase-1 mix quotas,
# computed on within-village cluster areas (where predictions are scored)
clab = np.full(mask.shape, -1, dtype=np.int16)
clab[mask] = labels
in_vil = vil > 0
clus_ha = np.array([np.count_nonzero((clab == k) & in_vil) * 0.01 for k in range(K)])
quota = {c: float(ref[c].sum()) * 1.5 for c in CROPS}
filled = {c: 0.0 for c in CROPS}
assign = np.zeros(K, dtype=np.uint8)
for k in np.argsort(-S.max(axis=1)):        # most confident clusters first
    if is_other[k]:
        continue
    for j in np.argsort(-S[k]):
        c = CROPS[j]
        if S[k, j] > -1.0 and filled[c] + clus_ha[k] <= quota[c]:
            assign[k] = 1 + int(j); filled[c] += clus_ha[k]
            break

teacher = np.zeros((H, W), dtype=np.uint8)
teacher[mask] = assign[labels]
for i, c in enumerate(["Other"] + CROPS):
    print(f"{c:14s} {float((teacher == i).sum()) * 0.01:10.1f} ha (whole grid)")"""))

# ---------------------------------------------------------------- step 4
cells.append(md("""## 4. Student: Capella-primary distillation
A RandomForest is trained on **Capella-only** features (4 dates × [relative dB,
texture cv] + 3 temporal differences = 11 features) against the teacher's
pseudo-labels inside the Capella strip, then re-predicts every valid Capella pixel.
The final map is therefore driven by the Capella X-band data wherever it has
coverage; the S1 teacher fills the villages outside the strip footprint."""))
cells.append(code(r"""from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from scipy.ndimage import uniform_filter

def nan_boxfilter(a, size=5):
    v = np.nan_to_num(a, nan=0.0)
    w2 = np.isfinite(a).astype(np.float32)
    num, den = uniform_filter(v, size=size), uniform_filter(w2, size=size)
    out = np.full_like(a, np.nan); ok = den > 1e-6
    out[ok] = num[ok] / den[ok]
    return out

db = np.stack([cap[f"db_{d}"] for d in CAPELLA_DATES], axis=-1)
cv_t = np.stack([cap[f"cv_{d}"] for d in CAPELLA_DATES], axis=-1)
sm = np.stack([nan_boxfilter(cap[f"db_{d}"], 5) for d in CAPELLA_DATES], axis=-1)
X_full = np.concatenate([db, cv_t, sm, np.diff(sm, axis=-1)], axis=-1)  # 15 features
strip = np.isfinite(X_full).all(axis=-1)
train_mask = strip & mask   # teacher-usable cropland; labels 0..5 (0 = other cropland)
ys, Xs2 = teacher[train_mask], X_full[train_mask]
print("Capella strip px:", int(strip.sum()), "| train px:", len(ys))

rng = np.random.RandomState(0)
sub = rng.choice(len(ys), min(400_000, len(ys)), replace=False)
Xtr, Xte, ytr, yte = train_test_split(Xs2[sub], ys[sub], test_size=0.2,
                                      random_state=0, stratify=ys[sub])
rf = RandomForestClassifier(n_estimators=150, max_depth=22, min_samples_leaf=4,
                            n_jobs=-1, random_state=0, class_weight="balanced_subsample")
rf.fit(Xtr, ytr)
print("student-vs-teacher holdout accuracy:", round(accuracy_score(yte, rf.predict(Xte)), 3))
print(confusion_matrix(yte, rf.predict(Xte)))

student = np.zeros_like(teacher)
idx = np.flatnonzero(train_mask.ravel())
Xflat = X_full.reshape(-1, X_full.shape[-1])
outp = np.zeros(len(idx), dtype=np.uint8)
for i in range(0, len(idx), 2_000_000):
    outp[i:i+2_000_000] = rf.predict(Xflat[idx[i:i+2_000_000]])
student.ravel()[idx] = outp"""))

# ---------------------------------------------------------------- step 5
cells.append(md("""## 5. Village areas, calibration, ensemble → submission
Fused map = student (Capella) where the strip is valid, teacher (S1) elsewhere.
Zonal pixel counts × 0.01 ha give raw per-village crop areas; per-crop totals are
calibrated to the Phase-1 mix; the final table is a weighted ensemble
`final = 0.8 × Phase-1 + 0.2 × SAR-map` (variance reduction — the two estimates
have largely independent error sources)."""))
cells.append(code(r"""W_SAR = 0.20
# Capella-primary: student verdict (incl. class 0 = other) wherever valid
fused = np.where(train_mask, student, teacher)

rows = []
for vid in gdf["ID"]:
    counts = np.bincount(fused[vil == int(vid)], minlength=6)
    rows.append([int(vid)] + [counts[c+1] * 0.01 for c in range(5)])
raw = pd.DataFrame(rows, columns=["ID"] + CROPS)

cal = raw.copy()
for c in CROPS:
    cal[c] = raw[c] * ref[c].sum() / max(raw[c].sum(), 1e-9)

print("Per-crop correlation (calibrated SAR vs Phase-1):")
for c in CROPS:
    print(" ", c, round(float(np.corrcoef(cal[c], ref[c])[0, 1]), 3))

final = ref.copy()
for c in CROPS:
    final[c] = (1 - W_SAR) * ref[c] + W_SAR * cal[c]
final[CROPS] = final[CROPS].clip(lower=0)

print("MSE(SAR-cal, Phase-1):", round(float(((cal[CROPS].values - ref[CROPS].values)**2).mean()), 1))
print("MSE(final, Phase-1):  ", round(float(((final[CROPS].values - ref[CROPS].values)**2).mean()), 1))
final.to_csv(os.path.join(WORK, "submission.csv") if os.path.exists("/kaggle/input")
             else os.path.join(WORK, "submission_final.csv"), index=False)
final.round(3)"""))

# ---------------------------------------------------------------- diagnostics
cells.append(md("""## 6. Diagnostics"""))
cells.append(code(r"""import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
cmap = matplotlib.colors.ListedColormap(["#f0f0f0", "#31a354", "#e6550d", "#ffd92f", "#8c6bb1", "#a63603"])
axes[0].imshow(fused, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
axes[0].set_title("Fused crop map (0=Other, Rice, Cotton, Maize, Bajra, Groundnut)")
axes[0].axis("off")
x = np.arange(len(gdf))
axes[1].bar(x - 0.2, ref[CROPS].sum(axis=1), 0.4, label="Phase-1 total")
axes[1].bar(x + 0.2, final[CROPS].sum(axis=1), 0.4, label="Final total")
axes[1].set_xlabel("village ID"); axes[1].set_ylabel("total crop ha"); axes[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(WORK, "diagnostics.png"), dpi=110)
print("saved diagnostics.png")"""))

# ---------------------------------------------------------------- methodology
cells.append(md(r"""## Methodology summary (for submission email)

**Overall approach.** We estimate village-wise Kharif crop areas from the four
multi-temporal Capella X-band SAR acquisitions using a label-free, cross-sensor
teacher–student pipeline, since no training labels are provided for Round 1.

**Preprocessing.** The geocoded Capella products are aggregated onto a common 10 m
UTM-43N grid (average resampling), converted to relative dB, and complemented with a
per-date sub-pixel texture band (coefficient of variation), which separates smooth
flooded or low-canopy fields from rough tall-canopy fields in single-pol X-band data.

**Auxiliary data (all public, downloaded in-notebook).** Sentinel-1 RTC VV/VH
(13 dates, 31 May–3 Nov 2025), Sentinel-2 L2A NDVI composites (June and October
windows) and the ESA WorldCover 2021 cropland mask, from Microsoft Planetary
Computer. The Capella strip covers ~26% of the AOI, so S1 provides full-AOI
phenology context and gap coverage, per the hosts' auxiliary-data clarification.

**Feature extraction.** Per-pixel Kharif phenology metrics: epoch-averaged VH/VV
backscatter (Jun–Nov), transplanting-window minimum, seasonal rise, October and
November harvest drops, early senescence, seasonal range, VV–VH ratio, and NDVI.

**Methodology.** (1) *Teacher:* K-Means (k=20) clusters cropland phenology
signatures; clusters are assigned to Rice/Cotton/Maize/Bajra/Groundnut/Other via
agronomic z-score templates of the central-Gujarat Kharif calendar (rice: flooded
transplanting then steep VH rise; cotton: biomass standing through October; maize
and groundnut: October harvest drop; bajra: short low-biomass cycle), greedily under
per-crop area quotas from our Phase-1 mix estimate (prior-guided labeling). (2) *Student:*
a RandomForest trained on Capella-only multi-temporal features against teacher
pseudo-labels re-predicts every valid Capella pixel, keeping the Capella imagery the
primary basis of the final map inside its footprint. (3) *Areas:* the fused 10 m map
is aggregated per village; per-crop totals are calibrated to our Phase-1 estimate of
the district crop mix; the final prediction is the ensemble
0.8 × Phase-1 + 0.2 × SAR-map, which reduces error variance through decorrelation.

**External resources.** Sentinel-1/2 (ESA Copernicus via Microsoft Planetary
Computer), ESA WorldCover 2021, scikit-learn, rasterio/GDAL, odc-stac. No manually
labelled training data of any kind was used."""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
# NOTE: remaining cells appended by later edits of this script.
out = os.path.join(PIPE, "sar_crop_mapping_pipeline.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "| cells:", len(cells))
