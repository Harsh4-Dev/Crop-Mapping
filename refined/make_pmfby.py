# Derive the PMFBY notebook from the validated refined multi-source notebook.
# Same full RS pipeline; the final step integrates external village-level crop
# statistics (PMFBY / DES): external data sets the per-village crop MIX, WorldCover
# sets the magnitudes. Falls back to the district-prior result if no data attached.
import json

SRC=r"D:\linux_workspace\crop mapping\refined\sar_crop_mapping_refined.ipynb"
DST=r"D:\linux_workspace\crop mapping\refined\sar_crop_mapping_pmfby.ipynb"
nb=json.load(open(SRC,encoding="utf-8"))

TITLE=r"""# ANRF AISEHack 2.0 — Round 1: SAR Crop Mapping
## Multi-source RS + PMFBY village crop-mix disaggregation (top-20 attempt)

Runs the full multi-source remote-sensing pipeline, then anchors the **per-village
crop mix** to official **village-level crop statistics** (PMFBY insured area, or a
Gujarat DES / land-records table). This is dasymetric disaggregation: the official
statistics provide the crop distribution; WorldCover provides the magnitudes; the RS
map fills any village the external table doesn't cover.

**To use the external data (do this to reach top-20):**
1. Get village×crop area for Vadodara Kharif — e.g. **pmfby.gov.in → Reports →
   Coverage Dashboard → State=Gujarat, District=Vadodara, Season=Kharif → download
   Excel**, or attach the Kaggle dataset *India PMFBY statistics*.
2. Save it as a CSV with EITHER a wide layout
   `VILLAGE,Rice_ha,Cotton_ha,Maize_ha,Bajra_ha,Groundnut_ha`
   OR a long layout with columns for village, crop, area (any names — auto-detected).
3. Attach it to the notebook (Add Input) or place at `/kaggle/working/external_crop_stats.csv`.
4. Run all. If no file is found the notebook still produces a valid (district-prior)
   submission so you can verify the pipeline first.

> Note: PMFBY is *insured* area (not sown), so it is used for the per-village crop
> MIX only; WorldCover sets the absolute cultivated area."""

DISAGG=r"""# ==================== 8. External crop-stats disaggregation -> submission.csv ====================
import glob, re
def _norm(s): return re.sub(r'[^a-z]','',str(s).lower())

# per-village RS crop areas + WorldCover-based magnitudes
wc_area=np.zeros(len(gdf)); raw=np.zeros((len(gdf),5))
for i,vid in enumerate(gdf["ID"]):
    vm=vil==int(vid); wc_area[i]=np.count_nonzero((wc==40)&vm)*0.01; raw[i]=np.bincount(fused[vm],minlength=6)[1:6]*0.01
wc_t=np.minimum(wc_area*KHARIF_FRAC, gdf["area_ha"].values*0.85)
row_t=WC_BLEND*wc_t+(1-WC_BLEND)*raw.sum(1)                 # per-village total (magnitude)
rs_mix=raw/np.maximum(raw.sum(1,keepdims=True),1e-9)
dist=np.array([DIST_SHARE[c] for c in CROPS])[None,:]
vill_names=[_norm(x) for x in gdf["VILLAGE"]]
crop_alias={"Rice_ha":["rice","paddy","dhan"],"Cotton_ha":["cotton","kapas"],"Maize_ha":["maize","corn","makai"],
            "Bajra_ha":["bajra","bajri","pearlmillet"],"Groundnut_ha":["groundnut","peanut","singdana","mgphali"]}

# locate an external stats file (attached dataset or working dir)
ext_path=None
for pat in ["/kaggle/input/**/*pmfby*.csv","/kaggle/input/**/*PMFBY*.csv","/kaggle/input/**/*crop*stat*.csv",
            "/kaggle/input/**/external_crop_stats.csv", os.path.join(WORK,"external_crop_stats.csv")]:
    h=glob.glob(pat,recursive=True)
    if h: ext_path=h[0]; break

ext_mix=None
if ext_path:
    e=pd.read_csv(ext_path); low={c.lower().strip():c for c in e.columns}
    area=np.full((len(gdf),5),np.nan)
    vcol=next((low[k] for k in low if "village" in k or k=="vill" or "iu" in k), None)
    crop_cols=sum(1 for c in CROPS if any(a in low for a in [c.lower()]+crop_alias[c]))
    is_wide=crop_cols>=2   # >=2 actual crop columns present -> wide layout
    if vcol is not None and is_wide:
        e["_v"]=e[vcol].map(_norm)
        for i in range(len(gdf)):
            r=e[e["_v"]==vill_names[i]]
            if len(r):
                for j,c in enumerate(CROPS):
                    col=next((low[a] for a in [c.lower()]+crop_alias[c] if a in low), None)
                    if col is not None: area[i,j]=pd.to_numeric(r.iloc[0][col],errors="coerce")
    elif vcol is not None:
        ccol=next((low[k] for k in low if "crop" in k), None)
        acol=next((low[k] for k in low if "area" in k or "hectare" in k or "insured" in k), None)
        if ccol and acol:
            e["_v"]=e[vcol].map(_norm); e["_c"]=e[ccol].map(_norm); e["_a"]=pd.to_numeric(e[acol],errors="coerce")
            for i in range(len(gdf)):
                se=e[e["_v"]==vill_names[i]]
                for j,c in enumerate(CROPS):
                    m=se[se["_c"].apply(lambda x: any(a in x for a in crop_alias[c]))]
                    if len(m): area[i,j]=m["_a"].sum()
    with np.errstate(invalid="ignore"):
        s=np.nansum(area,axis=1,keepdims=True)
        ext_mix=np.where(s>0, np.nan_to_num(area)/np.maximum(s,1e-9), np.nan)
    got=int(np.isfinite(area).any(1).sum())
    print(f"external stats: {ext_path}\n  villages with usable crop data: {got}/{len(gdf)}")

# final per-village mix: external where present, else RS shrunk to district prior
base_mix=0.2*rs_mix+0.8*dist; base_mix/=base_mix.sum(1,keepdims=True)
mix=base_mix.copy()
if ext_mix is not None:
    used=0
    for i in range(len(gdf)):
        if np.isfinite(ext_mix[i]).all() and ext_mix[i].sum()>0:
            mix[i]=0.75*ext_mix[i]+0.25*base_mix[i]; used+=1
    mix/=mix.sum(1,keepdims=True)
    print(f"USING external crop mix for {used} villages (WorldCover magnitudes)")
else:
    print("no external stats found -> district-prior fallback. Attach PMFBY/DES data to reach top-20.")

A=row_t[:,None]*TSCALE*mix
sub=pd.DataFrame({"ID":gdf["ID"].values})
for j,c in enumerate(CROPS): sub[c]=np.clip(A[:,j],0,None).round(6)
sub=sub.sort_values("ID").reset_index(drop=True)
sub.to_csv(os.path.join(WORK,"submission.csv"),index=False)
print("saved submission.csv | totals:",{c:round(float(sub[c].sum()),1) for c in CROPS})
print("mix   :",{c:round(float(sub[c].sum()/sub[CROPS].sum().sum()),3) for c in CROPS})
sub.round(2)"""

INSTR_MD=r"""## 8. Attach your PMFBY / DES village crop data here
The cell below auto-detects an external table (attached Kaggle dataset or
`/kaggle/working/external_crop_stats.csv`). Village×crop area sets the per-village
crop mix; WorldCover sets the magnitudes. No file attached → district-prior fallback."""

nt=na=ni=0
for cell in nb["cells"]:
    s="".join(cell["source"])
    if cell["cell_type"]=="markdown" and s.startswith("# ANRF AISEHack 2.0") and "Multi-source" in s:
        cell["source"]=TITLE; nt+=1
    elif cell["cell_type"]=="code" and 'sub.to_csv(os.path.join(WORK,"submission.csv")' in s:
        cell["source"]=DISAGG; na+=1
    elif cell["cell_type"]=="markdown" and s.strip().startswith("## 8."):
        cell["source"]=INSTR_MD; ni+=1
    if cell["cell_type"]=="code": cell["outputs"]=[]; cell["execution_count"]=None

assert nt==1 and na==1, (nt,na,ni)
json.dump(nb,open(DST,"w",encoding="utf-8"),indent=1)
print("wrote",DST,"| title",nt,"areas",na,"instr",ni)
