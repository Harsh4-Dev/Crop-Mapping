# Build the DEEP-LEARNING crop-mapping notebook by surgery on the validated refined
# notebook: keep the full data + teacher pipeline, replace the RandomForest student &
# area cells with a U-Net trained on the teacher pseudo-labels (spatial context),
# then aggregate to villages. Runs on Kaggle GPU.
import json

SRC=r"D:\linux_workspace\crop mapping\refined\sar_crop_mapping_refined.ipynb"
DST=r"D:\linux_workspace\crop mapping\refined\sar_crop_mapping_deep.ipynb"
nb=json.load(open(SRC,encoding="utf-8"))
def S(c): return "".join(c["source"])

TITLE=r"""# ANRF AISEHack 2.0 — Round 1: SAR Crop Mapping
## Deep U-Net over the multi-source stack (Capella + S1 + S2 + DEM)

Runs the full multi-source pipeline, builds a per-pixel feature stack from **all our
data**, then trains a **U-Net** (ResNet encoder) on the teacher's pseudo-labels. The
CNN adds spatial/field context a per-pixel classifier can't, denoising the crop map and
sharpening field boundaries — which is what improves the per-village aggregation.
Village areas are anchored to WorldCover and the district crop mix.

**Requires a GPU accelerator (Kaggle: Settings → Accelerator → GPU T4) and Internet ON.**
No ground-truth labels exist for this task, so the CNN learns the teacher's pseudo-labels;
its job is better spatial extraction, not inventing labels. Expected genuine range ~650-800."""

# ---- deep-learning cells ----
CH_MD="""## 7. Build the per-pixel multi-source feature stack"""
CH_CODE=r"""# channels: Capella dB (4) + S1 epochs (9) + S2 indices (6) + DEM (3)
chans=[]
for d in CAPELLA_DATES: chans.append(np.nan_to_num(cap[f"db_{d}"],nan=0.0))
for a in [vh_e,vh_aug,vh_s,vh_o,vh_minJJ,vh_rise,vh_oct_drop,vh_range,vv_e]: chans.append(np.nan_to_num(a,nan=0.0))
for a in [ndvi_jun,ndvi_sep,ndvi_oct,ndwi_jun,ndvi_max,ndvi_amp]: chans.append(np.nan_to_num(a,nan=0.0))
for a in [elev,slope,rel]: chans.append(np.nan_to_num(a,nan=0.0))
X=np.stack(chans,0).astype(np.float32)                    # (C,H,W)
cm=mask
for c in range(X.shape[0]):
    v=X[c][cm]
    if v.size: mu,sd=float(v.mean()),float(v.std()+1e-6); X[c]=(X[c]-mu)/sd
C=X.shape[0]; H,W=X.shape[1:]
Y=teacher.astype(np.uint8).copy(); Y[~mask]=255           # 0=Other,1..5 crops, 255=ignore
print("stack:",X.shape,"| classes present:",np.unique(teacher[mask]))"""

TRAIN_MD="""## 8. Train U-Net on the teacher pseudo-labels (GPU)"""
TRAIN_CODE=r"""import torch, torch.nn as nn, random, math
_ensure([("segmentation_models_pytorch","segmentation-models-pytorch")])
import segmentation_models_pytorch as smp
dev="cuda" if torch.cuda.is_available() else "cpu"
print("device:",dev)
if dev=="cpu": print("WARNING: no GPU -> training will be very slow. Enable GPU accelerator.")

PS=128; STR=64
rs=list(range(0,H-PS,STR)); cs=list(range(0,W-PS,STR))
tiles=[(r,c) for r in rs for c in cs if mask[r:r+PS,c:c+PS].mean()>0.05]
print("training tiles:",len(tiles))
Xt=torch.from_numpy(X); Yt=torch.from_numpy(Y.astype(np.int64))
def make_batch(tls,aug=True):
    xb=[]; yb=[]
    for r,c in tls:
        x=Xt[:,r:r+PS,c:c+PS].clone(); y=Yt[r:r+PS,c:c+PS].clone()
        if aug:
            if random.random()<0.5: x=torch.flip(x,[2]); y=torch.flip(y,[1])
            if random.random()<0.5: x=torch.flip(x,[1]); y=torch.flip(y,[0])
            k=random.randint(0,3); x=torch.rot90(x,k,[1,2]); y=torch.rot90(y,k,[0,1])
        xb.append(x); yb.append(y)
    return torch.stack(xb),torch.stack(yb)

# class weights (down-weight the dominant "Other")
cnts=np.bincount(Y[mask],minlength=6).astype(np.float64); cnts[cnts==0]=1
w=torch.tensor((cnts.sum()/(6*cnts)),dtype=torch.float32).to(dev)
model=smp.Unet(encoder_name="resnet18",encoder_weights="imagenet",in_channels=C,classes=6).to(dev)
opt=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=1e-4)
lossf=nn.CrossEntropyLoss(weight=w,ignore_index=255)
BS=8; EPOCHS=30
model.train()
for ep in range(EPOCHS):
    random.shuffle(tiles); tot=0; nb_=0
    for i in range(0,len(tiles),BS):
        xb,yb=make_batch(tiles[i:i+BS]); xb,yb=xb.to(dev),yb.to(dev)
        opt.zero_grad(); out=model(xb); l=lossf(out,yb); l.backward(); opt.step()
        tot+=float(l.item()); nb_+=1
    if ep%5==0 or ep==EPOCHS-1: print(f"epoch {ep:2d}  loss {tot/max(nb_,1):.3f}")
print("training done")"""

PRED_MD="""## 9. Predict the full AOI (sliding window) -> crop map"""
PRED_CODE=r"""model.eval()
prob=np.zeros((6,H,W),np.float32); cover=np.zeros((H,W),np.float32)
rs2=list(range(0,H-PS,PS))+[H-PS]; cs2=list(range(0,W-PS,PS))+[W-PS]
with torch.no_grad():
    for r in rs2:
        for c in cs2:
            p=torch.softmax(model(Xt[:,r:r+PS,c:c+PS].unsqueeze(0).to(dev)),1)[0].cpu().numpy()
            prob[:,r:r+PS,c:c+PS]+=p; cover[r:r+PS,c:c+PS]+=1
prob/=np.maximum(cover,1e-6)
crop=np.argmax(prob,0).astype(np.uint8)
fused=np.where(mask,crop,0).astype(np.uint8)
for i,c0 in enumerate(["Other"]+CROPS): print(f"{c0:14s}{float((fused==i).sum())*0.01:9.1f} ha")"""

AGG_MD="""## 10. Village areas (WorldCover totals x district-anchored mix) -> submission.csv"""
AGG_CODE=r"""wc_area=np.zeros(len(gdf)); raw=np.zeros((len(gdf),5))
for i,vid in enumerate(gdf["ID"]):
    vm=vil==int(vid); wc_area[i]=np.count_nonzero((wc==40)&vm)*0.01; raw[i]=np.bincount(fused[vm],minlength=6)[1:6]*0.01
wc_t=np.minimum(wc_area*KHARIF_FRAC,gdf["area_ha"].values*0.85)
row_t=WC_BLEND*wc_t+(1-WC_BLEND)*raw.sum(1)
our_mix=raw/np.maximum(raw.sum(1,keepdims=True),1e-9)
dist=np.array([DIST_SHARE[c] for c in CROPS])[None,:]
mix=(1-MIX_SHRINK)*our_mix+MIX_SHRINK*dist; mix/=mix.sum(1,keepdims=True)
A=row_t[:,None]*TSCALE*mix
sub=pd.DataFrame({"ID":gdf["ID"].values})
for j,c in enumerate(CROPS): sub[c]=np.clip(A[:,j],0,None).round(6)
sub=sub.sort_values("ID").reset_index(drop=True)
sub.to_csv(os.path.join(WORK,"submission.csv"),index=False)
print("saved submission.csv | totals:",{c:round(float(sub[c].sum()),1) for c in CROPS})
sub.round(2)"""

def md(s): return {"cell_type":"markdown","metadata":{},"source":s}
def code(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s}

# assemble: keep cells up to teacher code; then deep cells; then diagnostics + methodology
out=[]; kept_teacher=False; diag_md=diag_code=meth_md=None
for c in nb["cells"]:
    s=S(c)
    if c["cell_type"]=="markdown" and s.startswith("# ANRF AISEHack 2.0"):
        c["source"]=TITLE
    if c["cell_type"]=="markdown" and s.strip().startswith("## 7. Diagnostics"):
        diag_md=c; continue
    if c["cell_type"]=="code" and "diagnostics.png" in s:
        diag_code=c; continue
    if c["cell_type"]=="markdown" and "Methodology summary" in s:
        meth_md=c; continue
    if not kept_teacher:
        out.append(c)
        if c["cell_type"]=="code" and "teacher=np.zeros((H,W),np.uint8)" in s:
            kept_teacher=True
    # drop the old student/areas/calib cells (everything between teacher and diagnostics)

out += [md(CH_MD),code(CH_CODE),md(TRAIN_MD),code(TRAIN_CODE),
        md(PRED_MD),code(PRED_CODE),md(AGG_MD),code(AGG_CODE)]
if diag_md: out.append(md("## 11. Diagnostics"))
if diag_code: out.append(diag_code)
if meth_md: out.append(meth_md)

for i,c in enumerate(out):
    c["id"]=f"d{i:02d}"
    if c["cell_type"]=="code": c["outputs"]=[]; c["execution_count"]=None
nb["cells"]=out
json.dump(nb,open(DST,"w",encoding="utf-8"),indent=1)
print("wrote",DST,"| cells:",len(out),"| teacher kept:",kept_teacher)
