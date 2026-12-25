# Final push: upgrade the deep notebook to an ENSEMBLE of U-Nets with test-time
# augmentation + confidence-filtered training labels. The single U-Net scored 861;
# ensemble + TTA + cleaner labels is the proven direction (models help, not labels).
import json

SRC=r"D:\linux_workspace\crop mapping\refined\sar_crop_mapping_deep.ipynb"
DST=r"D:\linux_workspace\crop mapping\refined\sar_crop_mapping_ensemble.ipynb"
nb=json.load(open(SRC,encoding="utf-8"))
def S(c): return "".join(c["source"])

TITLE=r"""# ANRF AISEHack 2.0 — Round 1: SAR Crop Mapping
## Deep ENSEMBLE (multi-encoder U-Nets + TTA) over the multi-source stack

Final configuration. Full multi-source pipeline (Capella + S1 + S2 + DEM), teacher
pseudo-labels **confidence-filtered** (train only on spatially-coherent labels), an
**ensemble of U-Nets** (ResNet-18 + ResNet-34) trained on them, **test-time augmentation**
(rotations + flip) and **soft-vote** fusion, then village aggregation anchored to
WorldCover totals and the district crop mix.

Single U-Net scored 861; ensemble + TTA + cleaner labels pushes on that. Requires
**GPU + Internet**. Tune `MIX_SHRINK` in the config cell against the leaderboard —
now that the map is stronger, trusting it more (lower MIX_SHRINK) may help."""

# channel cell: add confidence filtering of the training labels
CH_CODE=r"""# channels: Capella dB (4) + S1 epochs (9) + S2 indices (6) + DEM (3)
chans=[]
for d in CAPELLA_DATES: chans.append(np.nan_to_num(cap[f"db_{d}"],nan=0.0))
for a in [vh_e,vh_aug,vh_s,vh_o,vh_minJJ,vh_rise,vh_oct_drop,vh_range,vv_e]: chans.append(np.nan_to_num(a,nan=0.0))
for a in [ndvi_jun,ndvi_sep,ndvi_oct,ndwi_jun,ndvi_max,ndvi_amp]: chans.append(np.nan_to_num(a,nan=0.0))
for a in [elev,slope,rel]: chans.append(np.nan_to_num(a,nan=0.0))
X=np.stack(chans,0).astype(np.float32)
cm=mask
for c in range(X.shape[0]):
    v=X[c][cm]
    if v.size: mu,sd=float(v.mean()),float(v.std()+1e-6); X[c]=(X[c]-mu)/sd
C=X.shape[0]; H,W=X.shape[1:]
# training-label confidence: keep only pixels whose teacher label agrees with its 5x5
# neighbourhood (drops salt-and-pepper / boundary noise -> cleaner labels to learn)
conf=np.zeros((H,W),np.float32)
for cls in range(6):
    agree=uniform_filter((teacher==cls).astype(np.float32),size=5)
    conf=np.where(teacher==cls,agree,conf)
Y=teacher.astype(np.uint8).copy(); Y[~mask]=255; Y[(conf<0.55)&mask]=255
print("stack:",X.shape,"| training px kept:",int((Y!=255).sum()),"of",int(mask.sum()))"""

TRAIN_CODE=r"""import torch, torch.nn as nn, random
_ensure([("segmentation_models_pytorch","segmentation-models-pytorch")])
import segmentation_models_pytorch as smp
dev="cuda" if torch.cuda.is_available() else "cpu"; print("device:",dev)
if dev=="cpu": print("WARNING: no GPU -> enable GPU accelerator for reasonable speed.")

PS=128; STR=64
tiles=[(r,c) for r in range(0,H-PS,STR) for c in range(0,W-PS,STR) if mask[r:r+PS,c:c+PS].mean()>0.05]
print("training tiles:",len(tiles))
Xt=torch.from_numpy(X); Yt=torch.from_numpy(Y.astype(np.int64))
def make_batch(tls):
    xb=[];yb=[]
    for r,c in tls:
        x=Xt[:,r:r+PS,c:c+PS].clone(); y=Yt[r:r+PS,c:c+PS].clone()
        if random.random()<0.5: x=torch.flip(x,[2]); y=torch.flip(y,[1])
        if random.random()<0.5: x=torch.flip(x,[1]); y=torch.flip(y,[0])
        k=random.randint(0,3); x=torch.rot90(x,k,[1,2]); y=torch.rot90(y,k,[0,1])
        xb.append(x); yb.append(y)
    return torch.stack(xb),torch.stack(yb)
cnts=np.bincount(Y[Y!=255],minlength=6).astype(np.float64); cnts[cnts==0]=1
w=torch.tensor(cnts.sum()/(6*cnts),dtype=torch.float32).to(dev)
lossf=nn.CrossEntropyLoss(weight=w,ignore_index=255)
BS=8; EPOCHS=30
def train_one(encoder,seed):
    torch.manual_seed(seed); random.seed(seed)
    m=smp.Unet(encoder_name=encoder,encoder_weights="imagenet",in_channels=C,classes=6).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=2e-4,weight_decay=1e-4); m.train()
    for ep in range(EPOCHS):
        random.shuffle(tiles); tot=0;nb_=0
        for i in range(0,len(tiles),BS):
            xb,yb=make_batch(tiles[i:i+BS]); xb,yb=xb.to(dev),yb.to(dev)
            opt.zero_grad(); l=lossf(m(xb),yb); l.backward(); opt.step(); tot+=float(l.item()); nb_+=1
        if ep%10==0 or ep==EPOCHS-1: print(f"  [{encoder}] epoch {ep:2d} loss {tot/max(nb_,1):.3f}")
    m.eval(); return m
ENSEMBLE=[("resnet18",0),("resnet34",1)]   # multi-encoder ensemble
models=[]
for enc,sd in ENSEMBLE:
    print("training",enc,"..."); models.append(train_one(enc,sd)); torch.cuda.empty_cache()
print("ensemble trained:",len(models),"models")"""

PRED_CODE=r"""# TTA (4 rotations + hflip) soft-vote across the ensemble, sliding window
def tta_prob(model,patch):
    acc=None
    for k in range(4):
        p=torch.softmax(model(torch.rot90(patch,k,[2,3])),1); p=torch.rot90(p,-k,[2,3])
        acc=p if acc is None else acc+p
    pf=torch.softmax(model(torch.flip(patch,[3])),1); acc=acc+torch.flip(pf,[3])
    return acc/5.0
prob=np.zeros((6,H,W),np.float32); cover=np.zeros((H,W),np.float32)
rs2=list(range(0,H-PS,PS))+[H-PS]; cs2=list(range(0,W-PS,PS))+[W-PS]
with torch.no_grad():
    for r in rs2:
        for c in cs2:
            patch=Xt[:,r:r+PS,c:c+PS].unsqueeze(0).to(dev)
            acc=None
            for m in models:
                p=tta_prob(m,patch); acc=p if acc is None else acc+p
            p=(acc/len(models))[0].cpu().numpy()
            prob[:,r:r+PS,c:c+PS]+=p; cover[r:r+PS,c:c+PS]+=1
prob/=np.maximum(cover,1e-6)
crop=np.argmax(prob,0).astype(np.uint8)
fused=np.where(mask,crop,0).astype(np.uint8)
for i,c0 in enumerate(["Other"]+CROPS): print(f"{c0:14s}{float((fused==i).sum())*0.01:9.1f} ha")"""

nt=nc=ntr=npd=0
for cell in nb["cells"]:
    s=S(cell)
    if cell["cell_type"]=="markdown" and s.startswith("# ANRF AISEHack 2.0"):
        cell["source"]=TITLE; nt+=1
    elif cell["cell_type"]=="code" and "np.stack(chans" in s:
        cell["source"]=CH_CODE; nc+=1
    elif cell["cell_type"]=="code" and "smp.Unet" in s and "train_one" not in s:
        cell["source"]=TRAIN_CODE; ntr+=1
    elif cell["cell_type"]=="code" and "argmax(prob" in s and "tta_prob" not in s:
        cell["source"]=PRED_CODE; npd+=1
    if cell["cell_type"]=="code": cell["outputs"]=[]; cell["execution_count"]=None

assert nt==1 and nc==1 and ntr==1 and npd==1, (nt,nc,ntr,npd)
json.dump(nb,open(DST,"w",encoding="utf-8"),indent=1)
print("wrote",DST,"| title",nt,"channel",nc,"train",ntr,"predict",npd)
