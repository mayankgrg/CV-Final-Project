import numpy as np
from pathlib import Path
from PIL import Image
S = Path("/private/tmp/claude-501/s/041342516271/scratchpad")
def auc(score, y):
    y = y.ravel(); s = score.ravel()
    if y.all() or not y.any(): return np.nan
    r = s.argsort().argsort().astype(float) + 1
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1*(n1+1)/2) / (n1*n0)
rows = []
for z in sorted((S/"silt").glob("*.npz")):
    d = np.load(z); g = d["glob"].astype(float); t = d["tta"].astype(float)
    img = np.asarray(Image.open(f"images/pilot_v2f/images/{z.stem}.png").convert("RGB").resize((512,512))).astype(float)/255
    Y = 0.299*img[...,0]+0.587*img[...,1]+0.114*img[...,2]
    O = np.asarray(Image.open(f"labels/obj_pilot_v2f/masks/{z.stem}.png").convert("L").resize((512,512), Image.NEAREST)) > 127
    M = t > 0.7; Mg = g > 0.7
    if M.sum() < 50: continue
    rows.append(dict(
        area=M.mean(), area_glob=Mg.mean(),
        crop_only=(M & ~Mg).sum()/M.sum(),              # share of mask added only by the 2x2 crops
        border=((t>0.7)&(t<0.9)).sum()/M.sum(),          # share of mask with prob 0.7-0.9
        on_object=(M & O).sum()/M.sum(),                 # share of mask lying on the object
        auc_dark=auc(-Y, M),                              # how well "darkness" alone predicts the mask
        dark_cov=(M & (Y < np.quantile(Y, 0.2))).sum()/max(1,(Y < np.quantile(Y,0.2)).sum()),  # share of darkest 20% marked shadow
    ))
import statistics as st
print(f"{len(rows)} images with a mask")
for k in rows[0]:
    v = [r[k] for r in rows]
    print(f"{k:10s} median {np.median(v):.3f}  IQR [{np.quantile(v,.25):.3f}, {np.quantile(v,.75):.3f}]")
