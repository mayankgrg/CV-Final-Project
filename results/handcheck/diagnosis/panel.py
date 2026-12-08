import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
S = Path("/private/tmp/claude-501/s/041342516271/scratchpad")
stems = sorted(z.stem for z in (S/"silt").glob("*.npz"))
T = 256
def tile(stem):
    d = np.load(S/"silt"/f"{stem}.npz"); g = d["glob"].astype(float); t = d["tta"].astype(float)
    im = Image.open(f"images/pilot_v2f/images/{stem}.png").convert("RGB").resize((512,512))
    O = np.asarray(Image.open(f"labels/obj_pilot_v2f/masks/{stem}.png").convert("L").resize((512,512), Image.NEAREST)) > 127
    M = t > .7; Mg = g > .7
    a = np.asarray(im).astype(float)
    def paint(mask, col, alpha=.55):
        b = a.copy(); b[mask] = b[mask]*(1-alpha) + np.array(col)*alpha; return b
    cat = a.copy()
    for m, c in [(M & ~O & Mg, (37,125,224)), (M & ~O & ~Mg, (242,166,0)), (M & O, (230,40,40))]:
        cat[m] = cat[m]*.45 + np.array(c)*.55
    cols = [a, cat, paint(Mg & ~O, (37,125,224))]
    return [Image.fromarray(c.astype(np.uint8)).resize((T,T)) for c in cols]
for page in range(4):
    ss = stems[page*10:(page+1)*10]
    W = Image.new("RGB", (3*T+40, len(ss)*T+20), "white"); dr = ImageDraw.Draw(W)
    dr.text((40,4), "image | current: blue=kept by both, YELLOW=crop-only, RED=on object | global-only, object removed", fill="black")
    for r, s in enumerate(ss):
        dr.text((2, 20+r*T+T//2), str(page*10+r+1), fill="black")
        for c, t in enumerate(tile(s)): W.paste(t, (40+c*T, 20+r*T))
    W.save(S/f"diag_{page}.png")
