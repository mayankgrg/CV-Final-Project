"""Build the human rating page for the 50 test images.

Usage: python prepare.py <folder where human50.tar.gz was unpacked>
Writes rate.html (from rate_template.html, 2 annotators) + overlay pictures next to this script. Open rate.html in a browser.
"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

H = Path(__file__).parent
root = Path(sys.argv[1])
stems = H.joinpath("stems.txt").read_text().split()
pics = H / "pics"; pics.mkdir(exist_ok=True)


def find(*cands):
    for c in cands:
        if c.exists():
            return c
    raise FileNotFoundError(cands[0])


def overlay(img, mask, rgb):
    m = (np.asarray(Image.open(mask).convert("L").resize(img.size)) > 127)[..., None]
    a = np.asarray(img, dtype=np.float32)
    grey = a.mean(axis=2, keepdims=True) * 0.55 + 90          # faded photo so the colour stands out
    out = np.where(m, grey * 0.35 + np.array(rgb) * 0.65, grey)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


for s in stems:
    img = Image.open(find(root / "pass1/images" / f"{s}.png")).convert("RGB")
    sh = find(root / "pass1/labels_v2/shadow/masks" / f"{s}.png", root / "pass1/labels_v2/shadow" / f"{s}.png")
    ca = find(root / "pass1/labels_v2/cast/masks" / f"{s}.png", root / "pass1/labels_v2/cast" / f"{s}.png")
    img.resize((384, 384)).save(pics / f"{s}_img.jpg", quality=90)
    overlay(img, sh, (40, 120, 214)).resize((384, 384)).save(pics / f"{s}_shadow.jpg", quality=90)
    overlay(img, ca, (240, 170, 0)).resize((384, 384)).save(pics / f"{s}_cast.jpg", quality=90)

html = (H / "rate_template.html").read_text()
(H / "rate.html").write_text(html.replace("__STEMS__", json.dumps(stems)))
print(f"{len(stems)} images -> {H / 'rate.html'}")
