import sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from PIL import Image
sys.path.insert(0, ".")
import shadow_detect as sd
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
dev = "mps"
net = sd.load_model("weights/silt_pvt_b5_sbu.pth", dev, False)
for f in sorted(Path(sys.argv[1]).glob("*.png")):
    img = Image.open(f).convert("RGB")
    x = torch.from_numpy(np.asarray(img.resize((512,512), Image.BILINEAR))).float().div(255).permute(2,0,1)[None].to(dev)
    with torch.no_grad():
        g = net(x)[0,0].float().cpu().numpy()
    tta = sd.predict(net, img, dev)
    np.savez_compressed(out / f"{f.stem}.npz", glob=g.astype(np.float16), tta=tta.astype(np.float16))
    print(f.stem, flush=True)
