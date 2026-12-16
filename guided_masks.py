"""Generate the selected dataset's cast-shadow targets from cached SSISv2 pairs."""
from collections import Counter
import csv
import gzip
import random
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_1000/pass1"
LABELS = DATA / "labels_v2"
GUIDED = LABELS / "cast_guided"
MANIFEST = LABELS / "cast_guided.csv"


def sample():
    with gzip.open(ROOT / "results/per_image_v3/prior.csv.gz", "rt") as f:
        stems = sorted({r["stem"] for r in csv.DictReader(f)})
    rng = random.Random(42)
    rng.shuffle(stems)
    prompts = {}
    for stem in stems:
        prompts.setdefault(stem.split("_s")[0], stem)
    return rng.sample(sorted(prompts.values()), 50)


def read_mask(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 127


def guided_union(seed, general, baseline, status):
    """Expand SSIS by the single 8-connected SILT region with most shared pixels."""
    if seed.shape != general.shape or seed.shape != baseline.shape:
        raise ValueError("Inconsistent mask sizes")
    if status != "matched" or not seed.any():
        return baseline, "fallback"
    labels, count = ndimage.label(general, structure=np.ones((3, 3), dtype=bool))
    hits = np.bincount(labels[seed], minlength=count + 1)
    hits[0] = 0
    if not hits.any():
        return seed, "seed_only"
    # argmax resolves ties in component scan order.
    return seed | (labels == hits.argmax()), "guided"


def save_mask(mask, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        Image.fromarray(mask.astype(np.uint8) * 255).save(temp, format="PNG")
    Path(temp.name).replace(path)


def build():
    cache = DATA / "ssis_cache"
    stems = sorted((DATA / "keep.txt").read_text().split())
    if len(stems) != 1000 or set(stems) != {p.stem for p in (DATA / "images").glob("*.png")}:
        raise ValueError("Expected exactly 1,000 selected images matching keep.txt")
    missing = [stem for stem in stems if not (cache / f"{stem}.json").exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} records. Run instance_shadow_detect.py --all first.")
    GUIDED.mkdir(exist_ok=True)
    rows = []
    for stem in stems:
        record = json.loads((cache / f"{stem}.json").read_text())
        if record["stem"] != stem:
            raise ValueError(f"Mismatched inference record for {stem}")
        name = f"{stem}.png"
        obj = read_mask(LABELS / "object/masks" / name)
        general = read_mask(LABELS / "shadow/masks" / name)
        baseline = read_mask(LABELS / "cast" / name)
        seed = read_mask(cache / "cast" / name)
        mask, method = guided_union(seed, general, baseline, record["status"])
        if mask.shape != (512, 512) or np.any(mask & obj) or not obj.any():
            raise ValueError(f"Invalid cast or object mask for {stem}")
        save_mask(mask, GUIDED / name)
        rows.append(dict(name=stem, method=method, status=record["status"],
                         pairs=record["pairs"], object_iou=record["iou"],
                         object_fraction=obj.mean(), shadow_fraction=general.mean(),
                         cast_score=mask.sum() / obj.sum(), seed_pixels=int(seed.sum()),
                         cast_pixels=int(mask.sum()),
                         sha256=hashlib.sha256((GUIDED / name).read_bytes()).hexdigest()))
    with NamedTemporaryFile(mode="w", dir=LABELS, suffix=".tmp", newline="", delete=False) as temp:
        writer = csv.DictWriter(temp, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    Path(temp.name).replace(MANIFEST)
    print(GUIDED, Counter(row["method"] for row in rows))


if __name__ == "__main__":
    build()
