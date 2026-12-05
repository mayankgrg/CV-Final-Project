"""
Build a prompt list for the shadow dataset from templates.

    python make_prompts.py --n 1000 --out prompts_v2_1000.txt            # v2 (default)
    python make_prompts.py --version v1 --n 1000 --out prompts_1000.txt  # original list

Writes:
    <out>.txt        one prompt per line (feed to generate.py --prompts-file)
    <out>_meta.csv   prompt_index, object, category, scene, lighting, prompt

Design choices
- One main object, open hard ground, strong direct sun -> large, clear cast shadows.
- The word "shadow" is NEVER in the prompt (or the negative prompt), so the text can't tell the
  model where/whether to draw one. Lighting phrases say the sun is strong; that hints shadows
  exist, not where they are.
- Every prompt is a unique (object, scene, lighting) combination, sampled with a fixed seed.

v1 -> v2 (after the 40-image pilot, see pilot_review.csv: 16 clear / 13 weak / 11 none)
- lighting: dropped golden hour and "from behind the camera" (sun in frame -> silhouettes)
- scenes:   dropped lawn, dry grass, parking lot, beach, asphalt road (shadows lost or weak);
            added white concrete floor, sidewalk, rooftop, tennis court (plain hard surfaces)
- objects:  dropped ones often missing/tiny (jogger, stool, suitcase, traffic cone, street lamp,
            lone tree, man walking) and animals with face artifacts (goat, sheep, camel, duck, chicken)
- optional --framing ("full view, wide shot") and a negative prompt: both OFF by default, because
  a 4-image local test with them on lost objects and flattened the light
"""

from __future__ import annotations

import argparse
import csv
import itertools
import random
from pathlib import Path

V1 = dict(
    objects={
        "dog": "animal", "cat": "animal", "horse": "animal", "cow": "animal", "sheep": "animal",
        "goat": "animal", "deer": "animal", "camel": "animal", "duck": "animal", "chicken": "animal",
        "man walking": "person", "woman standing": "person", "child playing": "person",
        "person riding a bicycle": "person", "jogger": "person",
        "red car": "vehicle", "pickup truck": "vehicle", "motorcycle": "vehicle", "bicycle": "vehicle",
        "scooter": "vehicle", "tractor": "vehicle", "vintage van": "vehicle",
        "wooden chair": "furniture", "park bench": "furniture", "armchair": "furniture",
        "small table": "furniture", "stool": "furniture", "lounge chair": "furniture",
        "fire hydrant": "object", "street lamp": "object", "mailbox": "object", "traffic cone": "object",
        "beach umbrella": "object", "trash can": "object", "potted plant": "object", "suitcase": "object",
        "wooden crate": "object", "barrel": "object", "basketball": "object", "lone tree": "object",
    },
    scenes=[
        "on a sandy beach", "on a green lawn", "on an empty concrete plaza", "on a wooden deck",
        "in an empty parking lot", "on a snowy field", "on a white tiled floor", "in a desert",
        "on an empty asphalt road", "on stone pavement", "on a dirt path", "on a dry grass field",
    ],
    lighting=[
        "low afternoon sun", "harsh midday sunlight", "golden hour sunlight from the left",
        "golden hour sunlight from the right", "bright sunlight from behind the camera",
        "strong sunlight, clear sky",
    ],
    template="a photo of a {object} {scene}, {lighting}, high detail",
    negative="",
)

V2 = dict(
    objects={
        # animals (the ones without face artifacts in the pilot)
        "dog": "animal", "cat": "animal", "horse": "animal", "cow": "animal", "deer": "animal",
        # people
        "woman standing": "person", "man standing": "person", "child playing": "person",
        "person riding a bicycle": "person",
        # vehicles
        "red car": "vehicle", "pickup truck": "vehicle", "motorcycle": "vehicle", "bicycle": "vehicle",
        "scooter": "vehicle", "tractor": "vehicle", "vintage van": "vehicle",
        # furniture
        "wooden chair": "furniture", "park bench": "furniture", "armchair": "furniture",
        "small round table": "furniture", "lounge chair": "furniture", "picnic table": "furniture",
        # objects
        "fire hydrant": "object", "mailbox": "object", "trash can": "object", "potted plant": "object",
        "wooden crate": "object", "barrel": "object", "basketball": "object", "beach ball": "object",
        "metal bucket": "object", "watering can": "object", "garden gnome": "object",
    },
    scenes=[
        "on stone pavement", "on an empty concrete plaza", "in a desert", "on a dirt path",
        "on a wooden deck", "on a snowy field", "on a white concrete floor", "on a sidewalk",
        "on a flat rooftop", "on an empty tennis court",
    ],
    lighting=[
        "strong sunlight, clear sky",
        "harsh midday sunlight",
        "bright afternoon sunlight from the side",
        "hard direct sunlight, sunny day",
    ],
    template="a photo of a {object} {scene}, {lighting}, high detail",
    # Optional extras. A 4-image local test with both on looked WORSE (objects lost in "wide shot",
    # flat light), so they are off by default; compare on the HPC pilot before using.
    framing=", full view, wide shot",   # added before ", high detail" with --framing
    negative="close-up, cropped, sunset, silhouette, backlit, sun in frame, lens flare, blurry",
)

VERSIONS = {"v1": V1, "v2": V2}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", choices=list(VERSIONS), default="v2")
    p.add_argument("--n", type=int, default=1000, help="number of prompts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default=None, help="default: prompts_<version>_<n>.txt")
    p.add_argument("--framing", action="store_true", help='v2 only: add "full view, wide shot"')
    args = p.parse_args()

    v = VERSIONS[args.version]
    objects, template = v["objects"], v["template"]
    if args.framing:
        template = template.replace(", high detail", v["framing"] + ", high detail")
    combos = list(itertools.product(objects, v["scenes"], v["lighting"]))
    if args.n > len(combos):
        raise SystemExit(f"only {len(combos)} unique combinations; ask for fewer or add words")

    rng = random.Random(args.seed)
    picked = rng.sample(combos, args.n)

    out = Path(args.out or f"prompts_{args.version}_{args.n}.txt")
    meta = out.with_name(out.stem + "_meta.csv")
    prompts = [template.format(object=o, scene=s, lighting=l) for o, s, l in picked]
    out.write_text("\n".join(prompts) + "\n")
    with meta.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt_index", "object", "category", "scene", "lighting", "prompt"])
        for i, ((o, s, l), pr) in enumerate(zip(picked, prompts)):
            w.writerow([i, o, objects[o], s, l, pr])

    cats = {}
    for o, _, _ in picked:
        cats[objects[o]] = cats.get(objects[o], 0) + 1
    print(f"[{args.version}] {args.n} prompts (from {len(combos)} combinations) -> {out}, {meta}")
    print("per category:", dict(sorted(cats.items())))
    if v["negative"]:
        print(f'optional (test first): --negative-prompt "{v["negative"]}"')


if __name__ == "__main__":
    main()
