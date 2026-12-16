"""Build an offline comparison page using the saved masks, without inference."""
import base64
import csv
import json
from pathlib import Path
import random

from guided_masks import guided_union, read_mask, sample, save_mask

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_1000"
PILOT = ROOT / "results/ssis_pilot"


def fuse(row, folders):
    """Use the largest pixel overlap, with scan order breaking component ties."""
    filename = row["stem"] + ".png"
    seed = read_mask(folders["instance"] / filename)
    general = read_mask(folders["general"] / filename)
    baseline = read_mask(folders["baseline"] / filename)
    component, method = guided_union(seed, general, baseline, row["status"])
    row["fallback"] = method == "fallback"
    union = baseline if row["fallback"] else seed | general
    save_mask(component, folders["component"] / filename)
    save_mask(union, folders["union"] / filename)


def build():
    with (DATA / "dataset_prompts.csv").open(newline="") as f:
        prompts = {row["image"]: row["prompt"] for row in csv.DictReader(f)}
    labels = DATA / "pass1/labels_v2"
    PILOT.mkdir(parents=True, exist_ok=True)
    cache = DATA / "pass1/ssis_cache"
    source = cache if all((cache / f"{s}.json").exists() for s in sample()) else PILOT
    folders = {
        "image": DATA / "pass1/images",
        "general": labels / "shadow/masks",
        "tracer": labels / "object/masks",
        "baseline": labels / "cast",
        "instance": source / "cast",
        "object": source / "object",
        "raw": source / "raw",
        "component": PILOT / "component",
        "union": PILOT / "union",
    }
    records = [json.loads((source / f"{s}.json").read_text()) for s in sorted(sample())]
    random.Random(64).shuffle(records)
    sides = [True, False] * 25
    random.Random(21).shuffle(sides)
    for key in ("component", "union"):
        folders[key].mkdir(exist_ok=True)
    for row, swap in zip(records, sides):
        fuse(row, folders)
        stem = row["stem"]
        row["prompt"] = prompts[stem]
        row["swap"] = swap
        for name, folder in folders.items():
            data = (folder / f"{stem}.png").read_bytes()
            row[name] = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    template = (ROOT / "mask_review.html").read_text()
    output = PILOT / "review.html"
    temp = output.with_suffix(".tmp")
    temp.write_text(template.replace("/* PILOT_DATA */[]", json.dumps(records).replace("</", "<\\/")))
    temp.replace(output)
    print(output)


if __name__ == "__main__":
    build()
