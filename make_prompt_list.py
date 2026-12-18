"""Write the prompt for every image in the dataset as one CSV.

Image names look like 00039_s1000039: prompt index 39, seed 1000039.
    python make_prompt_list.py pass1/keep.txt prompts_v2_all_meta.csv dataset_prompts.csv
The first argument can also be a folder of images instead of keep.txt.
"""
import csv
import sys
from pathlib import Path


def main(stems_src: str, meta_csv: str, out_csv: str) -> None:
    src = Path(stems_src)
    if src.is_dir():
        stems = sorted(p.stem for p in src.glob("*.png"))
    else:
        stems = [s for s in src.read_text().split() if s]
    with open(meta_csv, newline="") as f:
        meta = {int(r["prompt_index"]): r for r in csv.DictReader(f)}

    rows, missing = [], 0
    for s in stems:
        idx_str, seed_str = s.split("_s", 1)
        r = meta.get(int(idx_str))
        if r is None:
            missing += 1
            continue
        rows.append({"image": s, "prompt_index": int(idx_str), "seed": int(seed_str),
                     "object": r["object"], "category": r["category"], "scene": r["scene"],
                     "lighting": r["lighting"], "prompt": r["prompt"]})

    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} images -> {out_csv}" + (f" ({missing} without a prompt)" if missing else ""))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
