# Source from either probe job after activating the environment and entering code/.
# LABELS supplies the four general labels. CAST_DIR overrides the guided target.
L=${LABELS:-$BASE/pass1/labels_v2}
GUIDED="$BASE/code/dataset_1000/pass1/labels_v2/cast_guided"
CAST_DIR=${CAST_DIR:-$GUIDED}
TAG=${TAG:-_guided}
if [[ "$CAST_DIR" == "$GUIDED" ]]; then
    python - "$GUIDED" "$BASE/pass2/activations" <<'PY'
import csv
import hashlib
from pathlib import Path
import sys

masks, activations = map(Path, sys.argv[1:])
with masks.with_suffix(".csv").open() as f:
    hashes = {row["name"]: row["sha256"] for row in csv.DictReader(f)}
if len(hashes) != 1000 or set(hashes) != {p.stem for p in activations.glob("*.pt")}:
    raise SystemExit("Expected the 1,000 guided mask IDs to match pass2/activations exactly.")
for stem, digest in hashes.items():
    if hashlib.sha256((masks / f"{stem}.png").read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Guided mask failed verification: {stem}")
PY
fi
PROBE_LABELS=("shadow=$L/shadow" "cast=$CAST_DIR" "object=$L/object" "dark=$L/dark" "dark_ns=$L/dark_nonshadow")
echo "labels: $L | cast: $CAST_DIR | tag: $TAG"
