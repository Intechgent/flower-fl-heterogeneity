"""Step 5a: what is in TORSO-21? Object counts per recording."""
import collections
import pickle
import time
from pathlib import Path

import yaml

ANN = Path("TORSO_21_dataset/data/reality/train/annotations.yaml")
CACHE = Path.home() / ".cache" / "fl-heterogeneity" / "torso_train_annotations.pkl"

t = time.time()
if CACHE.exists():
    data = pickle.load(open(CACHE, "rb"))
else:
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)   # C version is much faster
    data = yaml.load(open(ANN), Loader=loader)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(data, open(CACHE, "wb"))
print(f"Loaded {len(data['images'])} images in {time.time() - t:.0f} s")

counts = collections.defaultdict(collections.Counter)
for fname, img in data["images"].items():
    rec = fname.split("-")[0]            # recording ID = number before the first '-'
    counts[rec]["images"] += 1
    for a in img.get("annotations") or []:
        if a.get("in_image"):
            counts[rec][a["type"]] += 1

types = ["ball", "robot", "goalpost"]
print(f"\n{'rec':>6} {'images':>7} " + " ".join(f"{t:>9}" for t in types))
top = sorted(counts.items(), key=lambda kv: -kv[1]["images"])[:12]
for rec, c in top:
    print(f"{rec:>6} {c['images']:>7} " + " ".join(f"{c[t]:>9}" for t in types))

all_types = collections.Counter()
for c in counts.values():
    all_types.update(c)
print("\nAll object types in the dataset:", dict(all_types))