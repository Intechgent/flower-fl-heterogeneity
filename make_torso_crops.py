"""Cut 32x32 crops (ball / robot / goalpost / background) from TORSO-21.

Train: the 10 recordings with the most images become clients 0-9.
Test:  every image in TORSO's own test split (one shared test set, like CIFAR).
Output: ~/.cache/fl-heterogeneity/torso_train.pt and torso_test.pt
"""
import collections
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path("TORSO_21_dataset/data/reality")
CACHE = Path.home() / ".cache" / "fl-heterogeneity"
CLASSES = ["ball", "robot", "goalpost", "background"]
NUM_CLIENTS = 10
SIZE = 32          # crop size fed to the CNN, same as CIFAR
MIN_SIDE = 10      # skip objects smaller than this many pixels


def load_annotations(split):
    """Read annotations.yaml once, then use a pickle copy (fast)."""
    pkl = CACHE / f"torso_{split}_annotations.pkl"
    if pkl.exists():
        return pickle.load(open(pkl, "rb"))
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    data = yaml.load(open(ROOT / split / "annotations.yaml"), Loader=loader)
    CACHE.mkdir(parents=True, exist_ok=True)
    pickle.dump(data, open(pkl, "wb"))
    return data


def box_of(ann):
    """Bounding box (x0, y0, x1, y1) around all points of an annotation."""
    pts = np.array(ann["vector"], dtype=float).reshape(-1, 2)
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def square_crop(img, box):
    """Square crop around the box centre (10% margin), resized to SIZE x SIZE.
    A square keeps the shape: balls stay round, robots stay tall."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * 1.1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    crop = img.crop((int(cx - side / 2), int(cy - side / 2),
                     int(cx + side / 2), int(cy + side / 2)))
    return np.asarray(crop.resize((SIZE, SIZE)), dtype=np.uint8)


def overlaps(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def background_crop(img, boxes, rng):
    """One random square patch that touches no annotated object."""
    w, h = img.size
    for _ in range(20):
        side = rng.randint(32, 96)
        x, y = rng.randint(0, w - side), rng.randint(0, h - side)
        cand = (x, y, x + side, y + side)
        if not any(overlaps(cand, b) for b in boxes):
            return square_crop(img, cand)
    return None


def crops_from_image(path, anns, rng):
    """All object crops plus one background crop from one image."""
    if os.name == "nt":   # Windows can't store ':' in file names, so the zip saved them with '_'
        path = path.with_name(path.name.replace(":", "_"))
    if not path.exists():
        print(f"Skipping missing image {path.name}")
        return []    
    img = Image.open(path).convert("RGB")
    out, boxes = [], []
    for a in anns or []:
        if not a.get("in_image") or a.get("vector") is None:
            continue
        box = box_of(a)
        if a["type"] in ("ball", "robot", "goalpost", "obstacle"):
            boxes.append(box)
        if a["type"] in CLASSES and min(box[2] - box[0], box[3] - box[1]) >= MIN_SIDE:
            out.append((square_crop(img, box), CLASSES.index(a["type"])))
    bg = background_crop(img, boxes, rng)
    if bg is not None:
        out.append((bg, CLASSES.index("background")))
    return out


def build(split, recordings=None):
    data = load_annotations(split)
    rng = random.Random(0)
    xs, ys, clients = [], [], []
    for fname, info in data["images"].items():
        rec = fname.split("-")[0]
        if recordings is not None and rec not in recordings:
            continue
        cid = recordings.index(rec) if recordings is not None else -1
        for crop, label in crops_from_image(ROOT / split / "images" / fname,
                                            info.get("annotations"), rng):
            xs.append(crop)
            ys.append(label)
            clients.append(cid)
    x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).contiguous()
    return x, torch.tensor(ys), torch.tensor(clients)


def print_table(y, clients, recordings):
    print(f"{'client':>6} {'rec':>5} " + " ".join(f"{c:>10}" for c in CLASSES) + "  total")
    for cid, rec in enumerate(recordings):
        c = torch.bincount(y[clients == cid], minlength=len(CLASSES)).tolist()
        print(f"{cid:>6} {rec:>5} " + " ".join(f"{n:>10}" for n in c) + f"  {sum(c):>5}")


if __name__ == "__main__":
    t = time.time()
    train_ann = load_annotations("train")
    per_rec = collections.Counter(f.split("-")[0] for f in train_ann["images"])
    recordings = [rec for rec, _ in per_rec.most_common(NUM_CLIENTS)]
    print("Clients = recordings", recordings)

    x, y, clients = build("train", recordings)
    torch.save({"x": x, "y": y, "client": clients, "recordings": recordings,
                "classes": CLASSES}, CACHE / "torso_train.pt")
    print(f"\nTrain: {len(y)} crops")
    print_table(y, clients, recordings)

    x, y, _ = build("test")
    torch.save({"x": x, "y": y, "classes": CLASSES}, CACHE / "torso_test.pt")
    print(f"\nTest: {len(y)} crops, per class {torch.bincount(y, minlength=4).tolist()}")
    print(f"Done in {time.time() - t:.0f} s")