"""Where are the classification errors? Independent replay using saved weights."""

import csv
import sys
from pathlib import Path

import numpy as np
from data import ROOT, read
from heads import center, detect

cache, dest = map(Path, sys.argv[1:3])
weights = np.load(dest / "heads.npz")
preds = list(csv.DictReader((dest / "predictions.csv").open()))
rows = read(ROOT / "confirm.jsonl")
ix = np.array([i for i, r in enumerate(rows) if r["variant"] == "pad"])
truth = np.array([[t == rows[i]["target"] for t in rows[i]["items"]] for i in ix])
out = []
for key in ["raw", "scores"]:
    s = center(np.load(cache / "confirm.npz")[key][ix])
    for i in range(5):
        name = f"{key}_1152_{i}"
        w = weights[name]
        slots, soft = detect(s, (w[:-1], w[-1]))
        assert np.array_equal(slots.sum(1), [int(preds[j][name]) for j in ix])
        for label, sl in [("far", slice(0, 24)), ("near", slice(24, 48))]:
            t = truth[:, sl]
            p = slots[:, sl]
            out.append(
                [name, label, (p & ~t).sum(), (~t).sum(), (~p & t).sum(), t.sum()]
            )
    for label in ["far", "near"]:
        fp, neg, fn, pos = np.array(
            [r[2:] for r in out if r[0].startswith(key) and r[1] == label]
        ).sum(0)
        print(key, label, fp, neg, fn, pos, fp / neg, fn / pos)
with (dest / "distance.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "model",
            "region",
            "false_positive",
            "negatives",
            "false_negative",
            "positives",
        ]
    )
    w.writerows(out)
