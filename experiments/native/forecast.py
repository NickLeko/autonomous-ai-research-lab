import csv
import json
import sys
from pathlib import Path

import numpy as np

from design import ARMS, MODELS, TASKS, sha


def orient(arm):
    return -1 if arm == "inverse" else 1


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path, stage, family):
    rr = [
        json.loads(r)
        for r in (path / f"{stage}_{family}.jsonl").read_text().splitlines()
    ]
    assert all("y" not in r for r in rr)
    return rr


def arrange(rr, task, split):
    return [
        [r for r in rr if r["task"] == task and r["split"] == split and r["arm"] == a]
        for a in ARMS
    ]


def margins(g):
    assert all([r["id"] for r in h] == [r["id"] for r in g[0]] for h in g)
    return np.array(
        [[orient(a) * (r["yes"] - r["no"]) for r in h] for a, h in zip(ARMS, g)]
    )


def predict(x, j):
    # Empirical probability of lying between the zero and planned thresholds.
    # A flip toward positive adds +1 for a positive case and -1 for a negative.
    z = x[j]
    b = z.mean()
    move = (z > b).astype(int) - (z > 0).astype(int)
    # The item label is unknown. Use other phrasings only, equally weighted.
    votes = 2 * (x > x.mean(1, keepdims=True)).astype(int) - 1
    proxy = votes[[i for i in (0, 2, 3) if i != j]].mean(0)
    p = (z > 0).mean()
    q = p + move.mean()
    return dict(
        offset=b,
        forecast=(move * proxy).mean(),
        zero=0.0,
        flip=np.mean(abs(move)),
        balance=abs(p - 0.5) - abs(q - 0.5),
        anchor=(move * (2 * (x[0] > 0).astype(int) - 1)).mean(),
        bias=abs(p - 0.5),
        shift=b - x[0].mean(),
    )


def main(path):
    rows = []
    for family in MODELS:
        rr = read(path, "cal", family)
        for task in TASKS:
            x = margins(arrange(rr, task, "cal"))
            for j, arm in enumerate(ARMS):
                rows.append(dict(model=family, task=task, arm=arm, **predict(x, j)))
    save(path / "forecast.csv", rows)
    files = ["forecast.csv", "cal_qwen.jsonl", "cal_smol.jsonl"]
    (path / "forecast.sha256").write_text(
        "".join(sha(path / f) + "  " + f + "\n" for f in files)
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
