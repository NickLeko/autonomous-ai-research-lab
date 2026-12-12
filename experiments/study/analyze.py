"""Recompute all grouped statistics and paired case-bootstrap CIs from predictions."""

import csv
import sys
from pathlib import Path

import numpy as np


def analyze(folder):
    with (folder / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    y = np.array([int(r["y"]) for r in rows])
    var = np.array([r["variant"] for r in rows])
    assert len(rows) == 6900
    pred = {k: np.array([int(r[k]) for r in rows]) for k in list(rows[0])[5:]}
    groups = {k: (var == k) for k in dict.fromkeys(var)}
    groups.update(
        extrapolated=(var == "double") & (y > 6), within=(var == "double") & (y <= 6)
    )
    methods = {"direct": ["direct"], "free": ["free"]}
    for k in list(pred)[2:]:
        typ, n, i, *s = k.split("_")
        tag = f"{typ}_{n}" + ("_soft" if s else "")
        methods.setdefault(tag, []).append(k)
    stats = []
    for tag, keys in methods.items():
        assert len(keys) == (1 if tag in ("direct", "free") else 5)
        for name, ix in groups.items():
            p = np.stack([pred[k][ix] for k in keys])
            diff = p - y[ix]
            acc = (diff == 0).mean(1)
            stats.append(
                [
                    tag,
                    name,
                    ix.sum(),
                    acc.mean(),
                    *([np.nan] * 5 if len(acc) == 1 else list(acc)),
                    np.mean(abs(diff)) if tag != "free" else "",
                    np.mean(p) if tag != "free" else "",
                ]
            )
    with (folder / "metrics.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "variant",
                "cases",
                "accuracy",
                "seed0",
                "seed1",
                "seed2",
                "seed3",
                "seed4",
                "mae",
                "mean_prediction",
            ]
        )
        w.writerows(stats)
    rng = np.random.default_rng(49012)
    ci = []
    for a, b in [
        ("raw_1152", "scores_1152"),
        ("raw_1152", "direct"),
        ("raw_1152", "raw_1152_soft"),
        ("raw_1152", "raw_24"),
        ("raw_1152", "broken_1152"),
    ]:
        for name, ix in groups.items():

            def correct(tag):
                return np.stack([pred[k][ix] == y[ix] for k in methods[tag]]).astype(
                    float
                )

            diff = correct(a) - correct(b)
            d = diff.mean(0)
            bs = np.concatenate(
                [d[rng.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(20)]
            )
            ci.append(
                [a, b, name, d.mean(), *np.quantile(bs, [0.025, 0.975]), *diff.mean(1)]
            )
    with (folder / "contrasts.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "reference",
                "variant",
                "delta",
                "lo",
                "hi",
                "seed0",
                "seed1",
                "seed2",
                "seed3",
                "seed4",
            ]
        )
        w.writerows(ci)
    print(" " * 19, " ".join("%6s" % n[:6] for n in groups))
    for k in methods:
        print(f"{k:19}", " ".join(f"{r[3] * 100:6.1f}" for r in stats if r[0] == k))
    print("Primary contrast", ci[list(groups).index("pad")])


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
