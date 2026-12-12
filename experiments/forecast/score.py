"""Locked primary statistics. All positions indexed by distance, nearest first."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from design import ARMS, N, digest, offsets


def csvout(path, rows):
    with path.open("w") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def rate(y, p):
    return ((~y)[..., None] & p).sum(0) / (~y).sum(0)[:, None]


def profile(path):
    a = np.load(path / "synthetic.npz")
    full = rate(a["truth"], a["forecast"])
    mean = rate(a["truth"], a["meanonly"])
    return full, mean


def detrend(a):
    x = np.arange(16) - 7.5
    v = a.reshape(*a.shape[:-1], 6, 16)
    return (
        v - v.mean(-1, keepdims=True) - x * (v * x).sum(-1, keepdims=True) / (x @ x)
    ).reshape(a.shape)


def corr(a, b):
    u = a - a.mean(-1, keepdims=True)
    v = b - b.mean(-1, keepdims=True)
    return (u * v).sum(-1) / np.maximum(
        1e-20, np.sqrt((u * u).sum(-1) * (v * v).sum(-1))
    )


def hotmask(f):
    order = np.argsort(detrend(f).reshape(6, 16), axis=-1, kind="stable")
    rank = order.argsort(axis=-1).ravel()
    return (rank >= 12).astype(int) - (rank < 4)


def freeze(path):
    full, mean = profile(path)
    hot = hotmask(full[96:].mean(1))
    rows = []
    for i in range(192):
        r = dict(
            distance=i + 6,
            predicted=full[i].mean(),
            meanonly=mean[i].mean(),
            group=hot[i - 96] if i >= 96 else "",
            assigned=offsets()[i] + 6,
        )
        for j, v in enumerate(full[i]):
            r["fit" + str(j)] = v
        rows.append(r)
    csvout(path / "forecast.csv", rows)
    files = [
        "forecast.csv",
        "synthetic.npz",
        "means.npz",
        "forecast_cost.json",
        "data/cal.jsonl",
        "data/short.jsonl",
        "data/long.jsonl",
    ]
    (path / "forecast.sha256").write_text(
        "".join(digest(path / f) + "  " + f + "\n" for f in files)
    )


def measures(f, g, a, b, perm):
    u = detrend(f)
    v = detrend(a)
    s = detrend(b[..., np.argsort(perm)])
    t = detrend(b)
    shifted = detrend(np.roll(f.reshape(6, 16), 8, axis=-1).ravel())
    r = corr(u, v)
    mask = hotmask(f)
    return dict(
        r=r,
        hot=(v * mask).sum(-1) / 24,
        hot_raw=(a * mask).sum(-1) / 24,
        assigned=corr(u, s),
        physical=corr(u, t),
        advantage=corr(u, s) - corr(u, t),
        shifted=corr(shifted, v),
        over_shift=r - corr(shifted, v),
        mean_r=corr(detrend(g), v),
        over_mean=r - corr(detrend(g), v),
        raw_r=corr(f, a),
        mae=abs(f - a).mean(-1),
        bias=(f - a).mean(-1),
        mean_mae=abs(g - a).mean(-1),
        forecast_sd=np.zeros_like(r) + u.std(),
        actual_sd=v.std(-1),
    )


def bootstrap(y):
    rng = np.random.default_rng(370103)
    cnt = y.sum(1)
    z = np.zeros((4000, N), dtype="f")
    for n in np.unique(cnt):
        idx = np.flatnonzero(cnt == n)
        z[:, idx] = rng.multinomial(len(idx), np.ones(len(idx)) / len(idx), size=len(z))
    return z


def run(path):
    full, mean = profile(path)
    stats = []
    dep = []
    position = []
    metrics = []
    for arm in ["short"] + ARMS:
        a = np.load(
            path / ("short_familiar.npz" if arm == "short" else "long_" + arm + ".npz")
        )
        y = a["truth"]
        for key in a.files:
            if key == "truth":
                continue
            p = a[key]
            tp = (y[..., None] & p).sum((0, 1))
            fp = ((~y)[..., None] & p).sum((0, 1))
            diff = p.sum(1) - y.sum(1)[:, None]
            res = dict(
                fpr=fp / (~y).sum(),
                fnr=1 - tp / y.sum(),
                error=(fp + y.sum() - tp) / y.size,
                exact=(diff == 0).mean(0),
                perfect=(p == y[..., None]).all(1).mean(0),
                mae=abs(diff).mean(0),
                bias=diff.mean(0),
            )
            for j in range(-1, 5):
                metrics.append(
                    dict(
                        arm=arm,
                        method=key,
                        fit=j,
                        **{k: x[j] if j >= 0 else x.mean() for k, x in res.items()},
                    )
                )
        if arm == "short":
            continue
        delta = 16 if arm == "gap" else 0
        ix = np.arange(96, 192) - delta
        perm = offsets()[ix] - ix.min()
        assert np.array_equal(np.sort(perm), np.arange(96))
        f, g = full[96:], mean[96:]
        pre = rate(y, a["pre"]).mean(1)
        base = rate(y, a["standard"])
        reass = rate(y, a["permute"])
        for i in range(192):
            d = i + delta
            position.append(
                dict(
                    arm=arm,
                    distance=d + 6,
                    assigned_distance=offsets()[i] + 6,
                    observed=base[i].mean(),
                    reassigned=reass[i].mean(),
                    pre=pre[i],
                    forecast=full[d].mean() if d < 192 else "",
                    meanonly=mean[d].mean() if d < 192 else "",
                )
            )
        observed = base[ix]
        swapped = reass[ix]
        for j in range(5):
            dep.append(
                dict(
                    arm=arm,
                    fit=j,
                    **measures(f[:, j], g[:, j], observed[:, j], swapped[:, j], perm),
                )
            )
        f, g = f.mean(1), g.mean(1)
        m = measures(f, g, observed.mean(1), swapped.mean(1), perm)
        weights = bootstrap(y)
        neg = (~y[:, ix]).astype("f")
        den = weights @ neg

        def boot(k):
            return (weights @ (neg * a[k][:, ix].mean(-1, dtype="f"))) / den

        bs = measures(f, g, boot("standard"), boot("permute"), perm)
        for k, v in m.items():
            lo, hi = np.quantile(bs[k], [0.025, 0.975])
            stats.append(dict(arm=arm, measure=k, value=v, lo=lo, hi=hi))
    for filename, rows in [
        ("statistics", stats),
        ("by_detector", dep),
        ("positions", position),
        ("metrics", metrics),
    ]:
        csvout(path / (filename + ".csv"), rows)
    r = {d["measure"]: d for d in stats if d["arm"] == "familiar"}
    checks = {
        k: bool(r[k]["value"] >= threshold and r[k]["lo"] > 0)
        for k, threshold in [
            ("r", 0.50),
            ("hot", 0.02),
            ("advantage", 0.25),
            ("over_shift", 0),
            ("assigned", 0.50),
        ]
    }
    (path / "decision.json").write_text(json.dumps(checks, indent=2))
    print(checks)


if __name__ == "__main__":
    (freeze if sys.argv[1] == "freeze" else run)(Path(sys.argv[2]))
