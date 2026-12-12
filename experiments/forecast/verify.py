"""Independent checks on saved predictions. Does not run the model."""

import csv
import sys
from pathlib import Path

import numpy as np

from design import ARMS, ROOT, digest, get, offsets, tiles


def check(base, manifest):
    for line in (base / manifest).read_text().splitlines():
        sha, f = line.split()
        assert digest(base / f) == sha, f


def residual(a):
    x = np.stack([np.ones(16), np.arange(16)], 1)
    return np.concatenate(
        [v - x @ np.linalg.lstsq(x, v, rcond=None)[0] for v in a.reshape(6, 16)]
    )


def profile(y, p):
    return np.array(
        [pred[~truth].mean() for truth, pred in zip(y.T, p.transpose(1, 0, 2))]
    )


def main(path):
    check(ROOT, "lock.sha256")
    check(path, "forecast.sha256")
    a = np.load(path / "synthetic.npz")
    _, cy = get(path / "data", "cal")
    assert np.array_equal(a["truth"], np.take_along_axis(cy, tiles(), axis=1))
    f = profile(a["truth"], a["forecast"])
    forecast = list(csv.DictReader((path / "forecast.csv").open()))
    assert np.allclose(f, [float(r["predicted"]) for r in forecast])
    f = residual(f[96:])
    group = np.array([int(r["group"]) for r in forecast[96:]])
    stats = {
        (r["arm"], r["measure"]): float(r["value"])
        for r in csv.DictReader((path / "statistics.csv").open())
    }
    table = {
        (r["arm"], r["method"]): r
        for r in csv.DictReader((path / "metrics.csv").open())
        if r["fit"] == "-1"
    }
    for arm in ["short"] + ARMS:
        name = "short_familiar" if arm == "short" else "long_" + arm
        z = np.load(path / (name + ".npz"))
        y = z["truth"]
        assert np.array_equal(y, get(path / "data", name.split("_")[0])[1])
        for k in z.files:
            if k == "truth":
                continue
            p = z[k]
            correct = p == y[:, :, None]
            diff = np.abs(p.sum(1) - y.sum(1)[:, None])
            metrics = dict(
                fpr=p[~y].mean(),
                fnr=(~p[y]).mean(),
                error=(~correct).mean(),
                perfect=correct.all(1).mean(),
                mae=diff.mean(),
                exact=(diff == 0).mean(),
            )
            for m, v in metrics.items():
                assert abs(v - float(table[arm, k][m])) < 1e-10
        if arm == "short":
            continue
        start = 80 if arm == "gap" else 96
        sl = slice(start, start + 96)

        def corr(a):
            return np.corrcoef(f, residual(a[sl]))[0, 1]

        observed = profile(y, z["standard"])
        changed = profile(y, z["permute"])
        aligned = np.zeros_like(changed)
        aligned[offsets()] = changed
        v = residual(observed[sl])
        for k, r in dict(
            r=corr(observed),
            assigned=corr(aligned),
            physical=corr(changed),
            hot=v[group == 1].mean() - v[group == -1].mean(),
        ).items():
            assert abs(stats[arm, k] - r) < 1e-10, (arm, k)
    print(
        "Passed file hashes, label masks, 44 aggregate method rows, position profiles, detrended contrasts and reassignment checks."
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
