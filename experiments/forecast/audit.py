"""Post-hoc sensitivity analysis. Oracle bounds are never deployable scores."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from design import N, get
from score import csvout
from verify import check


def main(path):
    check(path, "calibration.sha256")
    const = np.array(json.loads((path / "constants.json").read_text()))
    assert np.array_equal(const, np.load(path / "short_deltas.npy").mean(0))
    ref = {
        (r["arm"], r["method"], int(r["fit"])): r
        for r in csv.DictReader((path / "metrics.csv").open())
    }
    table = []
    for arm in ["short", "familiar", "letters", "words"]:
        z = np.load(
            path / ("short_familiar.npz" if arm == "short" else "long_" + arm + ".npz")
        )
        truth = z["truth"]
        assert np.array_equal(
            truth, get(path, "short" if arm == "short" else "long")[1]
        )
        for k, m in [("A", "AA"), ("I", "II"), ("P", "permuted"), ("O", "ordinary")]:
            # A threshold t gives a perfect set iff max(nonmatch)<=t<min(match).
            top = np.max(np.where(truth[..., None], -np.inf, z[k]), axis=1)
            bottom = np.min(np.where(truth[..., None], z[k], np.inf), axis=1)

            def accuracy(c):
                return ((top <= c) & (bottom > c)).mean(0)

            ceiling = (top < bottom).mean(0)
            best = []
            for j in range(5):
                # Hindsight maximum for a single scalar across the whole condition.
                grid = top[:, j]
                best.append(
                    int(
                        ((top[:, j, None] <= grid) & (bottom[:, j, None] > grid))
                        .sum(0)
                        .max()
                    )
                    / N
                )
            for name, c in [(m, 0)] + (
                [("AI", z["delta"]), ("constant", const), ("wrong", -const)]
                if k == "A"
                else [("IA", -z["delta"])]
                if k == "I"
                else []
            ):
                for j, acc in enumerate(accuracy(c)):
                    assert np.isclose(acc, float(ref[arm, name, j]["perfect"]))
                    assert np.isclose(ceiling[j], float(ref[arm, name, j]["ceiling"]))
            table.append(
                dict(
                    arm=arm,
                    source=k,
                    original=accuracy(0).mean(),
                    short_shift=accuracy(const).mean(),
                    pooled_shift=accuracy(const.mean()).mean(),
                    best_shared=np.mean(best),
                    best_per_list=ceiling.mean(),
                    median_max_negative=np.median(top),
                    median_min_positive=np.median(bottom),
                )
            )
    csvout(path / "audit.csv", table)
    print("Verified all threshold-exchange cells independently with rank bounds.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
