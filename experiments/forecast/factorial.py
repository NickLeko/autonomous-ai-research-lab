"""Paired threshold exchange, strict separability, AUC, and bootstrap."""

import json
import sys
from pathlib import Path

import numpy as np

from score import bootstrap, csvout


def ranking(z, y):
    ans = []
    for a, t in zip(z, y):
        p, n = a[t], a[~t]
        margin = p.min(0) - n.max(0)
        auc = []
        for i in range(5):
            v = np.sort(n[:, i])
            auc.append(
                (
                    np.searchsorted(v, p[:, i], "left")
                    + np.searchsorted(v, p[:, i], "right")
                ).mean()
                / (2 * len(v))
            )
        ans.append(np.stack([margin, margin > 0, auc]))
    return np.stack(ans)


def main(path):
    c = np.array(json.loads((path / "constants.json").read_text()))
    metrics = []
    contrasts = []
    decisions = {}
    for arm in ("short", "familiar", "letters", "words"):
        z = np.load(
            path / ("short_familiar.npz" if arm == "short" else "long_" + arm + ".npz")
        )
        y = z["truth"]
        a, i, d = z["A"].astype(float), z["I"].astype(float), z["delta"][:, None, :]
        donor = (
            np.arange(len(y))
            .reshape(-1, 16)[:, np.random.default_rng(851253).permutation(16)]
            .ravel()
        )
        assert np.all(donor != np.arange(len(y)))
        scores = dict(
            AA=a,
            AI=a - d,
            II=i,
            IA=i + d,
            constant=a - c,
            wrong=a + c,
            donor=a - d[donor],
            permuted=z["P"],
            ordinary=z["O"],
        )
        sets = {}
        ranks = {}
        totals = {}
        for name, v in scores.items():
            rank = ranking(v, y)
            guess = v > 0
            diff = guess.sum(1) - y.sum(1)[:, None]
            sets[name] = (guess == y[..., None]).all(1).astype(float)
            ranks[name] = rank[:, 1]
            totals[name] = (diff == 0).astype(float)
            assert np.all(sets[name] <= ranks[name])
            data = dict(
                perfect=sets[name].mean(0),
                exact=totals[name].mean(0),
                mae=abs(diff).mean(0),
                fpr=guess[~y].mean(0),
                fnr=1 - guess[y].mean(0),
                ceiling=rank[:, 1].mean(0),
                auc=rank[:, 2].mean(0),
                margin=rank[:, 0].mean(0),
            )
            if name in ("AI", "constant", "wrong", "donor"):
                assert np.array_equal(rank[:, 1:], ra[:, 1:])
            if name == "AA":
                ra = rank
            if name == "II":
                ri = rank
            if name == "IA":
                assert np.array_equal(rank[:, 1:], ri[:, 1:])
            for j in range(-1, 5):
                metrics.append(
                    dict(
                        arm=arm,
                        method=name,
                        fit=j,
                        **{k: v.mean() if j < 0 else v[j] for k, v in data.items()},
                    )
                )
        weights = bootstrap(y).astype(float) / len(y)
        tests = {}
        for k, m in [("set", sets), ("count", totals)]:
            for tag, u, v in [
                ("total", "II", "AA"),
                ("transfer", "AI", "AA"),
                ("residual", "II", "AI"),
                ("converse", "II", "IA"),
                ("constant", "constant", "AA"),
                ("permutation", "permuted", "II"),
                ("constant_vs_I", "constant", "II"),
            ]:
                tests[k + "_" + tag] = m[u] - m[v]
            tests[k + "_interaction"] = (m["II"] - m["IA"]) - (m["AI"] - m["AA"])
        tests["ceiling_diff"] = ranks["II"] - ranks["AA"]
        tests["mean_delta"] = z["delta"]
        for k, v in tests.items():
            lo, hi = np.quantile(weights @ v.mean(1), [0.025, 0.975])
            contrasts.append(dict(arm=arm, measure=k, value=v.mean(), lo=lo, hi=hi))
        rows = {r["measure"]: r for r in contrasts if r["arm"] == arm}
        decisions[arm] = {
            k: bool(rows[k]["lo"] > threshold)
            for k, threshold in [
                ("set_total", 0.20),
                ("set_transfer", 0.20),
                ("set_constant", 0.20),
            ]
        }
        for k in ["set_residual", "set_permutation", "set_constant_vs_I"]:
            decisions[arm][k + "_equivalent"] = bool(
                rows[k]["lo"] > -0.05 and rows[k]["hi"] < 0.05
            )
    csvout(path / "metrics.csv", metrics)
    csvout(path / "contrasts.csv", contrasts)
    (path / "decision.json").write_text(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
