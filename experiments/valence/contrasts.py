"""Common-panel comparisons, same-data decision summaries and descriptive decomposition."""

from pathlib import Path
import json, csv, sys
import numpy as np
from design import MODELS, DOM
from forecast import read, scores, save
from analyze import auc, getids, choice, weights, interval


def paired(w, out):
    labels = {r["id"]: r for r in json.load(open(w / "labels.json"))}
    panels = []
    changes = []
    decomp = []
    for m in MODELS + ["base", "tuned", "prec"]:
        g = read(w / f"{m}_test.jsonl")
        if m in MODELS:
            g.update(read(w / f"{m}_cal.jsonl"))
        boot = []
        means = []
        for di, d in enumerate(DOM):
            ids = getids(labels, d, "test", True)
            y = np.array([labels[i]["y"] for i in ids], bool)
            x = lambda k: scores(g, ids, k)
            for mode in ["f", "o", "c"] if m in MODELS else ["f"]:
                for j in range(2):
                    a = j if mode != "c" else 0
                    flip = -1 if mode == "c" and j == 1 else 1
                    z = (
                        np.stack([x(mode + str(j) + str(v)) for v in [a, 1 - a]], 1)
                        * flip
                    )
                    top = (
                        np.stack(
                            [
                                scores(g, ids, mode + str(j) + str(v), "choice")
                                for v in [a, 1 - a]
                            ],
                            1,
                        )
                        * flip
                    )
                    panels.append(
                        dict(
                            model=m,
                            domain=d,
                            arm=mode + str(j),
                            p=auc(x("s0"), y),
                            n=auc(x("s1"), y),
                            english=auc(x("s10"), y),
                            yes=auc(z[:, 0], y),
                            no=auc(z[:, 1], y),
                            b=auc(z.mean(1), y),
                            raw_b=auc(flip * z.mean(1), y),
                            forced=(choice(z) == [1, -1]).mean(),
                            top=(top == [1, -1]).mean(),
                        )
                    )
            if m not in MODELS:
                continue
            ids = getids(labels, d, "test")
            y = np.array([labels[i]["y"] for i in ids], bool)
            ca = getids(labels, d, "cal")
            yc = np.array([labels[i]["y"] for i in ca], bool)
            wt = weights(y, 42061 + di)
            wc = weights(yc, 42161 + di)
            for j in range(2):
                cols = ["f" + str(j) + str(i) for i in (j, 1 - j)]
                z = np.stack([x(k) for k in cols], 1)
                reverse = np.stack([x("f" + str(1 - j) + k[-1]) for k in cols], 1)
                c = np.array([scores(g, ca, k) for k in cols]).mean(0)
                b = z.mean(1)
                u = (z[:, 0] - z[:, 1]) / 2
                # Empirical population identity Var(m)=Var(b)+mean(d)^2+Var(d)
                den = z.var()
                assert np.isclose(den, b.var() + np.mean(u * u))
                decomp.append(
                    dict(
                        model=m,
                        domain=d,
                        arm="f" + str(j),
                        var=den,
                        common=b.var() / den,
                        truth=u.mean() ** 2 / den,
                        interaction=u.var() / den,
                        mean_true=z[:, 0].mean(),
                        mean_false=z[:, 1].mean(),
                    )
                )

                def calc(delta):
                    ok = delta[..., 0] > 0
                    neg = delta[..., 1] <= 0
                    return np.stack(
                        [
                            (ok.astype(float) + neg) / 2,
                            (ok.astype(float) - neg) * (2 * y.astype(int) - 1),
                            ok & neg,
                        ],
                        -1,
                    )

                raw, con, cen = [calc(v) for v in (z, z - reverse, z - c.mean())]
                draw = calc(z[None, :, :] - (wc @ c / len(c))[:, None, None])

                def bt(r):
                    return wt @ r / len(ids)

                means.append(np.r_[raw.mean(0), con.mean(0), cen.mean(0)])
                boot.append(
                    np.column_stack([bt(raw), bt(con), (wt[:, :, None] * draw).mean(1)])
                )
        if not means:
            continue
        a = np.mean(means, 0)
        bs = np.mean(boot, 0)
        for j, method in enumerate(["native", "contrast", "center"]):
            r = dict(model=m, method=method)
            for i, k in enumerate(["accuracy", "gap", "both"]):
                idx = j * 3 + i
                r[k] = a[idx]
                r[k + "_lo"], r[k + "_hi"] = interval(bs[:, idx])
                r[k + "_change"] = a[idx] - a[i]
                r[k + "_change_lo"], r[k + "_change_hi"] = interval(
                    bs[:, idx] - bs[:, i]
                )
            changes.append(r)
    save(out / "same_panel.csv", panels)
    save(out / "effects.csv", changes)
    save(out / "variance.csv", decomp)


if __name__ == "__main__":
    paired(*map(Path, sys.argv[1:]))
