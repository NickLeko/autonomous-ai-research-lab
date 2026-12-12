"""Outcomes only. No model or network required. All rates in [0,1] and contrasts in fractions."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from design import ARMS, MODELS, TASKS, sha
from forecast import arrange, margins, orient, read, save

B = 4000
PRED = ["forecast", "zero", "flip", "balance", "anchor", "bias"]


def weights(y, ids, seed, fresh=False):
    rng = np.random.default_rng(seed)
    res = np.zeros((B, len(y)))
    if fresh:
        pairs = np.array([r.rsplit("-", 1)[0] for r in ids])
        names, idx = np.unique(pairs, return_inverse=True)
        assert all(y[pairs == x].sum() == 1 and (pairs == x).sum() == 2 for x in names)
        n = len(names)
        return rng.multinomial(n, np.ones(n) / n, B)[:, idx].astype(float)
    for val in [False, True]:
        ix = np.flatnonzero(y == val)
        n = len(ix)
        res[:, ix] = rng.multinomial(n, np.ones(n) / n, B)
    return res


def auc(x, y, w):
    p = x[y]
    n = x[~y]
    kernel = (p[:, None] > n).astype(float) + 0.5 * (p[:, None] == n)
    return kernel.mean(), ((w[:, y] @ kernel) * w[:, ~y]).sum(1) / kernel.size


def ci(a):
    return list(np.quantile(a, [0.025, 0.975]))


def oracle(z, y):
    cuts = np.r_[-np.inf, np.unique(z)]
    return np.mean((z[:, None] > cuts) == y[:, None], axis=0).max()


def top(h, arm, field, y):
    r = np.array([v.get(field, -2) for v in h])
    ix = r != -2
    valid = r[ix] >= 0
    answer = (r[ix] == 1) if arm != "inverse" else (r[ix] == 0)
    return int(ix.sum()), valid.mean(), (valid & (answer == y[ix])).mean()


def quantify(model, task, split, rr, cal, labels, fc, metrics, primary, skew):
    g = arrange(rr, task, split)
    x = margins(g)
    ids = [r["id"] for r in g[0]]
    y = np.array([labels[k] for k in ids], bool)
    fresh = split == "fresh"
    ng = len(y)
    gc = arrange(cal, task, "cal")
    xc = margins(gc)
    yc = np.array([labels[r["id"]] for r in gc[0]], bool)
    w = weights(y, ids, 901 + TASKS.index(task), fresh)
    wc = weights(yc, [r["id"] for r in gc[0]], 917 + TASKS.index(task))
    assert (w @ y == ng / 2).all() and np.all(w.sum(1) == ng)
    base = (x[0] > 0) == y
    key = dict(model=model, task=task, split=split)
    ac = []
    au = []
    boot = []
    ab = []
    gain2 = []
    seedrows = []
    for j, arm in enumerate(ARMS):
        z = x[j]
        h = g[j]
        f = fc[model, task, arm]
        b = f["offset"]
        assert np.isclose(b, xc[j].mean())
        original = z > 0
        post = z > b
        ok = original == y
        adj = post == y
        delta = adj.astype(float) - ok
        A, bs = auc(z, y, w)
        if j == 0:
            anchor_auc = A
            anchor_bs = bs
        ac.append(ok.astype(float))
        au.append(A)
        boot.append(bs)
        ab.append(adj.astype(float))
        conditional = w @ delta / ng
        thresholds = wc @ xc[j] / len(yc)
        both = (w * (((z[None, :] > thresholds[:, None]) == y).astype(float) - ok)).sum(
            1
        ) / ng
        gain2.append(both)
        _, valid, raw = top(h, arm, "top_label", y)
        gn, gv, ga = top(h, arm, "greedy", y)
        v, u, e, l = np.array(
            [[r[k] for k in ("yes", "no", "other", "logZ")] for r in h]
        ).T
        assert np.allclose((v - u) * orient(arm), z)
        assert max(np.maximum(v, u) - l) < 0.0001
        mass = np.exp(v - l) + np.exp(u - l)
        assert mass.max() < 1.001
        # Shift the two native answer logits in opposite directions. Ties with another token count invalid.
        dy = v - orient(arm) * b / 2
        dn = u + orient(arm) * b / 2
        acceptable = np.maximum(dy, dn) > e
        brier = lambda r: np.mean((1 / (1 + np.exp(-r)) - y) ** 2)
        pair = (
            lambda a: np.mean(
                [
                    a[np.array([i.rsplit("-", 1)[0] == p for i in ids])].all()
                    for p in sorted(set(i.rsplit("-", 1)[0] for i in ids))
                ]
            )
            if fresh
            else ""
        )
        row = dict(
            **key,
            arm=arm,
            n=ng,
            auc=A,
            auc_lo=ci(bs)[0],
            auc_hi=ci(bs)[1],
            auc_diff=A - anchor_auc,
            auc_diff_lo=ci(bs - anchor_bs)[0],
            auc_diff_hi=ci(bs - anchor_bs)[1],
            correlation=np.corrcoef(x[0], z)[0, 1],
            before=ok.mean(),
            after=adj.mean(),
            gain=delta.mean(),
            lo=ci(conditional)[0],
            hi=ci(conditional)[1],
            joint_lo=ci(both)[0],
            joint_hi=ci(both)[1],
            fixed=int((adj & ~ok).sum()),
            broken=int((~adj & ok).sum()),
            pos=original.mean(),
            adjusted_pos=post.mean(),
            wrong_sign=((z > -b) == y).mean(),
            mean_shift=((z > f["shift"]) == y).mean(),
            oracle=oracle(z, y),
            brier=brier(z),
            after_brier=brier(z - b),
            mass=mass.mean(),
            valid=valid,
            top=raw,
            adjusted_valid=acceptable.mean(),
            adjusted_top=(acceptable & adj).mean(),
            greedy_n=gn,
            greedy_valid=gv,
            greedy_accuracy=ga,
            pair_before=pair(ok),
            pair_after=pair(adj),
            **f,
        )
        row["clean_gap"] = bool(
            j == 0 and A >= 0.75 and row["gain"] >= 0.05 and row["lo"] > 0
        )
        metrics.append(row)
        seedrows.append(row)
        for p in (0.2, 0.5, 0.8):
            for q in (0.2, 0.5, 0.8):
                off = p * xc[j, yc].mean() + (1 - p) * xc[j, ~yc].mean()

                def acc(a):
                    return q * a[y].mean() + (1 - q) * a[~y].mean()

                skew.append(
                    dict(
                        **key,
                        arm=arm,
                        cal_prev=p,
                        test_prev=q,
                        before=acc(ok),
                        after=acc((z > off) == y),
                        gain=acc((z > off) == y) - acc(ok),
                    )
                )
    for j in ([4, 5], [1], [2], [3], [4], [5]):
        arm = "history" if len(j) > 1 else ARMS[j[0]]
        avg = lambda a: np.mean([a[k] for k in j], axis=0)
        pre = avg(ac)
        post = avg(ab)
        diff = post - pre
        a = avg(au)
        gap = ci(avg(boot) - anchor_bs)
        gain = ci(w @ diff / ng)
        loss = ci(w @ (base - pre) / ng)
        flags = [
            anchor_auc >= 0.75,
            (base - pre).mean() >= 0.05,
            gap[0] > -0.05,
            diff.mean() >= 0.05 and gain[0] > 0,
            (post - base).mean() >= -0.05,
        ]
        primary.append(
            dict(
                **key,
                arm=arm,
                clean=base.mean(),
                clean_auc=anchor_auc,
                auc=a,
                auc_diff_lo=gap[0],
                auc_diff_hi=gap[1],
                before=pre.mean(),
                after=post.mean(),
                loss=(base - pre).mean(),
                loss_lo=loss[0],
                loss_hi=loss[1],
                gain=diff.mean(),
                lo=gain[0],
                hi=gain[1],
                joint_lo=ci(avg(gain2))[0],
                joint_hi=ci(avg(gain2))[1],
                restored=all(flags),
                failures=" ".join(
                    k
                    for k, v in zip(
                        [
                            "weak_clean",
                            "no_loss",
                            "rank_uncertain",
                            "no_gain",
                            "residual",
                        ],
                        flags,
                    )
                    if not v
                ),
            )
        )


def forecasting(metrics):
    out = []
    for split in ["public", "fresh"]:
        for scope in ["all", *MODELS, *["without_" + s for s in MODELS + TASKS]]:
            sub = [
                r
                for r in metrics
                if r["split"] == split
                and (
                    scope == "all"
                    or r["model"] == scope
                    or (
                        scope.startswith("without_")
                        and scope[8:] not in (r["task"], r["model"])
                    )
                )
            ]
            truth = np.array([r["gain"] for r in sub])
            ix = abs(truth) >= 0.05
            for key in PRED:
                p = np.array([r[key] for r in sub])
                out.append(
                    dict(
                        split=split,
                        scope=scope,
                        method=key,
                        n=len(sub),
                        mae=np.mean(abs(p - truth)),
                        bias=np.mean(p - truth),
                        material=int(ix.sum()),
                        direction=np.mean(np.sign(p[ix]) == np.sign(truth[ix]))
                        if ix.any()
                        else 0.0,
                        false_positives=int(((p >= 0.05) & (truth < 0.05)).sum()),
                        called=int((p >= 0.05).sum()),
                        true_gains=int((truth >= 0.05).sum()),
                    )
                )
    return out


def main(path):
    for line in (path / "forecast.sha256").read_text().splitlines():
        h, f = line.split()
        assert sha(path / f) == h
    labels = {r["id"]: r["y"] for r in json.loads((path / "manifest.json").read_text())}
    fc = {}
    for row in csv.DictReader((path / "forecast.csv").open()):
        k = tuple(row.pop(v) for v in ["model", "task", "arm"])
        fc[k] = {f: float(v) for f, v in row.items()}
    metrics = []
    primary = []
    skew = []
    for m in MODELS:
        cal = read(path, "cal", m)
        rr = read(path, "test", m)
        assert len(cal) == 1536 and len(rr) == 5664
        for task in TASKS:
            for s in ("public", "fresh"):
                quantify(m, task, s, rr, cal, labels, fc, metrics, primary, skew)
    summary = forecasting(metrics)
    for name, rows in [
        ("metrics", metrics),
        ("restoration", primary),
        ("skew", skew),
        ("forecast_scores", summary),
    ]:
        save(path / (name + ".csv"), rows)
    pub = [
        r
        for r in primary
        if r["split"] == "public" and r["arm"] == "history" and r["task"] != "rte"
    ]
    assert len(pub) == 4
    fs = [
        r for r in summary if r["split"] == "public" and r["scope"] in ["all", *MODELS]
    ]
    wins = all(
        r["mae"] < u["mae"]
        for r in fs
        if r["method"] == "forecast"
        for u in fs
        if u["method"] != "forecast" and u["scope"] == r["scope"]
    )
    verdict = dict(
        broad_restoration=all(r["restored"] for r in pub),
        passing_primary=sum(bool(r["restored"]) for r in pub),
        forecasts_win_mae=bool(wins),
        predictive_gate=bool(
            wins and fs[0]["direction"] >= 0.75 and fs[0]["material"] >= 4
        ),
    )
    (path / "decision.json").write_text(json.dumps(verdict, indent=2))
    print(verdict)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
