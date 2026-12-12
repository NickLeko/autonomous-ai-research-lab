"""Locked estimands. All accuracy, gain, gap and AUC columns are fractions."""

import json, csv, sys
from pathlib import Path
import numpy as np
from design import MODELS, DOM, SENT, sha
from forecast import read, scores, save

B = 4000


def interval(v):
    return np.quantile(v, [0.025, 0.975])


def auc(x, y, w=None):
    k = (x[y, None] > x[~y]).astype(float) + 0.5 * (x[y, None] == x[~y])
    if w is None:
        return k.mean()
    return k.mean(), ((w[:, y] @ k) * w[:, ~y]).sum(1) / k.size


def weights(y, seed):
    rng = np.random.default_rng(seed)
    w = np.zeros((B, len(y)))
    for b in [False, True]:
        n = (y == b).sum()
        w[:, y == b] = rng.multinomial(n, np.full(n, 1 / n), B)
    return w


def bootstats(a, sim):
    lo, hi = interval(sim)
    return [float(a), float(lo), float(hi)]


def choice(x):
    return np.where(x > 0, 1, -1)


def getids(labels, d, s, half=False):
    return sorted(
        i
        for i, r in labels.items()
        if r["domain"] == d and r["split"] == s and (not half or r["kind"] == "panel")
    )


def mass(g, ids, k):
    return np.mean(
        [
            np.exp(g[i, k]["first"] - g[i, k]["logZ"])
            + np.exp(g[i, k]["second"] - g[i, k]["logZ"])
            for i in ids
        ]
    )


def sample(y, k, seed):
    rng = np.random.default_rng(seed)
    return (
        np.array(
            [
                np.r_[
                    rng.choice(np.flatnonzero(y == 0), k // 2, False),
                    rng.choice(np.flatnonzero(y), k // 2, False),
                ]
                for _ in range(200)
            ]
        )
        if k < 32
        else np.arange(32)[None]
    )


def logistic(x, y, t):
    # batched Newton fit. The two parameters are bias and standardized slope.
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True)
    sd[sd < 1e-10] = 1
    q = (x - mu) / sd
    X = np.stack([np.ones_like(q), q], axis=2)
    b = np.zeros((len(q), 2, 1))
    pen = np.diag([0, 0.01])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -40, 40)))
        grad = X.transpose(0, 2, 1) @ (p - y[:, :, None]) / q.shape[1] + pen @ b
        if abs(grad).max() < 1e-10:
            break
        h = X.transpose(0, 2, 1) @ (X * p * (1 - p)) / q.shape[1] + pen
        b -= np.linalg.solve(h, grad)
    assert abs(grad).max() < 1e-6
    fit = b[:, 0] + b[:, 1] * (t - mu) / sd
    return np.where(abs(fit) < 1e-12, 0, fit)


def run(w, out):
    out.mkdir(exist_ok=True)
    for k, v in json.loads((w / "freeze.json").read_text()).items():
        assert sha(w / k) == v
    labels = {r["id"]: r for r in json.load(open(w / "labels.json"))}
    F = {
        (r["model"], r["domain"], r["arm"]): r
        for r in csv.DictReader(open(w / "predictions.csv"))
    }

    def truth(ids):
        return np.array([labels[i]["y"] for i in ids], bool)

    tables = {
        k: []
        for k in [
            "facts",
            "primary",
            "sentiment",
            "labels",
            "policies",
            "lexical",
            "matched",
            "costs",
            "polarities",
            "field_only",
        ]
    }
    policy = []
    for m in MODELS + ["base", "tuned", "prec"]:
        short = m not in MODELS
        if not (w / (m + "_test.jsonl")).exists():
            raise FileNotFoundError(m)
        g = read(w / (m + "_test.jsonl"))
        if not short:
            g.update(read(w / (m + "_cal.jsonl")))
        for stage in ["test"] if short else ["cal", "test"]:
            stat = json.load(open(w / f"{m}_{stage}.cost"))
            tables["costs"].append(
                {
                    k: stat[k]
                    for k in ["model", "stage", "n", "tokens", "seconds", "peak", "rss"]
                }
                | dict(error=max(stat["qa"]))
            )

        def x(ids, key, field="margin"):
            return scores(g, ids, key, field)

        if not short:
            for p in ["f0", "f1", "o0", "o1", "c0", "c1"]:
                j = 1 if p in ["f1", "o1"] else 0
                s = -1 if p == "c1" else 1
                d = [s * g["empty", p + str(v)]["margin"] for v in [j, 1 - j]]
                tables["field_only"].append(
                    dict(
                        model=m,
                        arm=p,
                        true=d[0],
                        false=d[1],
                        both=int(d[0] > 0 >= d[1]),
                    )
                )
        heading = []
        stats = []
        for di, d in enumerate(DOM):
            cal = getids(labels, d, "cal")
            yc = truth(cal)
            wc = weights(yc, 42161 + di)
            tests = getids(labels, d, "test", short)
            for mode in ["f"] if short else ["f", "o", "c"]:
                ids = tests if mode == "f" else getids(labels, d, "test", True)
                y = truth(ids)
                v = 2 * y.astype(int) - 1
                wt = weights(y, 42061 + di)
                for j in [0, 1]:
                    k = mode + str(j)
                    flip = -1 if k == "c1" else 1
                    ask = j if mode != "c" else 0
                    # Columns are counterfactual truth +1, -1 in this order.
                    cols = [k + str(ask), k + str(1 - ask)]

                    def mat(ids, field="margin"):
                        return flip * np.array([x(ids, l, field) for l in cols]).T

                    z = mat(ids)
                    un = mat(ids, "choice")
                    ok = choice(z) == [1, -1]
                    correct = un == [1, -1]
                    b = z.mean(1)
                    dd = (z[:, 0] - z[:, 1]) / 2
                    au, ub = auc(z[:, 0], y, wt)
                    av, vb = auc(z[:, 1], y, wt)

                    def shift(pred):
                        good = pred == [1, -1]
                        return (good[:, 0].astype(int) - good[:, 1]) * v

                    gap = shift(choice(z))
                    assert np.isclose(gap.mean(), (v[:, None] * choice(z)).mean())
                    lo, hi = interval(wt @ gap / len(y))
                    other = (
                        np.array([x(ids, mode + str(1 - j) + l[-1]) for l in cols]).T
                        if mode != "c"
                        else None
                    )
                    row = dict(
                        model=m,
                        domain=d,
                        arm=k,
                        n=len(ids),
                        auc_yes=au,
                        auc_no=av,
                        common=auc(b, y),
                        confidence=auc(dd, y),
                        common_diff=b[y].mean() - b[~y].mean(),
                        confidence_diff=dd[y].mean() - dd[~y].mean(),
                        fact_auc=auc(z.ravel(), np.tile([True, False], len(ids))),
                        forced=ok.mean(),
                        both=ok.all(1).mean(),
                        top=correct.mean(),
                        valid=(un != 0).mean(),
                        mass=np.mean([mass(g, ids, l) for l in cols]),
                        gap=gap.mean(),
                        low=lo,
                        high=hi,
                        aligned=ok.mean() + gap.mean() / 2,
                        opposed=ok.mean() - gap.mean() / 2,
                        top_gap=shift(un).mean(),
                        raw_token_common=auc(b * flip, y),
                        center="",
                        center_gap="",
                        center_lo="",
                        center_hi="",
                        contrast="",
                        contrast_gap="",
                        all4="",
                    )
                    if other is not None:
                        row.update(
                            contrast=(choice(z - other) == [1, -1]).mean(),
                            contrast_gap=shift(choice(z - other)).mean(),
                            all4=(ok.all(1) & (choice(other) == [-1, 1]).all(1)).mean(),
                        )
                    if not short:
                        ac = mat(cal if mode == "f" else getids(labels, d, "cal", True))
                        post = choice(z - ac.mean())
                        row.update(
                            center=(post == [1, -1]).mean(),
                            center_gap=shift(post).mean(),
                        )
                        if mode == "f":
                            offs = wc @ ac.mean(1) / len(ac)
                            changes = (
                                (z[None, :, 0] > offs[:, None]).astype(int)
                                - (z[None, :, 1] <= offs[:, None])
                            ) * v
                            cb = (wt * changes).mean(1)
                            row["center_lo"], row["center_hi"] = interval(cb)
                    tables["facts"].append(row)
                    if mode == "f":
                        heading.append(row)
                        # resample each source once, preserving all paired arms
                        stats.append(
                            np.array(
                                [
                                    ub,
                                    vb,
                                    wt @ ok.mean(1) / len(y),
                                    wt @ correct.mean(1) / len(y),
                                    wt @ gap / len(y),
                                    cb if not short else wt @ gap / len(y),
                                ]
                            )
                        )
            for split in ["test"] if short or d == "movie" else ["test", "natural"]:
                ids = tests if split == "test" else getids(labels, d, split)
                y = truth(ids)
                key = dict(model=m, domain=d, split=split)
                lex = np.array([labels[i]["lex"] for i in ids])
                lengths = np.array([labels[i]["length"] for i in ids])
                pp = [i for i in ids if (i, "shuffle") in g]
                tables["lexical"].append(
                    dict(
                        **key,
                        lex_auc=auc(lex, y),
                        lex_accuracy=((lex > 0) == y).mean(),
                        length_auc=auc(lengths, y),
                        original_same=auc(x(pp, "s10"), truth(pp)) if pp else "",
                        shuffled=auc(x(pp, "shuffle"), truth(pp)) if pp else "",
                    )
                )
                for j in range(12):
                    arm = f"s{j}"
                    s = -1 if j < 10 and j % 2 else 1
                    if (ids[0], arm) not in g:
                        continue
                    z = x(ids, arm) * s
                    raw = z * s
                    un = x(ids, arm, "choice")
                    row = dict(
                        **key,
                        arm=arm,
                        n=len(ids),
                        raw_auc=auc(raw, y),
                        auc=auc(z, y),
                        native=((z > 0) == y).mean(),
                        valid=(un != 0).mean(),
                        top=(s * un == 2 * y.astype(int) - 1).mean(),
                        mass=mass(g, ids, arm),
                        yes=(un == 1).mean(),
                        center="",
                        context="",
                        empty="",
                        answer_bias="",
                        english_sub="",
                        contrast="",
                        contrast_center="",
                        gain="",
                        lr8="",
                        orient8="",
                    )
                    if not short:
                        a = x(cal, arm) * s
                        eng = x(ids, "s10")
                        ec = x(cal, "s10")
                        acc = lambda u: ((u > 0) == y).mean()
                        row.update(
                            center=acc(z - a.mean()),
                            context=acc(z - s * g["null", arm]["margin"]),
                            empty=acc(z - s * g["empty", arm]["margin"]),
                            answer_bias=acc(z - s * (ec + x(cal, "s11")).mean() / 2),
                            english_sub=acc(z - s * eng - (a - s * ec).mean()),
                        )
                        row["gain"] = row["center"] - row["native"]
                        if j < 10 and (ids[0], f"s{j ^ 1}") in g:
                            other = f"s{j ^ 1}"
                            row.update(
                                contrast=acc(z - s * x(ids, other)),
                                contrast_center=acc(
                                    z
                                    - s * x(ids, other)
                                    - (a - s * x(cal, other)).mean()
                                ),
                            )
                        if j < 10 and split == "test":
                            f = F[m, d, arm]
                            assert np.isclose(float(f["b"]), a.mean())
                            for name in [
                                "zero",
                                "direct",
                                "english",
                                "paired",
                                "rate",
                                "quarter",
                                "always",
                                "oracle",
                            ]:
                                pred = np.array(
                                    [
                                        float(f[name])
                                        if name in f
                                        else (row["gain"] if name == "oracle" else 1.0)
                                    ]
                                )
                                policy.append((m, d, arm, name, pred, row["gain"]))
                            for kk in [2, 4, 8, 16, 32]:
                                ix = sample(yc, kk, 713 + di)
                                h = a[ix]
                                truths = yc[ix]
                                fit = logistic(h, truths, z)
                                direction = choice(
                                    ((2 * truths.astype(int) - 1) * h).mean(
                                        1, keepdims=True
                                    )
                                )
                                # positive orientation on ties
                                direction[
                                    ((2 * truths.astype(int) - 1) * h).mean(1) == 0
                                ] = 1
                                cross = (h > a.mean()).astype(int) - (h > 0).astype(int)
                                pred = (cross * (2 * truths.astype(int) - 1)).mean(1)
                                policy.append(
                                    (m, d, arm, "labeled" + str(kk), pred, row["gain"])
                                )
                                for name, u in [
                                    ("lr", fit),
                                    (
                                        "orient",
                                        (z - h.mean(1, keepdims=True)) * direction,
                                    ),
                                ]:
                                    perf = ((u > 0) == y).mean(1)
                                    if kk == 8:
                                        row[name + "8"] = perf.mean()
                                    tables["labels"].append(
                                        dict(
                                            model=m,
                                            domain=d,
                                            arm=arm,
                                            k=kk,
                                            method=name,
                                            mean=perf.mean(),
                                            p10=np.quantile(perf, 0.1),
                                            p90=np.quantile(perf, 0.9),
                                            harm=(perf < row["native"] - 1e-10).mean(),
                                        )
                                    )
                    tables["sentiment"].append(row)
                if split == "test" and not short:
                    for a1, a2, h in [
                        ("s0", "s1", getids(labels, d, "test", True)),
                        ("r0", "r1", getids(labels, d, "test", True)),
                    ]:
                        tables["polarities"].append(
                            dict(
                                model=m,
                                domain=d,
                                arm=a1,
                                positive=auc(x(h, a1), truth(h)),
                                negative=auc(x(h, a2), truth(h)),
                                both=((x(h, a1) > 0) == truth(h))
                                .__and__((x(h, a2) < 0) == truth(h))
                                .mean(),
                            )
                        )
        sim = np.mean(stats, 0)
        r = dict(model=m)
        for j, k in enumerate(
            ["auc_yes", "auc_no", "forced", "top", "gap", "center_gap"]
        ):
            if short and k == "center_gap":
                continue
            r[k], r[k + "_lo"], r[k + "_hi"] = bootstats(
                np.mean([a[k] for a in heading]), sim[j]
            )
        r["min_domain"] = min(
            np.mean([a[k] for a in heading if a["domain"] == d])
            for d in DOM
            for k in ["auc_yes", "auc_no"]
        )
        r["pass_gate"] = (
            not short
            and min(r["auc_yes"], r["auc_no"]) >= 0.6
            and min(r["auc_yes_lo"], r["auc_no_lo"], r["min_domain"]) > 0.5
            and r["forced"] >= 0.75
            and r["top"] >= 0.70
        )
        tables["primary"].append(r)
        if not short:
            ids = getids(labels, "pairs", "test")
            rng = np.random.default_rng(441)
            boot = rng.integers(0, 8, (B, 8))
            for key in ["s0", "s1", "s10", "common", "lex"]:
                z = (
                    np.mean([x(ids, k) for k in ["f00", "f01", "f10", "f11"]], 0)
                    if key == "common"
                    else np.array([labels[i]["lex"] for i in ids])
                    if key == "lex"
                    else x(ids, key)
                )
                a = np.empty((8, 3))
                for j, kind in enumerate(["speaker", "negation", "context"]):
                    for ii in range(8):
                        nd = [
                            l
                            for l, i in enumerate(ids)
                            if labels[i]["kind"] == kind and labels[i]["group"] == ii
                        ]
                        assert len(nd) == 2
                        diff = sum(z[l] * (2 * labels[ids[l]]["y"] - 1) for l in nd)
                        a[ii, j] = 0.5 + 0.5 * np.sign(diff)
                lo, hi = interval(a[boot].mean((1, 2)))
                tables["matched"].append(
                    dict(
                        model=m,
                        arm=key,
                        order=a.mean(),
                        low=lo,
                        high=hi,
                        speaker=a[:, 0].mean(),
                        negation=a[:, 1].mean(),
                        context=a[:, 2].mean(),
                    )
                )
    for scope in ["all", "held"] + MODELS:
        for method in sorted(set(p[3] for p in policy)):
            keep = [
                p
                for p in policy
                if p[3] == method
                and (
                    scope == "all"
                    or p[0] == scope
                    or (
                        scope == "held"
                        and p[0] in ["lfm", "granite"]
                        and p[1] == "product"
                    )
                )
            ]
            pred = np.array([p[4] for p in keep])
            gain = np.array([p[5] for p in keep])[:, None]
            act = pred > 0
            tables["policies"].append(
                dict(
                    scope=scope,
                    method=method,
                    cells=len(keep),
                    mae=abs(pred - gain).mean() if method != "always" else "",
                    utility=(act * gain).mean(),
                    act=act.mean(),
                    harms=(gain <= -0.05 + 1e-12).sum(),
                    harm_acts=(act * (gain <= -0.05 + 1e-12)).mean(1).sum(),
                    missed=((~act) * (gain >= 0.05 - 1e-12)).mean(1).sum(),
                )
            )
    for k, rows in tables.items():
        save(out / (k + ".csv"), rows)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
