"""Analyze paired native answers without accessing text or checkpoint."""

import numpy as np
import json, csv, sys
from pathlib import Path
from design import MODELS, sha
from followup import matrices, ARMS2, TASK
from forecast import save
from analyze import weights, auc, oracle, ci


def rank(a):
    return (a[:, None] > a).sum(1) + 0.5 * (a[:, None] == a).sum(1)


def load(path):
    for line in (path / "forecast.sha256").read_text().splitlines():
        h, f = line.split()
        assert sha(path / f) == h
    return {
        (r["model"], r["task"], r["arm"]): r
        for r in csv.DictReader((path / "forecast.csv").open())
    }


def addforecast(tab, stage, model, task, arm, f, gain):
    tab.append(
        dict(
            stage=stage,
            model=model,
            task=task,
            arm=arm,
            gain=gain,
            **{k: float(f[k]) for k in ["forecast", "flip", "balance", "anchor"]},
            zero=0.0,
            quarter=float(f["flip"]) / 4,
            half=float(f["flip"]) / 2,
            bias=float(f["bias"]),
        )
    )


def main(src, out):
    old, new = load(src), load(out)
    truth = {r["id"]: r["y"] for r in json.loads((out / "manifest.json").read_text())}
    summary = []
    contrasts = []
    forecasts = []
    rows = []
    for r in csv.DictReader((src / "metrics.csv").open()):
        addforecast(
            forecasts, r["split"], r["model"], r["task"], r["arm"], r, float(r["gain"])
        )
    for model in MODELS:
        rr = [
            json.loads(s)
            for s in (out / f"test_{model}.jsonl").read_text().splitlines()
        ]
        for ix, t in enumerate(TASK):
            ids, raw, top = matrices(out, "test", model, t)
            _, rawcal, _ = matrices(out, "cal", model, t)
            y = np.array([truth[k] for k in ids], bool)
            assert len(y) == 320 and y.sum() == 160
            w = weights(y, ids, 3301 + ix)
            gains = []
            base_auc = []
            bs_auc = []
            for j, arm in enumerate(ARMS2):
                z = raw[j]
                s = 1 if j < 2 else -1
                h = [r for r in rr if r["task"] == t and r["arm"] == arm]
                assert ids == [r["id"] for r in h]
                au, bs = auc(z, y, w)
                base_auc.append(au)
                bs_auc.append(bs)
                x = z * s
                a = x > 0
                ok = a == y
                ans = y if s == 1 else ~y
                g = [r.get("greedy", -2) for r in h]
                gi = np.array(g) != -2
                assert gi.sum() == 16
                v, u, l, o = np.array(
                    [[r[k] for k in ("yes", "no", "logZ", "other")] for r in h]
                ).T
                assert np.array_equal(z, v - u)
                key = dict(model=model, task=t, arm=arm)
                for kind in ["old", "local"] if j < 3 else ["local"]:
                    f = dict(
                        old[model, "sst2" if t == "yelp" else t, arm]
                        if kind == "old"
                        else new[model, t, arm]
                    )
                    b = float(f["offset"])
                    if kind == "local":
                        f["bias"] = abs((rawcal[j] * s > 0).mean() - 0.5)
                        assert np.isclose(b, (rawcal[j] * s).mean())
                    adj = (x > b) == y
                    d = adj.astype(float) - ok
                    if kind == "old":
                        gains.append(d)
                    stage = (
                        ("transport" if t == "yelp" else "repeat")
                        if kind == "old"
                        else "factorial"
                    )
                    addforecast(forecasts, stage, model, t, arm, f, d.mean())
                    gainci = ci(w @ d / len(y))
                    rows.append(
                        dict(
                            **key,
                            offset_source=kind,
                            offset=b,
                            yes_count=int((top[j] == 1).sum()),
                            no_count=int((top[j] == 0).sum()),
                            unrestricted=(top[j] == ans).mean(),
                            corrected_unrestricted=(
                                adj & (np.maximum(v - s * b / 2, u + s * b / 2) > o)
                            ).mean(),
                            option_mass=(np.exp(v - l) + np.exp(u - l)).mean(),
                            greedy_valid=(np.array(g)[gi] >= 0).mean(),
                            greedy_accuracy=(np.array(g)[gi] == ans[gi]).mean(),
                            before=ok.mean(),
                            after=adj.mean(),
                            gain=d.mean(),
                            lo=gainci[0],
                            hi=gainci[1],
                            wrong=((x > -b) == y).mean(),
                            oracle=oracle(x, y),
                            raw_auc=au,
                            raw_lo=ci(bs)[0],
                            raw_hi=ci(bs)[1],
                            oriented_auc=au if s == 1 else 1 - au,
                            positive20=0.2 * d[y].mean() + 0.8 * d[~y].mean(),
                            positive80=0.8 * d[y].mean() + 0.2 * d[~y].mean(),
                        )
                    )

            def record(k, value, sim):
                lo, hi = ci(sim)
                contrasts.append(
                    dict(model=model, task=t, contrast=k, value=value, lo=lo, hi=hi)
                )

            diff = gains[0] - gains[2]
            record("signed_gain_difference", diff.mean(), w @ diff / len(y))
            bs = np.array(bs_auc)
            a = np.array(base_auc)
            for k, v in [
                ("positive_order", [-1, 1, 0, 0]),
                ("negative_order", [0, 0, -1, 1]),
                ("raw_interaction", [-1, 1, 1, -1]),
                ("oriented_interaction", [-1, 1, -1, 1]),
            ]:
                record(k, v @ a, v @ bs)
            for i in [0, 1]:
                sel = (i, i + 2)
                yes = (top[list(sel)] == 1).all()
                # Compare actual vocabulary IDs, including any non-answer tokens.
                tops = [
                    [r["top"] for r in rr if r["arm"] == ARMS2[j] and r["task"] == t]
                    for j in sel
                ]
                rho = np.corrcoef(rank(raw[i]), rank(raw[i + 2]))[0, 1]
                summary.append(
                    dict(
                        model=model,
                        task=t,
                        order=["Yes-first", "No-first"][i],
                        both_all_yes=bool(yes),
                        top_agreement=np.mean(np.array(tops[0]) == tops[1]),
                        spearman=rho,
                    )
                )
    verdict = {}
    for t in TASK:
        a, b = [
            next(
                r
                for r in rows
                if r["task"] == t
                and r["model"] == "smol"
                and r["offset_source"] == "old"
                and r["arm"] == k
            )
            for k in ["clean", "inverse"]
        ]
        gap = next(
            r["lo"]
            for r in contrasts
            if r["task"] == t
            and r["model"] == "smol"
            and r["contrast"] == "signed_gain_difference"
        )
        signed = (
            a["gain"] >= 0.05
            and a["lo"] > 0
            and b["gain"] <= -0.05
            and b["hi"] < 0
            and gap > 0
        )
        verdict[t] = dict(
            signed=bool(signed),
            strict=bool(signed and a["yes_count"] == 320 and b["yes_count"] == 320),
        )
    summaryfc = []
    for stage in ["public", "fresh", "repeat", "transport", "factorial"]:
        sel = [r for r in forecasts if r["stage"] == stage]
        for m in [
            "forecast",
            "zero",
            "flip",
            "balance",
            "bias",
            "anchor",
            "quarter",
            "half",
        ]:
            y = np.array([r["gain"] for r in sel])
            p = np.array([r[m] for r in sel])
            ix = abs(y) >= 0.05
            summaryfc.append(
                dict(
                    stage=stage,
                    method=m,
                    n=len(y),
                    mae=np.abs(p - y).mean(),
                    material=ix.sum(),
                    direction=np.sum(np.sign(p[ix]) == np.sign(y[ix])),
                    false_positives=np.sum((p >= 0.05) & (y < 0.05)),
                )
            )
    for file, tab in [
        ("methods", rows),
        ("paired", summary),
        ("contrasts", contrasts),
        ("predictions", forecasts),
        ("comparison", summaryfc),
    ]:
        save(out / (file + ".csv"), tab)
    print(verdict)
    (out / "decision.json").write_text(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
