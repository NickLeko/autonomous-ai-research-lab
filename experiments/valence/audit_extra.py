"""Descriptive checks motivated during execution. No additional inference or tuning."""

from pathlib import Path
import numpy as np
import csv, sys, json
from design import MODELS, DOM
from forecast import save, read, scores
from analyze import getids, auc


def main(w, out):
    def table(name):
        return list(csv.DictReader((out / (name + ".csv")).open()))

    labels = {r["id"]: r for r in json.load(open(w / "labels.json"))}
    reference = []
    ordered = []
    summary = []
    for m in MODELS:
        g = read(w / (m + "_test.jsonl"))
        for d in DOM:
            ids = getids(labels, d, "test")
            y = np.array([labels[i]["y"] for i in ids], bool)
            for mode in ["f", "o"]:
                ii = [i for i in ids if (i, mode + "00") in g]
                a = lambda k: scores(g, ii, mode + k)
                z = np.stack([a("00") - a("10"), a("11") - a("01")], 1)
                # Predict the true, recorded field by larger answer margin. Ties count as failures of strict ordering.
                reference.append(
                    dict(
                        model=m,
                        domain=d,
                        mode=mode,
                        n=len(ii),
                        strict_order=(z > 0).mean(),
                        ties=int((z == 0).sum()),
                        min=z.min(),
                        median=np.median(z),
                        both_strict=(z > 0).all(1).mean(),
                    )
                )
            for j in range(2):
                v = np.array(
                    [scores(g, ids, "f" + str(j) + str(k)) for k in [0, 1]]
                ).mean(0)
                eng = scores(g, ids, "s10")
                within = lambda t: t - np.where(y, t[y].mean(), t[~y].mean())
                r = np.corrcoef(within(v), within(eng))[0, 1]
                ordered.append(dict(model=m, domain=d, asked=j, within_label_corr=r))
    rows = [
        r
        for r in table("sentiment")
        if r["model"] in MODELS and r["split"] == "test" and int(r["arm"][1:]) < 10
    ]
    for scope in ["all", "held"] + MODELS:
        sel = [
            r
            for r in rows
            if scope in ["all", r["model"]]
            or (
                scope == "held"
                and r["model"] in ["lfm", "granite"]
                and r["domain"] == "product"
            )
        ]
        direct = np.array([int(r["arm"][1:]) % 2 == 0 for r in sel])
        gain = np.array([float(r["gain"]) for r in sel])
        for rule, act in [
            ("positive_question_only", direct),
            (
                "english_forecast",
                np.array(
                    [
                        float(
                            next(
                                k["english"]
                                for k in csv.DictReader((w / "predictions.csv").open())
                                if all(k[t] == r[t] for t in ("model", "domain", "arm"))
                            )
                        )
                        > 0
                        for r in sel
                    ]
                ),
            ),
        ]:
            summary.append(
                dict(
                    scope=scope,
                    rule=rule,
                    n=len(gain),
                    utility=(gain * act).mean(),
                    harm_acts=(act & (gain <= -0.05 + 1e-12)).sum(),
                    missed=(~act & (gain >= 0.05 - 1e-12)).sum(),
                )
            )
    save(out / "strict.csv", reference)
    save(out / "residual.csv", ordered)
    save(out / "simple.csv", summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
