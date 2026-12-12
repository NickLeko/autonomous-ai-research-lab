import csv, json, sys
from pathlib import Path
import numpy as np
from design import MODELS, DOM, SENT, sha


def read(p):
    return {(r["id"], r["arm"]): r for r in map(json.loads, open(p))}


def scores(g, ids, key, field="margin"):
    return np.array([g[i, key][field] for i in ids])


def save(p, rows):
    with open(p, "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def forecast(w):
    rows = []
    targets = []
    for m in MODELS:
        file = w / (m + "_cal.jsonl")
        targets.append(file)
        g = read(file)
        for domain in DOM:
            ids = sorted(i for i, k in g if i.startswith(domain + ".") and k == "s0")
            assert len(ids) == 32
            eng = scores(g, ids, "s10")
            vote = lambda z: 2 * (z > z.mean()).astype(int) - 1
            for j, key in enumerate(SENT):
                z = scores(g, ids, key) * (-1) ** j
                cross = (z > z.mean()).astype(int) - (z > 0).astype(int)
                anchor = scores(g, ids, "s0" if j != 0 else "s2")
                rows.append(
                    dict(
                        model=m,
                        domain=domain,
                        arm=key,
                        b=z.mean(),
                        english=np.mean(cross * vote(eng)),
                        direct=np.mean(cross * vote(anchor)),
                        zero=0.0,
                        quarter=np.abs(cross).mean() / 4,
                        paired=np.mean(cross * vote(anchor - eng)),
                        rate=np.abs(cross).mean(),
                    )
                )
    file = w / "predictions.csv"
    save(file, rows)
    targets.append(file)
    (w / "freeze.json").write_text(
        json.dumps({p.name: sha(p) for p in targets}, indent=2)
    )


if __name__ == "__main__":
    forecast(Path(sys.argv[1]))
