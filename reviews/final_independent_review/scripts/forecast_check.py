"""Recompute realized centring gains for the 100 sentiment cells and score frozen forecasts. No Astra imports."""
import json, csv, sys, numpy as np
from pathlib import Path
W = Path(sys.argv[1])
lab = {r["id"]: r for r in json.load(open(W / "labels.json"))}
P = {(r["model"], r["domain"], r["arm"]): r for r in csv.DictReader(open(W / "predictions.csv"))}
rows = []
for m in ["smol", "qwen", "lfm", "granite", "q15"]:
    g = {}
    for st in ["cal", "test"]:
        for l in open(W / f"{m}_{st}.jsonl"):
            r = json.loads(l); g[(r["id"], r["arm"])] = r["margin"]
    for d in ["movie", "product"]:
        te = sorted(i for i, r in lab.items() if r["domain"] == d and r["split"] == "test")
        ca = sorted(i for i, r in lab.items() if r["domain"] == d and r["split"] == "cal")
        y = np.array([lab[i]["y"] for i in te], bool)
        for s in range(10):
            sign = -1 if s % 2 else 1
            z = sign * np.array([g[(i, f"s{s}")] for i in te]); zc = sign * np.array([g[(i, f"s{s}")] for i in ca])
            b = zc.mean(); f = P[(m, d, f"s{s}")]
            assert abs(float(f["b"]) - b) < 1e-9
            gain = ((z > b) == y).mean() - ((z > 0) == y).mean()
            rows.append(dict(m=m, d=d, s=s, gain=gain, **{k: float(f[k]) for k in ["english", "direct", "zero", "quarter", "paired"]}))
gain = np.array([r["gain"] for r in rows])
held = np.array([r["m"] in ("lfm", "granite") and r["d"] == "product" for r in rows])
for scope, sel in [("all", np.ones(len(rows), bool)), ("held", held)]:
    print(scope, "n", sel.sum(), "mean gain pts", round(gain[sel].mean() * 100, 2))
    for k in ["english", "direct", "zero", "quarter", "paired"]:
        p = np.array([r[k] for r in rows])
        util = np.where(p[sel] > 0, gain[sel], 0).mean()
        print(f"  {k:8s} MAE {np.abs(p[sel]-gain[sel]).mean()*100:6.2f}  utility(act if pred>0) {util*100:5.2f}  acts {(p[sel]>0).sum()}")
    print(f"  always   utility {gain[sel].mean()*100:5.2f}; oracle {np.maximum(gain[sel],0).mean()*100:5.2f}; major harms (<=-5) {(gain[sel]<=-0.05).sum()}")
# paired-cell bootstrap of MAE difference english - direct (resample cells; cells dependent -> optimistic)
rng = np.random.default_rng(5); e = np.abs(np.array([r["english"] for r in rows]) - gain); dd = np.abs(np.array([r["direct"] for r in rows]) - gain)
bs = [ (e[ix]-dd[ix]).mean() for ix in rng.integers(0, len(rows), (4000, len(rows)))]
print("MAE english-direct pts", round((e-dd).mean()*100,2), "cell-bootstrap CI", [round(np.quantile(bs,q)*100,2) for q in (.025,.975)])
# model-cluster bootstrap
ms = sorted(set(r["m"] for r in rows)); mi = np.array([ms.index(r["m"]) for r in rows])
bs2=[]
for _ in range(4000):
    pick = rng.integers(0, len(ms), len(ms)); ix = np.concatenate([np.flatnonzero(mi==k) for k in pick]); bs2.append((e[ix]-dd[ix]).mean())
print("model-cluster bootstrap CI", [round(np.quantile(bs2,q)*100,2) for q in (.025,.975)])
