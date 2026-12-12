import json, numpy as np, csv
from pathlib import Path
N = Path(__file__).resolve().parents[2] / "native"
lab = {r["id"]: r["y"] for r in json.load(open(N / "results/manifest.json"))}
SIGN = lambda a: -1 if a == "inverse" else 1
res = {}
for fam in ["qwen", "smol"]:
    cal = [json.loads(l) for l in open(N / f"results/cal_{fam}.jsonl")]
    te = [json.loads(l) for l in open(N / f"results/test_{fam}.jsonl")]
    for task in ["sst2", "news", "rte"]:
        def M(rr, arm, split):
            d = {r["id"]: SIGN(arm) * (r["yes"] - r["no"]) for r in rr if r["task"] == task and r["arm"] == arm and r["split"] == split}
            ids = sorted(d); return ids, np.array([d[i] for i in ids])
        ids, c0 = M(te, "clean", "public"); y = np.array([lab[i] for i in ids], bool)
        row = {}
        for arm in ["clean", "order", "reword", "inverse", "priorYes", "priorNo"]:
            _, z = M(te, arm, "public"); _, zc = M(cal, arm, "cal"); b = zc.mean()
            row[arm] = (round(((z > 0) == y).mean() * 100, 2), round(((z > b) == y).mean() * 100, 2))
        h_before = np.mean([row[a][0] for a in ["priorYes", "priorNo"]]); h_after = np.mean([row[a][1] for a in ["priorYes", "priorNo"]])
        row["history_avg"] = (round(h_before, 2), round(h_after, 2))
        res[f"{fam}/{task}"] = row
for k, v in res.items(): print(k, v)
# forecast table check: 'always positive' direction among material public cells
m = list(csv.DictReader(open(N / "results/metrics.csv")))
pub = [r for r in m if r["split"] == "public"]
g = np.array([float(r["gain"]) for r in pub]); f = np.array([float(r["forecast"]) for r in pub])
ix = abs(g) >= 0.05
print("public cells", len(pub), "material", ix.sum(), "forecast sign correct", int((np.sign(f[ix]) == np.sign(g[ix])).sum()), "always-positive correct", int((g[ix] > 0).sum()))
print("forecast MAE pts", round(np.mean(abs(f - g)) * 100, 2), "zero MAE", round(np.mean(abs(g)) * 100, 2))
