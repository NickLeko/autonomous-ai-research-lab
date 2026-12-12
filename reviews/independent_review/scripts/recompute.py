"""Independent recomputation of focal native-study numbers from raw JSONL score records.
Does NOT import any of Astra's modules. Reads Astra artifacts read-only."""
import json, sys, numpy as np
from pathlib import Path
N = Path(sys.argv[1])  # outputs/native

def load(p): return [json.loads(l) for l in open(p)]
def labels(man): return {r["id"]: r["y"] for r in json.load(open(man))}

def auc(s, y):
    # Mann-Whitney via average ranks (ties half credit)
    s = np.asarray(s, float); y = np.asarray(y, bool)
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); 
    ss = s[order]; i = 0; rk = np.empty(len(s))
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        rk[i:j + 1] = (i + j) / 2 + 1; i = j + 1
    r[order] = rk
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def oracle(z, y):
    best = max(np.mean(np.zeros_like(y)) == 0, 0)
    vals = np.unique(z); cuts = np.concatenate([[-np.inf], vals])
    return max(np.mean((z > c) == y) for c in cuts)

def strat_boot(y, B, seed):
    rng = np.random.default_rng(seed); idx = []
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    for _ in range(B):
        idx.append(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]))
    return np.array(idx)

def table(rr, task, arm, ids=None):
    d = {r["id"]: r for r in rr if r["task"] == task and r["arm"] == arm}
    return d

out = {}
# ---------- Study 2 focal: Smol SST-2 replication -------------
lab2 = labels(N / "replication/manifest.json")
lab1 = labels(N / "results/manifest.json")
for model in ["smol", "qwen"]:
    test2 = load(N / f"replication/test_{model}.jsonl")
    cal1 = load(N / f"results/cal_{model}.jsonl")
    for task, src in [("sst2", "sst2"), ("yelp", "sst2"), ("news", "news")]:
        res = {}
        # study-1 offsets recomputed from study-1 calibration raw scores (cal split, clean & inverse)
        offs = {}
        for arm, sign in [("clean", 1), ("inverse", -1), ("order", 1)]:
            c = [r for r in cal1 if r["task"] == src and r["arm"] == arm and r["split"] == "cal"]
            m = np.array([sign * (r["yes"] - r["no"]) for r in c])
            offs[arm] = m.mean()
            cy = np.array([lab1[r["id"]] for r in c]); res[f"cal_n_{arm}"] = len(c); res[f"cal_pos_{arm}"] = int(cy.sum())
        A = table(test2, task, "clean"); Bi = table(test2, task, "inverse"); O = table(test2, task, "order")
        ids = sorted(A); assert sorted(Bi) == ids
        y = np.array([lab2[i] for i in ids], bool)
        rawA = np.array([A[i]["yes"] - A[i]["no"] for i in ids]); rawB = np.array([Bi[i]["yes"] - Bi[i]["no"] for i in ids])
        res["n"] = len(ids); res["npos"] = int(y.sum())
        res["topYes_clean"] = int(sum(A[i]["top_label"] == 1 for i in ids)); res["topYes_inverse"] = int(sum(Bi[i]["top_label"] == 1 for i in ids))
        res["min_raw_margin_clean"] = float(rawA.min()); res["min_raw_margin_inverse"] = float(rawB.min())
        zA, zB = rawA, -rawB
        for nm, z, b in [("clean", zA, offs["clean"]), ("inverse", zB, offs["inverse"])]:
            before = ((z > 0) == y); after = ((z > b) == y)
            res[nm] = dict(offset=float(b), before=before.mean(), after=after.mean(), gain=after.mean() - before.mean(),
                           fixed=int((after & ~before).sum()), broken=int((~after & before).sum()),
                           raw_auc=auc(z if nm == "clean" else rawB, y), oriented_auc=auc(z, y), oracle=oracle(z, y),
                           pos_rate_after=float((z > b).mean()),
                           tpr_after=float((z > b)[y].mean()), tnr_after=float((z <= b)[~y].mean()))
        # Spearman of raw scores
        rA = np.argsort(np.argsort(rawA)); rB = np.argsort(np.argsort(rawB))
        res["spearman_raw"] = float(np.corrcoef(rA, rB)[0, 1])
        # Bootstrap: stratified, paired across arms
        idx = strat_boot(y, 4000, 12345)
        gA = (((zA > offs["clean"]) == y).astype(float) - ((zA > 0) == y))
        gB = (((zB > offs["inverse"]) == y).astype(float) - ((zB > 0) == y))
        bA = gA[idx].mean(1); bB = gB[idx].mean(1)
        q = lambda a: [float(np.quantile(a, .025)), float(np.quantile(a, .975))]
        res["gain_ci_clean"] = q(bA); res["gain_ci_inverse"] = q(bB); res["gain_diff"] = float(gA.mean() - gB.mean()); res["gain_diff_ci"] = q(bA - bB)
        # Unconditional: also resample calibration items (stratified) for offsets
        rng = np.random.default_rng(777)
        cc = {arm: [r for r in cal1 if r["task"] == src and r["arm"] == arm and r["split"] == "cal"] for arm in ["clean", "inverse"]}
        ccy = np.array([lab1[r["id"]] for r in cc["clean"]], bool)
        assert [r["id"] for r in cc["clean"]] == [r["id"] for r in cc["inverse"]]
        mc = np.array([r["yes"] - r["no"] for r in cc["clean"]]); mi = -np.array([r["yes"] - r["no"] for r in cc["inverse"]])
        cidx = strat_boot(ccy, 4000, 999)
        jA, jB = [], []
        for k in range(4000):
            ii = idx[k]; ci_ = cidx[k]
            ba, bb = mc[ci_].mean(), mi[ci_].mean()
            jA.append((((zA[ii] > ba) == y[ii]).mean() - ((zA[ii] > 0) == y[ii]).mean()))
            jB.append((((zB[ii] > bb) == y[ii]).mean() - ((zB[ii] > 0) == y[ii]).mean()))
        jA, jB = np.array(jA), np.array(jB)
        res["joint_ci_clean"] = q(jA); res["joint_ci_inverse"] = q(jB); res["joint_diff_ci"] = q(jA - jB)
        res["P_inverse_gain_negative_joint"] = float((jB < 0).mean())
        # Class balance breakpoints from confusion changes
        fp = lambda g: (int(((g > 0) & y).sum()), int(((g < 0) & y).sum()), int(((g > 0) & ~y).sum()), int(((g < 0) & ~y).sum()))
        res["changes_clean(fixPos,breakPos,fixNeg,breakNeg)"] = fp(gA); res["changes_inverse"] = fp(gB)
        out[f"{model}/{task}"] = res
print(json.dumps(out, indent=1, default=float))
