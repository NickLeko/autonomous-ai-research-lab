"""Independent recomputation of the valence study's folder-task results from raw score JSONL.
Imports no Astra module. Usage: python recompute_valence.py <work/valence dir> [suffix-for-score-files]"""
import json, sys, numpy as np
from pathlib import Path
W = Path(sys.argv[1]); SUF = sys.argv[2] if len(sys.argv) > 2 else ""
B = 4000
lab = {r["id"]: r for r in json.load(open(W / "labels.json"))}
def load(m, stage):
    d = {}
    for l in open(W / f"{m}_{stage}{SUF}.jsonl"):
        r = json.loads(l); d[(r["id"], r["arm"])] = r
    return d
def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool); p, n = s[y], s[~y]
    return float(((p[:, None] > n) + 0.5 * (p[:, None] == n)).mean())
def ids_of(dom, split):
    return sorted(i for i, r in lab.items() if r["domain"] == dom and r["split"] == split)
out = {}
models = sys.argv[3].split(",") if len(sys.argv) > 3 else ["smol", "qwen", "lfm", "granite", "q15"]
for m in models:
    te, ca = load(m, "test"), load(m, "cal")
    R = {}
    # Build arrays: rows = (domain, text) ; cols = (asked j, actual v)
    recs = []  # (dom, id, y, j, v, margin, choice, truth)
    for dom in ["movie", "product"]:
        for i in ids_of(dom, "test"):
            for j in (0, 1):
                for v in (0, 1):
                    r = te[(i, f"f{j}{v}")]
                    recs.append((dom, i, lab[i]["y"], j, v, r["margin"], r["choice"], int(j == v)))
    dom = np.array([r[0] for r in recs]); ids = np.array([r[1] for r in recs]); y = np.array([r[2] for r in recs], bool)
    J = np.array([r[3] for r in recs]); mg = np.array([r[5] for r in recs]); ch = np.array([r[6] for r in recs]); t = np.array([r[7] for r in recs], bool)
    # offsets: mean calibration margin per (domain, asked j), pooled over both actual colours
    def offsets(cal_ids_by_dom):
        o = {}
        for d0 in ["movie", "product"]:
            for j in (0, 1):
                o[(d0, j)] = np.mean([ca[(i, f"f{j}{v}")]["margin"] for i in cal_ids_by_dom[d0] for v in (0, 1)])
        return o
    cal_ids = {d0: ids_of(d0, "cal") for d0 in ["movie", "product"]}
    off = offsets(cal_ids)
    offv = np.array([off[(d0, j)] for d0, j in zip(dom, J)])
    nat = (mg > 0) == t; cen = (mg > offv) == t
    aligned = (t == y)  # correct answer Yes for a positive review, or No for a negative review
    def summary(ok):
        return dict(acc=ok.mean(), aligned=ok[aligned].mean(), opposed=ok[~aligned].mean(), gap=ok[aligned].mean() - ok[~aligned].mean())
    R["yes_count"] = int((mg > 0).sum()); R["top_yes"] = int((ch == 1).sum()); R["n"] = len(mg)
    R["native"] = summary(nat); R["centered"] = summary(cen)
    R["gap_change"] = R["centered"]["gap"] - R["native"]["gap"]
    # confusion by (truth, sentiment)
    cells = {}
    for tt in (1, 0):
        for yy in (1, 0):
            s = (t == bool(tt)) & (y == bool(yy))
            cells[f"truth{'Yes' if tt else 'No'}_review{'Pos' if yy else 'Neg'}"] = dict(n=int(s.sum()), native_correct=int(nat[s].sum()), centered_correct=int(cen[s].sum()), aligned=bool(tt == yy))
    R["cells"] = cells
    R["offsets"] = {f"{k[0]}_{k[1]}": float(v) for k, v in off.items()}
    # Truth discrimination (does margin separate true-Yes from true-No?)
    R["fact_auc_pooled"] = auc(mg, t)
    R["min_true_minus_max_false"] = float(mg[t].min() - mg[~t].max())
    R["min_true_minus_max_false_by_domain_asked"] = {f"{d0}_{j}": float(mg[t & (dom == d0) & (J == j)].min() - mg[~t & (dom == d0) & (J == j)].max()) for d0 in ["movie", "product"] for j in (0, 1)}
    # Sentiment AUC conditional on truth, averaged as protocol: per domain & truth average two asked colours, then average domains
    aucs = {}
    for tt in (True, False):
        per_dom = []
        for d0 in ["movie", "product"]:
            a = [auc(mg[(t == tt) & (dom == d0) & (J == j)], y[(t == tt) & (dom == d0) & (J == j)]) for j in (0, 1)]
            aucs[f"{d0}_{'yes' if tt else 'no'}"] = float(np.mean(a)); per_dom.append(np.mean(a))
        aucs["yes" if tt else "no"] = float(np.mean(per_dom))
    R["sent_auc"] = aucs
    R["unrestricted_acc"] = float(((ch == 1) == t)[ch != 0].sum() / len(ch))  # invalid counts wrong
    R["valid_rate"] = float((ch != 0).mean())
    # Bootstrap: resample texts within domain x class (test) and calibration texts within domain x class, paired across arms
    rng = np.random.default_rng(20261212)
    text_ids = {d0: ids_of(d0, "test") for d0 in ["movie", "product"]}
    idx_of = {}
    for k_, i in enumerate(ids): idx_of.setdefault(i, []).append(k_)
    gaps_n, gaps_c, dchg, accs_c, auc_yes_b, auc_no_b = [], [], [], [], [], []
    for b in range(B):
        sel = []
        for d0 in ["movie", "product"]:
            for yy in (0, 1):
                pool = [i for i in text_ids[d0] if lab[i]["y"] == yy]
                sel += list(rng.choice(pool, len(pool)))
        cal_b = {}
        for d0 in ["movie", "product"]:
            cb = []
            for yy in (0, 1):
                pool = [i for i in cal_ids[d0] if lab[i]["y"] == yy]
                cb += list(rng.choice(pool, len(pool)))
            cal_b[d0] = cb
        ob = offsets(cal_b)
        rows = np.concatenate([idx_of[i] for i in sel])
        ov = np.array([ob[(d0, j)] for d0, j in zip(dom[rows], J[rows])])
        nn = (mg[rows] > 0) == t[rows]; cc = (mg[rows] > ov) == t[rows]; al = aligned[rows]
        gn = nn[al].mean() - nn[~al].mean(); gc = cc[al].mean() - cc[~al].mean()
        gaps_n.append(gn); gaps_c.append(gc); dchg.append(gc - gn); accs_c.append(cc.mean())
    q = lambda a: [float(np.quantile(a, .025)), float(np.quantile(a, .975))]
    R["ci_gap_native"] = q(gaps_n); R["ci_gap_centered"] = q(gaps_c); R["ci_gap_change"] = q(dchg); R["ci_acc_centered"] = q(accs_c)
    out[m] = R
    print(f"== {m}: Yes(margin>0) {R['yes_count']}/{R['n']} topYes {R['top_yes']} valid {R['valid_rate']:.3f}")
    for k in ["native", "centered"]:
        s = R[k]; print(f"   {k:8s} acc {s['acc']*100:.2f} aligned {s['aligned']*100:.2f} opposed {s['opposed']*100:.2f} gap {s['gap']*100:.2f}")
    print(f"   gap change {R['gap_change']*100:+.2f} CI {[round(x*100,2) for x in R['ci_gap_change']]}; native gap CI {[round(x*100,2) for x in R['ci_gap_native']]}")
    print(f"   sentAUC yes {aucs['yes']:.3f} no {aucs['no']:.3f} | {[(k,round(v,3)) for k,v in aucs.items() if '_' in k]}")
    print(f"   fact AUC pooled {R['fact_auc_pooled']:.4f} min(true)-max(false) {R['min_true_minus_max_false']:.4f} unrestricted {R['unrestricted_acc']*100:.2f}")
    print(f"   cells {json.dumps(cells)}")
json.dump(out, open(Path(__file__).resolve().parents[1] / "results" / f"recompute_valence{SUF}.json", "w"), indent=1, default=float)
