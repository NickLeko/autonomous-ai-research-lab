"""Fixed analysis for PROTOCOL_challenge.md. Reads scores/<cond>_<data>.jsonl. Writes results/challenge.json."""
import json, sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]
S = R / "scores"
CONDS = ["smol6", "smol32", "qwen4", "qwen32"]
SIGN = dict(pos=1, label=1, neg=-1, neg2=-1, neg3=-1, irr1=1, irr2=1)
B = 4000

def auc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    p, n = s[y], s[~y]
    return ((p[:, None] > n).mean() + 0.5 * (p[:, None] == n).mean())

def boot_idx(y, seed):
    rng = np.random.default_rng(seed); P, N = np.flatnonzero(y), np.flatnonzero(~y)
    return np.array([np.concatenate([rng.choice(P, len(P)), rng.choice(N, len(N))]) for _ in range(B)])

def q(a): return [float(np.quantile(a, .025)), float(np.quantile(a, .975))]

def fastauc_boot(s, y, idx):
    # AUC on each bootstrap sample via kernel weights
    y = np.asarray(y, bool); P, N = np.flatnonzero(y), np.flatnonzero(~y)
    K = (s[P][:, None] > s[N]).astype(float) + 0.5 * (s[P][:, None] == s[N])
    pos_map = {v: i for i, v in enumerate(P)}; neg_map = {v: i for i, v in enumerate(N)}
    out = []
    for ii in idx:
        wp = np.bincount([pos_map[v] for v in ii if v in pos_map], minlength=len(P))
        wn = np.bincount([neg_map[v] for v in ii if v in neg_map], minlength=len(N))
        out.append(wp @ K @ wn / (wp.sum() * wn.sum()))
    return np.array(out)

def load(cond, data, labels):
    rr = [json.loads(l) for l in open(S / f"{cond}_{data}.jsonl")]
    d = {}
    for r in rr: d.setdefault(r["prompt"], {})[r["id"]] = r
    return d

def analyze(data, evalsplit, calsplit, seed):
    labels = json.load(open(R / "data" / f"{data}_labels.json"))
    res = {}
    for cond in CONDS:
        f = S / f"{cond}_{data}.jsonl"
        if not f.exists(): continue
        d = load(cond, data, labels)
        any_p = next(iter(d.values()))
        ev = sorted(k for k, r in any_p.items() if r["split"] == evalsplit)
        ca = sorted(k for k, r in any_p.items() if r["split"] == calsplit)
        y = np.array([labels[k] for k in ev], bool); yc = np.array([labels[k] for k in ca], bool)
        idx = boot_idx(y, seed)
        rng = np.random.default_rng(seed + 1)
        cidx = boot_idx(yc, seed + 2)
        out = {}; gains = {}; rawboot = {}
        for p, rows in d.items():
            raw = np.array([rows[k]["a"] - rows[k]["b"] for k in ev]); rawc = np.array([rows[k]["a"] - rows[k]["b"] for k in ca])
            s = SIGN[p]; z = s * raw; zc = s * rawc; b = zc.mean()
            base = (z > 0) == y; adj = (z > b) == y; g = adj.astype(float) - base
            gains[p] = g
            ab = fastauc_boot(raw, y, idx); rawboot[p] = ab
            # joint (calibration-resampled) gain
            joint = np.array([(((z[ii] > zc[ci].mean()) == y[ii]).mean() - base[ii].mean()) for ii, ci in zip(idx, cidx)])
            tops = np.array([rows[k]["top_label"] for k in ev])
            cuts = np.r_[-np.inf, np.unique(z)]
            out[p] = dict(
                n=len(ev), top_first=int((tops == 1).sum()), top_second=int((tops == 0).sum()), top_other=int((tops == -1).sum()),
                min_raw=float(raw.min()), raw_auc=auc(raw, y), raw_auc_ci=q(ab), oriented_auc=auc(z, y), offset=float(b),
                before=float(base.mean()), after=float(adj.mean()), gain=float(g.mean()), gain_ci=q(g[idx].mean(1)), gain_joint_ci=q(joint),
                fixed=int((adj & ~base).sum()), broken=int((~adj & base).sum()),
                oracle_increasing=float(max(((z > c) == y).mean() for c in cuts)),
                oracle_decreasing=float(max(((z <= c) == y).mean() for c in cuts)) if True else None,
                option_mass=float(np.mean([np.exp(rows[k]["a"] - rows[k]["logZ"]) + np.exp(rows[k]["b"] - rows[k]["logZ"]) for k in ev])),
            )
        # C5 paired comparisons
        for irr in ["irr1", "irr2"]:
            if irr in rawboot and "neg" in rawboot:
                out[f"neg_minus_{irr}_rawauc"] = dict(value=out["neg"]["raw_auc"] - out[irr]["raw_auc"], ci=q(rawboot["neg"] - rawboot[irr]))
        if "pos" in gains and "neg" in gains:
            dg = gains["pos"] - gains["neg"]; out["signed_gain_diff"] = dict(value=float(dg.mean()), ci=q(dg[idx].mean(1)))
        # C7 labeled logistic baseline on neg prompt (and pos)
        for p in ["neg", "pos"]:
            if p not in d: continue
            raw = np.array([d[p][k]["a"] - d[p][k]["b"] for k in ev]); rawc = np.array([d[p][k]["a"] - d[p][k]["b"] for k in ca])
            P, N = np.flatnonzero(yc), np.flatnonzero(~yc); lab = {}
            for kk in [8, 16, 32, 96]:
                accs = []
                for _ in range(200 if kk < 96 else 1):
                    sel = np.r_[rng.choice(P, kk // 2, replace=False), rng.choice(N, kk // 2, replace=False)] if kk < 96 else np.r_[P, N]
                    x, t = rawc[sel], yc[sel].astype(float)
                    mu, sd = x.mean(), x.std() + 1e-9; xs = (x - mu) / sd; w = np.zeros(2)
                    for _ in range(500):  # ridge-regularised logistic regression, gradient descent
                        pr = 1 / (1 + np.exp(-(w[0] + w[1] * xs)))
                        gr = np.array([np.mean(pr - t), np.mean((pr - t) * xs) + 0.01 * w[1]])
                        w -= 1.0 * gr
                    pred = (w[0] + w[1] * (raw - mu) / sd) > 0
                    accs.append(float((pred == y).mean()))
                lab[kk] = dict(mean=float(np.mean(accs)), p10=float(np.quantile(accs, .1)), p90=float(np.quantile(accs, .9)))
            out[f"labeled_logistic_{p}"] = lab
        # C8 calibration sample size for mean-centring
        for p in ["pos", "neg"]:
            if p not in d: continue
            s = SIGN[p]; z = s * np.array([d[p][k]["a"] - d[p][k]["b"] for k in ev]); zc = s * np.array([d[p][k]["a"] - d[p][k]["b"] for k in ca])
            base = ((z > 0) == y).mean(); P, N = np.flatnonzero(yc), np.flatnonzero(~yc); ss = {}
            for kk in [4, 8, 16, 32, 96]:
                gg = []
                for _ in range(500 if kk < 96 else 1):
                    sel = np.r_[rng.choice(P, kk // 2, replace=False), rng.choice(N, kk // 2, replace=False)] if kk < 96 else np.r_[P, N]
                    gg.append(float(((z > zc[sel].mean()) == y).mean() - base))
                ss[kk] = dict(mean=float(np.mean(gg)), p05=float(np.quantile(gg, .05)), p95=float(np.quantile(gg, .95)), frac_negative=float(np.mean(np.array(gg) < 0)))
            out[f"calsize_{p}"] = ss
        res[cond] = out
    return res

if __name__ == "__main__":
    which = sys.argv[1]  # rep | new-dev | new-final
    if which == "rep": r = analyze("rep", "test", "cal", 4101)
    elif which == "new-dev": r = analyze("new", "dev", "cal", 4201)
    else: r = analyze("new", "final", "cal", 4301)
    (R / "results" / f"challenge_{which}.json").write_text(json.dumps(r, indent=1))
    for c, o in r.items():
        print("==", c)
        for p in ["pos", "neg", "neg2", "neg3", "irr1", "irr2", "label"]:
            if p in o:
                x = o[p]; print(f"  {p:5s} top1st {x['top_first']:3d} other {x['top_other']:3d} rawAUC {x['raw_auc']:.3f} [{x['raw_auc_ci'][0]:.3f},{x['raw_auc_ci'][1]:.3f}] acc {x['before']:.3f}->{x['after']:.3f} gain {x['gain']:+.4f} [{x['gain_ci'][0]:+.3f},{x['gain_ci'][1]:+.3f}] joint [{x['gain_joint_ci'][0]:+.3f},{x['gain_joint_ci'][1]:+.3f}] minraw {x['min_raw']:.3f} mass {x['option_mass']:.3f} orc+ {x['oracle_increasing']:.3f}")
        for k in ["neg_minus_irr1_rawauc", "neg_minus_irr2_rawauc", "signed_gain_diff"]:
            if k in o: print("  ", k, round(o[k]["value"], 4), [round(v, 4) for v in o[k]["ci"]])
        for k in ["labeled_logistic_neg", "calsize_neg", "calsize_pos"]:
            if k in o: print("  ", k, {kk: round(v["mean"], 4) for kk, v in o[k].items()})
