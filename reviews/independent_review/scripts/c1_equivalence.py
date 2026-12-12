import json, sys, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; N = R.parent / "native"
out = {}
for cond, fam in [("smol6", "smol"), ("qwen4", "qwen")]:
    mine = {}
    for l in open(R / "scores" / f"{cond}_rep.jsonl"):
        r = json.loads(l)
        if r["prompt"] in ("pos", "neg"): mine[(r["id"], {"pos": "clean", "neg": "inverse"}[r["prompt"]])] = r
    theirs = {}
    for f in [N / f"results/cal_{fam}.jsonl", N / f"replication/test_{fam}.jsonl"]:
        for l in open(f):
            r = json.loads(l)
            if r["arm"] in ("clean", "inverse") and r["task"] == "sst2" and (r.get("split", "x") == "cal" or "replication" in str(f)):
                theirs[(r["id"], r["arm"])] = r
    keys = [k for k in mine if k in theirs]
    d = np.array([abs((mine[k]["a"] - mine[k]["b"]) - (theirs[k]["yes"] - theirs[k]["no"])) for k in keys])
    agree = np.mean([mine[k]["top"] == theirs[k]["top"] for k in keys])
    out[cond] = dict(n=len(keys), max_abs_margin_diff=float(d.max()), mean_abs=float(d.mean()), top_agreement=float(agree), pass_=bool(d.max() < 0.25 and agree >= 0.99))
print(json.dumps(out, indent=1)); (R / "results/c1_equivalence.json").write_text(json.dumps(out, indent=1))
