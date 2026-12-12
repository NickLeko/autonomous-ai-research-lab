"""Build D-rep (Astra's SST-2 items, text verified by manifest hash) and D-new (IMDB) item files."""
import json, hashlib, random, re, sys
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[3]  # project root
NAT = ROOT / "outputs/native"; R = ROOT / "outputs/independent_review"
sh = lambda s: hashlib.sha256(s.encode()).hexdigest()
out = R / "data"; out.mkdir(exist_ok=True)
sst = pq.read_table(ROOT / "work/native/sst2.parquet").to_pylist()
def sst_items(man, split):
    rows = []
    for r in json.load(open(man)):
        if r["task"] != "sst2" or r["split"] != split: continue
        i = int(r["id"].split("-")[1]); t = "Review: " + sst[i]["sentence"].strip()
        assert sh(t) == r["text_sha256"], r["id"]
        assert int(sst[i]["label"] == 1) == r["y"]
        rows.append(dict(id=r["id"], text=t, y=r["y"], split=split))
    return rows
rep = sst_items(NAT / "results/manifest.json", "cal") + sst_items(NAT / "replication/manifest.json", "test")
assert sum(r["split"] == "cal" for r in rep) == 96 and sum(r["split"] == "test" for r in rep) == 320
# D-new IMDB
im = pq.read_table(R / "external/imdb/test.parquet").to_pylist()
seen, groups = set(), [[], []]
for i, r in enumerate(im):
    t = re.sub(r"\s+", " ", r["text"].replace("<br />", " ")).strip()
    if len(t) > 500 or "<|im_" in t: continue
    k = t.lower()
    if k in seen: continue
    seen.add(k); groups[int(r["label"])].append(dict(id=f"imdb-{i}", text="Review: " + t, y=int(r["label"])))
rng = random.Random(20261211)
new = []
for g in groups:
    rng.shuffle(g); assert len(g) >= 240
    for j, r in enumerate(g[:240]):
        new.append(dict(**r, split="cal" if j < 48 else ("dev" if j < 80 else "final")))
rng.shuffle(new)
print("imdb eligible", len(groups[0]), len(groups[1]))
for name, rows in [("rep", rep), ("new", new)]:
    (out / f"{name}_items.jsonl").write_text("".join(json.dumps({k: v for k, v in r.items() if k != "y"}) + "\n" for r in rows))
    (out / f"{name}_labels.json").write_text(json.dumps({r["id"]: r["y"] for r in rows}))
    print(name, len(rows), {s: sum(r["split"] == s for r in rows) for s in ["cal", "dev", "final", "test"]})
