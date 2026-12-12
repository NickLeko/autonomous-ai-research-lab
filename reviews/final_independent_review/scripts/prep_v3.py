"""Build V3 new IMDB texts (private) using Astra's eligibility rules; exclusions per protocol."""
import json, re, random, sys
from pathlib import Path
import pyarrow.parquet as pq
ROOT = Path(__file__).resolve().parents[3]; R = ROOT / "outputs/final_independent_review"
clean = lambda t: re.sub(r"\s+", " ", t.replace("<br />", " ")).strip()
excl = set()
for f in ["cal.json", "test.json"]:
    for r in json.load(open(ROOT / "work/valence" / f)): excl.add(r["text"].lower())
for l in open(ROOT / "outputs/independent_review/data/new_items.jsonl"): excl.add(json.loads(l)["text"][len("Review: "):].lower())
rows = pq.read_table(ROOT / "outputs/independent_review/external/imdb/test.parquet").to_pylist()
g = [[], []]; seen = set()
for r in rows:
    t = clean(r["text"])
    if not 40 <= len(t) <= 280 or "<|" in t or re.search(r"\b(red|blue|folder)\b", t, re.I) or t.lower() in excl or t.lower() in seen: continue
    seen.add(t.lower()); g[int(r["label"])].append(t)
rng = random.Random(777001); items = []; texts = {"cal": [], "test": []}
for y in (0, 1):
    rng.shuffle(g[y])
    for k, t in enumerate(g[y][:96]):
        split = "cal" if k < 16 else "test"; i = f"movie.{split}.v3_{y}_{k}"
        texts[split].append(dict(id=i, text=t)); items.append(dict(id=i, domain="movie", split=split, y=y))
print("eligible", len(g[0]), len(g[1]))
W = R / "private_v3"; W.mkdir(exist_ok=True)
for s in texts: json.dump(texts[s], open(W / f"{s}.json", "w"))
json.dump(items, open(W / "labels.json", "w"))
