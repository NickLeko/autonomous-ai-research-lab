"""Read stage counters, counting repeated prompts across arms and checkpoints."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1] / "experiments"


def counters():
    for f in sorted((ROOT / "study").glob("*/*.json")):
        obj = json.loads(f.read_text())
        if 'batches' not in obj:
            continue
        batches = obj["batches"]
        n = sum(x["count"] for x in batches)
        assert n == len((ROOT / "study" / obj["source"]).read_text().splitlines())
        tokens = sum(x["count"] * x["tokens"] for x in batches)
        yield "study", n, tokens, obj["total_seconds"], obj["peak_mlx_bytes"]
    for f in sorted((ROOT / "forecast").glob("*/*cost.json")):
        obj = json.loads(f.read_text())
        runs = obj["runs"]
        yield ("forecast", sum(x["prompts"] for x in runs), sum(x["tokens"] for x in runs),
               obj["seconds"], obj["peak_mlx_bytes"])
    for f in sorted((ROOT / "native").glob("*/*cost.json")):
        for x in json.loads(f.read_text()):
            yield "native", x["prompts"], x["tokens"], x.get("with_audit", x["seconds"]), x["peak_bytes"]
    with (ROOT / "valence/tables/costs.csv").open() as f:
        for x in csv.DictReader(f):
            yield "valence", int(x["n"]), int(x["tokens"]), float(x["seconds"]), int(x["peak"])


def summarize():
    stages = list(counters())
    for k in ["study", "forecast", "native", "valence", "total"]:
        rows = [r for r in stages if k in (r[0], "total")]
        yield (k, len(rows), sum(r[1] for r in rows), sum(r[2] for r in rows),
               round(sum(r[3] for r in rows), 2), max(r[4] for r in rows))


if __name__ == "__main__":
    print("study stages prompts input_tokens seconds max_MLX_bytes")
    for record in summarize():
        print(*record)
