"""Offline integrity, split and score checks. Standard library only."""

import csv
import hashlib
from pathlib import Path

from data import ROOT, check, read


def verify():
    cases = {}
    for file in ["pretest", "confirm"]:
        for line in (ROOT / "results" / (file + ".sha256")).read_text().splitlines():
            sha, name = line.split()
            path = ROOT / Path(name).name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path
            if path.suffix == ".jsonl":
                cases[path.stem] = read(path)
    seen = set()
    for part, records in cases.items():
        assert all(r["y"] == check(r) for r in records)
        prompts = {r["text"] for r in records}
        assert not seen.intersection(prompts)
        seen.update(prompts)
    train = cases["rep"] + cases["fresh"] + cases["dev"][:1152]
    evaluation = cases["dev"][1152:] + sum(
        [cases[k] for k in ["test", "stress", "confirm", "challenge"]], []
    )
    lists = {tuple(r["items"]) for r in train}
    assert len(lists) == 11520 and lists.isdisjoint(
        {tuple(r["items"]) for r in evaluation}
    )
    for j in range(0, len(train), 6):
        assert sorted(r["y"] for r in train[j : j + 6]) == list(range(1, 7))
    for folder, first, second in [
        ("results", "test", "stress"),
        ("replication", "confirm", "challenge"),
    ]:
        with (ROOT / folder / "predictions.csv").open() as f:
            rows = list(csv.DictReader(f))
        groups = {}
        for r, t in zip(rows, cases[first] + cases[second], strict=True):
            assert all(r[k] == str(t[k]) for k in ("split", "id", "variant", "y"))
            groups.setdefault(r["variant"], []).append(r)
        assert len(rows) == 6900
        groups["extrapolated"] = [r for r in groups["double"] if int(r["y"]) > 6]
        groups["within"] = [r for r in groups["double"] if int(r["y"]) <= 6]
        with (ROOT / folder / "metrics.csv").open() as f:
            for row in csv.DictReader(f):
                m = row["method"]
                group = groups[row["variant"]]
                assert len(group) == int(row["cases"])
                cols = (
                    [m]
                    if m in ("direct", "free")
                    else [
                        m.replace("_soft", "")
                        + f"_{i}"
                        + ("_soft" if m.endswith("_soft") else "")
                        for i in range(5)
                    ]
                )
                acc = [sum(r[c] == r["y"] for r in group) / len(group) for c in cols]
                assert abs(sum(acc) / len(acc) - float(row["accuracy"])) < 1e-10
                if len(acc) == 5:
                    assert all(
                        abs(a - float(row[f"seed{i}"])) < 1e-10
                        for i, a in enumerate(acc)
                    )
        with (ROOT / folder / "slots.csv").open() as f:
            for r in csv.DictReader(f):
                g = groups[r["variant"]]
                assert int(r["tp"]) + int(r["fn"]) == sum(int(a["y"]) for a in g)
                assert int(r["tp"]) + int(r["fp"]) == sum(int(a[r["model"]]) for a in g)
    print(
        "PASS — 7 data hashes, two protocols, extractor, 11,520 unique training lists, disjoint held-out lists, all labels, per-seed accuracies and slot totals."
    )


if __name__ == "__main__":
    verify()
