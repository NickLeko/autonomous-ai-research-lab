"""Offline score replay. Requires Python 3.12 and NumPy, no model or public text."""

from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import math
import shutil
import numpy as np
import analyze
import compare
import followup
import forecast
from design import ROOT, sha


def verify(path, file):
    for line in (path / file).read_text().splitlines():
        digest, name = line.split()
        assert sha(path / name) == digest, name


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_table(a, b):
    x, y = table(a), table(b)
    assert len(x) == len(y)
    for row, other in zip(x, y):
        assert row.keys() == other.keys()
        for key, v in row.items():
            if other[key] != v:
                assert math.isclose(
                    float(other[key]), float(v), abs_tol=1e-10, rel_tol=1e-10
                ), (a.name, key, other[key], v)


def audit(src, out, second, seen):
    verify(src, "forecast.sha256")
    for f in [src / "manifest.json", *src.glob("*.jsonl")]:
        shutil.copyfile(f, out / f.name)
    truth = {r["id"]: r for r in json.loads((out / "manifest.json").read_text())}
    hashes = {x["text_sha256"] for x in truth.values()}
    assert len(hashes) == len(truth) == (1248 if second else 1200)
    assert not seen.intersection(hashes)
    seen.update(hashes)
    metrics = table(src / ("methods.csv" if second else "metrics.csv"))
    for family, tok in [("qwen", [2753, 9454]), ("smol", [5230, 10539])]:
        for stage in ["cal", "test"]:
            rr = forecast.read(out, stage, family)
            assert {r["id"] for r in rr} == {
                k for k in truth if (truth[k]["split"] == "cal") == (stage == "cal")
            }
            assert len(rr) == len({(r["id"], r["arm"]) for r in rr})
            assert len(rr) == len({r["id"] for r in rr}) * (4 if second else 6)
            for r in rr:
                assert r["task"] == truth[r["id"]]["task"]
                win = max(r["yes"], r["no"], r["other"])
                idx = tok.index(r["top"]) if r["top"] in tok else -1
                assert (
                    idx == r["top_label"]
                    and win == [r["no"], r["yes"], r["other"]][idx]
                )
                assert win <= r["logZ"] + 1e-5
                if stage == "test":
                    assert idx >= 0
                if "greedy" in r:
                    assert r["greedy"] == idx and r["continuation"][0] == r["top"]
        print(
            src.name,
            family,
            len(rr),
            "test prompts,",
            sum(r["yes"] == r["no"] for r in rr),
            "ties,",
            sum("greedy" in r for r in rr),
            "greedy prefixes",
        )
        for m in metrics:
            if m["model"] != family:
                continue
            sub = [
                r
                for r in rr
                if r["task"] == m["task"]
                and r["arm"] == m["arm"]
                and (second or r["split"] == m["split"])
            ]
            y = np.array([truth[r["id"]]["y"] for r in sub], bool)
            z = np.array([r["yes"] - r["no"] for r in sub])
            if m["arm"].startswith("inverse"):
                z = -z
            # Rank sum with average ranks for ties, independent of the pairwise kernel.
            values, count = np.unique(z, return_counts=True)
            ranks = (count.cumsum() - (count - 1) / 2)[np.searchsorted(values, z)]
            n = y.sum()
            auc = (ranks[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
            assert abs(auc - float(m["oriented_auc" if second else "auc"])) < 1e-12
            before, after = (z > 0) == y, (z > float(m["offset"])) == y
            assert abs(after.mean() - before.mean() - float(m["gain"])) < 1e-12
            if (
                second
                and family == "smol"
                and m["task"] == "sst2"
                and m["offset_source"] == "old"
            ):
                print(
                    m["arm"],
                    "fixed",
                    sum(after & ~before),
                    "broken",
                    sum(before & ~after),
                )


def main():
    assert __debug__, "Use Python without -O"
    for name in ["lock.txt", "lock2.txt"]:
        verify(ROOT, name)
    if (ROOT / "release.sha256").exists():
        verify(ROOT, "release.sha256")
    with TemporaryDirectory() as tmp:
        one, two = [Path(tmp) / label for label in ["results", "replication"]]
        seen = set()
        for folder in [one, two]:
            folder.mkdir()
            audit(ROOT / folder.name, folder, folder == two, seen)
        forecast.main(one)
        analyze.main(one)
        followup.freeze(two)
        compare.main(one, two)
        for folder in [one, two]:
            src = ROOT / folder.name
            for p in src.glob("*.csv"):
                check_table(p, folder / p.name)
            assert json.loads((src / "decision.json").read_text()) == json.loads(
                (folder / "decision.json").read_text()
            )
    print(
        "Verified both protocol locks, forecast records, ranks, gains and all tables."
    )


if __name__ == "__main__":
    main()
