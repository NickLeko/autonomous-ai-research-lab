"""Verify delivered run, then independently regenerate primary tables in a temporary directory."""

import shutil
import tempfile
from pathlib import Path

import numpy as np

import audit
import exchange
import factorial
import score
import verify
from design import ROOT, get, make


def main():
    verify.check(ROOT, "second-lock.sha256")
    verify.main(ROOT / "results")
    seeds = set()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        make(base / "results/data")
        exchange.prepare(base / "exchange")
        for folder in ["results/data", "exchange"]:
            for key in ["cal", "short", "long"]:
                name = folder + "/" + key + ".jsonl"
                assert (ROOT / name).read_bytes() == (base / name).read_bytes()
                for row in get(base / folder, key)[0]:
                    item = tuple(row["symbols"])
                    assert item not in seeds
                    seeds.add(item)
        for folder in ["results", "exchange"]:
            for path in (ROOT / folder).iterdir():
                if path.is_file() and path.suffix != ".csv":
                    shutil.copyfile(path, base / folder / path.name)
        a, b = base / "results", base / "exchange"
        score.freeze(a)
        score.run(a)
        factorial.main(b)
        audit.main(b)
        for folder in ["results", "exchange"]:
            for f in (base / folder).glob("*.csv"):
                original = ROOT / folder / f.name
                if original.read_bytes() != f.read_bytes():
                    import csv

                    with original.open() as x, f.open() as y:
                        for row, col in zip(csv.reader(x), csv.reader(y), strict=True):
                            for u, v in zip(row, col, strict=True):
                                if u != v:
                                    assert np.isclose(float(u), float(v), atol=1e-6), (
                                        f.name
                                    )
                    print(f.name, "matched within numerical tolerance")
                else:
                    print(folder, f.name, "identical")
    print("Verified independent data and no duplicate lists in either study.")


if __name__ == "__main__":
    main()
