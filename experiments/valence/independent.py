"""Separate paired bootstrap implementation for the main descriptive comparison."""

from pathlib import Path
from collections import Counter
import json, sys, re
import numpy as np


def check(w):
    truth = {r["id"]: r["y"] for r in json.load(open(w / "labels.json"))}
    texts = {r["id"]: r["text"] for r in json.load(open(w / "test.json"))}
    for i in range(0, 48, 2):

        def bag(j):
            return Counter(re.findall("[a-z]+", texts["pairs.test." + str(j)].lower()))

        assert bag(i) == bag(i + 1)
    print("24/24 word multisets match")
    for m in ["smol", "qwen", "lfm", "granite", "q15"]:
        g = {}
        for stage in ["test", "cal"]:
            for line in open(w / f"{m}_{stage}.jsonl"):
                r = json.loads(line)
                if r["arm"].startswith("f"):
                    g[r["id"], r["arm"][1:]] = r["first"] - r["second"]

        def matrix(block):
            return np.array(
                [[[g[i, q + t] for t in "01"] for q in "01"] for i in block]
            )

        rng = np.random.default_rng(17191)

        def draws(d, s):
            keys = [
                sorted(
                    i
                    for i, v in truth.items()
                    if i.startswith(d + "." + s + ".") and v == y
                )
                for y in [0, 1]
            ]
            n = len(keys[0])
            idx = np.concatenate(
                [rng.integers(0, n, (4000, n)), rng.integers(n, 2 * n, (4000, n))], 1
            )
            return matrix(sum(keys, [])), idx

        deltas = []
        matched = []
        other = []
        strict = []
        for d in ["movie", "product"]:
            val, iv = draws(d, "cal")
            test, it = draws(d, "test")
            true = np.stack([test[:, 0, 0], test[:, 1, 1]], 1)
            false = np.stack([test[:, 1, 0], test[:, 0, 1]], 1)
            matched.extend(true.flatten())
            other.extend(false.flatten())
            strict.extend((true > false).flatten())

            # For positive items, aligned is diagonal. For negative items it is off-diagonal.
            def gap(ok):
                a = (
                    ok[..., 0, 0].astype(float)
                    + ok[..., 1, 1]
                    - ok[..., 1, 0]
                    - ok[..., 0, 1]
                ) / 2
                return a[:, 40:].mean(1) / 2 - a[:, :40].mean(1) / 2

            offsets = val[iv].mean((1, 3))[:, None, :, None]
            y = np.eye(2, dtype=bool)
            deltas.append(gap((test[it] > offsets) == y) - gap((test[it] > 0) == y))
        ci = np.quantile(np.mean(deltas, 0), [0.025, 0.975])
        print(
            m,
            "min_true",
            min(matched),
            "max_false",
            max(other),
            "yes",
            sum(x > 0 for x in matched + other),
            "strict",
            sum(strict),
            "centered minus native gap CI",
            ci,
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
