"""Fit on train totals, store independent predictions and post-hoc diagnostics."""

import csv
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import heads as h
import numpy as np
from data import ROOT, check, read

SIZES = (24, 96, 384, 1152)
SEEDS = (76123, 31081, 69873, 97421, 54690)


def main(cache, output, confirm=False):
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    timing = []
    src = {}
    rows = {}
    from confirm_data import SEEDS as NEW

    parts = (
        dict(rep="fresh", test="confirm", stress="challenge")
        if confirm
        else {p: p for p in ("dev", "rep", "test", "stress")}
    )
    rows["dev"] = []
    for part, filename in parts.items():
        filepath = ROOT / (filename + ".jsonl")
        info = json.loads((cache / (filename + ".json")).read_text())
        assert hashlib.sha256(filepath.read_bytes()).hexdigest() == info["sha256"]
        rows[part] = read(filepath)
        src[part] = np.load(cache / (filename + ".npz"))
        assert all(r["y"] == check(r) for r in rows[part])
    trains = rows["dev"][:1152] + rows["rep"]
    labels = np.array([check(r) for r in trains])
    assert len(trains) == 5 * 1152 and all(
        r["split"].startswith("train") for r in trains
    )
    assert len({tuple(r["items"]) for r in trains}) == len(trains)
    test = rows["test"] + rows["stress"]
    assert not {r["text"] for r in trains}.intersection(
        r["text"] for r in test + rows["dev"][1152:]
    )
    assert not {tuple(r["items"]) for r in trains}.intersection(
        tuple(r["items"]) for r in test
    )
    N = len(test)
    lengths = np.array([len(r["items"]) for r in test])
    groups = {int(n): np.flatnonzero(lengths == n) for n in np.unique(lengths)}

    def outputs(key):
        return np.concatenate([src[p][key] for p in ("test", "stress")])

    def inputs(key):
        if confirm:
            return src["rep"][key]
        return np.concatenate([src["dev"][key][:1152], src["rep"][key]])

    digits = outputs("digits")
    preds = {
        "direct": 1 + digits[:, 1:7].argmax(1),
        "free": outputs("free").astype(int) - info["digits"][0],
    }
    preds["free"][(preds["free"] < 0) | (preds["free"] > 9)] = -1
    weights = {}
    diag = []

    def measure(key, fn, *args):
        t = time.monotonic()
        ret = fn(*args)
        timing.append(dict(name=key, seconds=time.monotonic() - t))
        return ret

    for key in ["digits", "q4", "end24", "scores", "raw", "broken"]:
        print("Fitting", key, flush=True)
        neural = key in ("scores", "raw", "broken")
        if neural:
            x = (
                h.center(inputs(key))
                if confirm
                else h.center(
                    np.concatenate([src["dev"][key][:1152, :24], src["rep"][key]])
                )
            )
        else:
            x = inputs(key)
        models = {}
        for i, seed in enumerate(NEW if confirm else SEEDS):
            for n in SIZES if key in ("scores", "raw", "q4") else [1152]:
                sl = slice(i * 1152, i * 1152 + n)
                y = labels[sl]
                methods = [key]
                if n == 1152:
                    if confirm and key in ("raw", "scores"):
                        methods += ["cold" + key, "spec" + key]
                    if key == "raw":
                        methods.append("shuffled")
                for method in methods:
                    name = f"{method}_{n}_{i}"
                    if method == "shuffled":
                        y = np.random.default_rng(seed).permutation(y)
                    if neural:
                        if confirm and not method.startswith("cold"):
                            init = measure("init_" + name, h.spectral, x[sl], y)
                            head = (
                                init
                                if method.startswith("spec")
                                else measure(name, h.train, x[sl], y, init)
                            )
                        else:
                            head = measure(name, h.train, x[sl], y)
                    else:
                        head = measure(
                            name, h.fit, x[sl], y, 0.01 if key == "q4" else 0.1
                        )
                    models[name] = head
                    weights[name] = np.r_[head[0], head[1]]
                    preds[name] = np.full(N, -1, int)
                    if neural:
                        preds[name + "_soft"] = np.full(N, -1, int)
        del x
        if neural:
            for part, offset in [("test", 0), ("stress", len(rows["test"]))]:
                a = src[part][key]
                for length, ix in groups.items():
                    idx = ix[(ix >= offset) & (ix < offset + len(a))]
                    if not len(idx):
                        continue
                    z = measure("center_" + key, h.center, a[idx - offset, :length])
                    for name, head in models.items():
                        slots, soft = measure("infer_" + name, h.detect, z, head)
                        preds[name][idx] = slots.sum(1)
                        preds[name + "_soft"][idx] = soft
                        if "_1152_" in name:
                            # Evaluation only, after fitting. Never pass token IDs to detector.
                            for variant in sorted(set(test[j]["variant"] for j in idx)):
                                sub = np.array(
                                    [test[j]["variant"] == variant for j in idx]
                                )
                                truth = np.array(
                                    [
                                        [
                                            u == test[j]["target"]
                                            for u in test[j]["items"]
                                        ]
                                        for j in idx[sub]
                                    ]
                                )
                                guessed = slots[sub]
                                diag.append(
                                    [
                                        name,
                                        variant,
                                        (guessed & truth).sum(),
                                        (guessed & ~truth).sum(),
                                        (~guessed & truth).sum(),
                                        (~guessed & ~truth).sum(),
                                        (guessed == truth).all(1).sum(),
                                    ]
                                )
                del a
        else:
            z = outputs(key)
            for name, head in models.items():
                preds[name] = h.rounded(h.predict(z, head))
        assert time.monotonic() - start < 900
    assert all((v >= 0).all() for k, v in preds.items() if k != "free")
    np.savez(output / "heads.npz", **weights)
    with (output / "slots.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "variant", "tp", "fp", "fn", "tn", "perfect_lists"])
        wr.writerows(diag)
    with (output / "predictions.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["split", "id", "variant", "length", "y"] + list(preds))
        for j, r in enumerate(test):
            wr.writerow(
                [r["split"], r["id"], r["variant"], lengths[j], check(r)]
                + [p[j] for p in preds.values()]
            )
    (output / "cost.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                maxrss_mac_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                events=timing,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), "--confirm" in sys.argv)
