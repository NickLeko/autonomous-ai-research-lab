"""Replay the exploratory ablations on development cases. Results never merged with test."""

import csv
import sys
from pathlib import Path

import heads as h
import numpy as np
from data import ROOT, read


def main(cache, dest):
    a = np.load(cache / "dev.npz")
    rows = read(ROOT / "dev.jsonl")
    y = np.array([r["y"] for r in rows])
    length = np.array([len(r["items"]) for r in rows])
    mask = np.arange(48)[None, :] < length[:, None]
    variants = ["base", "rename", "words", "rephrase", "pad", "double", "retarget"]
    labels = np.array([r["variant"] if r["split"] == "dev" else "" for r in rows])
    table = [["method"] + variants]

    def log(k, p):
        table.append(
            [k] + [np.mean(p[labels == v] == y[labels == v]) for v in variants]
        )

    log("direct", 1 + a["digits"][:, 1:7].argmax(1))
    for k in ["digits"] + [k + str(j) for k in ["q", "end"] for j in range(4, 25, 4)]:
        x = a[k].astype(float)
        for alpha in [0.001, 0.01, 0.1, 1]:
            p = h.predict(x, h.fit(x[:1152], y[:1152], alpha))
            log(f"ridge-{k}-{alpha}", h.rounded(p))
            # Exploratory transductive calibration. Uses balanced prior, never used in a test.
            for variant in variants:
                for tok in set(r["target"] for r in rows):
                    ix = (labels == variant) & np.array(
                        [r["target"] == tok for r in rows]
                    )
                    if ix.any():
                        p[ix] += 3.5 - p[ix].mean()
            log(f"transductive-{k}-{alpha}", h.rounded(p))
    for key in ["scores", "raw", "broken"]:
        s = a[key].astype("f")
        for n in (24, 48):
            s[length == n, :n] = h.center(s[length == n, :n])
        if key == "scores":
            for c in [1, 2, 3, 4, 5, 6, 8, 10]:
                p = (s > c).sum(1)
                best = (p[:1152] == y[:1152, None]).mean(0).argmax()
                log(f"one-{c}-head{best}", p[:, best])
            for f, x in [
                ("abs", abs(s)),
                ("pos", s.clip(0)),
                ("sq", s.clip(0) ** 2),
                ("thr", (s > 2).astype("f")),
            ]:
                for alpha in [0.001, 0.1, 1]:
                    w, b = h.fit(x[:1152].sum(1), y[:1152], alpha)
                    u = x @ w.astype("f") + b / 24
                    log(f"{f}-{alpha}", np.rint((u * mask).sum(1)))
                    log(f"{f}-{alpha}-hard", ((u > 0.5) * mask).sum(1))
        for alpha in [0.01, 0.1, 1, 10]:
            for n in [24, 96, 384, 1152]:
                w, b = h.spectral(s[:n, :24], y[:n], alpha)
                log(f"eig-{key}-{n}-{alpha}", ((s @ w + b > 0) * mask).sum(1))
        if key == "broken":
            continue
        configs = (
            [(d, n, 150, 0.025) for d in (4, 8, 16, 24) for n in (24, 96, 384, 1152)]
            if key == "scores"
            else [
                (d, n, 300, 0.01)
                for d in (1, 2, 4, 8, 16, 24)
                for n in (24, 96, 384, 1152)
            ]
        )
        if key == "scores":
            configs += [
                (d, 1152, 300, lr) for d in (8, 16, 24) for lr in (0.003, 0.01, 0.04)
            ]
        for d, n, steps, lr in configs:
            x = s[:, :, : d * 14].copy()
            # Pilot used full unlabeled training SD even at early checkpoints.
            scale = x[:1152, :24].std((0, 1))
            z = x[:n, :24].copy()
            z /= scale
            w, b = h.train(z, y[:n], steps=steps, lr=lr, init=None, standardize=False)
            z = x / scale
            p = h.sigmoid(z @ w + b)
            tag = f"{key}-d{d}-n{n}-t{steps}-lr{lr}"
            log(tag, ((p > 0.5) * mask).sum(1))
            log(tag + "-soft", np.rint((p * mask).sum(1)))
        rep = np.load(cache / "rep.npz")[key]
        ry = np.array([r["y"] for r in read(ROOT / "rep.jsonl")])
        for i in range(5):
            sl = slice((i - 1) * 1152, i * 1152)
            x, t = (h.center(rep[sl]), ry[sl]) if i else (s[:1152, :24], y[:1152])
            for n in [384, 1152]:
                init = h.spectral(x[:n], t[:n])
                w, b = h.train(x[:n], t[:n], init)
                log(f"warm-{key}-{i}-{n}", ((s @ w + b > 0) * mask).sum(1))
    with dest.open("w") as f:
        csv.writer(f).writerows(table)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
