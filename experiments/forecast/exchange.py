"""Generate per-position logits and paired reference differences without fitting."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from design import N, digest, generate, get, render


def prepare(path):
    path.mkdir(parents=True, exist_ok=True)
    for tag, n, seed in [
        ("cal", 24, 851229),
        ("short", 24, 851239),
        ("long", 192, 851243),
    ]:
        (path / (tag + ".jsonl")).write_text(
            "".join(
                json.dumps(r, separators=(",", ":")) + "\n" for r in generate(n, seed)
            )
        )


def run(mode, model, path):
    from measure import B, Tokenizer, W, forward, load_model, mx, project

    assert mode in ("cal", "test")
    if mode == "test":
        for row in (path / "calibration.sha256").read_text().splitlines():
            sha, file = row.split()
            assert digest(path / file) == sha
    assert (
        digest(model / "model.safetensors")
        == "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153"
    )
    start = time.monotonic()
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    m = load_model(model)[0].model
    mx.set_cache_limit(512 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    w = W["scores"].astype(float)
    plans = (
        [("cal", "familiar")]
        if mode == "cal"
        else [("short", "familiar")]
        + [("long", v) for v in ["familiar", "letters", "words"]]
    )
    log = []
    for tag, arm in plans:
        t = time.monotonic()
        rows, y = get(path, tag)
        n = y.shape[1]
        ids = [tok.encode(render(r, arm)).ids for r in rows]
        assert all(len(v) == n + 27 for v in ids)
        assert np.array_equal(
            [[v[n + 10] == i for i in v[5 : 5 + n][::-1]] for v in ids], y
        )
        dist = 6 + np.arange(n) * 23 / (n - 1)
        shuff = dist[np.random.default_rng(851251).permutation(n)]
        acc = []
        for i in range(0, N, B):
            assert time.monotonic() - start < 900
            q, k, _ = forward(m, mx.array(ids[i : i + B]), n, n + 10, False)
            batch = {}
            for name, d in [
                ("A", np.arange(6, 30)),
                ("I", dist),
                ("P", shuff),
                ("O", np.arange(n) + 6),
            ]:
                if mode == "cal" and name not in ("A", "I"):
                    continue
                s = np.asarray(project(q, k, d, name == "A")).astype(float)
                med = np.median(s, axis=1)
                batch[name] = ((s - med[:, None, :]) @ w[:, :-1].T + w[:, -1]).astype(
                    "f"
                )
                if name == "A":
                    anchor = med
                if name == "I":
                    batch["delta"] = (med - anchor) @ w[:, :-1].T
            acc.append(batch)
        vals = {name: np.concatenate([r[name] for r in acc]) for name in acc[0]}
        if mode == "cal":
            (path / "constants.json").write_text(
                json.dumps(vals["delta"].mean(0).tolist())
            )
            np.save(path / "short_deltas.npy", vals["delta"])
            files = [
                "constants.json",
                "short_deltas.npy",
                "short.jsonl",
                "long.jsonl",
                "cal.jsonl",
            ]
            (path / "calibration.sha256").write_text(
                "".join(digest(path / f) + "  " + f + "\n" for f in files)
            )
        else:
            np.savez_compressed(path / (tag + "_" + arm + ".npz"), truth=y, **vals)
        log.append(
            dict(
                tag=tag,
                arm=arm,
                seconds=time.monotonic() - t,
                prompts=N,
                tokens=N * len(ids[0]),
            )
        )
        print(log[-1], flush=True)
    (path / (mode + "_cost.json")).write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_mlx_bytes=mx.get_peak_memory(),
                runs=log,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
