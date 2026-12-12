"""Offline demo and bounded end-to-end latency comparison. One held-out stream, no votes."""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from data import ROOT, prompt, read
from extract import Tokenizer, create_attention_mask, load_model, mx, score_row
from heads import center, detect


def load(path, folder):
    model, _ = load_model(path)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    w = np.load(folder / "heads.npz")["raw_1152_0"]
    digits = [tok.encode(str(i)).ids[0] for i in range(1, 7)]

    def infer(ids, n, adapt):
        x = mx.array(ids)
        m = model.model
        h = m.embed_tokens(x)
        mask = create_attention_mask(h, None)
        taps = []
        for layer in m.layers:
            if adapt:
                taps.append(score_row(layer, h, n + 10, n)[1])
            h = layer(h, mask, None)
        logits = m.embed_tokens.as_linear(m.norm(h[:, -1, :]))[:, digits]
        direct = mx.argmax(logits, 1) + 1
        if not adapt:
            return np.array(direct), None
        scores = mx.concatenate(taps, axis=2)
        mx.eval(scores, direct)
        slots, _ = detect(center(np.array(scores)), (w[:-1], w[-1]))
        return np.array(direct), slots

    return tok, infer


def benchmark(path, folder):
    tok, infer = load(path, folder)
    rows = read(ROOT / "confirm.jsonl")
    saved = list(csv.DictReader((folder / "predictions.csv").open()))
    records = []
    for variant in ["base", "pad"]:
        ix = [i for i, r in enumerate(rows) if r["variant"] == variant][:256]
        n = len(rows[ix[0]]["items"])
        tokens = [tok.encode(rows[i]["text"]).ids for i in ix]
        for on in [False, True]:
            infer(tokens[:32], n, on)
        for run in range(4):
            for on in [False, True] if run % 2 == 0 else [True, False]:
                t = time.monotonic()
                results = [infer(tokens[k : k + 32], n, on) for k in range(0, 256, 32)]
                dt = time.monotonic() - t
                if on:
                    pred = np.concatenate([s.sum(1) for _, s in results])
                    assert np.array_equal(
                        pred, [int(saved[j]["raw_1152_0"]) for j in ix]
                    )
                direct = np.concatenate([d for d, _ in results])
                changed = sum(a != int(saved[j]["direct"]) for j, a in zip(ix, direct))
                records.append(
                    dict(
                        n=n,
                        adapt=on,
                        round=run,
                        seconds=dt,
                        direct_disagreements=int(changed),
                    )
                )
    print(records)
    (folder / "benchmark.json").write_text(
        json.dumps(
            dict(
                batch=32, examples=256, records=records, peak_mlx=mx.get_peak_memory()
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    path, folder = map(Path, sys.argv[1:3])
    if sys.argv[3] == "--benchmark":
        benchmark(path, folder)
    else:
        q, *items = sys.argv[3:]
        tok, infer = load(path, folder)
        assert 1 <= len(items) <= 96 and all(
            x.isalpha() and len(tok.encode(" " + x).ids) == 1 for x in [q] + items
        )
        ids = tok.encode(prompt(items, q)).ids
        assert (
            len(ids) == 27 + len(items)
            and tok.decode([ids[len(items) + 10]]) == " " + q
        )
        d, s = infer([ids], len(items), True)
        print(
            "Direct 1–6",
            int(d[0]),
            " | Adapted",
            int(s.sum()),
            " | Predicted slots (1-based)",
            (np.flatnonzero(s) + 1).tolist(),
        )
