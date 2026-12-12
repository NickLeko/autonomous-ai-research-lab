"""Fixed backbone. Only the readout sees remapped distances. Requires a local MLX checkpoint."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from design import ARMS, ROOT, N, digest, get, offsets, render, tiles

B = 16
W = np.load(ROOT / "detectors.npz")


def forward(m, ids, n, j, check):
    b, l = ids.shape
    h = m.embed_tokens(ids)
    mask = create_attention_mask(h, None)
    qs = []
    ks = []
    ref = []
    for block in m.layers:
        a = block.self_attn
        x = block.input_layernorm(h)
        q = a.q_proj(x).reshape(b, l, 14, 64).transpose(0, 2, 1, 3)
        k = a.k_proj(x).reshape(b, l, 2, 64).transpose(0, 2, 1, 3)
        qs.append(q[:, :, j, :].reshape(b, 2, 7, 64))
        ks.append(k[:, :, 5 : 5 + n, :][:, :, ::-1, :])
        if check:
            qr = a.rope(q)[:, :, j, :].reshape(b, 2, 7, 64)
            kr = a.rope(k)[:, :, 5 : 5 + n, :][:, :, ::-1, :]
            ref.append(((qr @ kr.swapaxes(-1, -2)) / 8).reshape(b, 14, n))
        h = block(h, mask, None)
    q = mx.stack(qs, axis=1).astype(mx.float32)
    k = mx.stack(ks, axis=1).astype(mx.float32)
    out = mx.concatenate(ref, axis=1).transpose(0, 2, 1) if check else None
    mx.eval(q, k, h)
    return q, k, out


def sincos(d):
    angles = -np.asarray(d)[:, None] * (1e6 ** (-np.arange(32) / 32))
    return np.cos(angles).astype("f"), np.sin(angles).astype("f")


def project(q, k, d, avg=False):
    c, s = sincos(d)
    if avg:
        c, s = c.mean(0), s.mean(0)
    c, s = mx.array(c), mx.array(s)
    x, y = k[..., :32], k[..., 32:]
    kr = mx.concatenate([x * c - y * s, y * c + x * s], axis=-1)
    return (
        ((q @ kr.swapaxes(-1, -2)) / 8)
        .reshape(q.shape[0], 336, k.shape[-2])
        .transpose(0, 2, 1)
    )


def classify(s, view="scores"):
    z = np.asarray(s, dtype="f")
    z = z - np.median(z, axis=1, keepdims=True)
    w = W[view]
    return (z @ w[:, :-1].T + w[:, -1]) > 0


def run(mode, model_path, folder):
    start = time.monotonic()
    assert mode in ("forecast", "test")
    assert (
        digest(model_path / "model.safetensors")
        == "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153"
    )
    tok = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    m = load_model(model_path)[0].model
    mx.set_cache_limit(512 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    folder.mkdir(parents=True, exist_ok=True)
    if mode == "test":
        for line in (folder / "forecast.sha256").read_text().splitlines():
            sha, f = line.split()
            assert digest(folder / f) == sha
        with np.load(folder / "means.npz") as a:
            qbar, kbar = mx.array(a["q"]), mx.array(a["k"])
    runs = (
        [("cal", "familiar")]
        if mode == "forecast"
        else [("short", "familiar")] + [("long", a) for a in ARMS]
    )
    stats = []
    tile = tiles()
    for tag, arm in runs:
        t = time.monotonic()
        rows, truth = get(folder / "data", tag)
        n = truth.shape[1]
        gap = 16 if arm == "gap" else 0
        j = n + 10 + gap
        ids = [tok.encode(render(r, arm)).ids for r in rows]
        assert all(len(v) == n + 27 + gap for v in ids)
        assert np.array_equal(
            [[v[j] == i for i in v[5 : 5 + n][::-1]] for v in ids], truth
        )
        res = {}
        qa = []
        ka = []
        errors = []

        def add(key, value):
            res.setdefault(key, []).append(np.asarray(value))

        d = np.arange(n) + 6 + gap
        if mode == "test":
            common = project(qbar, mx.broadcast_to(kbar, (1, 24, 2, n, 64)), d)
        for i in range(0, N, B):
            assert time.monotonic() - start < 900
            q, k, ref = forward(m, mx.array(ids[i : i + B]), n, j, i == 0)
            ordinary = project(q, k, d)
            if i == 0:
                ref = np.asarray(ref, dtype="f")
                test = np.asarray(ordinary)
                err = float(np.linalg.norm(ref - test) / np.linalg.norm(ref))
                delta = float(np.mean(classify(ref) != classify(test)))
                errors = [err, delta]
                print("QA", tag, arm, errors, flush=True)
                assert err < 0.003 and delta < 0.01
            if mode == "forecast":
                qa.append(np.array(q))
                ka.append(np.array(k))
                continue
            add("standard", classify(ordinary))
            raw = project(q, k, [0])
            add("pre", classify(raw, "raw"))
            add("zero", classify(raw))
            add("fixed", classify(project(q, k, [18])))
            add("average", classify(project(q, k, np.arange(6, 30), True)))
            add("interpolate", classify(project(q, k, 6 + np.arange(n) * 23 / (n - 1))))
            add("clamp", classify(project(q, k, np.minimum(d, 29))))
            add("subtract", classify(ordinary - common))
            if n == 192:
                add("permute", classify(project(q, k, d[offsets()])))
                if i == 0:
                    assert np.array_equal(
                        classify(raw, "raw"),
                        classify(project(q, k, d[offsets()] * 0), "raw"),
                    )
        if mode == "forecast":
            qa = np.concatenate(qa)
            ka = np.concatenate(ka)
            qm = qa.mean(axis=0, keepdims=True, dtype=np.float64).astype("f")
            km = ka.mean(axis=(0, 3), keepdims=True, dtype=np.float64).astype("f")
            np.savez(folder / "means.npz", q=qm, k=km)
            d = np.arange(192) + 6
            common = project(
                mx.array(qm), mx.broadcast_to(mx.array(km), (1, 24, 2, 192, 64)), d
            )
            for i in range(0, N, B):
                q = mx.array(qa[i : i + B])
                k = mx.array(
                    np.take_along_axis(
                        ka[i : i + B], tile[i : i + B, None, None, :, None], axis=3
                    )
                )
                add("forecast", classify(project(q, k, d)))
                add("meanonly", classify(project(q, k, [18]) + common))
            truth = np.take_along_axis(truth, tile, axis=1)
        res = {key: np.concatenate(v) for key, v in res.items()}
        outfile = "synthetic" if mode == "forecast" else tag + "_" + arm
        np.savez_compressed(folder / (outfile + ".npz"), truth=truth, **res)
        stats.append(
            dict(
                file=outfile,
                seconds=time.monotonic() - t,
                prompts=N,
                tokens=N * len(ids[0]),
                qa=errors,
            )
        )
        print(stats[-1], flush=True)
    report = dict(
        seconds=time.monotonic() - start,
        peak_mlx_bytes=mx.get_peak_memory(),
        batch=B,
        runs=stats,
    )
    (folder / (mode + "_cost.json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
