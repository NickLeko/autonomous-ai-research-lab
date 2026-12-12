"""Post-protocol numerical audit using MLX's ordinary absolute rotations, on every primary list."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from design import N, get, render
from measure import B, Tokenizer, classify, forward, load_model, mx
from score import corr, detrend, profile, rate


def main(model, path):
    t = time.monotonic()
    m = load_model(model)[0].model
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    mx.set_cache_limit(512 * 1024**2)
    mx.set_memory_limit(4 * 1024**3)
    rows, y = get(path / "data", "long")
    ids = [tok.encode(render(r, "familiar")).ids for r in rows]
    out = []
    for i in range(0, N, B):
        assert time.monotonic() - t < 180
        _, _, ref = forward(m, mx.array(ids[i : i + B]), 192, 202, True)
        out.append(classify(ref))
    p = np.concatenate(out)
    prev = np.load(path / "long_familiar.npz")["standard"]
    f = detrend(profile(path)[0][96:].mean(1))
    z = detrend(rate(y, p)[96:].mean(1))
    stats = dict(
        seconds=time.monotonic() - t,
        peak_mlx_bytes=mx.get_peak_memory(),
        disagree=float((p != prev).mean()),
        r=float(corr(f, z)),
        exact=float((p.sum(1) == y.sum(1)[:, None]).mean()),
    )
    np.savez_compressed(path / "precision.npz", ordinary_native=p)
    (path / "precision.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
