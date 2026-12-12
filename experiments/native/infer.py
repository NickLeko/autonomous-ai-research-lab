"""Native logits. Right padding follows all scored positions under the causal mask."""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from design import ARMS, MODELS, ROOT, TASKS, chat, sha


def run(stage, src, out, qpath, spath):
    assert stage in ("cal", "test")
    if stage == "test":
        for line in (out / "forecast.sha256").read_text().splitlines():
            h, f = line.split()
            assert sha(out / f) == h
    out.mkdir(exist_ok=True, parents=True)
    rows = [json.loads(s) for s in (src / (stage + ".jsonl")).read_text().splitlines()]
    assert all("y" not in r for r in rows) and len(rows) == (
        256 if stage == "cal" else 944
    )
    assert (
        sha(src / (stage + ".jsonl"))
        == (ROOT / "inputs.sha256")
        .read_text()
        .splitlines()[0 if stage == "cal" else 1]
        .split()[0]
    )
    selected = set()
    if stage == "test":
        for t in TASKS:
            for split, n in [("public", 16), ("fresh", 8)]:
                selected.update(
                    [r["id"] for r in rows if r["task"] == t and r["split"] == split][
                        :n
                    ]
                )
    stats = []
    for family, path in zip(MODELS, [qpath, spath]):
        start = time.monotonic()
        for line in (ROOT / (family + ".sha256")).read_text().splitlines():
            h, f = line.split()
            assert sha(path / f) == h
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        model, _ = load_model(path)
        mx.set_memory_limit(4 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        labels = [tok.encode(s).ids for s in ("Yes", "No")]
        assert all(len(z) == 1 for z in labels)
        yes, no = [z[0] for z in labels]
        ids = []
        keys = []
        for r in rows:
            for arm in ARMS:
                p = chat(r, family, arm)
                v = tok.encode(p).ids
                assert len(v) <= 320
                if len(keys) < 6:
                    assert all(
                        tok.encode(p + s).ids == v + [lab]
                        for s, lab in [("Yes", yes), ("No", no)]
                    )
                ids.append(v)
                keys.append([r["id"], r["task"], r["split"], arm])

        def batch(seqs, qa=False):
            l = max(map(len, seqs))
            x = mx.array([s + [0] * (l - len(s)) for s in seqs])
            h = model.model(x)
            logits = model.model.embed_tokens.as_linear(
                h[mx.arange(len(seqs)), mx.array([len(s) - 1 for s in seqs])]
            )
            if qa:
                for idx in (0, len(seqs) - 1):
                    native = model(mx.array([seqs[idx]]))[0, -1]
                    delta = mx.max(
                        mx.abs(native[[yes, no]] - logits[idx, [yes, no]])
                    ).item()
                    assert delta < 0.5, delta
                    qa_errors.append(float(delta))
            return logits.astype(mx.float32)

        qa_errors = []

        def chunks(order):
            order = sorted(order, key=lambda j: len(ids[j]))
            for start in range(0, len(order), 24):
                yield order[start : start + 24]

        records = [None] * len(ids)
        for k, ix in enumerate(chunks(range(len(ids)))):
            assert time.monotonic() - start < 900
            z = batch([ids[j] for j in ix], k in (0, 4, 12))
            best = mx.argmax(z, axis=1)
            logZ = mx.logsumexp(z, axis=1)
            vals = z[:, [yes, no]]
            z[:, yes] = -1e8
            z[:, no] = -1e8
            rest = mx.max(z, axis=1)
            mx.eval(best, vals, logZ, rest)
            for j, b, (v, u), norm, other in zip(
                ix, best.tolist(), vals.tolist(), logZ.tolist(), rest.tolist()
            ):
                a, t, s, arm = keys[j]
                records[j] = dict(
                    id=a,
                    task=t,
                    split=s,
                    arm=arm,
                    top=b,
                    yes=v,
                    no=u,
                    logZ=norm,
                    other=other,
                    top_label=int(b == yes) if b in (yes, no) else -1,
                    n=len(ids[j]),
                )
        seconds = time.monotonic() - start
        print(stage, family, "scored", len(records), seconds, qa_errors, flush=True)
        # Greedy, unrestricted continuation through four generated tokens or the end marker.
        gen = {j: [r["top"]] for j, r in enumerate(records) if r["id"] in selected}
        ends = {tok.token_to_id(s) for s in ["<|im_end|>", "<|endoftext|>"]}
        for _ in range(3):
            for ix in chunks([j for j, a in gen.items() if a[-1] not in ends]):
                logits = batch([ids[j] + gen[j] for j in ix])
                for j, b in zip(ix, mx.argmax(logits, axis=1).tolist()):
                    gen[j].append(b)
        for j, v in gen.items():
            answer = tok.decode(v, skip_special_tokens=True)
            m = re.match(r"^\s*(yes|no)\b", answer, re.I)
            records[j]["greedy"] = int(m.group(1).lower() == "yes") if m else -1
            records[j]["continuation"] = v
        (out / f"{stage}_{family}.jsonl").write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        )
        stats.append(
            dict(
                family=family,
                seconds=seconds,
                with_audit=time.monotonic() - start,
                qa=qa_errors,
                tokens=sum(map(len, ids)),
                prompts=len(ids),
                greedy=len(gen),
                peak_bytes=mx.get_peak_memory(),
                yes=yes,
                no=no,
            )
        )
        del model
        mx.clear_cache()
    (out / (stage + "_cost.json")).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    run(sys.argv[1], *map(Path, sys.argv[2:]))
