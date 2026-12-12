"""A separate 2 x 2 experiment on previously unused texts."""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from design import MODELS, QUESTIONS, ROOT, SYS, item, sha
from forecast import save

TASK = ["sst2", "news", "yelp"]
ARMS2 = ["clean", "order", "inverse", "inverse_order"]


def prep(folder, data, out):
    import pyarrow.parquet as pq

    assert sha(folder / "yelp.parquet") == (ROOT / "yelp.sha256").read_text().split()[0]
    data.mkdir(parents=True, exist_ok=True)
    seen = set(
        " ".join(json.loads(s)["text"].lower().split())
        for f in ["cal", "test"]
        for s in (folder / "data" / (f + ".jsonl")).read_text().splitlines()
    )
    rows = []
    for j, t in enumerate(TASK):
        bins = [[], []]
        for i, r in enumerate(pq.read_table(folder / (t + ".parquet")).to_pylist()):
            if t == "news" and r["label"] not in [1, 2]:
                continue
            s = r["sentence" if t == "sst2" else "text"]
            if len(s) > (360 if t == "yelp" else 800) or "<|im_" in s:
                continue
            txt = item("sst2" if t == "yelp" else t, s)
            key = " ".join(txt.lower().split())
            if key in seen:
                continue
            seen.add(key)
            y = int(r["label"] == 1)
            bins[y].append(dict(id=f"{t}-{i}", task=t, text=txt, y=y))
        rng = random.Random(7129 + j)
        for group in bins:
            assert len(group) >= 208
            rng.shuffle(group)
            for l, r in enumerate(group[:208]):
                rows.append(dict(**r, split="cal" if l < 48 else "test"))
    random.Random(775453).shuffle(rows)
    for stage in ["cal", "test"]:
        (data / (stage + ".jsonl")).write_text(
            "".join(
                json.dumps({k: v for k, v in r.items() if k != "y"}) + "\n"
                for r in rows
                if r["split"] == stage
            )
        )
    (out / "manifest.json").write_text(
        json.dumps(
            [
                {k: v for k, v in r.items() if k != "text"}
                | {"text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()}
                for r in rows
            ],
            indent=1,
        )
    )


def prompt(row, model, arm):
    t = row["task"]
    q = QUESTIONS["sst2" if t == "yelp" else t][2 if arm.startswith("inverse") else 0]
    if t == "yelp":
        q = q.replace("movie", "experience")
    instr = (
        " Answer with only No or Yes."
        if arm.endswith("order")
        else " Answer with only Yes or No."
    )
    return (
        "<|im_start|>system\n"
        + SYS[model]
        + "<|im_end|>\n<|im_start|>user\n"
        + row["text"]
        + "\n"
        + q
        + instr
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def matrices(path, stage, m, t):
    rr = [
        json.loads(s)
        for s in (path / (stage + "_" + m + ".jsonl")).read_text().splitlines()
    ]
    g = [[r for r in rr if r["arm"] == arm and r["task"] == t] for arm in ARMS2]
    ids = [r["id"] for r in g[0]]
    assert all(ids == [r["id"] for r in h] for h in g)
    raw = np.array([[v["yes"] - v["no"] for v in h] for h in g])
    return ids, raw, np.array([[v["top_label"] for v in h] for h in g])


def freeze(out):
    rows = []
    for m in MODELS:
        for t in TASK:
            _, raw, _ = matrices(out, "cal", m, t)
            x = raw * np.array([1, 1, -1, -1])[:, None]
            b = x.mean(1)
            vote = 2 * (x > b[:, None]).astype(int) - 1
            for j, a in enumerate(ARMS2):
                z = x[j]
                f = (z > b[j]).astype(int) - (z > 0).astype(int)
                rows.append(
                    dict(
                        model=m,
                        task=t,
                        arm=a,
                        offset=b[j],
                        forecast=(f * np.delete(vote, j, 0).mean(0)).mean(),
                        flip=np.abs(f).mean(),
                        balance=abs((z > 0).mean() - 0.5)
                        - abs((z > b[j]).mean() - 0.5),
                        anchor=(f * (2 * (x[0] > 0).astype(int) - 1)).mean(),
                    )
                )
    save(out / "forecast.csv", rows)
    (out / "forecast.sha256").write_text(
        "".join(
            sha(out / f) + "  " + f + "\n"
            for f in ["cal_qwen.jsonl", "cal_smol.jsonl", "forecast.csv"]
        )
    )


def run(stage, data, out, qpath, spath):
    from infer import Tokenizer, load_model, mx

    if stage == "test":
        for line in (out / "forecast.sha256").read_text().splitlines():
            h, f = line.split()
            assert sha(out / f) == h
    p = data / (stage + ".jsonl")
    assert (
        sha(p)
        == (ROOT / "second-inputs.sha256")
        .read_text()
        .splitlines()[int(stage == "test")]
        .split()[0]
    )
    rows = [json.loads(s) for s in p.read_text().splitlines()]
    assert len(rows) == (288 if stage == "cal" else 960) and all(
        "y" not in r for r in rows
    )
    costs = []
    for family, path in zip(MODELS, [qpath, spath]):
        start = time.monotonic()
        for line in (ROOT / (family + ".sha256")).read_text().splitlines():
            h, f = line.split()
            assert sha(path / f) == h
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        model, _ = load_model(path)
        mx.set_memory_limit(4 * 1024**3)
        mx.set_cache_limit(512 * 1024**2)
        yes, no = [tok.encode(v).ids[0] for v in ["Yes", "No"]]
        labels = [(r, a) for r in rows for a in ARMS2]
        ids = [tok.encode(prompt(r, family, a)).ids for r, a in labels]
        assert max(map(len, ids)) <= 360
        order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
        records = [None] * len(ids)
        audit = []
        for i in range(0, len(order), 24):
            assert time.monotonic() - start < 900
            ix = order[i : i + 24]
            n = len(ids[ix[-1]])
            x = mx.array([ids[j] + [0] * (n - len(ids[j])) for j in ix])
            h = model.model(x)
            z = model.model.embed_tokens.as_linear(
                h[mx.arange(len(ix)), mx.array([len(ids[j]) - 1 for j in ix])]
            ).astype(mx.float32)
            if i in (0, 240, 480):
                for j in [0, -1]:
                    q = model(mx.array([ids[ix[j]]]))[0, -1, [yes, no]]
                    err = float(mx.max(mx.abs(q - z[j, [yes, no]])).item())
                    assert err < 0.5
                    audit.append(err)
            top = mx.argmax(z, axis=1)
            pair = z[:, [yes, no]]
            denom = mx.logsumexp(z, axis=1)
            z[:, yes] = -1e8
            z[:, no] = -1e8
            other = mx.max(z, axis=1)
            mx.eval(top, pair, denom, other)
            for j, k, (v, u), logZ, rest in zip(
                ix, top.tolist(), pair.tolist(), denom.tolist(), other.tolist()
            ):
                r, a = labels[j]
                records[j] = dict(
                    id=r["id"],
                    task=r["task"],
                    arm=a,
                    yes=v,
                    no=u,
                    other=rest,
                    logZ=logZ,
                    top=k,
                    top_label=1 if k == yes else (0 if k == no else -1),
                )
        if stage == "test":
            import re

            audit_ids = {
                r["id"] for t in TASK for r in [r for r in rows if r["task"] == t][:16]
            }
            gen = {j: [r["top"]] for j, r in enumerate(records) if r["id"] in audit_ids}
            ends = {tok.token_to_id(s) for s in ["<|im_end|>", "<|endoftext|>"]}
            for step in range(3):
                active = sorted(
                    [j for j, v in gen.items() if v[-1] not in ends],
                    key=lambda j: len(ids[j]),
                )
                for k in range(0, len(active), 24):
                    ix = active[k : k + 24]
                    seqs = [ids[j] + gen[j] for j in ix]
                    n = max(map(len, seqs))
                    h = model.model(mx.array([s + [0] * (n - len(s)) for s in seqs]))
                    v = model.model.embed_tokens.as_linear(
                        h[mx.arange(len(ix)), mx.array([len(s) - 1 for s in seqs])]
                    )
                    for l, token in zip(ix, mx.argmax(v, axis=1).tolist()):
                        gen[l].append(token)
            for j, v in gen.items():
                m = re.match(
                    r"^\s*(yes|no)\b", tok.decode(v, skip_special_tokens=True), re.I
                )
                records[j]["greedy"] = int(m.group(1).lower() == "yes") if m else -1
                records[j]["continuation"] = v
        (out / (stage + "_" + family + ".jsonl")).write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
        )
        costs.append(
            dict(
                model=family,
                tokens=sum(map(len, ids)),
                prompts=len(labels),
                seconds=time.monotonic() - start,
                peak_bytes=mx.get_peak_memory(),
                qa=audit,
            )
        )
        print(costs[-1], flush=True)
        del model
        mx.clear_cache()
    (out / (stage + "_cost.json")).write_text(json.dumps(costs, indent=1))
    if stage == "cal":
        freeze(out)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prep(*map(Path, sys.argv[2:]))
    else:
        run(sys.argv[1], *map(Path, sys.argv[2:]))
