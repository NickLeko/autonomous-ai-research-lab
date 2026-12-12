import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import time, json, sys, gc, resource
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from design import ROOT, MODELS, files, sha, requests
from forecast import forecast


def run(w, m, stage):
    f = w / (m + "_" + stage + ".jsonl")
    if f.exists():
        raise FileExistsError(f)
    start = time.monotonic()
    if stage == "test":
        for k, v in json.loads((w / "freeze.json").read_text()).items():
            assert sha(w / k) == v
    src = files(w)
    ref = "tuned" if m == "prec" else m
    for k, v in json.loads((ROOT / "sources.json").read_text())[ref]["files"].items():
        assert sha(src[ref] / k) == v
    rows = json.loads((w / (stage + ".json")).read_text())
    panel = {
        r["id"]
        for r in json.loads((w / "labels.json").read_text())
        if r["kind"] == "panel"
    }
    if stage == "cal":
        for i, t in [("empty", ""), ("null", "N/A")]:
            rows.append(dict(id=i, text=t, domain="null", split="cal"))
    mx.set_memory_limit(4 * 1024**3)
    mx.set_cache_limit(384 * 1024**2)
    mx.reset_peak_memory()
    model, tok = load(str(src[ref]))
    plain = m in ["base", "tuned"]
    if plain:
        pre, post = "", "\nAnswer:"
    else:
        msg = [dict(role="user", content="MARKER")]
        if m == "granite":
            msg.insert(0, dict(role="system", content="You are a helpful assistant."))
        pre, post = tok.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True
        ).split("MARKER")
    enc = lambda t: tok.encode(t, add_special_tokens=False)
    ans = [enc((" " if plain else "") + s) for s in ["Yes", "No", "A", "B"]]
    assert all(len(a) == 1 for a in ans)
    codes = [a[0] for a in ans]
    cases = []
    for r in rows:
        for arm, question, ab in requests(
            r, m, r["id"] in panel or r["id"] in ["null", "empty"]
        ):
            ids = enc(pre + question + post)
            assert len(ids) < 420
            cases.append((r["id"], arm, ab, ids))
    cases.sort(key=lambda a: len(a[-1]))
    assert 0 < len(cases) <= 5200
    res = []
    qa = []
    batch = 20 if m != "granite" else 16
    for i in range(0, len(cases), batch):
        assert time.monotonic() - start < 650
        sub = cases[i : i + batch]
        mxlen = len(sub[-1][-1])
        n = len(sub)
        x = mx.array([ids + [0] * (mxlen - len(ids)) for *_, ids in sub])
        h = model.model(x)
        z = model.model.embed_tokens.as_linear(
            h[mx.arange(n), mx.array([len(a[-1]) - 1 for a in sub])]
        )
        if m == "granite":
            z = z / model.logits_scaling
        z = z.astype(mx.float32)
        if i in [
            0,
            (len(cases) // (2 * batch)) * batch,
            ((len(cases) - 1) // batch) * batch,
        ]:
            single = model(mx.array([sub[0][-1]]))[0, -1].astype(mx.float32)
            err = float(mx.max(mx.abs(single[codes] - z[0, codes])).item())
            qa.append(err)
            assert err < 0.5, (m, err)
        logits = z[:, codes]
        top = mx.argmax(z, axis=1)
        den = mx.logsumexp(z, axis=1)
        mx.eval(logits, top, den)
        for (idx, arm, ab, seq), v, k, l in zip(
            sub, logits.tolist(), top.tolist(), den.tolist()
        ):
            j = 2 * int(ab)
            res.append(
                dict(
                    id=idx,
                    arm=arm,
                    margin=v[j] - v[j + 1],
                    first=v[j],
                    second=v[j + 1],
                    logZ=l,
                    top=k,
                    choice=1 if k == codes[j] else -1 if k == codes[j + 1] else 0,
                    n=len(seq),
                )
            )
        if i and i % (batch * 100) == 0:
            print(m, stage, i, round(time.monotonic() - start), flush=True)
    f.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in res))
    stat = dict(
        model=m,
        stage=stage,
        n=len(res),
        tokens=sum(a["n"] for a in res),
        seconds=time.monotonic() - start,
        peak=mx.get_peak_memory(),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        qa=qa,
        ids=codes,
        prefix=pre,
        suffix=post,
    )
    print(stat, flush=True)
    f.with_suffix(".cost").write_text(json.dumps(stat))
    del model


if __name__ == "__main__":
    w = Path(sys.argv[1])
    for s in (ROOT / "inputs.sha256").read_text().splitlines():
        h, k = s.split()
        assert sha(w / k) == h
    start = time.monotonic()
    for stage in ["cal", "test"]:
        for m in MODELS + (["base", "tuned", "prec"] if stage == "test" else []):
            assert time.monotonic() - start < 1900
            if not (w / (m + "_" + stage + ".jsonl")).exists():
                run(w, m, stage)
            gc.collect()
            mx.clear_cache()
        if stage == "cal" and not (w / "freeze.json").exists():
            forecast(w)
