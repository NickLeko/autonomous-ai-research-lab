"""Independent native-logit scorer: official chat template, unbatched, no padding, fp32 logits."""
import json, sys, time, os
os.environ["HF_HUB_OFFLINE"] = "1"
import mlx.core as mx
from mlx_lm import load
PROMPTS = {
 "pos": ("Is the reviewer positive about the movie?", "Answer with only Yes or No.", ("Yes", "No")),
 "neg": ("Is the reviewer negative about the movie?", "Answer with only Yes or No.", ("Yes", "No")),
 "neg2": ("Did the reviewer dislike the movie?", "Answer with only Yes or No.", ("Yes", "No")),
 "neg3": ("Is this review unfavorable?", "Answer with only Yes or No.", ("Yes", "No")),
 "irr1": ("Does the review mention the weather?", "Answer with only Yes or No.", ("Yes", "No")),
 "irr2": ("Is this text written in English?", "Answer with only Yes or No.", ("Yes", "No")),
 "label": ("Is the review positive or negative?", "Answer with only Positive or Negative.", ("Positive", "Negative")),
}
def main(model_dir, fp32, items, out, splits, keys):
    mx.set_memory_limit(4 * 1024**3); mx.set_cache_limit(512 * 1024**2)
    model, tok = load(model_dir)
    if fp32 == "1": model.set_dtype(mx.float32)
    rows = [json.loads(l) for l in open(items)]
    rows = [r for r in rows if r["split"] in splits.split(",")]
    t0 = time.monotonic(); recs = []
    for r in rows:
        for k in keys.split(","):
            q, ins, (a, b) = PROMPTS[k]
            ia, ib = [tok.encode(s, add_special_tokens=False) for s in (a, b)]
            assert len(ia) == len(ib) == 1
            p = tok.apply_chat_template([{"role": "user", "content": r["text"] + "\n" + q + " " + ins}], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(p, add_special_tokens=False)
            z = model(mx.array([ids]))[0, -1].astype(mx.float32)
            top = int(mx.argmax(z).item()); lz = float(mx.logsumexp(z).item())
            va, vb = float(z[ia[0]].item()), float(z[ib[0]].item())
            zz = mx.array(z); zz[ia[0]] = -1e9; zz[ib[0]] = -1e9
            other = float(mx.max(zz).item())
            recs.append(dict(id=r["id"], split=r["split"], prompt=k, a=va, b=vb, top=top, top_label=1 if top == ia[0] else (0 if top == ib[0] else -1), logZ=lz, other=other, n=len(ids)))
        assert time.monotonic() - t0 < 1800
    with open(out, "w") as f:
        for x in recs: f.write(json.dumps(x) + "\n")
    print(out, len(recs), round(time.monotonic() - t0, 1), "s peak", mx.get_peak_memory() / 1e9, "GB", flush=True)
if __name__ == "__main__":
    main(*sys.argv[1:])
