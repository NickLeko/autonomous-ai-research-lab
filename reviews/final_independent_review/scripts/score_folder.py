"""Independent folder-task scorer: official chat template, unbatched, fp32 logits. No Astra imports.
usage: score_folder.py <model_dir> <items.json> <out.jsonl> <layout:after|before>"""
import os, sys, json, time
os.environ["HF_HUB_OFFLINE"] = "1"
import mlx.core as mx
from mlx_lm import load
mdir, items, out, layout = sys.argv[1:5]
mx.set_memory_limit(4 * 1024**3); mx.set_cache_limit(512 * 1024**2)
model, tok = load(mdir)
enc = lambda s: tok.encode(s, add_special_tokens=False)
Y, N = enc("Yes"), enc("No"); assert len(Y) == len(N) == 1; Y, N = Y[0], N[0]
rows = json.load(open(items)); t0 = time.monotonic(); res = []
for r in rows:
    for j, asked in enumerate(["blue", "red"]):
        for v, actual in enumerate(["blue", "red"]):
            q = f"Is the filing folder {asked}? Answer with only Yes or No."
            body = (f"Review: {r['text']}\nFiling folder: {actual}.\n{q}" if layout == "after"
                    else f"Filing folder: {actual}.\nReview: {r['text']}\n{q}")
            p = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
            z = model(mx.array([enc(p)]))[0, -1].astype(mx.float32)
            top = int(mx.argmax(z).item()); a, b = float(z[Y].item()), float(z[N].item())
            res.append(dict(id=r["id"], arm=f"f{j}{v}", margin=a - b, first=a, second=b, top=top, choice=1 if top == Y else (-1 if top == N else 0)))
    assert time.monotonic() - t0 < 1500
open(out, "w").write("".join(json.dumps(x) + "\n" for x in res))
print(out, len(res), round(time.monotonic() - t0, 1), "s peak GB", round(mx.get_peak_memory() / 1e9, 2), flush=True)
