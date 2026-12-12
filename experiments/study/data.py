"""Deterministic cases. All related cases stay together in a single split."""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALPH = [
    list("ABCDEFGH"),
    list("QRSTUVWX"),
    "red blue green black white gray pink gold".split(),
]


def prompt(a, q, alt=False):
    question = (
        f"Count occurrences of {q} in the sequence above. Give the number only."
        if alt
        else f"How many times does {q} appear in the list? Answer with just a number."
    )
    return (
        "<|im_start|>user\nList: "
        + " ".join(a)
        + "\n"
        + question
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def check(r):
    # Independent of the sampling routine. Also verify the rendered list.
    a = r["text"].splitlines()[1].split()[1:]
    assert a == r["items"] and r["target"] in r["text"].splitlines()[2].split()
    return a.count(r["target"])


def series(seed, n, split):
    rand = random.Random(seed)
    assert n % 6 == 0
    counts = []
    for _ in range(n // 6):
        block = list(range(1, 7))
        rand.shuffle(block)
        counts += block
    for i, y in enumerate(counts):
        t = rand.randrange(8)
        other = [j for j in range(8) if j != t]

        def draw(k):
            return rand.choices(other, k=k)

        a = [t] * y + draw(24 - y)
        rand.shuffle(a)
        padded = a + draw(24)
        doubled = a * 2
        rand.shuffle(padded)
        rand.shuffle(doubled)

        def record(variant, z, v=0, alt=False, target=t):
            items = [ALPH[v][j] for j in z]
            q = ALPH[v][target]
            r = dict(
                split=split,
                id=i,
                variant=variant,
                items=items,
                target=q,
                text=prompt(items, q, alt),
            )
            r["y"] = check(r)
            return r

        r = record("base", a)
        assert r["y"] == y
        yield r
        if split.startswith("train"):
            continue
        yield record("rename", a, 1)
        yield record("words", a, 2)
        yield record("rephrase", a, 0, True)
        yield record("pad", padded)
        yield record("double", doubled)
        yield record("retarget", a, target=rand.choice(other))


def build(splits, path):
    rows = [r for split, (seed, n) in splits.items() for r in series(seed, n, split)]
    seen = set()
    for r in rows:
        if r["variant"] == "base":
            k = tuple(r["items"])
            assert k not in seen
            seen.add(k)
    dump(rows, path)


def dump(rows, path):
    b = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    path.write_bytes(b)
    print(path.name, len(rows), hashlib.sha256(b).hexdigest())


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


if __name__ == "__main__":
    build(dict(train=(76123, 1152), dev=(20268, 240)), ROOT / "dev.jsonl")
    build(dict(test=(91358, 600)), ROOT / "test.jsonl")


def stress(seed=110091, base=60533):
    rng = random.Random(seed)
    novel = "cat dog bird fish man tree king queen".split()
    for r in series(base, 300, "train_stress_generator"):
        t = r["target"]
        others = [z for z in ALPH[0] if z != t]
        a = r["items"]
        long = a + rng.choices(others, k=72)
        four = a * 4
        rng.shuffle(long)
        rng.shuffle(four)
        for name, z, vocab in [
            ("long", long, ALPH[0]),
            ("four", four, ALPH[0]),
            ("novel", a, novel),
            ("both", long, novel),
        ] + [
            ("mass" + str(k), [t] * k + rng.choices(others, k=24 - k), ALPH[0])
            for k in (0, 9, 12, 13, 18)
        ]:
            if name.startswith("mass"):
                rng.shuffle(z)
            f = dict(zip(ALPH[0], vocab))
            items = list(map(f.get, z))
            row = dict(
                split="stress",
                id=r["id"],
                variant=name,
                items=items,
                target=f[t],
                text=prompt(items, f[t]),
            )
            row["y"] = check(row)
            yield row


if __name__ == "__main__":
    build(
        {
            f"train{i}": (seed, 1152)
            for i, seed in enumerate([31081, 69873, 97421, 54690], 1)
        },
        ROOT / "rep.jsonl",
    )
    dump(list(stress()), ROOT / "stress.jsonl")
