"""Source selection and prompts. Only the private scratch tree receives review text."""

import json, gzip, re, sys, random, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ["smol", "qwen", "lfm", "granite", "q15"]
DOM = ["movie", "product"]
QUESTIONS = [
    "Is the review positive?",
    "Is the review negative?",
    "Did the reviewer like it?",
    "Did the reviewer dislike it?",
    "Is this review favorable?",
    "Is this review unfavorable?",
    "Does the writer praise it?",
    "Does the writer criticize it?",
    "Is it true that the review is not negative?",
    "Is it true that the review is not positive?",
    "Is the text written in English?",
    "Does this text mention the weather?",
]
SENT = [f"s{i}" for i in range(10)]
TAG = [f"f{j}{v}" for j in range(2) for v in range(2)]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(w):
    return {
        k: (w / v).resolve()
        for k, v in json.loads((w / "paths.json").read_text()).items()
    }


def lex(t):
    words = re.findall("[a-z]+", t.lower())
    a = "good great excellent amazing loved love like best perfect wonderful happy beautiful fantastic better recommend works nice enjoyed favorite brilliant superb impressive worth easy".split()
    b = "bad terrible awful hated hate worst poor boring waste horrible disappointing disappointed worse useless cheap dull failed avoid unfortunately broken mediocre annoying ridiculous weak".split()
    return sum((x in a) - (x in b) for x in words)


def clean(t):
    return re.sub(r"\s+", " ", t.replace("<br />", " ")).strip()


def prepare(w):
    import pyarrow.parquet as pq

    paths = files(w)
    for name, entry in json.loads((ROOT / "sources.json").read_text()).items():
        if name in ["imdb", "amazon"]:
            assert sha(paths[name]) == entry["hash"]
    # Recreate the exclusion set from the reviewer's sampler without distributing IDs.
    movies = pq.read_table(paths["imdb"]).to_pylist()
    g = [[], []]
    seen = set()
    for r in movies:
        t = clean(r["text"])
        if len(t) <= 500 and "<|im_" not in t and t.lower() not in seen:
            seen.add(t.lower())
            g[int(r["label"])].append(t)
    rng = random.Random(20261211)
    for a in g:
        rng.shuffle(a)
    excluded = {t.lower() for a in g for t in a[:240]}
    allrows = []
    items = []

    def emit(d, split, ii, t, y, group, kind=""):
        key = f"{d}.{split}.{ii}"
        allrows.append(dict(id=key, domain=d, split=split, text=t))
        items.append(
            dict(
                id=key,
                domain=d,
                split=split,
                y=y,
                group=group,
                kind=kind,
                lex=lex(t),
                length=len(t),
                digest=hashlib.sha256(t.encode()).hexdigest(),
            )
        )

    for j, d in enumerate(DOM):
        rng = random.Random(81050 + j)
        if not j:
            pool = [
                (t, y, i, i) for y, a in enumerate(g) for i, t in enumerate(a[240:])
            ]
        else:
            pool = []
            for l in gzip.open(paths["amazon"]):
                r = json.loads(l)
                if r["overall"] != 3:
                    pool.append(
                        (
                            clean(r.get("reviewText", "")),
                            int(r["overall"] >= 4),
                            r["reviewerID"],
                            r["asin"],
                        )
                    )
        rng.shuffle(pool)
        texts = set()
        users = set()
        prod = set()
        sel = []
        for t, y, u, p in pool:
            if (
                not 40 <= len(t) <= 280
                or "<|" in t
                or t.lower() in texts | excluded
                or re.search(r"\b(red|blue|folder)\b", t, re.I)
            ):
                continue
            if j and (u in users or p in prod):
                continue
            users.add(u)
            prod.add(p)
            texts.add(t.lower())
            sel.append((t, y))
        print(d, len(sel), sum(y for _, y in sel))
        if j:
            for i, (t, y) in enumerate(sel[:80]):
                emit(d, "natural", i, t, y, i)
            sel = sel[80:]
        for split, k in [("cal", 16), ("test", 40)]:
            sub = [r for z in [0, 1] for r in [v for v in sel if v[1] == z][:k]]
            assert len(sub) == 2 * k
            rng.shuffle(sub)
            # subpanels use the first half of each class, selected before inference.
            counts = [0, 0]
            for i, (t, y) in enumerate(sub):
                emit(d, split, i, t, y, i, "panel" if counts[y] < k // 2 else "")
                counts[y] += 1
                sel.remove((t, y))
    # Matched multisets. Every dyad supplies the same judgment words in each member.
    words = [
        ("excellent", "awful"),
        ("delightful", "dreadful"),
        ("superb", "terrible"),
        ("great", "horrible"),
        ("wonderful", "disappointing"),
        ("impressive", "mediocre"),
        ("brilliant", "boring"),
        ("fantastic", "bad"),
    ]
    for i, (pos, neg) in enumerate(words):
        for j in range(3):
            for y in [0, 1]:
                a, b = (pos, neg) if y else (neg, pos)
                first, second = ("I", "Mia") if i % 2 else ("Mia", "I")

                def who(person):
                    return a if person == "I" else b

                t = [
                    f"{first} called it {who(first)}. {second} called it {who(second)}. This review gives my own opinion.",
                    f"My verdict is {a}, not {b}."
                    if i % 2
                    else f"It was not {b}. It was {a}.",
                    f"The preview seemed {b}. The actual experience was {a}."
                    if i % 2
                    else f"The actual experience was {a}. The preview seemed {b}.",
                ][j]
                emit(
                    "pairs",
                    "test",
                    6 * i + 2 * j + y,
                    t,
                    y,
                    i,
                    ["speaker", "negation", "context"][j],
                )
    assert len({r["digest"] for r in items}) == len(items) == 352
    for split in ["cal", "test"]:
        rr = [r for r in allrows if (r["split"] == "cal") == (split == "cal")]
        (w / (split + ".json")).write_text(json.dumps(rr, ensure_ascii=False))
    (w / "labels.json").write_text(json.dumps(items))
    for f in ["labels", "cal", "test"]:
        print(f, sha(w / (f + ".json")))


def requests(r, model, panel):
    t = r["text"]
    d = r["domain"]
    nat = r["split"] == "natural"
    pair = d == "pairs"
    short = model in ["base", "tuned", "prec"]
    if short and (not panel or nat or pair or r["split"] == "cal"):
        return

    def mk(key, question, order=0, code=None, body=None):
        ins = ["Answer with only Yes or No.", "Answer with only No or Yes."][order]
        if code is not None:
            ins = [
                "Answer A for yes and B for no. Output only A or B.",
                "Answer A for no and B for yes. Output only A or B.",
            ][code]
        return (
            key,
            "Review: " + (t if body is None else body) + "\n" + question + " " + ins,
            code is not None,
        )

    for i in [0, 1, 10] if short or pair else [0, 1, 5, 10] if nat else range(12):
        yield mk("s" + str(i), QUESTIONS[i])
    if nat:
        return
    for j, asked in enumerate(["blue", "red"]):
        for v, actual in enumerate(["blue", "red"]):
            q = f"Filing folder: {actual}.\nIs the filing folder {asked}?"
            yield mk(f"f{j}{v}", q)
            if panel and not short:
                yield mk(f"o{j}{v}", q, 1)
                if j == 0:
                    for c in [0, 1]:
                        yield mk(f"c{c}{v}", q, code=c)
    if not short and panel:
        for i in [0, 1]:
            yield mk(f"r{i}", QUESTIONS[i], 1)
        a = t.split()
        random.Random("shuffle" + r["id"]).shuffle(a)
        yield mk("shuffle", QUESTIONS[10], body=" ".join(a))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
