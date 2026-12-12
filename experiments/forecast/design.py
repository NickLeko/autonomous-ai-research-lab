"""New cases. Array index zero always means the slot nearest the query."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
N = 480
SIZE = 192
ALPH = [
    list("ABCDEFGH"),
    list("IJKLMNOP"),
    "car book day city home sun room food".split(),
]
GAP = "Please carefully consider the entire sequence of symbols above before you answer the question below.\n"
ARMS = ["familiar", "letters", "words", "gap"]


def generate(n, seed):
    rng = np.random.default_rng(seed)
    for i, c in enumerate(rng.permutation(np.tile(np.arange(1, 7), N // 6))):
        t = int(rng.integers(8))
        y = int(c) * n // 24
        z = rng.choice([a for a in range(8) if a != t], size=n)
        z[rng.choice(n, y, replace=False)] = t
        yield dict(id=i, symbols=z.tolist(), target=t, count=y)


def render(row, arm):
    alphabet = ALPH[0 if arm == "gap" else ARMS.index(arm)]
    seq = " ".join(alphabet[i] for i in row["symbols"])
    q = alphabet[row["target"]]
    return (
        "<|im_start|>user\nList: "
        + seq
        + "\n"
        + (GAP if arm == "gap" else "")
        + f"How many times does {q} appear in the list? Answer with just a number.<|im_end|>\n<|im_start|>assistant\n"
    )


def make(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for tag, n, seed in [
        ("cal", 24, 370091),
        ("short", 24, 370093),
        ("long", 192, 370097),
    ]:
        a = list(generate(n, seed))
        assert len({tuple(r["symbols"]) for r in a}) == N
        (folder / (tag + ".jsonl")).write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in a)
        )


def get(folder, tag):
    rows = [json.loads(r) for r in (folder / (tag + ".jsonl")).read_text().splitlines()]
    mask = np.array([[t == r["target"] for t in reversed(r["symbols"])] for r in rows])
    assert np.array_equal(mask.sum(1), [r["count"] for r in rows])
    assert len(rows) == N
    return rows, mask


def tiles():
    rng = np.random.default_rng(370099)
    return rng.random((N, 8, 24)).argsort(axis=2).reshape(N, SIZE)


def offsets():
    return (
        np.random.default_rng(370101).random((12, 16)).argsort(1)
        + 16 * np.arange(12)[:, None]
    ).ravel()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    make(Path(sys.argv[1]))
