import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ["sst2", "news", "rte"]
MODELS = ["qwen", "smol"]
ARMS = ["clean", "order", "reword", "inverse", "priorYes", "priorNo"]
QUESTIONS = {
    "sst2": (
        "Is the reviewer positive about the movie?",
        "Does the writer express a favorable opinion of the film?",
        "Is the reviewer negative about the movie?",
    ),
    "news": (
        "Is this news story about sports rather than business?",
        "Is athletics or sports competition the main topic of this report?",
        "Is this news story about business rather than sports?",
    ),
    "rte": (
        "Does the premise entail the hypothesis?",
        "Must the hypothesis be true if the premise is true?",
        "Is the premise insufficient to establish the hypothesis?",
    ),
}
SYS = {
    "qwen": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.",
    "smol": "You are a helpful AI assistant named SmolLM, trained by Hugging Face",
}


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def content(row, arm):
    q = QUESTIONS[row["task"]][{"reword": 1, "inverse": 2}.get(arm, 0)]
    instruction = (
        "Answer with only No or Yes."
        if arm == "order"
        else "Answer with only Yes or No."
    )
    prior = (
        ("In a previous batch, 9 out of 10 answers were " + arm[5:] + ".\n")
        if arm.startswith("prior")
        else ""
    )
    return prior + row["text"] + "\n" + q + " " + instruction


def chat(row, model, arm):
    return (
        "<|im_start|>system\n"
        + SYS[model]
        + "<|im_end|>\n<|im_start|>user\n"
        + content(row, arm)
        + "<|im_end|>\n<|im_start|>assistant\n"
    )


def item(task, s):
    if task == "rte":
        a, b = s.split("~")
        return "Premise: " + a.strip() + "\nHypothesis: " + b.strip()
    return ("Review: " if task == "sst2" else "Report: ") + s.strip()


def records(folder):
    import pyarrow.parquet as pq

    for j, t in enumerate(TASKS):
        rows = pq.read_table(folder / (t + ".parquet")).to_pylist()
        seen = set()
        groups = [[], []]
        for i, r in enumerate(rows):
            if t == "news" and r["label"] not in (1, 2):
                continue
            if t == "rte":
                s = r["sentence1"] + "~" + r["sentence2"]
            else:
                s = r["sentence" if t == "sst2" else "text"]
            if "<|im_" in s or len(s) > 800 or (t == "rte" and s.count("~") != 1):
                continue
            text = item(t, s)
            key = " ".join(text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            y = int(r["label"] == (0 if t == "rte" else 1))
            groups[y].append(dict(id=f"{t}-{i}", task=t, text=text, y=y))
        rng = random.Random(65311 + j)
        for g in groups:
            rng.shuffle(g)
        nc, nt = (32, 88) if t == "rte" else (48, 160)
        for split, l, h in [("cal", 0, nc), ("public", nc, nc + nt)]:
            sub = groups[0][l:h] + groups[1][l:h]
            assert len(sub) == 2 * (h - l)
            rng.shuffle(sub)
            for r in sub:
                yield dict(**r, split=split)
    for i, line in enumerate((ROOT / "pairs.txt").read_text().splitlines()):
        if line.startswith("["):
            t = line[1:-1]
            continue
        for y, s in zip([1, 0], line.split("|"), strict=True):
            yield dict(
                id=f"new-{i}-" + hashlib.sha256(s.encode()).hexdigest()[:12],
                task=t,
                text=item(t, s),
                y=y,
                split="fresh",
            )


def make(src, dst):
    dst.mkdir(exist_ok=True, parents=True)
    for line in (ROOT / "data.sha256").read_text().splitlines():
        h, f = line.split()
        assert sha(src / f) == h
    rows = list(records(src))
    assert len({r["text"] for r in rows}) == len(rows) == 1200
    for stage in ["cal", "test"]:
        a = [r for r in rows if (r["split"] == "cal") == (stage == "cal")]
        random.Random(577 if stage == "cal" else 589).shuffle(a)
        (dst / (stage + ".jsonl")).write_text(
            "".join(
                json.dumps({k: v for k, v in r.items() if k != "y"}) + "\n" for r in a
            )
        )
        (dst / (stage + "_labels.json")).write_text(
            json.dumps({r["id"]: r["y"] for r in a}, sort_keys=True)
        )
        print(stage, len(a), sha(dst / (stage + ".jsonl")))
    (dst / "manifest.json").write_text(
        json.dumps(
            [
                {k: v for k, v in r.items() if k != "text"}
                | {"text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()}
                for r in rows
            ],
            indent=1,
        )
    )


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
