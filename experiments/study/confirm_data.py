"""Fresh inputs after the first replication revealed seed sensitivity."""

from data import ROOT, build, dump, stress

SEEDS = (40001, 40009, 40013, 40031, 40037)
if __name__ == "__main__":
    build(
        {f"train{i}": (seed, 1152) for i, seed in enumerate(SEEDS)},
        ROOT / "fresh.jsonl",
    )
    build(dict(confirm=(801655, 600)), ROOT / "confirm.jsonl")
    dump(list(stress(117831, 902051)), ROOT / "challenge.jsonl")
