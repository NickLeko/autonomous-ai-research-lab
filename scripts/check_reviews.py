"""Count all discordant truth pairs in reviewer folder scores. No input texts needed."""
import json
from pathlib import Path
import sys


def count(folder):
    labels = json.loads((folder / 'labels.json').read_text())
    ids = {x['id'] for x in labels if x['domain'] in ('movie','product') and x['split']=='test'}
    scores = {}
    for line in (folder / 'q15_test.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row['id'] in ids and row['arm'] in ('f00','f01','f10','f11'):
            key = row['id'], row['arm']
            assert key not in scores
            scores[key] = row['margin']
    assert len(ids)==160 and len(scores)==640
    true = [v for (_, k),v in scores.items() if k[1]==k[2]]
    false = [v for (_, k),v in scores.items() if k[1]!=k[2]]
    inversions = sum(x < y for x in true for y in false)
    ties = sum(x == y for x in true for y in false)
    return inversions, ties, 1 - (inversions + ties/2)/(len(true)*len(false))


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        print(Path(folder).name, *count(Path(folder)))
