"""Independent checks using only the standard library. Optional private input directory."""

from pathlib import Path
from statistics import mean
import hashlib, math, json, csv, sys, itertools, collections

R = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(name, root):
    for line in (R / name).read_text().splitlines():
        h, k = line.split()
        assert digest(root / k) == h, k


def table(out, k):
    return list(csv.DictReader((out / (k + ".csv")).open()))


def same(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-9), (a, b)


def rank_auc(v):
    # Ascending ranks with mid-ranks for tied score blocks.
    n = sum(t for _, t in v)
    base = 0
    total = 0
    for _, g in itertools.groupby(sorted(v), lambda r: r[0]):
        a = list(g)
        total += sum(t for _, t in a) * (base + (len(a) + 1) / 2)
        base += len(a)
    return (total - n * (n + 1) / 2) / (n * (len(v) - n))


def public(out, root=R):
    p = table(out, "primary")
    f = table(out, "facts")
    assert len(p) == 8 and len(f) == 72
    for r in p:
        g = [a for a in f if a["model"] == r["model"] and a["arm"].startswith("f")]
        assert len(g) == 4
        for k in ["auc_yes", "auc_no", "forced", "top", "gap", "center_gap"]:
            if r[k] != "":
                same(r[k], mean(float(a[k]) for a in g))
        for a in g:
            same(a["gap"], float(a["aligned"]) - float(a["opposed"]))
            assert abs(float(a["gap"])) + abs(2 * float(a["forced"]) - 1) <= 1 + 1e-8
    forecasts = table(root, "predictions")
    assert len(forecasts) == 100
    ss = table(out, "sentiment")
    gain = {
        (r["model"], r["domain"], r["arm"]): float(r["gain"])
        for r in ss
        if r["gain"] and r["split"] == "test"
    }
    for r in table(out, "policies"):
        k = r["method"]
        scope = r["scope"]
        if k not in forecasts[0]:
            continue
        pairs = [
            (float(a[k]), gain[a["model"], a["domain"], a["arm"]])
            for a in forecasts
            if scope in ["all", a["model"]]
            or (
                scope == "held"
                and a["model"] in ["lfm", "granite"]
                and a["domain"] == "product"
            )
        ]
        same(mean(abs(a - b) for a, b in pairs), r["mae"])
        same(mean(b if a > 0 else 0 for a, b in pairs), r["utility"])
        same(sum(a > 0 and b <= -0.05 + 1e-12 for a, b in pairs), r["harm_acts"])
    print("Aggregate comparisons, score bounds and forecast policies agree.")


def independent(w, out):
    check("inputs.sha256", w)
    lab = json.load(open(w / "labels.json"))
    assert len(lab) == len({r["digest"] for r in lab}) == 352
    y = {r["id"]: r["y"] for r in lab}
    for f, d in json.load(open(w / "freeze.json")).items():
        assert digest(w / f) == d
    for m in [a["model"] for a in table(out, "primary")]:
        rows = {}
        for stage in ["cal", "test"]:
            p = w / f"{m}_{stage}.jsonl"
            if not p.exists():
                continue
            cost = json.load(open(p.with_suffix(".cost")))
            rr = [json.loads(s) for s in open(p)]
            assert len(rr) == cost["n"]
            assert max(cost["qa"]) < 0.5 and cost["peak"] < 4 * 1024**3
            for a in rr:
                key = a["id"], a["arm"]
                assert key not in rows
                pick = 2 if key[1].startswith("c") else 0
                l, r = cost["ids"][pick : pick + 2]
                assert a["choice"] == int(a["top"] == l) - int(a["top"] == r)
                same(a["margin"], a["first"] - a["second"])
                rows[key] = a

        def raw(i, k):
            return rows[i, k]["first"] - rows[i, k]["second"]

        def ids(d, k, s):
            return [i for i in y if i.startswith(d + "." + s + ".") and (i, k) in rows]

        for r in table(out, "facts"):
            if m != r["model"]:
                continue
            d, k = r["domain"], r["arm"]
            j = int(k[1]) if k[0] != "c" else 0
            flip = -1 if k == "c1" else 1
            ix = ids(d, k + "0", "test")
            assert len(ix) == int(r["n"])
            cond = {True: [], False: []}
            align = {True: [], False: []}
            top = []
            allcorrect = []
            for i in ix:
                for value in [0, 1]:
                    t = value == j
                    margin = flip * raw(i, k + str(value))
                    cond[t].append((margin, y[i]))
                    top.append(
                        flip * rows[i, k + str(value)]["choice"] == (1 if t else -1)
                    )
                    ok = (margin > 0) == t
                    align[t == y[i]].append(ok)
                    allcorrect.append(ok)
            same(r["top"], mean(top))
            same(r["forced"], mean(allcorrect))
            same(r["gap"], mean(align[1]) - mean(align[0]))
            for b, name in [(1, "auc_yes"), (0, "auc_no")]:
                same(rank_auc(cond[b]), r[name])
        for r in table(out, "sentiment"):
            if m != r["model"]:
                continue
            d, k, s = r["domain"], r["arm"], r["split"]
            ii = ids(d, k, s)
            sign = -1 if k in ["s1", "s3", "s5", "s7", "s9"] else 1
            same(rank_auc([(raw(i, k), y[i]) for i in ii]), r["raw_auc"])
            if r["gain"]:
                b = mean(sign * raw(i, k) for i in ids(d, k, "cal"))
                diff = sum(
                    (int(sign * raw(i, k) > b) - int(sign * raw(i, k) > 0))
                    * (2 * y[i] - 1)
                    for i in ii
                )
                same(diff / len(ii), r["gain"])
    print(
        "Private records, unrestricted winners, mid-rank AUCs, factual accuracies, shift gaps and gains agree."
    )


if __name__ == "__main__":
    assert __debug__
    if len(sys.argv) != 3:
        sys.exit("Supply a private scores directory and regenerated tables. See docs/reproduction.md.")
    for name in ["lock.sha256"]:
        if (R / name).exists():
            check(name, R)
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else R / "tables"
    public(out, Path(sys.argv[1]) if len(sys.argv) > 1 else R)
    if len(sys.argv) > 1:
        independent(Path(sys.argv[1]), out)
