"""Queue 26 (out-of-sample test of r/d > rho, plan out/oos/oos_plan.md): the two fresh problem pools.

  python oos_data.py aime --csv AIME_Dataset_1983_2024.csv --out data/aime_1983_2023.json
        AIME problems with Year <= 2023 from the Hugging Face dataset di-zhang-fdu/AIME_1983_2024 (MIT licence).
        A problem is kept only if its answer is a single integer in 0..999 (one is dropped: 2022-II-8, where two
        answers were accepted). pid = "aimeold-" + ID, source "aime_old".
  python oos_data.py pools --out data/oos_problems.json
        High-rho pool: data/math_train.json (MATH train, levels 3-5). Low-rho pool: data/aime_1983_2023.json.
        In each pool, problems duplicating an evaluation problem of data/problems.json (MATH500, AIME24/25,
        HMMT25) are dropped with the rule of setsel_data.contaminated (exact normalized text, a shared 60-character
        stretch, or a whole shorter problem contained). The rest is sorted by pid, shuffled with random.Random(0),
        and the first 600 (MATH-train) and 400 (AIME) are kept. Writes the combined list and <out>.meta.json
        (dropped ids, counts, and problems shared between the two pools, which are reported, not removed).
"""
import argparse
import csv
import json
import random
from pathlib import Path

from setsel_data import contaminated

HERE = Path(__file__).resolve().parent
POOLS = (("math_train", HERE / "data/math_train.json", 600), ("aime_old", HERE / "data/aime_1983_2023.json", 400))


def aime(args):
    out, dropped = [], []
    with open(args.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["Year"]) > 2023:
                continue
            a = r["Answer"].strip()
            if not (a.isdigit() and 0 <= int(a) <= 999):
                dropped.append((r["ID"], a))
                continue
            out.append(dict(pid=f"aimeold-{r['ID']}", source="aime_old", problem=r["Question"].strip(),
                            answer=str(int(a)), year=int(r["Year"])))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{len(out)} AIME problems (Year <= 2023) -> {args.out}; dropped {dropped}")


def select(probs, test, n):
    """(kept, dropped): drop duplicates of test problems, sort by pid, shuffle with Random(0), keep the first n."""
    hits = contaminated(probs, test)
    rest = sorted((p for p in probs if p["pid"] not in hits), key=lambda p: p["pid"])
    random.Random(0).shuffle(rest)
    return rest[:n], hits


def pools(args):
    test = json.loads((HERE / "data/problems.json").read_text(encoding="utf-8"))
    out, meta = [], {}
    for name, path, n in POOLS:
        probs = json.loads(path.read_text(encoding="utf-8"))
        for p in probs:
            p["source"] = name
        kept, hits = select(probs, test, n)
        out += kept
        meta[name] = dict(file=path.name, available=len(probs), dropped=len(hits), dropped_ids=hits, kept=len(kept))
    by = {name: [p for p in out if p["source"] == name] for name, _, _ in POOLS}
    shared = contaminated(by["math_train"], by["aime_old"])
    meta["shared_between_pools"] = shared
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=0), encoding="utf-8")
    Path(str(args.out) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, _, _ in POOLS:
        m = meta[name]
        print(f"{name}: {m['available']} available, {m['dropped']} duplicates of evaluation problems, {m['kept']} kept")
    print(f"{len(shared)} MATH-train problems shared with the AIME pool (kept in both, reported)")
    print(f"{len(out)} problems -> {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("aime")
    a.add_argument("--csv", required=True)
    a.add_argument("--out", type=Path, default=HERE / "data/aime_1983_2023.json")
    p = sub.add_parser("pools")
    p.add_argument("--out", type=Path, default=HERE / "data/oos_problems.json")
    args = ap.parse_args()
    {"aime": aime, "pools": pools}[args.cmd](args)


if __name__ == "__main__":
    main()
