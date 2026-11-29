"""Set-selector pilot, data: MATH-train problems, and candidate sets for training and evaluation.

  python setsel_data.py problems --out data/math_train.json [--from-dir /path/to/MATH/train] [--levels 3,4,5]
        MATH training problems with the final answer from the last \\boxed{} of the reference solution. Loads the
        Hugging Face dataset EleutherAI/hendrycks_math (7 subject configs, split "train") unless --from-dir points to
        the original MATH release (train/<subject>/<id>.json). MATH500 is drawn from the MATH test split, so these
        problems do not overlap with the evaluation problems.
  python setsel_data.py train-sets --graded out/setsel/graded_train_qwen3-4b.jsonl --out out/setsel/train_sets.jsonl \\
        --holdout-out out/setsel/eval_sets_heldout-qwen3-4b.jsonl
        Training sets: for every problem with at least one correct and one wrong valid candidate, up to --per
        sets of each size in --sizes (default 4 and 8), each containing at least one correct and one wrong candidate.
        --holdout (default 0.15) of the problems, chosen by a hash of the problem id, are kept out of training and
        give a second in-distribution evaluation pool.
  python setsel_data.py eval-sets --graded out/graded_qwen3-4b.jsonl --out out/setsel/eval_sets_qwen3-4b.jsonl
        Evaluation sets on MATH500 from the existing graded candidates, --per sets per problem and size
        (default N = 4, 8, 16), same composition rule.

A valid candidate finished and has a final \\boxed{} answer ("pred" is not None). Sampling is seeded per problem.
"""
import argparse
import json
import random
import zlib
from collections import defaultdict
from pathlib import Path

from common import last_boxed, load_jsonl, dump_jsonl

HERE = Path(__file__).resolve().parent
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus")


def problems(args):
    rows = []
    if args.from_dir:
        for subj_dir in sorted(Path(args.from_dir).iterdir()):
            for f in sorted(subj_dir.glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                rows.append(dict(subject=subj_dir.name, idx=f.stem, problem=d["problem"], level=d["level"],
                                 solution=d["solution"]))
    else:
        from datasets import load_dataset
        for s in SUBJECTS:
            for i, d in enumerate(load_dataset("EleutherAI/hendrycks_math", s, split="train")):
                rows.append(dict(subject=s, idx=str(i), problem=d["problem"], level=d["level"], solution=d["solution"]))
    levels = {f"Level {x}" for x in args.levels.split(",")}
    out = []
    for r in rows:
        ans = last_boxed(r["solution"])
        if ans is None or r["level"] not in levels:
            continue
        out.append(dict(pid=f"mtrain-{r['subject']}-{r['idx']}", source="math_train", problem=r["problem"],
                        answer=ans, level=r["level"]))
    random.Random(0).shuffle(out)
    if args.limit:
        out = out[:args.limit]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"{len(out)} problems ({args.levels}) -> {args.out}")


def draw_sets(graded, sizes, per, tag, sources=None):
    by = defaultdict(list)
    for r in graded:
        if r.get("pred") is not None and r.get("correct") is not None:
            if sources is None or any(r["pid"].startswith(s) for s in sources):
                by[r["pid"]].append(r)
    sets = []
    for pid in sorted(by):
        cands = by[pid]
        cor = [c for c in cands if c["correct"]]
        wrong = [c for c in cands if not c["correct"]]
        if not cor or not wrong:
            continue
        rng = random.Random(zlib.crc32(f"{tag}|{pid}".encode()))
        for N in sizes:
            if len(cands) < N:
                continue
            seen = set()
            for j in range(per * 4):
                if len([s for s in sets if s["pid"] == pid and s["N"] == N]) >= per:
                    break
                pick = rng.sample(cands, N)
                ks = tuple(sorted(c["k"] for c in pick))
                if ks in seen or not any(c["correct"] for c in pick) or all(c["correct"] for c in pick):
                    continue
                seen.add(ks)
                sets.append(dict(set_id=f"{pid}-N{N}-{len(seen) - 1}", pid=pid, N=N, ks=[c["k"] for c in pick],
                                 cor=[bool(c["correct"]) for c in pick], key=[c["key"] for c in pick]))
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("problems")
    p.add_argument("--out", required=True)
    p.add_argument("--from-dir")
    p.add_argument("--levels", default="3,4,5")
    p.add_argument("--limit", type=int, default=0)
    t = sub.add_parser("train-sets")
    t.add_argument("--graded", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--sizes", default="4,8")
    t.add_argument("--per", type=int, default=2)
    t.add_argument("--holdout", type=float, default=0.15, help="share of problems kept out of training (by pid hash)")
    t.add_argument("--holdout-out", help="evaluation sets drawn from the held-out problems")
    e = sub.add_parser("eval-sets")
    e.add_argument("--graded", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--sizes", default="4,8,16")
    e.add_argument("--per", type=int, default=2)
    args = ap.parse_args()
    if args.cmd == "problems":
        return problems(args)
    graded = load_jsonl(args.graded)
    sizes = [int(x) for x in args.sizes.split(",")]
    if args.cmd == "train-sets":
        held = lambda pid: zlib.crc32(pid.encode()) % 1000 < 1000 * args.holdout   # fixed before any training
        sets = draw_sets([r for r in graded if not held(r["pid"])], sizes, args.per, "train")
        if args.holdout_out:
            ev = draw_sets([r for r in graded if held(r["pid"])], sizes, args.per, "eval")
            Path(args.holdout_out).parent.mkdir(parents=True, exist_ok=True)
            dump_jsonl(ev, args.holdout_out)
            print(f"held out {len({s['pid'] for s in ev})} problems: {len(ev)} evaluation sets -> {args.holdout_out}")
    else:
        sets = draw_sets(graded, sizes, args.per, "eval", sources=("math500",))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    dump_jsonl(sets, args.out)
    n_p = len({s["pid"] for s in sets})
    print(f"{len(sets)} sets over {n_p} problems -> {args.out}; by N: "
          + ", ".join(f"{N}: {sum(s['N'] == N for s in sets)}" for N in sizes))


if __name__ == "__main__":
    main()
