"""Queue 23: can a selector learn to spot the correct answer when it is outvoted? Plan and gates:
out/setsel/curve_plan.md (registered a893909 before any code).

  subsets    Q1 training subsets: the 525 training problems shuffled with random.Random(23); half-a = first 262,
             half-b = the other 263, quarter-a = first 131 (inside half-a), quarter-b = problems 263-393 (inside
             half-b). Each subset keeps every set of its problems from train_sets.jsonl, unchanged.
  balance    Q2 training sets for causal-bal: the original sets plus new N=4 "minority" sets (the correct answer has
             fewer votes than some wrong answer), drawn round-robin over problems (at most one new set per problem
             per round) until there are as many minority sets as plurality sets, or no problem has a new one left.
             Only candidates with an answer; no repeated candidate combination within a problem.
  check-iso  self-check: scores recomputed from queue 20's isolated checkpoint match the stored ones (<= 0.05).
  analyze    report and gates (reads whatever eval files exist); last line "Q1 ... ; Q2 ...".

Set kinds: plurality (a correct answer has strictly the most votes), tie (tied for most), minority (outvoted).
Primary metric: candidate-level AUROC within each minority set of the gate pool (MATH500-4b + held-out, Qwen3-4B
candidates), averaged over sets; 95% intervals from 5,000 problem-cluster bootstrap draws, paired on the same sets.
"""
import argparse
import collections
import itertools
import json
import random
import sys
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE / "out" / "setsel"
C = D / "curve"
GATE_GENS = ("qwen3-4b", "heldout-qwen3-4b")
SUBSETS = ("quarter-a", "quarter-b", "half-a", "half-b")
Q1_MIN, Q2_MIN = 0.07, 0.08      # raised before any result (plan addendum); 0.03 was the registered value
OLD_MIN = 0.03


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dump_jsonl(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def kind_of(keys, cor):
    cnt = collections.Counter(keys)
    good = {k for k, c in zip(keys, cor) if c}
    if not good:
        return "none"
    top = max(cnt.values())
    gbest = max(cnt[k] for k in good)
    if gbest < top:
        return "minority"
    return "tie" if sum(v == top for v in cnt.values()) > 1 else "plurality"


# ---------------------------------------------------------------------------- data
def split_pids(pids):
    p = sorted(pids)
    random.Random(23).shuffle(p)
    return {"half-a": p[:262], "half-b": p[262:], "quarter-a": p[:131], "quarter-b": p[262:393]}


def cmd_subsets(args):
    sets = load_jsonl(args.train_sets)
    per = collections.Counter(s["pid"] for s in sets)
    sp = split_pids(per)
    a, b = set(sp["half-a"]), set(sp["half-b"])
    assert len(per) == 525, len(per)
    assert not a & b and a | b == set(per), "halves must partition the training problems"
    assert set(sp["quarter-a"]) <= a and set(sp["quarter-b"]) <= b, "quarters must sit inside their halves"
    assert len(sp["quarter-a"]) == len(sp["quarter-b"]) == 131 and len(a) == 262 and len(b) == 263
    for name in SUBSETS:
        keep = set(sp[name])
        rows = [s for s in sets if s["pid"] in keep]
        assert len(rows) == sum(per[p] for p in keep)
        kinds = collections.Counter(kind_of(s["key"], s["cor"]) for s in rows)
        dump_jsonl(rows, args.out_dir / f"train_sets_{name}.jsonl")
        print(f"{name}: {len(keep)} problems, {len(rows)} sets, kinds {dict(kinds)}")
    Path(args.out_dir / "splits.json").write_text(json.dumps(sp, indent=1), encoding="utf-8")
    print("SUBSETS OK")


def cmd_balance(args):
    sets = load_jsonl(args.train_sets)
    kinds = collections.Counter(kind_of(s["key"], s["cor"]) for s in sets)
    target = kinds["plurality"] - kinds["minority"]
    have = collections.defaultdict(set)
    for s in sets:
        have[s["pid"]].add(tuple(sorted(s["ks"])))
    cands = collections.defaultdict(list)
    for r in load_jsonl(args.graded):
        if r["pid"] in have and r.get("pred") is not None and r.get("correct") is not None:
            cands[r["pid"]].append(r)
    options = {}
    for pid in sorted(have):
        rows = sorted(cands[pid], key=lambda r: r["k"])
        opts = []
        for combo in itertools.combinations(rows, 4):
            ks = tuple(c["k"] for c in combo)
            if ks in have[pid]:
                continue
            if kind_of([c["key"] for c in combo], [bool(c["correct"]) for c in combo]) == "minority":
                opts.append(list(combo))
        if opts:
            rng = random.Random(zlib.crc32(f"bal|{pid}".encode()))
            rng.shuffle(opts)
            for o in opts:
                rng.shuffle(o)
            options[pid] = opts
    new, r = [], 0
    while len(new) < target and any(len(o) > r for o in options.values()):
        for pid in sorted(options):
            if len(new) >= target:
                break
            if len(options[pid]) > r:
                combo = options[pid][r]
                new.append(dict(set_id=f"{pid}-N4-bal{r}", pid=pid, N=4, ks=[c["k"] for c in combo],
                                cor=[bool(c["correct"]) for c in combo], key=[c["key"] for c in combo]))
        r += 1
    # checks
    ids = [s["set_id"] for s in sets] + [s["set_id"] for s in new]
    assert len(ids) == len(set(ids)), "duplicate set ids"
    byk = {(c["pid"], c["k"]): c for v in cands.values() for c in v}
    seen = collections.defaultdict(set)
    for s in new:
        assert kind_of(s["key"], s["cor"]) == "minority"
        for k, c, key in zip(s["ks"], s["cor"], s["key"]):
            g = byk[s["pid"], k]
            assert bool(g["correct"]) == c and g["key"] == key and g["pred"] is not None
        t = tuple(sorted(s["ks"]))
        assert t not in have[s["pid"]] and t not in seen[s["pid"]], "repeated candidate combination"
        seen[s["pid"]].add(t)
    out = sets + new
    dump_jsonl(out, args.out)
    k2 = collections.Counter(kind_of(s["key"], s["cor"]) for s in out)
    print(f"original {len(sets)} sets {dict(kinds)}; eligible problems {len(options)}; "
          f"available new minority sets {sum(map(len, options.values()))}; target {target}; added {len(new)} "
          f"from {len({s['pid'] for s in new})} problems in {r} rounds")
    print(f"balanced: {len(out)} sets {dict(k2)}")
    print("BALANCE OK")


def cmd_check_iso(args):
    old = {r["set_id"]: r for r in load_jsonl(args.old)}
    new = load_jsonl(args.new)
    diff = max(float(np.max(np.abs(np.array(r["scores"]) - np.array(old[r["set_id"]]["scores"])))) for r in new)
    ok = len(new) >= 20 and diff <= 0.05
    print(f"isolated regression on {len(new)} sets: max |diff| {diff:.5f} -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------------------- analysis
def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


def cand_auc(sc, cor):
    pos = [s for s, c in zip(sc, cor) if c]
    neg = [s for s, c in zip(sc, cor) if not c]
    if not pos or not neg:
        return None
    return float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))


def key_scores(sc, keys, how):
    by = collections.defaultdict(list)
    for s, k in zip(sc, keys):
        by[k].append(s)
    if how == "mass":
        p = softmax(sc)
        m = collections.defaultdict(float)
        for pi, k in zip(p, keys):
            m[k] += pi
        return dict(m)
    return {k: float(np.mean(v)) for k, v in by.items()}


def key_auc(ks, good):
    pos = [v for k, v in ks.items() if k in good]
    neg = [v for k, v in ks.items() if k not in good]
    if not pos or not neg:
        return None
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


def pick_acc(ks, good):
    best = max(ks.values())
    tied = [k for k, v in ks.items() if v >= best - 1e-9]
    return float(np.mean([k in good for k in tied]))


def arm_files(gen):
    f = {"isolated": D / f"eval_isolated_{gen}.jsonl", "causal": D / f"eval_causal_{gen}.jsonl",
         "causal-bal": C / f"eval_causal-bal_{gen}.jsonl"}
    for s in SUBSETS:
        f[f"iso-{s}"] = C / f"eval_iso-{s}_{gen}.jsonl"
    return f


def per_set(gen):
    out = {}
    for arm, path in arm_files(gen).items():
        if not path.exists():
            continue
        for r in load_jsonl(path):
            keys, cor = r["key"], r["cor"]
            d = out.setdefault(r["set_id"], dict(gen=gen, pid=r["pid"], N=r["N"], kind=kind_of(keys, cor), keys=keys,
                                                 cor=cor))
            cnt = collections.Counter(keys)
            good = {k for k, c in zip(keys, cor) if c}
            top = max(cnt.values())
            d["majority"] = float(np.mean([k in good for k, v in cnt.items() if v == top]))
            sc = r["scores"][0]                   # order 0 (isolated: the only one)
            d[arm] = dict(sc=sc, auc=cand_auc(sc, cor), kauc=key_auc(key_scores(sc, keys, "mass"), good),
                          acc=pick_acc(dict(enumerate(sc)), {i for i, c in enumerate(cor) if c}),
                          ans=pick_acc(key_scores(sc, keys, "mass"), good))
    return out


def prior_acc(d, arm, r):
    """Count prior plus count-blind content: r * log(votes) + mean score of the answer's candidates."""
    cnt = collections.Counter(d["keys"])
    ms = key_scores(d[arm]["sc"], d["keys"], "mean")
    good = {k for k, c in zip(d["keys"], d["cor"]) if c}
    return pick_acc({k: r * np.log(cnt[k]) + v for k, v in ms.items()}, good)


R_GRID = (0, 0.5, 1, 2, 3, 5, 8, 12, 20, 50, 1e6)


def boot(rows, f, draws=5000, seed=0):
    by = collections.defaultdict(list)
    for d in rows:
        v = f(d)
        if v is not None:
            by[d["pid"]].append(v)
    pids = sorted(by)
    if not pids:
        return None
    sums = np.array([sum(by[p]) for p in pids])
    ns = np.array([len(by[p]) for p in pids])
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(draws):
        i = rng.integers(0, len(pids), len(pids))
        bs.append(sums[i].sum() / ns[i].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(sums.sum() / ns.sum()), float(lo), float(hi), int(ns.sum()), len(pids)


def fmt(b, scale=1.0, pp=False):
    if b is None:
        return "—"
    e, lo, hi = (x * scale for x in b[:3])
    return f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]" if pp else f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def has(d, *arms):
    return all(a in d for a in arms)


def quarter_auc(d):
    return 0.5 * (d["iso-quarter-a"]["auc"] + d["iso-quarter-b"]["auc"])


def cmd_analyze(args):
    pools = {g: per_set(g) for g in GATE_GENS + ("qwen3-8b",)}
    gate = [d for g in GATE_GENS for d in pools[g].values()]
    b8 = list(pools["qwen3-8b"].values())
    arms = ["isolated", "iso-quarter-a", "iso-quarter-b", "iso-half-a", "iso-half-b", "causal", "causal-bal"]
    L = ["# 少数派识别：学习曲线与票数平衡训练（队列 23）", "",
         "由 `setsel_curve.py analyze` 生成；计划与判定标准见 `out/setsel/curve_plan.md`（a893909 登记）。"
         "causal 类只用顺序 0。区间按原题整群重采样 5,000 次。", ""]
    for name, rows in (("判定池（MATH500-4b + 留出题，Qwen3-4B 候选）", gate), ("Qwen3-8B 候选（MATH500）", b8)):
        if not rows:
            continue
        kinds = collections.Counter(d["kind"] for d in rows)
        L += [f"## {name}", "", f"集合 {len(rows)} 个：{dict(kinds)}", "",
              "| 组 | 候选 AUROC（全部） | 候选 AUROC（少数派） | 答案 AUROC（少数派） | 准确率 | +answers | 少数派准确率 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for a in arms:
            sub = [d for d in rows if a in d]
            if not sub:
                continue
            mi = [d for d in sub if d["kind"] == "minority"]
            L.append(f"| {a} | {np.mean([d[a]['auc'] for d in sub]):.3f} | {np.mean([d[a]['auc'] for d in mi]):.3f} | "
                     f"{np.mean([d[a]['kauc'] for d in mi]):.3f} | {100 * np.mean([d[a]['acc'] for d in sub]):.1f} | "
                     f"{100 * np.mean([d[a]['ans'] for d in sub]):.1f} | {100 * np.mean([d[a]['ans'] for d in mi]):.1f} |")
        L.append(f"| majority | — | — | — | {100 * np.mean([d['majority'] for d in rows]):.1f} | — | 0.0 |")
        L.append("")
    # gates
    mg = [d for d in gate if d["kind"] == "minority"]
    q1 = q2 = None
    if mg and all(has(d, "isolated", "iso-quarter-a", "iso-quarter-b") for d in mg):
        q1 = boot(mg, lambda d: d["isolated"]["auc"] - quarter_auc(d))
    if mg and all(has(d, "isolated", "causal-bal") for d in mg):
        q2 = boot(mg, lambda d: d["causal-bal"]["auc"] - d["isolated"]["auc"])
    L += ["## 次要比较（判定池少数派集合，候选 AUROC 差）", "", "| 比较 | 差值 [95% 区间] |", "|---|---|"]
    for a, b in (("isolated", "iso-half-a"), ("isolated", "iso-half-b"), ("causal-bal", "causal"),
                 ("causal", "isolated")):
        if mg and all(has(d, a, b) for d in mg):
            L.append(f"| {a} − {b} | {fmt(boot(mg, lambda d, a=a, b=b: d[a]['auc'] - d[b]['auc']))} |")
    if mg and all(has(d, "iso-half-a", "iso-half-b", "iso-quarter-a", "iso-quarter-b") for d in mg):
        L.append(f"| half（a、b 平均）− quarter（a、b 平均） | "
                 f"{fmt(boot(mg, lambda d: 0.5 * (d['iso-half-a']['auc'] + d['iso-half-b']['auc']) - quarter_auc(d)))} |")
    m8 = [d for d in b8 if d["kind"] == "minority"]
    if m8 and all(has(d, "causal-bal", "isolated") for d in m8):
        L.append(f"| 8B 候选：causal-bal − isolated | "
                 f"{fmt(boot(m8, lambda d: d['causal-bal']['auc'] - d['isolated']['auc']))} |")
    L.append("")
    # count prior (exploratory): r cross-fitted between the two gate sub-pools; 8B uses r chosen on the gate pool
    L += ["## 票数先验 + 内容（探索性）：r·log 票数 + 答案平均分", "",
          "| 组 | 池 | r | 准确率 | 对 causal+answers |", "|---|---|---:|---:|---|"]
    for arm in ("isolated", "causal-bal"):
        if not all(has(d, arm, "causal") for d in gate + b8):
            continue
        best = {}
        for g in GATE_GENS:
            rows = list(pools[g].values())
            best[g] = max(R_GRID, key=lambda r: (np.mean([prior_acc(d, arm, r) for d in rows]), r))
        rg = max(R_GRID, key=lambda r: (np.mean([prior_acc(d, arm, r) for d in gate]), r))
        use = {"qwen3-4b": best["heldout-qwen3-4b"], "heldout-qwen3-4b": best["qwen3-4b"], "qwen3-8b": rg}
        for label, rows in (("判定池", gate), ("8B 候选", b8)):
            for d in rows:
                d[f"prior-{arm}"] = prior_acc(d, arm, use[d["gen"]])
            rs = sorted({use[d["gen"]] for d in rows})
            L.append(f"| {arm} | {label} | {', '.join(f'{r:g}' for r in rs)} | "
                     f"{100 * np.mean([d[f'prior-{arm}'] for d in rows]):.1f} | "
                     f"{fmt(boot(rows, lambda d: d[f'prior-{arm}'] - d['causal']['ans']), 100, pp=True)} |")
    L.append("")
    # verdicts
    def verdict(b, thr, yes, no):
        if b is None:
            return "INCOMPLETE"
        return yes if b[0] >= thr and b[1] > 0 else no
    v1 = verdict(q1, Q1_MIN, "RISING", "FLAT")
    v2 = verdict(q2, Q2_MIN, "WORKS", "FAILS")
    o1 = verdict(q1, OLD_MIN, "RISING", "FLAT")
    o2 = verdict(q2, OLD_MIN, "WORKS", "FAILS")
    L += ["## 判定（事先登记）", "",
          f"- Q1：AUROC(isolated，525 题) − AUROC(quarter，131 题，a、b 平均)，判定池少数派集合："
          f"{fmt(q1)}{'' if q1 is None else f'（{q1[3]} 个集合 / {q1[4]} 道题）'}。"
          f"标准：≥ +{Q1_MIN} 且区间下限 > 0。结论：**{v1}**。",
          f"- Q2：AUROC(causal-bal) − AUROC(isolated)，判定池少数派集合：{fmt(q2)}。"
          f"标准：≥ +{Q2_MIN} 且区间下限 > 0。结论：**{v2}**。",
          f"- 对照（开跑前调整之前的门槛 +{OLD_MIN}，不作判定）：Q1 {o1}，Q2 {o2}。", ""]
    text = "\n".join(L)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"Q1 {v1}; Q2 {v2}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subsets")
    s.add_argument("--train-sets", default=str(D / "train_sets.jsonl"))
    s.add_argument("--out-dir", type=Path, default=C)
    b = sub.add_parser("balance")
    b.add_argument("--train-sets", default=str(D / "train_sets.jsonl"))
    b.add_argument("--graded", default=str(D / "graded_train_qwen3-4b.jsonl"))
    b.add_argument("--out", default=str(C / "train_sets_bal.jsonl"))
    c = sub.add_parser("check-iso")
    c.add_argument("--new", required=True)
    c.add_argument("--old", default=str(D / "eval_isolated_qwen3-4b.jsonl"))
    a = sub.add_parser("analyze")
    a.add_argument("--output", default=str(C / "report_curve.md"))
    args = ap.parse_args()
    {"subsets": cmd_subsets, "balance": cmd_balance, "check-iso": cmd_check_iso, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
