"""Set-selector pilot: accuracy of every arm on the evaluation sets, paired differences, and the pilot gate.

Per set: the selector picks the argmax of its scores (the causal arm: of the scores averaged over its random orders,
"causal" = 1 order, "causal@3" = 3 orders). "+answers": the softmax probabilities are summed per final answer and
the answer with the most mass is chosen (uses answer keys, comparable to majority voting). Baselines on the same sets:
random candidate, majority vote (ties broken uniformly). Accuracy with ties counted as the expected value.
Intervals: 95% bootstrap over problems, 5000 draws. Gate (out/setsel/pilot_plan.md): symmetric minus isolated, pooled
over N on the generator the selector was trained on, at least +2.0 pp with a lower bound above 0.

  python setsel_analyze.py --gen qwen3-4b --gen qwen3-8b --output out/setsel/report_pilot.md
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("isolated", "symmetric", "interact", "causal")
GATE_GENS = ("qwen3-4b", "heldout-qwen3-4b")   # in-distribution: MATH500 and held-out MATH-train, Qwen3-4B candidates


def softmax(x):
    x = np.asarray(x, float)
    e = np.exp(x - x.max())
    return e / e.sum()


def acc_of(scores, cor):
    top = max(scores)
    tied = [i for i, v in enumerate(scores) if v >= top - 1e-9]
    return float(np.mean([cor[i] for i in tied]))


def answer_acc(p, keys, cor):
    mass = collections.defaultdict(float)
    for pi, k in zip(p, keys):
        mass[k] += pi
    best = max(mass.values())
    tied = [k for k, v in mass.items() if v >= best - 1e-9]
    good = {k for k, c in zip(keys, cor) if c}
    return float(np.mean([k in good for k in tied]))


def per_set(gen):
    out = {}
    for arm in ARMS:
        path = HERE / f"out/setsel/eval_{arm}_{gen}.jsonl"
        if not path.exists():
            continue
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            d = out.setdefault(r["set_id"], dict(pid=r["pid"], N=r["N"]))
            cnt = collections.Counter(r["key"])
            top = max(cnt.values())
            good = {k for k, c in zip(r["key"], r["cor"]) if c}
            d["random"] = float(np.mean(r["cor"]))
            d["majority"] = float(np.mean([k in good for k, v in cnt.items() if v == top]))
            names = [arm] if arm != "causal" else ["causal", "causal@3"]
            for name in names:
                sc = r["scores"][0] if name == "causal" else np.mean(r["scores"], axis=0)
                d[name] = acc_of(list(sc), r["cor"])
                d[name + "+answers"] = answer_acc(softmax(sc), r["key"], r["cor"])
    return out


def boot(ps, a, b, keep=lambda v: True, draws=5000, seed=0):
    ids = [i for i, v in ps.items() if keep(v) and a in v and b in v]
    if not ids:
        return None
    pids = sorted({ps[i]["pid"] for i in ids})
    ix = {p: j for j, p in enumerate(pids)}
    g = np.array([ix[ps[i]["pid"]] for i in ids])
    v = 100 * np.array([ps[i][a] - ps[i][b] for i in ids], float)
    tot, cnt = np.bincount(g, v, len(pids)), np.bincount(g, None, len(pids)).astype(float)
    d = np.random.default_rng(seed).integers(0, len(pids), (draws, len(pids)))
    bs = tot[d].sum(1) / cnt[d].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi), len(ids), len(pids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", action="append", default=[])
    ap.add_argument("--output", type=Path, default=HERE / "out/setsel/report_pilot.md")
    args = ap.parse_args()
    lines = ["# 集合选择器小规模验证", "",
             "由 `setsel_analyze.py` 生成，计划与判定标准见 `out/setsel/pilot_plan.md`。准确率为 argmax 的期望正确率（并列时取平均）；"
             "`+answers` 把 softmax 概率按最终答案求和再选；区间按原题整群重采样 5000 次。", ""]
    methods = ["random", "majority"] + [m for a in ARMS for m in ((a, a + "+answers") if a != "causal" else
                                                                  ("causal", "causal@3", "causal@3+answers"))]
    gate_sets = {}
    for gen in args.gen:
        ps = per_set(gen)
        if not ps:
            continue
        if gen in GATE_GENS:
            gate_sets.update(ps)
        Ns = sorted({v["N"] for v in ps.values()})
        lines += [f"## 候选来自 {gen}（{len(ps)} 个集合，{len({v['pid'] for v in ps.values()})} 道题）", "",
                  "| 方法 | " + " | ".join(f"N={N}" for N in Ns) + " | 合并 |", "|---|" + "---:|" * (len(Ns) + 1)]
        for m in methods:
            if not any(m in v for v in ps.values()):
                continue
            cells = [100 * np.mean([v[m] for v in ps.values() if v["N"] == N and m in v]) for N in Ns]
            pooled = 100 * np.mean([v[m] for v in ps.values() if m in v])
            lines.append(f"| {m} | " + " | ".join(f"{c:.1f}" for c in cells) + f" | {pooled:.1f} |")
        lines += ["", "| 比较 | " + " | ".join(f"N={N}" for N in Ns) + " | 合并 |", "|---|" + "---|" * (len(Ns) + 1)]
        for a, b in (("symmetric", "isolated"), ("interact", "isolated"), ("symmetric", "causal@3"),
                     ("symmetric", "majority"), ("symmetric+answers", "majority"), ("isolated", "majority"),
                     ("causal@3", "causal"), ("symmetric+answers", "isolated+answers")):
            res = [boot(ps, a, b, lambda v, N=N: v["N"] == N) for N in Ns] + [boot(ps, a, b)]
            if res[-1] is None:
                continue
            lines.append(f"| {a} − {b} | " + " | ".join(
                f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]" if r else "—" for r in res) + " |")
        lines.append("")
    gate = boot(gate_sets, "symmetric", "isolated") if gate_sets else None
    if gate:
        est, lo, hi, n, p = gate
        passed = est >= 2.0 and lo > 0
        lines += ["## 判定（事先登记）", "",
                  f"symmetric − isolated（{' + '.join(GATE_GENS)}，合并 N）：{est:+.1f} [{lo:+.1f}, {hi:+.1f}] pp，"
                  f"{n} 个集合 / {p} 道题。标准：≥ +2.0 且区间下限 > 0。结论：**{'通过' if passed else '未通过'}**。", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
