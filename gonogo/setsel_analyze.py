"""Set-selector pilot: accuracy of every arm on the evaluation sets, paired differences, and the pilot gate.

Per set: the selector picks the argmax of its scores (the causal arm: of the scores averaged over its random orders,
"causal" = 1 order, "causal@3" = 3 orders). "+answers": the softmax probabilities are summed per final answer and
the answer with the most mass is chosen (uses answer keys, comparable to majority voting). Baselines on the same sets:
random candidate, majority vote (ties broken uniformly). Accuracy with ties counted as the expected value.
Intervals: 95% bootstrap over problems, 5000 draws. Gate (out/setsel/pilot_plan.md): symmetric minus isolated, pooled
over N on the generator the selector was trained on, at least +2.0 pp with a lower bound above 0.

Diagnostic slices (reported, not part of the gate; added before any training, see the plan's addendum):
  symmetric − isolated+answers    does attention between candidates beat isolated scoring plus an answer vote
                                  weighted by its probabilities, i.e. more than "learning to vote"?
  majority-wrong sets             sets where majority voting is wrong (expected accuracy < 0.5): the only sets where
                                  a selector must go against the consensus; symmetric / interact vs isolated there.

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


COMPARE = (("symmetric", "isolated"), ("interact", "isolated"), ("symmetric", "isolated+answers"),
           ("interact", "isolated+answers"), ("symmetric", "causal@3"), ("symmetric", "causal"),
           ("symmetric", "majority"), ("symmetric+answers", "majority"), ("isolated", "majority"),
           ("causal@3", "causal"), ("symmetric+answers", "isolated+answers"))
SUBSET_COMPARE = (("symmetric", "isolated"), ("interact", "isolated"), ("symmetric", "isolated+answers"),
                  ("symmetric+answers", "isolated+answers"), ("symmetric", "causal@3"))
majority_wrong = lambda v: v["majority"] < 0.5


def acc_rows(ps, Ns, methods):
    rows = ["| 方法 | " + " | ".join(f"N={N}" for N in Ns) + " | 合并 |", "|---|" + "---:|" * (len(Ns) + 1)]
    for m in methods:
        if not any(m in v for v in ps.values()):
            continue
        cells = [[v[m] for v in ps.values() if v["N"] == N and m in v] for N in Ns]
        pooled = 100 * np.mean([v[m] for v in ps.values() if m in v])
        rows.append(f"| {m} | " + " | ".join(f"{100 * np.mean(c):.1f}" if c else "—" for c in cells)
                    + f" | {pooled:.1f} |")
    return rows


def cmp_rows(ps, Ns, pairs):
    rows = ["| 比较 | " + " | ".join(f"N={N}" for N in Ns) + " | 合并 |", "|---|" + "---|" * (len(Ns) + 1)]
    for a, b in pairs:
        res = [boot(ps, a, b, lambda v, N=N: v["N"] == N) for N in Ns] + [boot(ps, a, b)]
        if res[-1] is None:
            continue
        rows.append(f"| {a} − {b} | " + " | ".join(
            f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]" if r else "—" for r in res) + " |")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", action="append", default=[])
    ap.add_argument("--output", type=Path, default=HERE / "out/setsel/report_pilot.md")
    args = ap.parse_args()
    lines = ["# 集合选择器小规模验证", "",
             "由 `setsel_analyze.py` 生成，计划与判定标准见 `out/setsel/pilot_plan.md`。准确率为 argmax 的期望正确率（并列时取平均）；"
             "`+answers` 把 softmax 概率按最终答案求和再选；区间按原题整群重采样 5000 次。", "",
             "causal 组在结构上信息不对称：靠后的候选能看到前面所有候选，靠前的看不到后面的。因此报两个数："
             "`causal`（1 个顺序，与其他组算力相同）和 `causal@3`（3 个顺序取平均，算力是 3 倍）。", ""]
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
        lines += [f"## 候选来自 {gen}（{len(ps)} 个集合，{len({v['pid'] for v in ps.values()})} 道题）", ""]
        lines += acc_rows(ps, Ns, methods) + [""] + cmp_rows(ps, Ns, COMPARE) + [""]
        sub = {i: v for i, v in ps.items() if majority_wrong(v)}
        if sub:
            lines += [f"### 多数投票答错的集合（{len(sub)} 个，占 {100 * len(sub) / len(ps):.0f}%，"
                      f"{len({v['pid'] for v in sub.values()})} 道题）", "",
                      "只有在这些集合上，选择器必须违背多数才能选对。", ""]
            lines += acc_rows(sub, Ns, methods) + [""] + cmp_rows(sub, Ns, SUBSET_COMPARE) + [""]
    gate = boot(gate_sets, "symmetric", "isolated") if gate_sets else None
    if gate:
        est, lo, hi, n, p = gate
        passed = est >= 2.0 and lo > 0
        lines += ["## 判定（事先登记）", "",
                  f"symmetric − isolated（{' + '.join(GATE_GENS)}，合并 N）：{est:+.1f} [{lo:+.1f}, {hi:+.1f}] pp，"
                  f"{n} 个集合 / {p} 道题。标准：≥ +2.0 且区间下限 > 0。结论：**{'通过' if passed else '未通过'}**。", ""]
        lines += ["同一合并池上的诊断（只报告，不参与判定）：", ""]
        for a, b, keep, what in (("symmetric", "isolated+answers", lambda v: True, "全部集合"),
                                 ("symmetric", "isolated", majority_wrong, "多数投票答错的集合"),
                                 ("interact", "isolated", majority_wrong, "多数投票答错的集合")):
            r = boot(gate_sets, a, b, keep)
            if r:
                lines.append(f"- {a} − {b}（{what}）：{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}] pp，{r[3]} 个集合 / {r[4]} 道题")
        lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
