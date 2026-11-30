"""Review-readout pilot (queue 22): accuracy, the registered gate and the secondary metrics.
Plan and gate: out/setsel/review_plan.md (registered 87e77cc, before any review arm existed).

Per set, with the orders every arm shares (seeded by the set id; order 0 = the first):
  causal / causal+answers     queue-20 causal arm, order 0: argmax candidate / softmax mass summed per final answer
  causal@3 / causal@3+answers the same on the scores averaged over the 3 orders
  review / review@3           review arm, order 0 / scores averaged over the 3 orders (scores are per answer)
  review-cons(@3)             exploratory arm, same readouts
  vote-xfit                   softmax(isolated scores / T) summed per answer; T chosen on the other gate pool (ties: the
                              larger T); the 8B pool uses the T chosen on the whole gate pool
  vote-gateT                  the same with T chosen on the gate pool itself (most favourable to the baseline)
Accuracy is the expected correctness of the argmax (ties averaged). Intervals: 95% bootstrap over problems, 5000 draws.

Gate: review - causal+answers (order 0), MATH500-4b + held-out-4b pooled over N, >= +2.0 pp with lower bound > 0.
Only pre-set extension: if the estimate is >= +2.0 but the lower bound <= 0, seeds 1 and 2 of causal and review are
trained (run_queue22.sh with EXTEND=1); the gate is then re-tested on the logits averaged over seeds 0-2 (order 0).

  python setsel_review_analyze.py --output out/setsel/review/report_review.md
"""
import argparse
import collections
import json
import random
import zlib
from pathlib import Path

import numpy as np

from setsel_analyze import acc_of, answer_acc, boot, softmax

HERE = Path(__file__).resolve().parent
D = HERE / "out" / "setsel"
GENS = ("qwen3-4b", "heldout-qwen3-4b", "qwen3-8b")
GATE_GENS = ("qwen3-4b", "heldout-qwen3-4b")
TS = (0.25, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 32, 1e6)
REVIEW = ("review", "review-cons")
SEEDS = (1, 2)


def load(path):
    path = Path(path)
    if not path.exists():
        return None
    return {r["set_id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def order0(set_id, N):
    order = list(range(N))
    random.Random(zlib.crc32(set_id.encode())).shuffle(order)
    return order


def top_key(scores, keys):
    """Final answer of the argmax candidate (first one on exact ties: only used for order agreement)."""
    return keys[int(np.argmax(scores))]


def per_pool(gen, rdir):
    iso = load(D / f"eval_isolated_{gen}.jsonl")
    cau = load(D / f"eval_causal_{gen}.jsonl")
    rev = {a: load(rdir / f"eval_{a}_{gen}.jsonl") for a in REVIEW}
    seeds = {(a, s): load(rdir / f"eval_{a}-s{s}_{gen}.jsonl") for a in ("causal", "review") for s in SEEDS}
    ps = {}
    for sid, r in iso.items():
        c = cau[sid]
        key, cor, N = r["key"], r["cor"], r["N"]
        cnt = collections.Counter(key)
        good = {k for k, ok in zip(key, cor) if ok}
        d = dict(pid=r["pid"], N=N, key=key, cor=cor, order0=order0(sid, N))
        d["majority"] = float(np.mean([k in good for k, v in cnt.items() if v == max(cnt.values())]))
        d["isolated"] = acc_of(r["scores"][0], cor)
        s = np.array(r["scores"][0])
        for T in TS:
            d[f"vote T={T:g}"] = answer_acc(softmax(s / T), key, cor)
        cs = np.array(c["scores"])
        d["causal"] = acc_of(list(cs[0]), cor)
        d["causal+answers"] = answer_acc(softmax(cs[0]), key, cor)
        d["causal@3"] = acc_of(list(cs.mean(0)), cor)
        d["causal@3+answers"] = answer_acc(softmax(cs.mean(0)), key, cor)
        d["_agree causal"] = len({top_key(x, key) for x in cs}) == 1
        d["_logits causal"] = [cs[0]]
        for a in REVIEW:
            if rev[a] and sid in rev[a]:
                rs = np.array(rev[a][sid]["scores"])
                assert rev[a][sid]["cor"] == cor and rev[a][sid]["orders"][0] == d["order0"]
                d[a] = acc_of(list(rs[0]), cor)
                d[a + "@3"] = acc_of(list(rs.mean(0)), cor)
                d["_agree " + a] = len({top_key(x, key) for x in rs}) == 1
                d["_tokens " + a] = rev[a][sid]["tokens"][0]
                if a == "review":
                    d["_logits review"] = [rs[0]]
        for (a, sd), rows in seeds.items():
            if rows and sid in rows and "_logits " + a in d:
                d["_logits " + a].append(np.array(rows[sid]["scores"][0]))
        ps[sid] = d
    return ps


def best_T(ps):
    acc = {T: np.mean([v[f"vote T={T:g}"] for v in ps.values()]) for T in TS}
    top = max(acc.values())
    return max(T for T in TS if acc[T] >= top - 1e-12)


def add_votes(P):
    """vote-xfit and vote-gateT, returning the T values used."""
    t4, th = best_T(P["heldout-qwen3-4b"]), best_T(P["qwen3-4b"])
    tg = best_T({**P["qwen3-4b"], **P["heldout-qwen3-4b"]})
    used = {"qwen3-4b": t4, "heldout-qwen3-4b": th, "qwen3-8b": tg}
    for gen, ps in P.items():
        for v in ps.values():
            v["vote-xfit"] = v[f"vote T={used[gen]:g}"]
            v["vote-gateT"] = v[f"vote T={tg:g}"]
    return used, tg


def acc_rows(ps, Ns, methods):
    rows = ["| 方法 | " + " | ".join(f"N={N}" for N in Ns) + " | 合并 |", "|---|" + "---:|" * (len(Ns) + 1)]
    for m in methods:
        if not any(m in v for v in ps.values()):
            continue
        cells = [[v[m] for v in ps.values() if v["N"] == N and m in v] for N in Ns]
        rows.append(f"| {m} | " + " | ".join(f"{100 * np.mean(c):.1f}" if c else "—" for c in cells)
                    + f" | {100 * np.mean([v[m] for v in ps.values() if m in v]):.1f} |")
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


def mechanism_rows(ps, methods):
    """Sets whose correct answer is held by exactly one candidate: accuracy by that candidate's slot in order 0."""
    groups = collections.defaultdict(list)
    for v in ps.values():
        if sum(v["cor"]) != 1:
            continue
        p = v["order0"].index(v["cor"].index(True))
        groups["第一位" if p == 0 else ("最后一位" if p == v["N"] - 1 else "中间")].append(v)
    names = ("第一位", "中间", "最后一位")
    rows = ["| 方法 | " + " | ".join(f"{g}（{len(groups[g])} 个集合）" for g in names) + " |",
            "|---|" + "---:|" * len(names)]
    for m in methods:
        if not any(m in v for v in ps.values()):
            continue
        rows.append(f"| {m} | " + " | ".join(
            f"{100 * np.mean([v[m] for v in groups[g] if m in v]):.1f}" if any(m in v for v in groups[g]) else "—"
            for g in names) + " |")
    return rows


def seed_gate(gate):
    """The extension test: logits averaged over seeds 0-2 (order 0), same rule. None unless all seeds are present."""
    sub = {}
    for sid, v in gate.items():
        if len(v.get("_logits causal", [])) != 3 or len(v.get("_logits review", [])) != 3:
            return None
        zc, zr = np.mean(v["_logits causal"], 0), np.mean(v["_logits review"], 0)
        sub[sid] = dict(pid=v["pid"], N=v["N"], c=answer_acc(softmax(zc), v["key"], v["cor"]), r=acc_of(list(zr), v["cor"]))
    return boot(sub, "r", "c")


METHODS = ["majority", "isolated", "vote-xfit", "vote-gateT", "causal", "causal+answers", "causal@3",
           "causal@3+answers", "review", "review@3", "review-cons", "review-cons@3"]
COMPARE = (("review", "causal+answers"), ("review", "causal"), ("review@3", "causal@3+answers"),
           ("review", "vote-xfit"), ("review", "vote-gateT"), ("review", "majority"),
           ("review-cons", "causal+answers"), ("review-cons", "review"), ("review-cons@3", "review@3"),
           ("causal+answers", "vote-xfit"))
SUB_COMPARE = (("review", "causal+answers"), ("review", "causal"), ("review", "isolated"), ("review-cons", "review"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review-dir", type=Path, default=D / "review")
    ap.add_argument("--output", type=Path, default=D / "review" / "report_review.md")
    args = ap.parse_args()
    P = {g: per_pool(g, args.review_dir) for g in GENS}
    used, tg = add_votes(P)
    gate_sets = {**P["qwen3-4b"], **P["heldout-qwen3-4b"]}
    lines = ["# 回看读出验证", "",
             "由 `setsel_review_analyze.py` 生成，计划与判定标准见 `out/setsel/review_plan.md`（87e77cc 登记）。"
             "所有组用同一组顺序（按 set_id 播种），`causal`、`review` 等不带 @3 的都只用顺序 0。"
             "`+answers` 把 softmax 概率按最终答案求和；review 组本来就按答案打分，不再求和。"
             "区间按原题整群重采样 5,000 次。", "",
             f"温度投票的 T：MATH500-4b 用留出题上选的 T={used['qwen3-4b']:g}，留出题用 MATH500-4b 上选的 "
             f"T={used['heldout-qwen3-4b']:g}，qwen3-8b 用判定池上选的 T={tg:g}（vote-xfit）；vote-gateT 全部用 "
             f"T={tg:g}。", ""]
    for gen in GENS:
        ps = P[gen]
        Ns = sorted({v["N"] for v in ps.values()})
        lines += [f"## 候选来自 {gen}（{len(ps)} 个集合，{len({v['pid'] for v in ps.values()})} 道题）", ""]
        lines += acc_rows(ps, Ns, METHODS) + [""] + cmp_rows(ps, Ns, COMPARE) + [""]
        sub = {i: v for i, v in ps.items() if v["majority"] < 0.5}
        lines += [f"### 多数投票答错的集合（{len(sub)} 个，{len({v['pid'] for v in sub.values()})} 道题）", ""]
        lines += acc_rows(sub, Ns, METHODS) + [""] + cmp_rows(sub, Ns, SUB_COMPARE) + [""]
    lines += ["## 机制：只有一个候选正确的集合，按它在顺序 0 里的位置", "",
              "causal 在每个候选块末尾打分，第一位看不到其他候选；review 的每个分数都看过全部候选。", ""]
    for name, ps in (("判定池", gate_sets), ("qwen3-8b", P["qwen3-8b"])):
        lines += [f"**{name}**", ""] + mechanism_rows(ps, ["causal", "causal+answers", "review", "review-cons"]) + [""]
    lines += ["## 顺序稳健性与计算量", "", "| 池 | 方法 | 3 个顺序选出同一答案的集合比例 | 每个集合的 token（全部 / 回看段） |",
              "|---|---|---:|---:|"]
    for name, ps in (("判定池", gate_sets), ("qwen3-8b", P["qwen3-8b"])):
        for a in ("causal",) + REVIEW:
            ag = [v["_agree " + a] for v in ps.values() if "_agree " + a in v]
            tk = [v["_tokens " + a] for v in ps.values() if "_tokens " + a in v]
            if ag:
                tok = f"{np.mean([t[0] for t in tk]):.0f} / {np.mean([t[1] for t in tk]):.0f}" if tk else "—"
                lines.append(f"| {name} | {a} | {100 * np.mean(ag):.1f}% | {tok} |")
    lines.append("")
    lines += ["## 判定（事先登记）", ""]
    gate = boot(gate_sets, "review", "causal+answers")
    if gate is None or gate[3] != len(gate_sets):
        lines.append(f"review 组的分数不全（{0 if gate is None else gate[3]} / {len(gate_sets)} 个集合），暂不判定。")
        verdict = "INCOMPLETE"
    else:
        est, lo, hi, n, p = gate
        passed = est >= 2.0 and lo > 0
        lines.append(f"review − causal+answers（{' + '.join(GATE_GENS)}，顺序 0，合并 N）：{est:+.1f} [{lo:+.1f}, {hi:+.1f}] pp，"
                     f"{n} 个集合 / {p} 道题。标准：≥ +2.0 且区间下限 > 0。结论：**{'通过' if passed else '未通过'}**。")
        verdict = "PASS" if passed else "FAIL"
        if not passed and est >= 2.0:
            sg = seed_gate(gate_sets)
            if sg is None:
                lines += ["", "差值 ≥ +2.0 但区间下限 ≤ 0：按计划触发唯一的扩展，给 causal 和 review 各训练种子 1、2"
                              "（`EXTEND=1 bash run_queue22.sh`），再用 3 个种子 logit 的平均重判。"]
                verdict = "EXTEND"
            else:
                passed = sg[0] >= 2.0 and sg[1] > 0
                lines += ["", f"扩展判定（种子 0–2 的 logit 平均，顺序 0）：review − causal+answers = {sg[0]:+.1f} "
                              f"[{sg[1]:+.1f}, {sg[2]:+.1f}] pp，{sg[3]} 个集合 / {sg[4]} 道题。结论："
                              f"**{'通过' if passed else '未通过'}**。"]
                verdict = "PASS" if passed else "FAIL"
    lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"GATE {verdict}")


if __name__ == "__main__":
    main()
