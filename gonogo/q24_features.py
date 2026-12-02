"""Queue 24 follow-up (exploratory, NOT registered; run 2026-12-02 after the gate failed): which per-sample features
separate correct from wrong thinking-mode samples, can a feature-weighted vote recover the H(8) headroom, and how the
headroom splits by the leading answer's vote count t. The gated-verification plan (gated_plan.md) took its gate t <= 3 from here.
Usage: python q24_features.py GEN GRADED OUT_MD   (gonogo/ and gonogo/pylib on PYTHONPATH)."""
import collections
import json
import math
import re
import sys

import numpy as np

import think_headroom as th

GEN, GRADED, OUT = sys.argv[1:4]

HEDGE = re.compile(r"\b(hmm|alternatively|maybe|perhaps|not sure|mistake|wrong|confus\w*)\b")
CHECK = re.compile(r"(double[- ]check|let me check|let me verify|verify|confirm)")
WAIT = re.compile(r"\bwait\b")


def features(text, n_tokens, writeup, pred):
    think = text.split("</think>")[0] if text else ""
    low = think.lower()
    kt = max(1, n_tokens) / 1000
    f = dict(len=float(n_tokens), wait=WAIT.findall(low).__len__() / kt, hedge=len(HEDGE.findall(low)) / kt,
             check=len(CHECK.findall(low)) / kt, writeup=float(len(writeup or "")))
    if pred and pred.strip():
        p = re.escape(pred.strip())
        pos = [m.start() for m in re.finditer(r"(?<![\d.])" + p + r"(?![\d.])", think)]
        f["ans_first"] = pos[0] / max(1, len(think)) if pos else 1.0
        f["ans_mentions"] = float(len(pos))
    else:
        f["ans_first"], f["ans_mentions"] = 1.0, 0.0
    return f


FEATS = ["len", "wait", "hedge", "check", "writeup", "ans_first", "ans_mentions"]

gen = {}
with open(GEN, encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        gen[(r["pid"], r["k"])] = r["text"]
rows = [json.loads(l) for l in open(GRADED, encoding="utf-8")]
by = collections.defaultdict(list)
for r in rows:
    r["f"] = features(gen[(r["pid"], r["k"])], r["n_tokens"], r["writeup"], r["pred"])
    by[r["pid"]].append(r)
for rs in by.values():
    rs.sort(key=lambda r: r["k"])
pids = sorted(by, key=lambda p: (p.split("-")[0], int(p.split("-")[1])))
src = {p: by[p][0]["source"] for p in pids}
out = []
P = out.append


def boot(vals, draws=5000, seed=0):
    v = np.asarray(vals, float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------- 1) within-problem AUROC of each feature (answered samples only) ----------
P("# 推理样本的特征分析（队列 24 数据，探索性，未登记）\n")
P("每个特征的题内 AUROC = P(正确样本的特征值 > 错误样本的特征值)，只比同一道题里有答案的样本；<0.5 表示特征值越小越可能对。"
  "按题等权平均，区间按题重采样。“少数正确题”= 16 个样本里正确答案存在但不是最多票。\n")
P("| 特征 | 全部有对有错的题 | 题数 | 少数正确题 | 题数 |")
P("|---|---:|---:|---:|---:|")
kinds = {}
for p in pids:
    rs = [r for r in by[p] if r["pred"] is not None]
    votes = collections.Counter(r["cluster"] for r in rs)
    cor = [r for r in rs if r["correct"]]
    if not cor or len(cor) == len(rs):
        kinds[p] = "pure"
        continue
    top = max(votes.values())
    ccl = {r["cluster"] for r in cor}
    kinds[p] = "minority" if max(votes[c] for c in ccl) < top else "plurality"
for name in FEATS:
    res = {}
    for subset in ["all", "minority"]:
        vals = []
        for p in pids:
            if kinds[p] == "pure" or (subset == "minority" and kinds[p] != "minority"):
                continue
            rs = [r for r in by[p] if r["pred"] is not None]
            a = [r["f"][name] for r in rs if r["correct"]]
            b = [r["f"][name] for r in rs if not r["correct"]]
            s = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
            vals.append(s)
        m, lo, hi = boot(vals)
        res[subset] = (f"{m:.3f} [{lo:.3f}, {hi:.3f}]", len(vals))
    P(f"| {name} | {res['all'][0]} | {res['all'][1]} | {res['minority'][0]} | {res['minority'][1]} |")

# ---------- 2) problems with headroom: cluster-level view ----------
P("\n## 有余量的题：正确簇与最大错误簇的特征对比（全部 16 个样本）\n")
P("| 题 | 正确票 | 最大错误簇票 | 正确簇平均长度 | 最大错误簇平均长度 | 正确簇 wait/千词元 | 错误簇 wait/千词元 | H(8) |")
P("|---|---:|---:|---:|---:|---:|---:|---:|")
for p in pids:
    rs = by[p]
    s = [(r["cluster"], bool(r["correct"]), {x["cluster"]: x["cluster_correct"] for x in rs if x["cluster"] is not None})
         for r in rs]
    m = [th.subset_metrics(s, i) for i in th.draw_subsets(len(s), 8, f"{p}|8")]
    h = 100 * (np.mean([x[0] for x in m]) - np.mean([x[1] for x in m]))
    if h <= 0.05:
        continue
    ans = [r for r in rs if r["pred"] is not None]
    votes = collections.Counter(r["cluster"] for r in ans)
    wrong = [c for c in votes if not any(r["correct"] for r in ans if r["cluster"] == c)]
    wtop = max(wrong, key=lambda c: votes[c]) if wrong else None
    cr = [r for r in ans if r["correct"]]
    wr = [r for r in ans if r["cluster"] == wtop]
    mean = lambda xs, k: np.mean([x["f"][k] for x in xs]) if xs else float("nan")
    P(f"| {p} | {len(cr)} | {votes[wtop] if wtop is not None else 0} | {mean(cr, 'len'):.0f} | {mean(wr, 'len'):.0f} | "
      f"{mean(cr, 'wait'):.1f} | {mean(wr, 'wait'):.1f} | {h:+.1f} |")


# ---------- 3) feature-weighted selection rules over the registered 8-subsets ----------
def pick_value(sub, rule):
    """Expected correctness of the cluster a rule picks from one subset (ties -> expectation)."""
    ans = [r for r in sub if r["pred"] is not None]
    if not ans:
        return 0.0
    cc = {r["cluster"]: bool(r["cluster_correct"]) for r in ans}
    score = collections.defaultdict(float)
    if rule == "maj":
        for r in ans:
            score[r["cluster"]] += 1
    elif rule == "shortest":
        r0 = min(ans, key=lambda r: r["n_tokens"])
        score[r0["cluster"]] = 1
    elif rule.startswith("short_m"):
        m = int(rule[len("short_m"):])
        for r in sorted(ans, key=lambda r: r["n_tokens"])[:m]:
            score[r["cluster"]] += 1
    elif rule == "w_invlen":
        for r in ans:
            score[r["cluster"]] += 1000.0 / r["n_tokens"]
    elif rule == "w_wait":
        for r in ans:
            score[r["cluster"]] += 1.0 / (1.0 + r["f"]["wait"])
    elif rule == "maj_tb_short":
        for r in ans:
            score[r["cluster"]] += 1
        top = max(score.values())
        tied = [c for c, v in score.items() if v == top]
        if len(tied) > 1:
            ml = {c: np.mean([r["n_tokens"] for r in ans if r["cluster"] == c]) for c in tied}
            best = min(ml.values())
            score = {c: (1 if ml[c] == best else 0) for c in tied}
    top = max(score.values())
    tied = [c for c, v in score.items() if v == top]
    return sum(cc[c] for c in tied) / len(tied)


RULES = ["maj", "maj_tb_short", "shortest", "short_m3", "short_m5", "w_invlen", "w_wait"]
per = {r: [] for r in RULES}
orc = []
rec = {r: [0.0, 0] for r in RULES}  # majority wrong but correct present: picks correct
dmg = {r: [0.0, 0] for r in RULES}  # majority right: picks wrong
for p in pids:
    rs = by[p]
    subs = th.draw_subsets(len(rs), 8, f"{p}|8")
    vals = {r: [] for r in RULES}
    o = []
    for idx in subs:
        sub = [rs[i] for i in idx]
        o.append(float(any(r["correct"] for r in sub)))
        mv = pick_value(sub, "maj")
        for rule in RULES:
            v = pick_value(sub, rule)
            vals[rule].append(v)
            if o[-1] == 1.0 and mv < 1.0:
                rec[rule][0] += (v - mv) if rule != "maj" else 0.0
                rec[rule][1] += 1
            if mv > 0.0:
                dmg[rule][0] += max(0.0, mv - v)
                dmg[rule][1] += 1
    for rule in RULES:
        per[rule].append(100 * np.mean(vals[rule]))
    orc.append(100 * np.mean(o))

P("\n## 用特征加权的选择规则（每题同样的 200 个 8 样本子集）\n")
P("Δ 是对多数投票的差，按题重采样 5,000 次。“救回”= 多数没稳拿但有正确候选时，规则比多数多得的正确率（平均每个这样的子集）；"
  "“损坏”= 多数投对时，规则改错的比例。\n")
P("| 规则 | 准确率 | Δ vs maj@8 | 救回 | 损坏 |")
P("|---|---:|---:|---:|---:|")
base = np.array(per["maj"])
for rule in RULES:
    acc = np.mean(per[rule])
    d, lo, hi = boot(np.array(per[rule]) - base)
    rcv = 100 * rec[rule][0] / max(1, rec[rule][1])
    dm = 100 * dmg[rule][0] / max(1, dmg[rule][1])
    P(f"| {rule} | {acc:.1f} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {rcv:+.1f} | {dm:.1f} |")
P(f"| pass@8（上限） | {np.mean(orc):.1f} | {np.mean(np.array(orc) - base):+.1f} | | |")
P(f"\n救回分母：{rec['maj'][1]} 个子集；损坏分母：{dmg['maj'][1]} 个子集（共 {len(pids) * 200}）。")

# by source for the best few
P("\n### 按来源（Δ vs maj@8）\n")
P("| 规则 | " + " | ".join(sorted(set(src.values()))) + " |")
P("|---|" + "---:|" * len(set(src.values())))
for rule in RULES[1:]:
    cells = []
    for s in sorted(set(src.values())):
        ii = [i for i, p in enumerate(pids) if src[p] == s]
        d = np.array(per[rule])[ii] - base[ii]
        cells.append(f"{d.mean():+.1f}")
    P(f"| {rule} | " + " | ".join(cells) + " |")

P(f"\n题型：{collections.Counter(kinds.values())}")


# ---------- 4) by the leading answer's vote count t in the 8-subset; gated override ----------
def top_votes(sub):
    v = collections.Counter(r["cluster"] for r in sub if r["pred"] is not None)
    return max(v.values()) if v else 0


P("\n## 按子集里领先答案的票数 t 分组（每题 200 个 8 样本子集，合计）\n")
P("| t | 子集数 | 多数正确率 | pass@8 | 有余量的子集 | shortest Δ | w_invlen Δ |")
P("|---:|---:|---:|---:|---:|---:|---:|")
buck = collections.defaultdict(lambda: dict(n=0, maj=0.0, ps=0.0, hr=0, sh=0.0, wi=0.0))
gated = {(rule, T): [] for rule in ["shortest", "w_invlen", "short_m3"] for T in [2, 3, 4]}
gate_or = {T: [] for T in [2, 3, 4]}
for p in pids:
    rs = by[p]
    acc = {k: [] for k in gated}
    orr = {T: [] for T in gate_or}
    for idx in th.draw_subsets(len(rs), 8, f"{p}|8"):
        sub = [rs[i] for i in idx]
        t = top_votes(sub)
        mv = pick_value(sub, "maj")
        ps = float(any(r["correct"] for r in sub))
        b = buck[t]
        b["n"] += 1; b["maj"] += mv; b["ps"] += ps; b["hr"] += int(ps == 1.0 and mv < 1.0)
        b["sh"] += pick_value(sub, "shortest") - mv; b["wi"] += pick_value(sub, "w_invlen") - mv
        for (rule, T) in gated:
            acc[(rule, T)].append(pick_value(sub, rule) if t <= T else mv)
        for T in gate_or:
            orr[T].append(ps if t <= T else mv)
    for k in gated:
        gated[k].append(100 * np.mean(acc[k]))
    for T in gate_or:
        gate_or[T].append(100 * np.mean(orr[T]))
for t in sorted(buck):
    b = buck[t]
    n = b["n"]
    P(f"| {t} | {n} | {100 * b['maj'] / n:.1f} | {100 * b['ps'] / n:.1f} | {b['hr']} | {100 * b['sh'] / n:+.1f} | "
      f"{100 * b['wi'] / n:+.1f} |")

P("\n### 只在领先答案票数 t ≤ T 时改用特征规则，其余照多数投票\n")
P("| 规则 | T=2 | T=3 | T=4 |")
P("|---|---:|---:|---:|")
for rule in ["shortest", "short_m3", "w_invlen"]:
    cells = []
    for T in [2, 3, 4]:
        d, lo, hi = boot(np.array(gated[(rule, T)]) - base)
        cells.append(f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
    P(f"| {rule} | " + " | ".join(cells) + " |")
cells = [f"{np.mean(np.array(gate_or[T]) - base):+.1f}" for T in [2, 3, 4]]
P("| 门控内完美选择（上限） | " + " | ".join(cells) + " |")
open(OUT, "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
