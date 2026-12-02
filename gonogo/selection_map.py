"""When can selection beat majority voting? Fixes and breaks of every selector we ran (exploratory, not registered).

Accounting. For a candidate set s let m_s be the majority vote's expected accuracy (ties broken uniformly at random)
and x_s a selector's expected accuracy. If the tie-break is independent of the selector,
    mean(x - m) = F - B,   F = mean x_s (1 - m_s)  (fixes),   B = mean (1 - x_s) m_s  (breaks).
Only contested sets, with at least one correct and one wrong answered candidate, contribute to F and B. On them write
    pi_R = mean (1 - m_s),  pi_K = mean m_s,  r = F / pi_R  (fix rate),  d = B / pi_K  (break rate),
so a selector beats voting exactly when r / d > rho = pi_K / pi_R. rho depends only on the candidates (how often the
majority is already right where a selector could act); r and d depend on the selector.

Regimes
  direct    E1 natural sets (MATH500 and AIME/HMMT, each with at least one correct and one wrong candidate), Qwen3
            non-thinking candidates. Listwise rules as in bayes_select.py, duel rules as in e6_analyze.py (5-fold
            cross-fitting, the registered duel posterior with tau^2 = 0). Thinking-mode listwise calls from E1.
  trained   set-selector pilots (queues 20-23) on their gate pool: Qwen3-4B non-thinking candidates on MATH500 and
            held-out MATH-train problems; order 0 of each set.
  thinking  queues 24/25: Qwen3-4B thinking candidates on AIME 2024/2025 and HMMT 2025, registered 8-subsets; the same
            model selects in thinking mode. Population weights as in gated_select.estimate: each problem weighs 1,
            g_p spread over its sampled gated subsets (leading answer <= 3 votes), 1 - g_p over its sampled others.

  python selection_map.py --e1-data <dir with e1_sets_/e1_direct_/e1_think_ jsonl> \
      --output out/selection_map/report_selection_map.md      (also writes selection_map.json next to it)
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

import bayes_select as B
import e6_analyze as E6

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DRAWS = 5000
BIG = 1e9       # r / d in a bootstrap draw without breaks


# ---------------------------------------------------------------- accounting (pure)

def summarize(recs, draws=DRAWS, seed=0):
    """recs: dicts with pid, w (weight), x (selector), m (majority), c (contested). Problem-cluster bootstrap."""
    pids = sorted({r["pid"] for r in recs})
    ix = {p: i for i, p in enumerate(pids)}
    cols = np.zeros((6, len(pids)))      # W, F, B, R, K, C
    xs = np.zeros(len(pids))
    ms = np.zeros(len(pids))
    for r in recs:
        i, w, x, m, c = ix[r["pid"]], r["w"], r["x"], r["m"], float(r["c"])
        cols[:, i] += w * np.array([1.0, x * (1 - m), (1 - x) * m, c * (1 - m), c * m, c])
        xs[i] += w * x
        ms[i] += w * m

    def stats(idx):
        W, F, Bk, R, K, C = cols[:, idx].sum(1)
        return dict(gain=100 * (F - Bk) / W, headroom=100 * R / W, F=100 * F / W, B=100 * Bk / W, r=F / R if R else np.nan,
                    d=Bk / K if K else np.nan, rho=K / R if R else np.inf, contested=C / W,
                    sel=100 * xs[idx].sum() / W, maj=100 * ms[idx].sum() / W)

    point = stats(np.arange(len(pids)))
    rng = np.random.default_rng(seed)
    boots = collections.defaultdict(list)
    for _ in range(draws):
        s = stats(rng.integers(0, len(pids), len(pids)))
        for k in ("gain", "r", "d", "rho"):
            boots[k].append(s[k])
        boots["ratio"].append(s["r"] / s["d"] if s["d"] > 0 else BIG)
    ci = {k: tuple(np.nanpercentile(np.asarray(v, float), [2.5, 97.5])) for k, v in boots.items()}
    point["ratio"] = point["r"] / point["d"] if point["d"] > 0 else np.inf
    return dict(point, ci=ci, n_sets=len(recs), n_problems=len(pids))


def contested(cor):
    return any(cor) and not all(cor)


# ---------------------------------------------------------------- direct regime: E1 natural sets

def e1_records(e1, gen, judges):
    """judges: list of (label, calls path, duel path or None, think calls path or None). Returns label -> records."""
    sets = {s["set_id"]: s for s in B.load(e1 / f"e1_sets_{gen}.jsonl")}
    out = {}
    for label, calls, duels, think in judges:
        if duels is not None:
            ps, _, _ = E6.duel_per_set(sets, B.load_calls(calls), E6.load_duels(duels))
            for col, name in (("list-raw1", "one call"), ("list-vote3", "3-order vote"),
                              ("list-ours3", "listwise posterior"), ("duel-ours", "duel posterior")):
                out[f"{label}, {name}"] = [dict(pid=v["pid"], w=1.0, x=float(v[col]), m=float(v["majority"]),
                                                 c=contested(list(sets[k]["cor"].values()))) for k, v in ps.items()]
        if think is not None:
            ps, _, _ = B.listwise_per_set(sets, B.load_calls(think))
            out[f"{label} thinking, one call"] = [dict(pid=v["pid"], w=1.0, x=float(v["raw1"]), m=float(v["majority"]),
                                                       c=contested(list(sets[k]["cor"].values()))) for k, v in ps.items()]
    return out


# ---------------------------------------------------------------- trained regime: set-selector pilots

def trained_records():
    import setsel_review_analyze as SR
    from setsel_analyze import acc_of, per_set as arms_per_set
    from setsel_late import per_set_late
    out = collections.defaultdict(list)
    for gen in SR.GATE_GENS:
        ps = SR.per_pool(gen, SR.D / "review")
        arms = arms_per_set(gen)
        late = per_set_late(gen)
        bal = SR.load(SR.D / "curve" / f"eval_causal-bal_{gen}.jsonl")
        for sid, v in ps.items():
            base = dict(pid=f"{gen}|{v['pid']}", w=1.0, m=float(v["majority"]), c=contested(v["cor"]))
            for col, name in (("isolated", "isolated (pointwise LoRA)"), ("causal", "causal (listwise LoRA)"),
                              ("causal+answers", "causal + answer sum"), ("review", "review readout")):
                out[name].append(dict(base, x=float(v[col])))
            for col, name in (("symmetric", "symmetric (bidirectional LoRA)"), ("interact", "interact (score tokens)")):
                out[name].append(dict(base, x=float(arms[sid][col])))
            out["late-interaction head"].append(dict(base, x=float(late[sid]["late-set"])))
            b = bal[sid]
            assert b["cor"] == v["cor"]
            out["count-balanced causal"].append(dict(base, x=acc_of(list(b["scores"][0]), b["cor"])))
    return dict(out)


# ---------------------------------------------------------------- thinking regime: queues 24/25

def thinking(graded, gated_rows, open_rows):
    import gated_select as G
    from think_headroom import draw_subsets, per_problem, subset_metrics
    S, P = per_problem(graded), G.plan_sets(per_problem(graded))
    by = G.sorted_by_problem(graded)
    calls = collections.defaultdict(list)
    for r in list(gated_rows) + list(open_rows):
        calls[(r["pid"], r["sub"])].append(r)

    def is_contested(samples, idx):
        ans = [samples[i] for i in idx if samples[i][0] is not None]
        return any(c for _, c, _ in ans) and not all(c for _, c, _ in ans)

    recs = collections.defaultdict(list)       # stratum -> records
    for pid, d in P.items():
        cor = {r["k"]: bool(r["correct"]) for r in by[pid]}
        for phase, w in (("gated", d["g"]), ("open", 1 - d["g"])):
            subs = d[phase]
            for j, idx in subs:
                p, m, _ = subset_metrics(S[pid], idx)
                x, _, _ = G.set_score(calls.get((pid, j), []), m, cor)
                rec = dict(pid=pid, w=w / len(subs), x=x, m=m, c=is_contested(S[pid], idx))
                recs[phase].append(rec)
                recs["all"].append(rec)

    # population over all registered subsets (no selector): where the majority errs, and rho by stratum
    pop = collections.defaultdict(float)
    pop["n_problems"] = len(S)
    kinds = collections.Counter()
    for pid, s in S.items():
        n_cor = sum(c for _, c, _ in s)
        kinds["0/16" if n_cor == 0 else ("16/16" if n_cor == len(s) else "mixed")] += 1
        subs = draw_subsets(len(s), G.N, f"{pid}|{G.N}")
        for idx in subs:
            p, m, _ = subset_metrics(s, idx)
            t = G.top_votes(s, idx)
            st = "gated" if t <= G.T_GATE else "open"
            w = 1 / len(subs)
            pop["err"] += w * (1 - m)
            pop["err_nocorrect"] += w * (1 - m) * (p == 0)
            if is_contested(s, idx):
                pop[f"R_{st}"] += w * (1 - m)
                pop[f"K_{st}"] += w * m
                pop[f"C_{st}"] += w
            pop[f"W_{st}"] += w
    return recs, pop, kinds


def thinking_primacy(graded, gated_rows):
    """Descriptive position statistics of the thinking selector on its gated calls (both orders)."""
    def pos_class(i, n):
        return "first" if i == 0 else ("last" if i == n - 1 else "middle")
    pick = collections.Counter()
    n_calls = 0
    wrong = collections.defaultdict(lambda: [0, 0])     # class -> [picked, shown]
    single = collections.defaultdict(lambda: [0, 0])
    first_maj = [0, 0]
    by_sub = collections.defaultdict(dict)
    for r in gated_rows:
        if r["choice"] is None:
            continue
        n, c = len(r["ks"]), r["choice"] - 1
        n_calls += 1
        pick[c + 1] += 1
        for i, ok in enumerate(r["cor"]):
            if not ok:
                wrong[pos_class(i, n)][0] += (i == c)
                wrong[pos_class(i, n)][1] += 1
        if sum(r["cor"]) == 1:
            i = r["cor"].index(True)
            single[pos_class(i, n)][0] += (i == c)
            single[pos_class(i, n)][1] += 1
        by_sub[(r["pid"], r["sub"])][r["order"]] = (r["ks"][c], r["cluster"][c])
    both = [v for v in by_sub.values() if len(v) == 2]
    same_k = np.mean([v["fwd"][0] == v["rev"][0] for v in both])
    same_cl = np.mean([v["fwd"][1] == v["rev"][1] for v in both])
    return dict(n_calls=n_calls, pick={k: pick[k] / n_calls for k in sorted(pick)},
                wrong={k: (a / b if b else np.nan, b) for k, (a, b) in wrong.items()},
                single={k: (a / b if b else np.nan, b) for k, (a, b) in single.items()},
                same_k=same_k, same_cl=same_cl, n_both=len(both))


# ---------------------------------------------------------------- report

def fmt_ci(v, ci, f="{:+.1f}"):
    g = lambda x: "∞" if x >= BIG / 10 else f.format(x)
    return f"{g(v)} [{g(ci[0])}, {g(ci[1])}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-data", type=Path, default=HERE / "results", help="directory with the E1 jsonl files")
    ap.add_argument("--output", type=Path, default=OUT / "selection_map" / "report_selection_map.md")
    args = ap.parse_args()
    e1, d6, H = args.e1_data, OUT / "e6_duels", OUT / "headroom"

    groups = []    # (regime, candidates, {selector: summary})
    j8 = [("Qwen3-8B", e1 / "e1_direct_qwen3-8b.jsonl", d6 / "e6_qwen3-8b.jsonl", e1 / "e1_think_qwen3-8b.jsonl"),
          ("DeepSeek", OUT / "e1_api-deepseek-flash-prefill-direct_qwen3-8b.jsonl",
           d6 / "e6_api-deepseek-flash-prefill_qwen3-8b.jsonl", None),
          ("Llama-3.1-8B", OUT / "e1_direct_llama-3.1-8b_on_qwen3-8b.jsonl", d6 / "e6_llama-3.1-8b_on_qwen3-8b.jsonl", None)]
    j4 = [("Qwen3-4B", e1 / "e1_direct_qwen3-4b.jsonl", d6 / "e6_qwen3-4b.jsonl", e1 / "e1_think_qwen3-4b.jsonl")]
    for gen, js in (("qwen3-8b", j8), ("qwen3-4b", j4)):
        recs = e1_records(e1, gen, js)
        groups.append(("direct", f"E1 natural sets, {gen} non-thinking candidates",
                       {k: summarize(v) for k, v in recs.items()}))
    groups.append(("trained", "gate pool (MATH500 + held-out MATH-train), qwen3-4b non-thinking candidates",
                   {k: summarize(v) for k, v in trained_records().items()}))
    graded = B.load(H / "graded_think_qwen3-4b.jsonl")
    gated_rows, open_rows = B.load(H / "gated_sel_qwen3-4b.jsonl"), B.load(H / "open_sel_qwen3-4b.jsonl")
    trecs, pop, kinds = thinking(graded, gated_rows, open_rows)
    groups.append(("thinking", "AIME/HMMT 8-subsets, qwen3-4b thinking candidates",
                   {f"Qwen3-4B thinking, {k}": summarize(trecs[k]) for k in ("all", "gated", "open")}))
    prim = thinking_primacy(graded, gated_rows)

    L = ["# 选择什么时候能赢多数投票：救回与改错（探索性，未登记）", "",
         "由 `selection_map.py` 生成。对每个集合，m = 多数投票的期望正确率（并列按期望），x = 选择器的期望正确率。"
         "x − m 的均值 = F − B，F = 均值 x(1 − m)（救回），B = 均值 (1 − x)m（改错）。只有“有争议”的集合"
         "（有答案的候选里既有对也有错）对 F、B 有贡献。在这些集合上，π_R = 均值 (1 − m)，π_K = 均值 m，"
         "救回率 r = F/π_R，改错率 d = B/π_K，ρ = π_K/π_R；“上限”= 完美选择器的增益（多数投错而有正确候选的质量）。**选择器赢多数投票 ⇔ r/d > ρ。** ρ 只取决于候选，r、d 取决于选择器。",
         "", "区间按题整群重采样 5,000 次。E1 集合按设计都有对有错；推理模式的权重同 `gated_select.estimate`（每题权重 1）。", "",
         "| 情形 | 选择器 | 集合 | 题 | 有争议 | 多数 | 选择 | 差 (pp) [95% CI] | 上限 | 救回 F | 改错 B | ρ | r | d | r/d [95% CI] |",
         "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    js_out = []
    for regime, cands, sels in groups:
        for name, s in sels.items():
            L.append(f"| {regime} | {name} | {s['n_sets']} | {s['n_problems']} | {100 * s['contested']:.0f}% | {s['maj']:.1f} | "
                     f"{s['sel']:.1f} | {fmt_ci(s['gain'], s['ci']['gain'])} | +{s['headroom']:.1f} | {s['F']:.1f} | {s['B']:.1f} | {s['rho']:.2f} | "
                     f"{s['r']:.3f} | {s['d']:.3f} | {fmt_ci(s['ratio'], s['ci']['ratio'], '{:.2f}')} |")
            js_out.append(dict(regime=regime, candidates=cands, selector=name,
                               **{k: (float(v) if np.isfinite(v) else None) for k, v in s.items()
                                  if k not in ("ci", "n_sets", "n_problems")},
                               n_sets=s["n_sets"], n_problems=s["n_problems"],
                               ci={k: [float(a), float(b)] for k, (a, b) in s["ci"].items()}))
    L += ["", "候选：" + "；".join(f"{r} = {c}" for r, c, _ in groups) + "。", ""]

    def rho(st):
        return pop[f"K_{st}"] / pop[f"R_{st}"]
    rho_all = (pop["K_gated"] + pop["K_open"]) / (pop["R_gated"] + pop["R_open"])
    L += ["## 推理模式候选：全部登记子集（每题 200 个，不需要选择器）", "",
          f"- 题型（16 个样本）：{dict(kinds)}。",
          f"- maj@8 的错误里，子集中没有正确候选的比例：{100 * pop['err_nocorrect'] / pop['err']:.1f}%。",
          f"- 有争议子集占比：全部 {100 * (pop['C_gated'] + pop['C_open']) / pop['n_problems']:.1f}%；门控内（t ≤ 3）"
          f"{100 * pop['C_gated'] / pop['W_gated']:.1f}%，门控外 {100 * pop['C_open'] / pop['W_open']:.1f}%。",
          f"- ρ = π_K/π_R：全部有争议子集 {rho_all:.2f}；门控内 {rho('gated'):.2f}；门控外 {rho('open'):.2f}。", "",
          "## 推理模式选择器的位置效应（门控子集的调用，两种顺序；描述性）", "",
          f"- 读出编号的调用 {prim['n_calls']} 次。各位置被选比例：" +
          "，".join(f"{k}: {100 * v:.1f}%" for k, v in prim["pick"].items()) + "。",
          "- 错误候选在该位置被选中的比例：" + "，".join(
              f"{k} {100 * v:.1f}%（{n}）" for k, (v, n) in sorted(prim["wrong"].items())) + "。",
          "- 只有一个正确候选时，它被选中的比例（按它所在位置）：" + "，".join(
              f"{k} {100 * v:.1f}%（{n}）" for k, (v, n) in sorted(prim["single"].items())) + "。",
          f"- 两种顺序都读出的子集 {prim['n_both']} 个：选中同一样本 {100 * prim['same_k']:.1f}%，同一答案簇 {100 * prim['same_cl']:.1f}%。"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(L) + "\n", encoding="utf-8")
    (args.output.parent / "selection_map.json").write_text(json.dumps(
        dict(points=js_out, thinking_population=dict(rho_all=rho_all, rho_gated=rho("gated"), rho_open=rho("open"),
                                                     unrecoverable=pop["err_nocorrect"] / pop["err"], kinds=dict(kinds)),
             thinking_primacy={k: v for k, v in prim.items()}), indent=1, default=float), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
