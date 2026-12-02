"""Queue 25: agreement-gated thinking-mode selection. Plan and gate: out/headroom/gated_plan.md (registered b1a8bc5
before this code; readout amended in 3f45935 after the smoke run, before any main-phase call).

Readout, as in e1_run.py think mode: the index boxed after </think>; if there is none in 1..N, the generated text is
extended with "The best solution is Solution " and the index decoded greedily (forced = True).

The candidates are the queue 24 samples (Qwen3-4B thinking mode, 16 per problem). On the registered 200 random
8-subsets per problem, a subset passes the gate when the leading answer has at most T_GATE votes; there the same model
reads the candidates' writeups in thinking mode and picks one, elsewhere the majority vote stands.

  selftest     offline checks of the gate, the call builder, the estimator and the parse fallback
  select       selection calls: --phase gated (first 4 gated subsets per problem, two orders) or --phase open
               (first 2 ungated subsets, one order; descriptive only)
  smoke-check  the smoke calls must yield at least 2 parsed choices
  analyze      report and the verdict line GATED PASS|FAIL
"""
import argparse
import collections
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, build_chat, build_user_content, load_jsonl  # noqa: E402
from think_headroom import (MAX_MODEL_LEN, MAX_TOKENS, THINK, boot_mean, draw_subsets, parse_choice,  # noqa: E402
                            per_problem, problems, subset_metrics)

N = 8
T_GATE = 3      # gate: leading answer's votes among answered samples <= 3
K_GATED = 4     # gated subsets per problem, two orders each
K_OPEN = 2      # ungated subsets per problem, one order (descriptive)
D_MIN = 2.0     # verdict: Delta >= +2.0 pp and the 95% interval above 0
FORCE = "The best solution is Solution "   # e1_run.py's forced ending
MARGIN = 32     # tokens left free for the forced readout


def force_prefix(prompt, text):
    """Prompt for the forced readout: the generated text, the thinking closed if it never ended, then FORCE."""
    return prompt + text + ("\n\n" if "</think>" in text else "\n</think>\n\n") + FORCE


def parse_forced(text, N):
    m = re.match(r"\s*(\d+)", text or "")
    return int(m.group(1)) if m and 1 <= int(m.group(1)) <= N else None


# ---------------------------------------------------------------- sets and calls (pure, tested by selftest)

def top_votes(samples, idx):
    v = collections.Counter(samples[i][0] for i in idx if samples[i][0] is not None)
    return max(v.values()) if v else 0


def plan_sets(S):
    """S: per_problem() output. pid -> dict(g = gated share of the 200 subsets, gated = first K_GATED gated
    (j, idx), open = first K_OPEN ungated (j, idx)), in the registered draw order."""
    out = {}
    for pid in sorted(S):
        s = S[pid]
        subs = draw_subsets(len(s), N, f"{pid}|{N}")
        gated, opened = [], []
        for j, idx in enumerate(subs):
            (gated if top_votes(s, idx) <= T_GATE else opened).append((j, idx))
        out[pid] = dict(g=len(gated) / len(subs), n_sub=len(subs), gated=gated[:K_GATED], open=opened[:K_OPEN])
    return out


def sorted_by_problem(graded):
    by = collections.defaultdict(list)
    for r in graded:
        by[r["pid"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["k"])
    return by


def build_calls(graded, phase):
    """One call per (subset, order). Only answered samples are shown, in the subset's draw order; subsets with fewer
    than 2 answered samples get no call (their selection equals the majority vote)."""
    S, by = per_problem(graded), sorted_by_problem(graded)
    P = plan_sets(S)
    calls = []
    for pid in sorted(P):
        rs = by[pid]
        for j, idx in P[pid]["gated" if phase == "gated" else "open"]:
            ks = [rs[i]["k"] for i in idx if rs[i]["pred"] is not None]
            if len(ks) < 2:
                continue
            orders = (("fwd", ks), ("rev", ks[::-1])) if phase == "gated" else (("fwd", ks),)
            for order, kk in orders:
                calls.append(dict(set_id=f"{pid}-s{j}", pid=pid, phase=phase, sub=j, order=order, ks=kk))
    return calls


# ---------------------------------------------------------------- estimator (pure, tested by selftest)

def set_score(rows, m, correct_of_k):
    """rows: the calls of one subset (any orders). Score = mean over orders of the chosen sample's correctness; a call
    without a parsed choice falls back to the majority expectation m. Returns (score, n_fallback, n_calls)."""
    if not rows:
        return m, 0, 0
    vals, fb = [], 0
    for r in rows:
        if r["choice"] is None:
            vals.append(m)
            fb += 1
        else:
            vals.append(float(correct_of_k[r["ks"][r["choice"] - 1]]))
    return sum(vals) / len(vals), fb, len(rows)


def estimate(graded, rows, phase="gated", free_only=False):
    """Per problem: g, Delta_p = g * mean_j (sel_j - maj_j) over the sampled subsets of this phase, the sampled
    oracle g * mean_j (pass_j - maj_j), and per-subset records. For phase 'open' the weight is (1 - g).
    free_only: forced readouts count as unparsed (fall back to the majority)."""
    S, by = per_problem(graded), sorted_by_problem(graded)
    P = plan_sets(S)
    calls = collections.defaultdict(list)
    for r in rows:
        if r.get("phase", "gated") == phase:
            calls[(r["pid"], r["sub"])].append(dict(r, choice=None) if free_only and r.get("forced") else r)
    expected = {(c["set_id"], c["order"]) for c in build_calls(graded, phase)}
    got = {(r["set_id"], r["order"]) for r in rows if r.get("phase", "gated") == phase}
    per, recs = {}, []
    for pid in sorted(P):
        d = P[pid]
        w = d["g"] if phase == "gated" else 1 - d["g"]
        cor = {r["k"]: bool(r["correct"]) for r in by[pid]}
        diffs, orc = [], []
        for j, idx in d["gated" if phase == "gated" else "open"]:
            p, m, cv = subset_metrics(S[pid], idx)
            sc, fb, nc = set_score(calls.get((pid, j), []), m, cor)
            diffs.append(sc - m)
            orc.append(p - m)
            recs.append(dict(pid=pid, sub=j, sel=sc, maj=m, pas=p, cv=cv, t=top_votes(S[pid], idx), fb=fb, nc=nc))
        per[pid] = dict(g=d["g"], w=w, D=w * statistics.mean(diffs) if diffs else 0.0,
                        O=w * statistics.mean(orc) if orc else 0.0)
    return per, recs, expected - got


def maj8(graded):
    S = per_problem(graded)
    return {pid: statistics.mean(subset_metrics(S[pid], idx)[1] for idx in draw_subsets(len(S[pid]), N, f"{pid}|{N}"))
            for pid in S}


# ---------------------------------------------------------------- selftest

def _fake_graded():
    """Problem 'x-0': answers spread (many gated subsets); problem 'x-1': everyone agrees (no gated subset)."""
    rows = []
    spread = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6, None, 7]     # cluster 7 correct, one vote
    for k, cl in enumerate(spread):
        rows.append(dict(pid="x-0", source="x", k=k, cluster=cl, cluster_correct=(cl == 7) if cl is not None else None,
                         correct=cl == 7, pred=None if cl is None else str(cl), n_tokens=100 + k, finish="stop"))
    for k in range(16):
        rows.append(dict(pid="x-1", source="x", k=k, cluster=0, cluster_correct=True, correct=True, pred="1",
                         n_tokens=100, finish="stop"))
    return rows


def selftest(_args):
    g = _fake_graded()
    S = per_problem(g)
    cc = S["x-0"][0][2]
    assert top_votes(S["x-0"], list(range(16))) == 2 and top_votes(S["x-1"], list(range(8))) == 8
    assert top_votes([(None, False, cc)] * 3, [0, 1, 2]) == 0
    P = plan_sets(S)
    assert P == plan_sets(S)
    assert P["x-0"]["g"] == 1.0 and len(P["x-0"]["gated"]) == K_GATED and not P["x-0"]["open"]
    assert P["x-1"]["g"] == 0.0 and not P["x-1"]["gated"] and len(P["x-1"]["open"]) == K_OPEN
    assert all(top_votes(S["x-0"], idx) <= T_GATE for _, idx in P["x-0"]["gated"])
    calls = build_calls(g, "gated")
    assert len(calls) == 2 * K_GATED and all(c["pid"] == "x-0" for c in calls)
    assert calls[1]["ks"] == calls[0]["ks"][::-1] and 14 not in sum((c["ks"] for c in calls), [])   # k=14 unanswered
    oc = build_calls(g, "open")
    assert len(oc) == K_OPEN and all(c["pid"] == "x-1" and c["order"] == "fwd" for c in oc)
    # a selector that never parses falls back to the majority: Delta = 0 exactly, every call counted as fallback
    none = [dict(c, choice=None) for c in calls]
    per, recs, missing = estimate(g, none)
    assert not missing and all(abs(v["D"]) < 1e-12 for v in per.values()) and sum(r["fb"] for r in recs) == len(none)
    # a perfect selector reaches the sampled oracle
    perfect = []
    for c in calls:
        pos = [i for i, k in enumerate(c["ks"]) if k == 15]
        perfect.append(dict(c, choice=pos[0] + 1 if pos else 1))
    per, recs, _ = estimate(g, perfect)
    assert abs(per["x-0"]["D"] - per["x-0"]["O"]) < 1e-12 and per["x-0"]["O"] > 0, per
    assert per["x-1"]["D"] == 0.0
    # missing calls are reported
    _, _, missing = estimate(g, perfect[:-1])
    assert len(missing) == 1
    # set_score: two orders, one parsed right, one fallback
    sc, fb, nc = set_score([dict(choice=1, ks=[15, 0]), dict(choice=None, ks=[0, 15])], 0.25,
                           {15: True, 0: False})
    assert (sc, fb, nc) == ((1.0 + 0.25) / 2, 1, 2)
    # forced readout
    assert parse_forced("3.", 8) == 3 and parse_forced(" 7 is best", 8) == 7
    assert parse_forced("12", 8) is None and parse_forced("x", 8) is None and parse_forced("", 8) is None
    assert force_prefix("P", "<think>a</think>\n\nans \\boxed{287}") == "P<think>a</think>\n\nans \\boxed{287}\n\n" + FORCE
    assert force_prefix("P", "<think>cut") == "P<think>cut\n</think>\n\n" + FORCE
    # free_only: forced readouts fall back to the majority, so a perfect but fully forced selector gives Delta = 0
    forced = [dict(r, forced=True) for r in perfect]
    per_f, _, _ = estimate(g, forced, free_only=True)
    per_all, _, _ = estimate(g, forced)
    assert all(abs(v["D"]) < 1e-12 for v in per_f.values()) and per_all["x-0"]["D"] == per["x-0"]["D"]
    print("SELFTEST OK")


# ---------------------------------------------------------------- GPU

def select(args):
    from vllm import LLM, SamplingParams
    graded = load_jsonl(args.graded)
    G = {(r["pid"], r["k"]): r for r in graded}
    probs = {p["pid"]: p for p in problems(args.sources)}
    calls = build_calls(graded, args.phase)
    if args.limit:
        calls = calls[: args.limit]
    done = {(r["set_id"], r["order"]) for r in load_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [c for c in calls if (c["set_id"], c["order"]) not in done]
    print(f"{len(calls)} {args.phase} calls, {len(todo)} to do", flush=True)
    if not todo:
        return
    llm = LLM(model=MODELS[args.model], max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    t0, ntok = time.time(), 0
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0: c0 + args.chunk]
        prompts, sps = [], []
        for c in chunk:
            content, _ = build_user_content(probs[c["pid"]]["problem"], [G[(c["pid"], k)]["writeup"] for k in c["ks"]], "A")
            pr = build_chat(tok, content, enable_thinking=True)
            n_prompt = len(tok(pr).input_ids)
            prompts.append(pr)
            sps.append(SamplingParams(max_tokens=min(MAX_TOKENS, MAX_MODEL_LEN - n_prompt - MARGIN), seed=0, **THINK))
            c["n_prompt"] = n_prompt
        rows, need = [], []
        for c, pr, o in zip(chunk, prompts, llm.generate(prompts, sps)):
            out = o.outputs[0]
            tail = out.text.rsplit("</think>", 1)[1] if "</think>" in out.text else None
            free = parse_choice(out.text, len(c["ks"]))
            rows.append(dict(c, N=len(c["ks"]), choice=free, choice_free=free, forced=False, forced_text=None,
                             cor=[bool(G[(c["pid"], k)]["correct"]) for k in c["ks"]],
                             cluster=[G[(c["pid"], k)]["cluster"] for k in c["ks"]],
                             n_tokens=len(out.token_ids), finish=out.finish_reason,
                             tail=tail[-2000:] if tail else None))
            if free is None:
                need.append((len(rows) - 1, force_prefix(pr, out.text)))
            ntok += len(out.token_ids)
        if need:   # forced readout, greedy, on the calls without an index in 1..N
            fo = llm.generate([p for _, p in need], SamplingParams(temperature=0.0, max_tokens=3), use_tqdm=False)
            for (i, _), o in zip(need, fo):
                txt = o.outputs[0].text
                rows[i].update(choice=parse_forced(txt, rows[i]["N"]), forced=True, forced_text=txt)
        with open(args.out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {c0 + len(chunk)}/{len(todo)} calls; {ntok} tokens; {ntok / el:.0f} tok/s",
              flush=True)


def smoke_check(args):
    rows = load_jsonl(args.inp)
    ok = sum(r["choice"] is not None for r in rows)
    print(f"smoke: {len(rows)} calls, {ok} parsed ({sum(bool(r.get('forced')) for r in rows)} forced); "
          f"tokens {[r['n_tokens'] for r in rows]}; finish {[r['finish'] for r in rows]}; "
          f"choices {[r['choice'] for r in rows]}")
    if len(rows) < 1 or ok < 2:
        print("SMOKE FAILED")
        sys.exit(1)
    print("SMOKE OK")


# ---------------------------------------------------------------- report

def analyze(args):
    graded = load_jsonl(args.graded)
    rows = load_jsonl(args.gated)
    per, recs, missing = estimate(graded, rows, "gated")
    if missing:
        print(f"refusing: {len(missing)} gated calls missing")
        sys.exit(1)
    src = {r["pid"]: r["source"] for r in graded}
    M8 = maj8(graded)
    pids = sorted(per)
    m8 = 100 * statistics.mean(M8.values())
    d, lo, hi = boot_mean([100 * per[p]["D"] for p in pids])
    o = 100 * statistics.mean(per[p]["O"] for p in pids)
    ok = d >= D_MIN and lo > 0
    L = ["# 队列 25：按一致性门控的推理模式选择", "",
         "由 `gated_select.py analyze` 生成；计划与判定标准见 `out/headroom/gated_plan.md`（b1a8bc5 登记，先于代码）。"
         f"门控：领先答案票数 t ≤ {T_GATE}；每题取前 {K_GATED} 个门控子集，两种顺序；区间按题重采样 5,000 次。", ""]
    ng = sum(1 for p in pids if per[p]["g"] > 0)
    calls = [r for r in rows if r.get("phase", "gated") == "gated"]
    L.append(f"- 题数 {len(pids)}，有门控子集的题 {ng}；门控子集占全部子集 {100 * statistics.mean(per[p]['g'] for p in pids):.1f}%。")
    L.append(f"- 选择调用 {len(calls)} 次；强制读出 {sum(bool(r.get('forced')) for r in calls)}；"
             f"强制读出后仍读不出 {sum(r['choice'] is None for r in calls)}；截断 "
             f"{sum(r['finish'] != 'stop' for r in calls)}；思考长度中位数 "
             f"{statistics.median(r['n_tokens'] for r in calls) if calls else 0:.0f}；提示长度中位数 "
             f"{statistics.median(r['n_prompt'] for r in calls) if calls else 0:.0f}。")
    L.append(f"- maj@8 = {m8:.1f}；门控方法 = {m8 + d:.1f}；门控内完美选择（抽样版上限）= {m8 + o:.1f}。")
    per_free, _, _ = estimate(graded, rows, "gated", free_only=True)
    df, lf, hf = boot_mean([100 * per_free[p]["D"] for p in pids])
    L.append(f"- 只用自由读出（强制读出的调用退回多数）：Δ = {df:+.1f} [{lf:+.1f}, {hf:+.1f}]。")
    # gated subsets, pooled
    gr = [r for r in recs]
    if gr:
        S_, M_, P_ = (100 * statistics.mean(r[k] for r in gr) for k in ("sel", "maj", "pas"))
        L.append(f"- 门控子集上（{len(gr)} 个，不加权）：选择 {S_:.1f}，多数 {M_:.1f}，pass@8 {P_:.1f}；拿回的余量比例 "
                 f"{(S_ - M_) / (P_ - M_) if P_ > M_ else float('nan'):.2f}。")
        for name, f in (("正确答案 0 票", lambda r: r["cv"] == 0), ("正确答案 1 票", lambda r: r["cv"] == 1),
                        ("正确答案 ≥2 票", lambda r: r["cv"] >= 2)):
            sub = [r for r in gr if f(r)]
            if sub:
                L.append(f"  - {name}（{len(sub)} 个）：选择 {100 * statistics.mean(r['sel'] for r in sub):.1f}，"
                         f"多数 {100 * statistics.mean(r['maj'] for r in sub):.1f}，"
                         f"pass {100 * statistics.mean(r['pas'] for r in sub):.1f}。")
    L.append("\n| 来源 | 题数 | 门控题 | Δ（加权，百分点） | 抽样上限 |")
    L.append("|---|---:|---:|---:|---:|")
    for s in sorted(set(src.values())):
        ps = [p for p in pids if src[p] == s]
        L.append(f"| {s} | {len(ps)} | {sum(per[p]['g'] > 0 for p in ps)} | "
                 f"{100 * statistics.mean(per[p]['D'] for p in ps):+.1f} | {100 * statistics.mean(per[p]['O'] for p in ps):+.1f} |")
    # behaviour
    G = {(r["pid"], r["k"]): r for r in graded}
    valid = [r for r in calls if r["choice"] is not None]
    if valid:
        follow = []
        for r in valid:
            v = collections.Counter(c for c in r["cluster"] if c is not None)
            follow.append(v[r["cluster"][r["choice"] - 1]] == max(v.values()))
        slot = collections.Counter(r["choice"] for r in valid)
        pairs = collections.defaultdict(dict)
        for r in valid:
            pairs[r["set_id"]][r["order"]] = r["ks"][r["choice"] - 1]
        agree = [x["fwd"] == x["rev"] for x in pairs.values() if len(x) == 2]
        L.append(f"\n- 选中的答案是子集里票数最多的答案（含并列）：{100 * statistics.mean(follow):.1f}%。")
        L.append("- 各位置被选比例：" + ", ".join(f"{k}: {100 * slot[k] / len(valid):.1f}%" for k in sorted(slot)) + "。")
        L.append(f"- 两种顺序选中同一个样本：{100 * statistics.mean(agree) if agree else float('nan'):.1f}%（{len(agree)} 个子集）。")
        gen_tok = collections.defaultdict(list)
        for r in graded:
            gen_tok[r["pid"]].append(r["n_tokens"])
        sel_tok = collections.defaultdict(list)
        for r in calls:
            sel_tok[r["pid"]].append(r["n_tokens"] + r["n_prompt"])
        num = sum(per[p]["g"] * 2 * statistics.mean(sel_tok[p]) for p in pids if sel_tok[p])
        den = sum(N * statistics.mean(gen_tok[p]) for p in pids)
        L.append(f"- 计算量：门控选择（两种顺序，含提示）约为 8 个样本生成词元的 {100 * num / den:.1f}%。"
                 f"参照：maj@16 − maj@8 = +1.5（队列 24）。")
    # open phase
    if args.open and os.path.exists(args.open):
        orows = load_jsonl(args.open)
        oper, orecs, omiss = estimate(graded, orows, "open")
        L.append("\n## 不加门控的零样本 sel@8（第二阶段，只描述）\n")
        if omiss:
            L.append(f"- 缺 {len(omiss)} 次调用，未计算。")
        else:
            und = [100 * (per[p]["D"] + oper[p]["D"]) for p in pids]
            du, lu, hu = boot_mean(und)
            dg, lg, hg = boot_mean([-100 * oper[p]["D"] for p in pids])
            L.append(f"- 非门控子集 {len(orecs)} 个：选择 {100 * statistics.mean(r['sel'] for r in orecs):.1f}，"
                     f"多数 {100 * statistics.mean(r['maj'] for r in orecs):.1f}。")
            L.append(f"- sel@8（不加门控）− maj@8 = {du:+.1f} [{lu:+.1f}, {hu:+.1f}]；"
                     f"门控方法 − sel@8 = {dg:+.1f} [{lg:+.1f}, {hg:+.1f}] 个百分点。")
    L.append("\n## 判定（事先登记）\n")
    verdict = f"GATED {'PASS' if ok else 'FAIL'} D={d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    L.append(f"- Δ = 门控方法 − maj@8 = {d:+.1f} [{lo:+.1f}, {hi:+.1f}] 个百分点（{len(pids)} 道题）。"
             f"标准：Δ ≥ +{D_MIN:.1f} 且区间下界 > 0。结论：**{'PASS' if ok else 'FAIL'}**。")
    with open(args.output, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(verdict)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    se = sub.add_parser("select")
    se.add_argument("--model", default="qwen3-4b", choices=list(MODELS))
    se.add_argument("--graded", required=True)
    se.add_argument("--phase", choices=["gated", "open"], required=True)
    se.add_argument("--sources", default="aime24,aime25,hmmt25")
    se.add_argument("--limit", type=int, default=0)
    se.add_argument("--chunk", type=int, default=150)
    se.add_argument("--out", required=True)
    s = sub.add_parser("smoke-check")
    s.add_argument("--inp", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--graded", required=True)
    a.add_argument("--gated", required=True)
    a.add_argument("--open", default="")
    a.add_argument("--output", required=True)
    args = ap.parse_args()
    dict(selftest=selftest, select=select, analyze=analyze, **{"smoke-check": smoke_check})[args.cmd](args)


if __name__ == "__main__":
    main()
