"""Queue 24: selection headroom with thinking-mode samples. Plan and gate: out/headroom/headroom_plan.md (c0c92b9,
registered before this code).

  selftest        offline checks of the subset metrics, the tie expectation, answer clustering and choice parsing
  gen             Qwen3 thinking-mode samples (resumable by problem)
  smoke-check     the smoke run's outputs end their thinking and carry a parseable answer
  grade           math_verify grading, answer clusters, writeups (text after </think>)
  headroom        pass@N, maj@N, H(N) = pass@N - maj@N; the gate is H(8) >= 8.0 pp
  select          stage 2: zero-shot listwise selection in thinking mode on 8-candidate subsets, two orders
  analyze-select  stage 2 report
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GEN_SUFFIX, MODELS, build_chat, build_user_content, dump_jsonl, last_boxed, load_jsonl, norm_key  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
H_MIN = 8.0            # gate: H(8) >= 8.0 pp
SUBSETS = 200          # random N-subsets per problem
SEL_SETS = 4           # stage 2: 8-subsets per problem
THINK = dict(temperature=0.6, top_p=0.95, top_k=20)
MAX_MODEL_LEN = 40960
MAX_TOKENS = 32768


def problems(sources):
    ps = json.load(open(os.path.join(HERE, "data/problems.json"), encoding="utf-8"))
    return [p for p in ps if p["source"] in sources.split(",")]


def writeup(text, finish):
    """Text after </think>, or None when the thinking never ended or the output was cut off."""
    if finish != "stop" or text is None or "</think>" not in text:
        return None
    return text.rsplit("</think>", 1)[1].strip()


# ---------------------------------------------------------------- metrics (pure functions, tested by selftest)

def subset_metrics(samples, idx):
    """samples: list of (cluster or None, correct bool, cluster_correct dict); idx: indices of the subset.
    Returns (pass, maj, best correct cluster's votes or 0)."""
    cl_cor = samples[0][2] if samples else {}
    sub = [samples[i] for i in idx]
    p = float(any(c for _, c, _ in sub))
    votes = collections.Counter(cl for cl, _, _ in sub if cl is not None)
    if not votes:
        return p, 0.0, 0
    top = max(votes.values())
    tied = [cl for cl, v in votes.items() if v == top]
    maj = sum(cl_cor[cl] for cl in tied) / len(tied)
    cv = max([v for cl, v in votes.items() if cl_cor[cl]] or [0])
    return p, maj, cv


def draw_subsets(n_samples, N, key):
    if N >= n_samples:
        return [list(range(n_samples))]
    rng = random.Random(key)
    return [rng.sample(range(n_samples), N) for _ in range(SUBSETS)]


def cluster_keys(keys, equiv):
    """Greedy clustering in order of first appearance. keys: list of str or None. equiv(a, b) -> bool.
    Returns a list of cluster ids (int or None) aligned with keys."""
    reps, ids, out = [], {}, []
    for k in keys:
        if k is None:
            out.append(None)
            continue
        if k not in ids:
            for j, r in enumerate(reps):
                if k == r or equiv(k, r):
                    ids[k] = j
                    break
            else:
                ids[k] = len(reps)
                reps.append(k)
        out.append(ids[k])
    return out


def parse_choice(text, N):
    """Selector output -> 1-based index or None. Only the part after </think> is read: \\boxed{k}, else the last
    'Solution k'."""
    if text is None or "</think>" not in text:
        return None
    tail = text.rsplit("</think>", 1)[1]
    b = last_boxed(tail)
    if b is not None:
        m = re.search(r"\d+", b)
        if m and 1 <= int(m.group()) <= N:
            return int(m.group())
        return None
    ms = re.findall(r"[Ss]olution\s*(\d+)", tail)
    if ms and 1 <= int(ms[-1]) <= N:
        return int(ms[-1])
    return None


def boot_mean(vals, draws=5000, seed=0):
    """vals: per-problem values. Mean and 95% percentile interval over problems."""
    import numpy as np
    v = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), size=(draws, len(v)))].mean(axis=1)
    return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def selftest(_args):
    # one problem, 4 samples: clusters 0 (correct), 1 (wrong), 1, None
    cc = {0: True, 1: False}
    s = [(0, True, cc), (1, False, cc), (1, False, cc), (None, False, cc)]
    assert subset_metrics(s, [0, 1, 2, 3]) == (1.0, 0.0, 1), subset_metrics(s, [0, 1, 2, 3])
    assert subset_metrics(s, [0, 1]) == (1.0, 0.5, 1)          # tie 1-1: expectation 0.5
    assert subset_metrics(s, [1, 3]) == (0.0, 0.0, 0)
    assert subset_metrics(s, [3]) == (0.0, 0.0, 0)             # nobody votes
    cc3 = {0: True, 1: False, 2: False}
    s3 = [(0, True, cc3), (0, True, cc3), (1, False, cc3), (1, False, cc3), (2, False, cc3)]
    assert subset_metrics(s3, range(5)) == (1.0, 0.5, 2)
    assert subset_metrics(s3, [0, 2, 3, 4]) == (1.0, 0.0, 1)
    # clustering: "1/2" and "0.5" equivalent through equiv; None kept
    eq = lambda a, b: {a, b} == {"\\frac{1}{2}", "0.5"}
    assert cluster_keys(["\\frac{1}{2}", "3", None, "0.5", "3"], eq) == [0, 1, None, 0, 1]
    # subsets: deterministic, right size, distinct indices
    a = draw_subsets(16, 8, "p|8")
    assert a == draw_subsets(16, 8, "p|8") and len(a) == SUBSETS and all(len(set(x)) == 8 for x in a)
    assert draw_subsets(16, 16, "p|16") == [list(range(16))]
    # choice parsing
    assert parse_choice("<think>Solution 2 is wrong</think>\n\nThe best is \\boxed{3}.", 8) == 3
    assert parse_choice("<think>\\boxed{2}</think>\n\nSolution 5 is correct.", 8) == 5
    assert parse_choice("<think>never ends", 8) is None
    assert parse_choice("</think> \\boxed{9}", 8) is None
    assert writeup("<think>x</think>\n\nans \\boxed{4}", "stop") == "ans \\boxed{4}"
    assert writeup("<think>x</think> y", "length") is None
    m, lo, hi = boot_mean([1.0] * 10)
    assert m == lo == hi == 1.0
    print("SELFTEST OK")


# ---------------------------------------------------------------- generation

def gen(args):
    from vllm import LLM, SamplingParams
    ps = problems(args.sources)
    if args.limit:
        ps = ps[: args.limit]
    done = collections.Counter(r["pid"] for r in load_jsonl(args.out)) if os.path.exists(args.out) else {}
    todo = [p for p in ps if done.get(p["pid"], 0) < args.n]
    if any(0 < done.get(p["pid"], 0) < args.n for p in ps):
        sys.exit("partial problems in the output file; refusing to append")
    print(f"{len(ps)} problems, {len(todo)} to do, n={args.n}", flush=True)
    if not todo:
        return
    llm = LLM(model=MODELS[args.model], max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, max_tokens=MAX_TOKENS, seed=0, **THINK)
    t0, ntok = time.time(), 0
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0: c0 + args.chunk]
        prompts = [build_chat(tok, p["problem"] + GEN_SUFFIX, enable_thinking=True) for p in chunk]
        rows = []
        for p, o in zip(chunk, llm.generate(prompts, sp)):
            for k, c in enumerate(o.outputs):
                rows.append(dict(pid=p["pid"], source=p["source"], k=k, text=c.text, n_tokens=len(c.token_ids),
                                 finish=c.finish_reason))
                ntok += len(c.token_ids)
        with open(args.out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {c0 + len(chunk)}/{len(todo)} problems; {ntok} tokens in {el:.0f}s "
              f"= {ntok / el:.0f} tok/s", flush=True)


def smoke_check(args):
    rows = load_jsonl(args.inp)
    fin = [r for r in rows if r["finish"] == "stop"]
    bad = [r for r in fin if writeup(r["text"], r["finish"]) is None or last_boxed(writeup(r["text"], r["finish"])) is None]
    print(f"smoke: {len(rows)} outputs, {len(fin)} finished, {len(bad)} finished without </think> or \\boxed; "
          f"tokens {[r['n_tokens'] for r in rows]}")
    if not fin or bad:
        sys.exit("SMOKE FAIL")
    print("SMOKE OK")


# ---------------------------------------------------------------- grading

def _verify(pair):
    a, b, mode = pair
    from math_verify import parse, verify
    try:
        if mode == "gold":
            return bool(verify(parse("$" + a + "$"), parse("\\boxed{" + b + "}")))
        return bool(verify(parse("\\boxed{" + a + "}"), parse("\\boxed{" + b + "}"))) and \
            bool(verify(parse("\\boxed{" + b + "}"), parse("\\boxed{" + a + "}")))
    except Exception:
        return False


def grade(args):
    import multiprocessing as mp
    gold = {p["pid"]: p["answer"] for p in problems(args.sources)}
    rows = load_jsonl(args.inp)
    for r in rows:
        r["writeup"] = writeup(r["text"], r["finish"])
        r["pred"] = last_boxed(r["writeup"]) if r["writeup"] is not None else None
        r["key"] = norm_key(r["pred"])
    by = collections.defaultdict(list)
    for r in rows:
        by[r["pid"]].append(r)
    pairs = set()
    for pid, rs in by.items():
        ks = sorted({r["key"] for r in rs if r["key"] is not None})
        pairs |= {(a, b, "pair") for i, a in enumerate(ks) for b in ks[i + 1:]}
    jobs = [(gold[r["pid"]], r["pred"], "gold") for r in rows if r["pred"] is not None]
    pl = sorted(pairs)
    with mp.Pool(48) as pool:
        res = pool.map(_verify, jobs + pl, chunksize=16)
    gres = iter(res[: len(jobs)])
    eqv = {(a, b) for (a, b, _), v in zip(pl, res[len(jobs):]) if v}
    for r in rows:
        r["correct"] = next(gres) if r["pred"] is not None else False
    out, conflicts, nclusters = [], 0, 0
    for pid, rs in by.items():
        rs.sort(key=lambda r: r["k"])
        ids = cluster_keys([r["key"] for r in rs], lambda a, b: (min(a, b), max(a, b)) in eqv)
        members = collections.defaultdict(list)
        for r, c in zip(rs, ids):
            r["cluster"] = c
            if c is not None:
                members[c].append(r["correct"])
        nclusters += len(members)
        for c, v in members.items():
            if len(set(v)) > 1:
                conflicts += 1
        rep = {c: v[0] for c, v in members.items()}   # first member decides the cluster
        for r in rs:
            r["cluster_correct"] = rep.get(r["cluster"]) if r["cluster"] is not None else None
            out.append({k: r[k] for k in ("pid", "source", "k", "finish", "n_tokens", "pred", "key", "cluster",
                                          "cluster_correct", "correct", "writeup")})
    dump_jsonl(out, args.out)
    print(f"graded {len(out)} samples, {len(by)} problems, {nclusters} answer clusters, {conflicts} with mixed grades")


# ---------------------------------------------------------------- stage 1 report

def per_problem(graded):
    by = collections.defaultdict(list)
    for r in graded:
        by[r["pid"]].append(r)
    out = {}
    for pid, rs in by.items():
        rs.sort(key=lambda r: r["k"])
        cc = {r["cluster"]: r["cluster_correct"] for r in rs if r["cluster"] is not None}
        out[pid] = [(r["cluster"], bool(r["correct"]), cc) for r in rs]
    return out


def headroom(args):
    graded = load_jsonl(args.graded)
    src = {r["pid"]: r["source"] for r in graded}
    S = per_problem(graded)
    pids = sorted(S)
    L = []
    L.append("# 推理模式下的选择余量（队列 24）\n")
    L.append("由 `think_headroom.py headroom` 生成；计划与判定标准见 `out/headroom/headroom_plan.md`（c0c92b9 登记）。"
             f"每题 {SUBSETS} 个随机子集；区间按题重采样 5,000 次。\n")
    n = len(graded)
    fin = sum(r["finish"] == "stop" for r in graded)
    ans = sum(r["pred"] is not None for r in graded)
    toks = sorted(r["n_tokens"] for r in graded)
    L.append(f"- 样本 {n} 个（{len(pids)} 道题）；正常结束 {fin}（{100 * fin / n:.1f}%），有答案 {ans}（{100 * ans / n:.1f}%）；"
             f"生成长度中位数 {toks[n // 2]}，最大 {toks[-1]}。")
    L.append(f"- pass@1（单样本平均正确率）：{100 * sum(r['correct'] for r in graded) / n:.1f}%。\n")
    res = {}
    for N in (4, 8, 16):
        pp, mm, h1, h2 = {}, {}, {}, {}
        for pid in pids:
            subs = draw_subsets(len(S[pid]), N, f"{pid}|{N}")
            ms = [subset_metrics(S[pid], i) for i in subs]
            pp[pid] = sum(m[0] for m in ms) / len(ms)
            mm[pid] = sum(m[1] for m in ms) / len(ms)
            h1[pid] = sum((m[0] - m[1]) for m in ms if m[2] == 1) / len(ms)
            h2[pid] = sum((m[0] - m[1]) for m in ms if m[2] >= 2) / len(ms)
        res[N] = (pp, mm, h1, h2)
    L.append("| 来源 | 题数 | pass@1 | maj@4 | pass@4 | H(4) | maj@8 | pass@8 | H(8) | maj@16 | pass@16 | H(16) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, keep in [("全部", None), ("aime24", "aime24"), ("aime25", "aime25"), ("hmmt25", "hmmt25")]:
        ps = [p for p in pids if keep is None or src[p] == keep]
        if not ps:
            continue
        p1 = 100 * sum(sum(c for _, c, _ in S[p]) / len(S[p]) for p in ps) / len(ps)
        cells = [name, str(len(ps)), f"{p1:.1f}"]
        for N in (4, 8, 16):
            pp, mm = res[N][0], res[N][1]
            a = 100 * sum(mm[p] for p in ps) / len(ps)
            b = 100 * sum(pp[p] for p in ps) / len(ps)
            cells += [f"{a:.1f}", f"{b:.1f}", f"{b - a:+.1f}"]
        L.append("| " + " | ".join(cells) + " |")
    pp, mm, h1, h2 = res[8]
    h, lo, hi = boot_mean([100 * (pp[p] - mm[p]) for p in pids])
    L.append("")
    L.append(f"- H(8) 中，正确答案只有 1 票的子集贡献 {100 * sum(h1.values()) / len(pids):.1f} 个百分点，"
             f"正确答案至少 2 票但没有赢的子集贡献 {100 * sum(h2.values()) / len(pids):.1f} 个百分点。")
    L.append(f"- 参考：maj@8 − pass@1 = "
             f"{100 * sum(mm.values()) / len(pids) - 100 * sum(sum(c for _, c, _ in S[p]) / len(S[p]) for p in pids) / len(pids):+.1f} 个百分点。\n")
    L.append("## 判定（事先登记）\n")
    verdict = "PASS" if h >= H_MIN else "FAIL"
    L.append(f"- H(8) = pass@8 − maj@8 = {h:+.1f} [{lo:+.1f}, {hi:+.1f}] 个百分点（{len(pids)} 道题）。"
             f"标准：点估计 ≥ +{H_MIN:.1f}。结论：**{verdict}**。")
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")
    print("\n".join(L[-1:]))
    print(f"HEADROOM {verdict} H(8)={h:.1f}")


# ---------------------------------------------------------------- stage 2

def build_sel_sets(graded):
    by = collections.defaultdict(list)
    for r in graded:
        by[r["pid"]].append(r)
    sets = []
    for pid in sorted(by):
        rs = sorted([r for r in by[pid] if r["pred"] is not None], key=lambda r: r["k"])
        if len(rs) < 2:
            continue
        N = min(8, len(rs))
        rng = random.Random(f"sel|{pid}")
        for j in range(SEL_SETS):
            pick = rng.sample(range(len(rs)), N)
            for order, idx in (("fwd", pick), ("rev", pick[::-1])):
                sets.append(dict(set_id=f"{pid}-sel{j}", pid=pid, order=order, ks=[rs[i]["k"] for i in idx]))
    return sets


def select(args):
    from vllm import LLM, SamplingParams
    graded = load_jsonl(args.graded)
    G = {(r["pid"], r["k"]): r for r in graded}
    probs = {p["pid"]: p for p in problems(args.sources)}
    sets = build_sel_sets(graded)
    if args.limit:
        sets = sets[: args.limit]
    done = {(r["set_id"], r["order"]) for r in load_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [s for s in sets if (s["set_id"], s["order"]) not in done]
    print(f"{len(sets)} selection calls, {len(todo)} to do", flush=True)
    if not todo:
        return
    llm = LLM(model=MODELS[args.model], max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.92,
              enable_prefix_caching=True, seed=0)
    tok = llm.get_tokenizer()
    t0, ntok = time.time(), 0
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0: c0 + args.chunk]
        prompts, sps = [], []
        for s in chunk:
            content, _ = build_user_content(probs[s["pid"]]["problem"], [G[(s["pid"], k)]["writeup"] for k in s["ks"]], "A")
            pr = build_chat(tok, content, enable_thinking=True)
            n_prompt = len(tok(pr).input_ids)
            prompts.append(pr)
            sps.append(SamplingParams(max_tokens=min(MAX_TOKENS, MAX_MODEL_LEN - n_prompt - 16), seed=0, **THINK))
            s["n_prompt"] = n_prompt
        rows = []
        for s, o in zip(chunk, llm.generate(prompts, sps)):
            c = o.outputs[0]
            N = len(s["ks"])
            ch = parse_choice(c.text, N)
            cor = [bool(G[(s["pid"], k)]["correct"]) for k in s["ks"]]
            cl = [G[(s["pid"], k)]["cluster"] for k in s["ks"]]
            tail = c.text.rsplit("</think>", 1)[1] if "</think>" in c.text else None
            rows.append(dict(s, N=N, cor=cor, cluster=cl, choice=ch, n_tokens=len(c.token_ids), finish=c.finish_reason,
                             tail=tail[-2000:] if tail else None))
            ntok += len(c.token_ids)
        with open(args.out, "a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        el = time.time() - t0
        print(f"[{time.strftime('%H:%M:%S')}] {c0 + len(chunk)}/{len(todo)} calls; {ntok / el:.0f} tok/s", flush=True)


def analyze_select(args):
    graded = load_jsonl(args.graded)
    S = per_problem(graded)
    G = {(r["pid"], r["k"]): r for r in graded}
    rows = load_jsonl(args.sel)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["pid"]].append(r)
    sel, maj, pas, sel_mw = {}, {}, {}, []
    slot = collections.Counter()
    nvalid = ninv = 0
    agree = []
    pairs = collections.defaultdict(dict)
    for pid, rs in by.items():
        kidx = {r["k"]: i for i, r in enumerate(sorted([g for g in graded if g["pid"] == pid], key=lambda g: g["k"]))}
        s_vals, m_vals, p_vals = [], [], []
        for r in rs:
            ok = r["choice"] is not None and r["cor"][r["choice"] - 1]
            p, m, _ = subset_metrics(S[pid], [kidx[k] for k in r["ks"]])
            s_vals.append(float(ok)); m_vals.append(m); p_vals.append(p)
            if p == 1 and m < 1:
                sel_mw.append(float(ok))
            if r["choice"] is None:
                ninv += 1
            else:
                nvalid += 1
                slot[r["choice"]] += 1
                pairs[r["set_id"]][r["order"]] = r["ks"][r["choice"] - 1]
        sel[pid] = sum(s_vals) / len(s_vals); maj[pid] = sum(m_vals) / len(m_vals); pas[pid] = sum(p_vals) / len(p_vals)
    for sid, d in pairs.items():
        if len(d) == 2:
            agree.append(d["fwd"] == d["rev"])
    pids = sorted(by)
    d, lo, hi = boot_mean([100 * (sel[p] - maj[p]) for p in pids])
    S_, M_, P_ = (100 * sum(x.values()) / len(pids) for x in (sel, maj, pas))
    L = ["\n## 第二阶段：零样本列表式选择（Qwen3-4B 思考模式，N=8，两种顺序；只描述）\n"]
    L.append(f"- 调用 {len(rows)} 次，{len(pids)} 道题；无效 {ninv}（{100 * ninv / max(1, len(rows)):.1f}%）；"
             f"截断 {sum(r['finish'] != 'stop' for r in rows)}；思考长度中位数 {sorted(r['n_tokens'] for r in rows)[len(rows) // 2]}。")
    L.append(f"- 同一批集合上：sel@8 {S_:.1f}，maj@8 {M_:.1f}，pass@8 {P_:.1f}。")
    L.append(f"- sel@8 − maj@8 = {d:+.1f} [{lo:+.1f}, {hi:+.1f}] 个百分点；拿回的余量比例 (sel − maj)/(pass − maj) = "
             f"{(S_ - M_) / (P_ - M_) if P_ > M_ else float('nan'):.2f}。")
    L.append(f"- 有正确候选、但多数投票没有稳拿（含并列）的调用（{len(sel_mw)} 次）：sel 正确率 {100 * sum(sel_mw) / max(1, len(sel_mw)):.1f}%。")
    tot = sum(slot.values())
    L.append("- 各位置被选比例（有效调用）：" + ", ".join(f"{k}: {100 * slot[k] / tot:.1f}%" for k in sorted(slot)) + "。")
    L.append(f"- 两种顺序选中同一个样本的比例：{100 * sum(agree) / max(1, len(agree)):.1f}%（{len(agree)} 个集合）。")
    with open(args.output, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    g = sub.add_parser("gen")
    g.add_argument("--model", default="qwen3-4b", choices=list(MODELS))
    g.add_argument("--sources", default="aime24,aime25,hmmt25")
    g.add_argument("--n", type=int, default=16)
    g.add_argument("--limit", type=int, default=0)
    g.add_argument("--chunk", type=int, default=45)
    g.add_argument("--out", required=True)
    s = sub.add_parser("smoke-check")
    s.add_argument("--inp", required=True)
    r = sub.add_parser("grade")
    r.add_argument("--inp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--sources", default="aime24,aime25,hmmt25")
    h = sub.add_parser("headroom")
    h.add_argument("--graded", required=True)
    h.add_argument("--output", default="")
    se = sub.add_parser("select")
    se.add_argument("--model", default="qwen3-4b", choices=list(MODELS))
    se.add_argument("--graded", required=True)
    se.add_argument("--sources", default="aime24,aime25,hmmt25")
    se.add_argument("--limit", type=int, default=0)
    se.add_argument("--chunk", type=int, default=240)
    se.add_argument("--out", required=True)
    a = sub.add_parser("analyze-select")
    a.add_argument("--graded", required=True)
    a.add_argument("--sel", required=True)
    a.add_argument("--output", required=True)
    args = ap.parse_args()
    dict(selftest=selftest, gen=gen, grade=grade, headroom=headroom, select=select,
         **{"smoke-check": smoke_check, "analyze-select": analyze_select})[args.cmd](args)


if __name__ == "__main__":
    main()
