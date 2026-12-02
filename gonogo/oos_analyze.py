"""Queue 26: out-of-sample test of the rule "a selector beats majority voting iff r/d > rho" (plan out/oos/oos_plan.md).

Accounting (as selection_map.py). Per set, m = majority vote's expected accuracy (ties split), x = a selector's
expected accuracy; every set holds a correct and a wrong candidate. Per pool: M = mean m, F = mean x(1 - m),
B = mean (1 - x)m, gain = F - B, r = F / (1 - M), d = B / M, rho = M / (1 - M). Prediction for a fresh pool from r, d
frozen on E1: gain_hat = (1 - M) r - M d (percentage points). Intervals: problem-cluster bootstrap, 5,000 draws,
seed 0, the same draws as selection_map.summarize.

  python oos_analyze.py calibrate --e1-data <dir with e1_sets_/e1_direct_/e1_think_qwen3-8b.jsonl>
        r, d of the five Qwen3-8B selectors on the E1 sets with N in {4, 8}; must reproduce the registered table
        digit for digit; writes out/oos/calibration.json (point values and the 5,000 joint (r, d) draws).
  python oos_analyze.py predict
        Phase A, before any selector call: checks the new sets, then writes out/oos/predictions.json and
        predictions.md (M, rho, gain_hat with E1-only intervals, sign, decisive cells, predicted pool difference).
  python oos_analyze.py analyze
        Phase B: observed gains and the registered tests (a)-(e); writes out/oos/report_oos.md and oos_results.json
        and prints the verdict line "OOS PASS|FAIL a=... b=... c=...".
  python oos_analyze.py selftest --e1-data <dir>
        Offline checks (no GPU): the prediction equals the observation on the calibration data, copy-majority and
        perfect selectors, bootstrap identical to selection_map.summarize, group(), the set checks.
  python oos_analyze.py check --kind gen|direct|think|duels --inp FILE [--smoke K]
        Queue checks: smoke outputs readable, or every call of every set present exactly once.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

import bayes_select as B
import e6_analyze as E6

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "oos"
MODEL = "qwen3-8b"
DRAWS = 5000
BIG = 1e9            # r / d in a draw without breaks, as selection_map.py
SELECTORS = (("one call", "direct", "list-raw1"), ("3-order vote", "direct", "list-vote3"),
             ("listwise posterior", "direct", "list-ours3"), ("duel posterior", "direct", "duel-ours"),
             ("thinking one call", "think", "raw1"))
NAMES = tuple(s[0] for s in SELECTORS)
POOLS = (("math_train", "MATH-train"), ("aime_old", "AIME 1983–2023"))     # (source, label): high rho, low rho
E1_SOURCES = ("math500", "aime24", "aime25", "hmmt25")
# oos_plan.md, frozen calibration table: r [CI], d [CI], r/d [CI], as printed there.
REGISTERED = {
    "one call": ("0.312", "0.243", "0.386", "0.243", "0.198", "0.288", "1.29", "0.94", "1.75"),
    "3-order vote": ("0.316", "0.223", "0.418", "0.208", "0.157", "0.261", "1.52", "0.99", "2.27"),
    "listwise posterior": ("0.186", "0.111", "0.272", "0.055", "0.031", "0.084", "3.36", "1.65", "6.95"),
    "duel posterior": ("0.386", "0.279", "0.501", "0.054", "0.029", "0.084", "7.19", "3.95", "14.83"),
    "thinking one call": ("0.658", "0.560", "0.758", "0.027", "0.015", "0.041", "24.80", "15.14", "46.44"),
}
NEW = dict(sets=OUT / f"sets_{MODEL}.jsonl", direct=OUT / f"direct_{MODEL}.jsonl", think=OUT / f"think_{MODEL}.jsonl",
           duels=OUT / f"duels_{MODEL}.jsonl", problems=HERE / "data/oos_problems.json",
           graded=OUT / f"graded_{MODEL}.jsonl")


# ---------------------------------------------------------------- per-set accuracies

def contested(s):
    return any(s["cor"].values()) and not all(s["cor"].values())


def per_set_x(sets, direct_calls, duel_rows, think_calls):
    """set_id -> dict(pid, pool, N, m, <selector>: x) for sets every selector covers; plus the ids left out."""
    ps, _, _ = E6.duel_per_set(sets, direct_calls, duel_rows)
    pt, _, _ = B.listwise_per_set(sets, think_calls)
    recs = {}
    for sid in sorted(set(ps) & set(pt)):
        s = sets[sid]
        assert contested(s), sid
        rec = dict(pid=s["pid"], pool=B.group(s), N=s["N"], m=float(ps[sid]["majority"]))
        for name, src, col in SELECTORS:
            rec[name] = float((ps if src == "direct" else pt)[sid][col])
        recs[sid] = rec
    return recs, sorted(set(sets) - set(recs))


# ---------------------------------------------------------------- accounting on problem clusters

class Pool:
    """Per-problem sums of one pool: W (sets), Mm (sum m), and F, B per selector."""

    def __init__(self, recs, names=NAMES):
        self.pids = sorted({r["pid"] for r in recs})
        ix = {p: i for i, p in enumerate(self.pids)}
        n = len(self.pids)
        self.W, self.Mm = np.zeros(n), np.zeros(n)
        self.F = {k: np.zeros(n) for k in names}
        self.Bk = {k: np.zeros(n) for k in names}
        for r in recs:
            i, m = ix[r["pid"]], r["m"]
            self.W[i] += 1
            self.Mm[i] += m
            for k in names:
                self.F[k][i] += r[k] * (1 - m)
                self.Bk[k][i] += (1 - r[k]) * m
        self.names = names

    def sums(self, idx=None):
        """(W, Mm, {k: (F, B)}) summed over the problems in idx (all if None)."""
        sl = (lambda a: a.sum()) if idx is None else (lambda a: a[idx].sum())
        return sl(self.W), sl(self.Mm), {k: (sl(self.F[k]), sl(self.Bk[k])) for k in self.names}


def stats(W, Mm, fb):
    """Pool statistics from sums: M, rho, and per selector gain (pp), r, d."""
    M = Mm / W
    out = dict(M=M, rho=M / (1 - M) if M < 1 else np.inf)
    for k, (F, Bk) in fb.items():
        out[k] = dict(gain=100 * (F - Bk) / W, F=F / W, B=Bk / W, r=F / (W - Mm) if W > Mm else np.nan,
                      d=Bk / Mm if Mm > 0 else np.nan)
    return out


def merge(*parts):
    W = sum(p[0] for p in parts)
    Mm = sum(p[1] for p in parts)
    fb = {k: (sum(p[2][k][0] for p in parts), sum(p[2][k][1] for p in parts)) for k in parts[0][2]}
    return W, Mm, fb


def boot_indices(sizes, draws=DRAWS, seed=0):
    """One rng; per draw, one resample per pool in order. For a single pool this is selection_map.summarize's sequence."""
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        yield [rng.integers(0, n, n) for n in sizes]


def ci(v):
    return tuple(float(x) for x in np.nanpercentile(np.asarray(v, float), [2.5, 97.5]))


def ratio(r, d):
    return r / d if d > 0 else BIG


def gain_hat(M, r, d):
    return 100 * ((1 - M) * r - M * d)


# ---------------------------------------------------------------- calibrate

def e1_recs(e1, Ns=(4, 8)):
    sets = {s["set_id"]: s for s in B.load(e1 / f"e1_sets_{MODEL}.jsonl")}
    recs, left = per_set_x(sets, B.load_calls(e1 / f"e1_direct_{MODEL}.jsonl"),
                           E6.load_duels(HERE / "out" / "e6_duels" / f"e6_{MODEL}.jsonl"),
                           B.load_calls(e1 / f"e1_think_{MODEL}.jsonl"))
    return sets, [r for r in recs.values() if r["N"] in Ns], left


def calibration_from(recs):
    pool = Pool(recs)
    point = stats(*pool.sums())
    draws = {k: dict(r=[], d=[]) for k in NAMES}
    for (idx,) in boot_indices([len(pool.pids)]):
        st = stats(*pool.sums(idx))
        for k in NAMES:
            draws[k]["r"].append(st[k]["r"])
            draws[k]["d"].append(st[k]["d"])
    sel = {}
    for k in NAMES:
        r, d = point[k]["r"], point[k]["d"]
        sel[k] = dict(r=r, d=d, ratio=ratio(r, d), gain=point[k]["gain"], r_ci=ci(draws[k]["r"]), d_ci=ci(draws[k]["d"]),
                      ratio_ci=ci([ratio(a, b) for a, b in zip(draws[k]["r"], draws[k]["d"])]))
    return dict(n_sets=len(recs), n_problems=len(pool.pids), majority=100 * point["M"], selectors=sel), draws


def registered_mismatches(sel):
    bad = []
    for k, reg in REGISTERED.items():
        v = sel[k]
        got = (f"{v['r']:.3f}", f"{v['r_ci'][0]:.3f}", f"{v['r_ci'][1]:.3f}", f"{v['d']:.3f}", f"{v['d_ci'][0]:.3f}",
               f"{v['d_ci'][1]:.3f}", f"{v['ratio']:.2f}", f"{v['ratio_ci'][0]:.2f}", f"{v['ratio_ci'][1]:.2f}")
        if got != reg:
            bad.append((k, got, reg))
    return bad


def first_slot_rate(calls, set_ids):
    """Share of single direct calls (random orders) whose argmax label is slot 1."""
    v = [int(np.argmax(r["p"])) == 0 for sid in set_ids for r in calls.get(sid, []) if r["order_name"].startswith("r")]
    return float(np.mean(v)) if v else float("nan"), len(v)


def calibrate(args):
    sets, recs, left = e1_recs(args.e1_data)
    cal, draws = calibration_from(recs)
    bad = registered_mismatches(cal["selectors"])
    for k in NAMES:
        v = cal["selectors"][k]
        print(f"{k:20s} r={v['r']:.3f} [{v['r_ci'][0]:.3f}, {v['r_ci'][1]:.3f}] d={v['d']:.3f} "
              f"[{v['d_ci'][0]:.3f}, {v['d_ci'][1]:.3f}] r/d={v['ratio']:.2f} [{v['ratio_ci'][0]:.2f}, {v['ratio_ci'][1]:.2f}]")
    print(f"{cal['n_sets']} sets, {cal['n_problems']} problems, majority {cal['majority']:.1f}%")
    if bad:
        raise SystemExit(f"calibration does not reproduce the registered table: {bad}")
    groups = collections.defaultdict(list)
    for r in recs:
        groups[f"{r['pool']} N={r['N']}"].append(r)
    e1_groups = {}
    for g, rs in sorted(groups.items()):
        st = stats(*Pool(rs).sums())
        e1_groups[g] = dict(n_sets=len(rs), M=st["M"], rho=st["rho"],
                            selectors={k: {q: st[k][q] for q in ("gain", "r", "d")} for k in NAMES})
    direct = B.load_calls(args.e1_data / f"e1_direct_{MODEL}.jsonl")
    fs, n = first_slot_rate(direct, [sid for sid, s in sets.items() if s["N"] in (4, 8)])
    cal.update(source=f"E1, judge {MODEL} on {MODEL} candidates, N in {{4, 8}}, both sources", e1_groups=e1_groups,
               e1_first_slot=dict(rate=fs, calls=n), left_out_sets=len([s for s in left if sets[s]["N"] in (4, 8)]),
               draws={k: {q: [round(x, 9) for x in v] for q, v in d.items()} for k, d in draws.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "calibration.json").write_text(json.dumps(cal, indent=0), encoding="utf-8")
    print(f"reproduces the registered table; wrote {OUT / 'calibration.json'}")


def load_calibration():
    cal = json.loads((OUT / "calibration.json").read_text(encoding="utf-8"))
    if registered_mismatches(cal["selectors"]):
        raise SystemExit("calibration.json does not match the registered table")
    return cal


# ---------------------------------------------------------------- predict (phase A)

def check_sets(sets, problems, eval_pids):
    """Raises on a set the design does not allow."""
    seen = set()
    pools = {p for p, _ in POOLS}
    for s in sets:
        if not contested(s):
            raise ValueError(f"{s['set_id']}: not contested")
        if s["source"] not in pools or problems.get(s["pid"], {}).get("source") != s["source"]:
            raise ValueError(f"{s['set_id']}: pool/source mismatch")
        if s["pid"] in eval_pids:
            raise ValueError(f"{s['set_id']}: evaluation problem")
        if s["N"] not in (4, 8) or len(s["ks"]) != s["N"]:
            raise ValueError(f"{s['set_id']}: N")
        if sorted(o for o in s["orders"] if o.startswith("r")) != ["r0", "r1", "r2"]:
            raise ValueError(f"{s['set_id']}: orders")
        key = (s["source"], s["N"], s["pid"])
        if key in seen:
            raise ValueError(f"{s['set_id']}: duplicate problem in its (pool, N)")
        seen.add(key)


def majority_m(s):
    return B.accuracy(dict(B.counts(s)), s)


def predictions_from(cal, M_by_pool):
    """Predicted gains, E1-only intervals, signs and decisive cells for pools with majority accuracy M."""
    out = {}
    for pool, M in M_by_pool.items():
        rho = M / (1 - M)
        cells = {}
        for k in NAMES:
            v, dr = cal["selectors"][k], cal["draws"][k]
            g = gain_hat(M, v["r"], v["d"])
            gi = ci([gain_hat(M, a, b) for a, b in zip(dr["r"], dr["d"])])
            lo, hi = v["ratio_ci"]
            decisive = "+" if lo > rho else ("-" if hi < rho else "")
            cells[k] = dict(gain_hat=g, gain_hat_ci_e1=gi, sign="+" if g > 0 else "-", decisive=decisive,
                            decisive_by_gain_ci=("+" if gi[0] > 0 else ("-" if gi[1] < 0 else "")))
        out[pool] = dict(M=M, rho=rho, cells=cells)
    return out


def predict(args):
    cal = load_calibration()
    sets = B.load(NEW["sets"])
    problems = {p["pid"]: p for p in json.loads(NEW["problems"].read_text(encoding="utf-8"))}
    eval_pids = {p["pid"] for p in json.loads((HERE / "data/problems.json").read_text(encoding="utf-8"))}
    check_sets(sets, problems, eval_pids)
    by = collections.defaultdict(list)
    for s in sets:
        by[s["source"]].append(majority_m(s))
    M = {p: float(np.mean(by[p])) for p, _ in POOLS}
    pred = predictions_from(cal, M)
    low, high = POOLS[1][0], POOLS[0][0]
    diff = {}
    for k in NAMES:
        v, dr = cal["selectors"][k], cal["draws"][k]
        f = lambda a, b: gain_hat(M[low], a, b) - gain_hat(M[high], a, b)
        diff[k] = dict(diff_hat=f(v["r"], v["d"]), ci_e1=ci([f(a, b) for a, b in zip(dr["r"], dr["d"])]))
    cells_n = collections.Counter((s["source"], s["N"]) for s in sets)
    byN = collections.defaultdict(list)
    for s in sets:
        byN[f"{s['source']} N={s['N']}"].append(majority_m(s))
    res = dict(registered_plan="out/oos/oos_plan.md", n_sets={f"{p} N={n}": c for (p, n), c in sorted(cells_n.items())},
               n_problems={p: len({s["pid"] for s in sets if s["source"] == p}) for p, _ in POOLS},
               M_by_pool_N={g: dict(M=float(np.mean(v)), rho=float(np.mean(v) / (1 - np.mean(v))), sets=len(v))
                            for g, v in sorted(byN.items())},
               pools=pred, difference_low_minus_high=diff,
               sets_sha256=hashlib.sha256(NEW["sets"].read_bytes()).hexdigest())
    text = json.dumps(res, indent=1)
    (OUT / "predictions.json").write_text(text, encoding="utf-8")
    L = ["# 队列 26 · 登记的预测（第一阶段，任何选择调用之前）", "",
         "由 `oos_analyze.py predict` 生成。Δ̂ = (1 − M) r̂ − M d̂（百分点），r̂、d̂ 来自 `calibration.json`（E1，N ∈ {4, 8}）。"
         "区间只计 E1 的不确定性。确定格：ρ 落在 r̂/d̂ 的 95% 区间之外。", "",
         "| 池 | 集合 | 题 | M | ρ |", "|---|---:|---:|---:|---:|"]
    for p, lab in POOLS:
        L.append(f"| {lab} | {sum(c for (q, _), c in cells_n.items() if q == p)} | {res['n_problems'][p]} | "
                 f"{100 * M[p]:.1f} | {pred[p]['rho']:.2f} |")
    L += ["", "| 选择器 | r̂/d̂ [95%] | " + " | ".join(f"Δ̂ {lab} [E1 95%] | 确定格" for _, lab in POOLS)
          + " | 预测差 低 − 高 [E1 95%] |", "|---|---|" + "---|---|" * len(POOLS) + "---|"]
    for k in NAMES:
        v = cal["selectors"][k]
        row = f"| {k} | {v['ratio']:.2f} [{v['ratio_ci'][0]:.2f}, {v['ratio_ci'][1]:.2f}] | "
        for p, _ in POOLS:
            c = pred[p]["cells"][k]
            row += (f"{c['gain_hat']:+.1f} [{c['gain_hat_ci_e1'][0]:+.1f}, {c['gain_hat_ci_e1'][1]:+.1f}] | "
                    f"{c['decisive'] or '否'} | ")
        dd = diff[k]
        L.append(row + f"{dd['diff_hat']:+.1f} [{dd['ci_e1'][0]:+.1f}, {dd['ci_e1'][1]:+.1f}] |")
    L += ["", "按 (池, N)：" + "；".join(f"{g}: M = {100 * v['M']:.1f}, ρ = {v['rho']:.2f}（{v['sets']} 个集合）"
                                      for g, v in res["M_by_pool_N"].items()) + "。",
          "", f"sets 文件 sha256 = `{res['sets_sha256']}`。", ""]
    (OUT / "predictions.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"predictions.json sha256 = {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


# ---------------------------------------------------------------- analyze (phase B)

def analyze(args):
    cal = load_calibration()
    pred = json.loads((OUT / "predictions.json").read_text(encoding="utf-8"))
    if hashlib.sha256(NEW["sets"].read_bytes()).hexdigest() != pred["sets_sha256"]:
        raise SystemExit("the sets file changed after the predictions were written")
    sets = {s["set_id"]: s for s in B.load(NEW["sets"])}
    direct, think = B.load_calls(NEW["direct"]), B.load_calls(NEW["think"])
    recs, left = per_set_x(sets, direct, E6.load_duels(NEW["duels"]), think)
    by = {p: [r for r in recs.values() if r["pool"] == p] for p, _ in POOLS}
    pools = {p: Pool(by[p]) for p, _ in POOLS}
    low, high = POOLS[1][0], POOLS[0][0]
    point = {p: stats(*pools[p].sums()) for p, _ in POOLS}
    pooled_point = stats(*merge(*(pools[p].sums() for p, _ in POOLS)))
    # predicted gains at the analysed sets' M (equal to the registered M when no set is left out)
    reg = predictions_from(cal, {p: point[p]["M"] for p, _ in POOLS})
    for p, _ in POOLS:      # the registered prediction must follow from the same formula
        again = predictions_from(cal, {p: pred["pools"][p]["M"]})[p]["cells"]
        for k in NAMES:
            assert abs(again[k]["gain_hat"] - pred["pools"][p]["cells"][k]["gain_hat"]) < 1e-9
    bt = collections.defaultdict(list)
    sizes = [len(pools[p].pids) for p, _ in POOLS]
    for b, idxs in enumerate(boot_indices(sizes)):
        parts = {p: pools[p].sums(ix) for (p, _), ix in zip(POOLS, idxs)}
        st = {p: stats(*parts[p]) for p, _ in POOLS}
        pst = stats(*merge(*parts.values()))
        for k in NAMES:
            rb, db = cal["draws"][k]["r"][b], cal["draws"][k]["d"][b]
            for p, _ in POOLS:
                bt[p, k, "gain"].append(st[p][k]["gain"])
                bt[p, k, "r"].append(st[p][k]["r"])
                bt[p, k, "d"].append(st[p][k]["d"])
                bt[p, k, "D"].append(st[p][k]["gain"] - gain_hat(st[p]["M"], rb, db))
            bt["diff", k].append(st[low][k]["gain"] - st[high][k]["gain"])
            bt["pooled", k, "gain"].append(pst[k]["gain"])
            bt["pooled", k, "d"].append(pst[k]["d"])
        bt["pooled", "d_duel-d_one"].append(pst["duel posterior"]["d"] - pst["one call"]["d"])
        for p, _ in POOLS:
            bt[p, "M"].append(st[p]["M"])
    C = {key: ci(v) for key, v in bt.items()}

    # registered tests
    one = "one call"
    a_est = point[low][one]["gain"] - point[high][one]["gain"]
    a_ok = bool(C["diff", one][0] > 0)
    cells, wrong_ci, wrong_point, n_dec, n_cons = [], 0, 0, 0, 0
    for p, lab in POOLS:
        for k in NAMES:
            reg_cell = pred["pools"][p]["cells"][k]
            obs, D = point[p][k]["gain"], point[p][k]["gain"] - reg[p]["cells"][k]["gain_hat"]
            lo, hi = C[p, k, "gain"]
            dec = reg_cell["decisive"]
            w_ci = bool(dec) and ((dec == "+" and hi < 0) or (dec == "-" and lo > 0))
            w_pt = bool(dec) and ((dec == "+" and obs <= 0) or (dec == "-" and obs >= 0))
            cons = C[p, k, "D"][0] <= 0 <= C[p, k, "D"][1]
            n_dec += bool(dec)
            wrong_ci += w_ci
            wrong_point += w_pt
            n_cons += cons
            cells.append(dict(pool=p, selector=k, gain=obs, gain_ci=C[p, k, "gain"], gain_hat=reg[p]["cells"][k]["gain_hat"],
                              gain_hat_registered=reg_cell["gain_hat"], D=D, D_ci=C[p, k, "D"], decisive=dec,
                              wrong_ci=w_ci, wrong_point=w_pt, consistent=cons))
    b_ok = wrong_ci == 0 and wrong_point <= 1
    c_ok = n_cons >= 8
    verdict = "PASS" if a_ok and b_ok and c_ok else "FAIL"
    d_est = pooled_point["duel posterior"]["d"] - pooled_point[one]["d"]
    d_ok = bool(C["pooled", "d_duel-d_one"][1] < 0)
    e_est = pooled_point["duel posterior"]["gain"]
    e_ok = bool(C["pooled", "duel posterior", "gain"][0] > 0)
    line = (f"OOS {verdict} a={'pass' if a_ok else 'fail'}({a_est:+.1f}, CI {C['diff', one][0]:+.1f}..{C['diff', one][1]:+.1f}) "
            f"b={'pass' if b_ok else 'fail'}({n_dec} decisive, {wrong_point} wrong sign, {wrong_ci} wrong CI) "
            f"c={'pass' if c_ok else 'fail'}({n_cons}/10 consistent)")

    # descriptive
    mae = float(np.mean([abs(c["D"]) for c in cells]))
    groups = collections.defaultdict(list)
    for r in recs.values():
        groups[f"{r['pool']} N={r['N']}"].append(r)
    gstats = {g: stats(*Pool(rs).sums()) for g, rs in sorted(groups.items())}
    fs_new = first_slot_rate(direct, list(recs))
    th = [r for sid in recs for r in think.get(sid, []) if r["order_name"].startswith("r")]
    forced = float(np.mean([bool(r.get("forced")) for r in th])) if th else float("nan")
    n_out = float(np.median([r.get("n_out", 0) for r in th])) if th else float("nan")

    L = [f"# 队列 26 · r/d > ρ 规则的样本外检验 · 判官 {MODEL}", "",
         "由 `oos_analyze.py analyze` 生成，按登记的计划 `out/oos/oos_plan.md`；预测见 `predictions.md`（第一阶段推送）。"
         "区间：池内按题整群重采样 5,000 次（seed 0）；D 的区间同时取 E1 的一组 (r, d)。", "",
         f"**{line}**", "",
         f"复现：(d) d_对决 − d_单次 = {d_est:+.3f} [{C['pooled', 'd_duel-d_one'][0]:+.3f}, {C['pooled', 'd_duel-d_one'][1]:+.3f}]"
         f" → {'通过' if d_ok else '未通过'}；(e) 对决后验合并增益 = {e_est:+.1f} "
         f"[{C['pooled', 'duel posterior', 'gain'][0]:+.1f}, {C['pooled', 'duel posterior', 'gain'][1]:+.1f}]"
         f" → {'通过' if e_ok else '未通过'}。", "",
         "| 池 | 分析的集合 | 题 | M | ρ | 未覆盖的集合 |", "|---|---:|---:|---:|---:|---:|"]
    for p, lab in POOLS:
        L.append(f"| {lab} | {len(by[p])} | {len(pools[p].pids)} | {100 * point[p]['M']:.1f} | {point[p]['rho']:.2f} | "
                 f"{sum(sets[s]['source'] == p for s in left)} |")
    L += ["", "## 预测与观测（百分点）", "",
          "| 池 | 选择器 | 确定格 | 预测 Δ̂ | 观测 Δ [95%] | D = 观测 − 预测 [95%] | 区间含 0 |", "|---|---|---|---:|---|---|---|"]
    for c in cells:
        lab = dict(POOLS)[c["pool"]]
        L.append(f"| {lab} | {c['selector']} | {c['decisive'] or '否'} | {c['gain_hat']:+.1f} | {c['gain']:+.1f} "
                 f"[{c['gain_ci'][0]:+.1f}, {c['gain_ci'][1]:+.1f}] | {c['D']:+.1f} [{c['D_ci'][0]:+.1f}, {c['D_ci'][1]:+.1f}] | "
                 f"{'是' if c['consistent'] else '否'} |")
    L += ["", f"10 个格子的平均 |D| = {mae:.1f} 个百分点。", "",
          "## 两池之差（低 ρ − 高 ρ）", "", "| 选择器 | 预测差 | 观测差 [95%] |", "|---|---:|---|"]
    for k in NAMES:
        L.append(f"| {k} | {pred['difference_low_minus_high'][k]['diff_hat']:+.1f} | "
                 f"{point[low][k]['gain'] - point[high][k]['gain']:+.1f} [{C['diff', k][0]:+.1f}, {C['diff', k][1]:+.1f}] |")
    L += ["", "## 观测的 r、d 与冻结值", "",
          "| 选择器 | 冻结 r | 冻结 d | " + " | ".join(f"{lab} r [95%] | {lab} d [95%]" for _, lab in POOLS) + " |",
          "|---|---:|---:|" + "---|---|" * len(POOLS)]
    for k in NAMES:
        v = cal["selectors"][k]
        row = f"| {k} | {v['r']:.3f} | {v['d']:.3f} | "
        for p, _ in POOLS:
            row += (f"{point[p][k]['r']:.3f} [{C[p, k, 'r'][0]:.3f}, {C[p, k, 'r'][1]:.3f}] | "
                    f"{point[p][k]['d']:.3f} [{C[p, k, 'd'][0]:.3f}, {C[p, k, 'd'][1]:.3f}] | ")
        L.append(row)
    L += ["", "## 按 (池, N)（描述）", "", "| 组 | 集合 | M | ρ | " + " | ".join(f"{k} Δ" for k in NAMES) + " |",
          "|---|---:|---:|---:|" + "---:|" * len(NAMES)]
    for g, st in gstats.items():
        L.append(f"| {g} | {len(groups[g])} | {100 * st['M']:.1f} | {st['rho']:.2f} | "
                 + " | ".join(f"{st[k]['gain']:+.1f}" for k in NAMES) + " |")
    L += ["", "E1 对应组（校准数据）：" + "；".join(
        f"{g}: M = {100 * v['M']:.1f}, ρ = {v['rho']:.2f}, 单次 {v['selectors'][one]['gain']:+.1f}, "
        f"对决 {v['selectors']['duel posterior']['gain']:+.1f}" for g, v in cal["e1_groups"].items()) + "。", "",
          "## 其他", "",
          f"- 单次直接调用选中第 1 位的比例：{100 * fs_new[0]:.1f}%（{fs_new[1]} 次调用）；E1 同设置 "
          f"{100 * cal['e1_first_slot']['rate']:.1f}%（{cal['e1_first_slot']['calls']} 次）。",
          f"- 推理模式调用：{len(th)} 次，强制读出 {100 * forced:.1f}%，生成长度中位数 {n_out:.0f} 个词元。", ""]
    text = "\n".join(L)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report_oos.md").write_text(text, encoding="utf-8")
    res = dict(verdict=verdict, line=line, a=dict(ok=a_ok, est=a_est, ci=C["diff", one]),
               b=dict(ok=b_ok, decisive=n_dec, wrong_point=wrong_point, wrong_ci=wrong_ci),
               c=dict(ok=c_ok, consistent=n_cons), d=dict(ok=d_ok, est=d_est, ci=C["pooled", "d_duel-d_one"]),
               e=dict(ok=e_ok, est=e_est, ci=C["pooled", "duel posterior", "gain"]), mae=mae, cells=cells,
               left_out=left)
    (OUT / "oos_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(text)
    print(line)


# ---------------------------------------------------------------- queue checks

def check(args):
    """Smoke and coverage checks for the queue scripts; exits non-zero on failure."""
    rows = B.load(args.inp)
    if args.kind == "gen":            # graded smoke candidates: every row graded, at least one final answer
        ok = rows and all("correct" in r for r in rows) and any(r.get("pred") is not None for r in rows)
        print(f"gen smoke: {len(rows)} rows, {sum(r.get('pred') is not None for r in rows)} with a final answer")
    elif args.smoke:                  # selector smoke: every call read a label distribution
        mass = [r.get("p_mass", sum(r["p"])) for r in rows if r.get("p") is not None]
        ok = len(rows) >= args.smoke and len(mass) == len(rows) and float(np.mean(mass)) >= 0.9
        forced = sum(bool(r.get("forced")) for r in rows)
        print(f"{args.kind} smoke: {len(rows)} calls, {len(mass)} read, mean label mass "
              f"{np.mean(mass) if mass else float('nan'):.3f}, forced {forced}")
    elif args.kind == "duels":        # every duel of every set exactly once
        from e6_run import duel_calls
        sets = B.load(NEW["sets"])
        problems = {p["pid"]: p["problem"] for p in json.loads(NEW["problems"].read_text(encoding="utf-8"))}
        cands = {(r["pid"], r["k"]): "" for r in B.load(NEW["graded"])}
        want = {c["request_id"] for c in duel_calls(sets, problems, cands)}
        got = [r["request_id"] for r in rows]
        ok = len(got) == len(set(got)) and set(got) == want and all(r.get("p") is not None for r in rows)
        print(f"duels: {len(set(got) & want)} of {len(want)} covered, {len(got)} rows")
    else:                             # direct / think: orders r0-r2 of every set, each read
        sets = B.load(NEW["sets"])
        want = {(s["set_id"], o) for s in sets for o in ("r0", "r1", "r2")}
        got = collections.Counter((r["set_id"], r["order_name"]) for r in rows if r.get("p") is not None)
        ok = set(got) == want and max(got.values()) == 1
        forced = np.mean([bool(r.get("forced")) for r in rows]) if rows else float("nan")
        print(f"{args.kind}: {len(set(got) & want)} of {len(want)} calls read, forced {100 * forced:.1f}%")
    if not ok:
        raise SystemExit(f"check failed: {args.kind} {args.inp}")


# ---------------------------------------------------------------- selftest

def selftest(args):
    # group(): E1 mapping unchanged, other sources are their own group
    assert [B.group(dict(source=s)) for s in E1_SOURCES] == ["math500", "comp", "comp", "comp"]
    assert [B.group(dict(source=p)) for p, _ in POOLS] == [p for p, _ in POOLS]
    sets, recs, _ = e1_recs(args.e1_data)
    cal, draws = calibration_from(recs)
    assert not registered_mismatches(cal["selectors"]), registered_mismatches(cal["selectors"])
    # the bootstrap is selection_map.summarize's, selector by selector
    import selection_map as SM
    for k in ("one call", "duel posterior"):
        sm = SM.summarize([dict(pid=r["pid"], w=1.0, x=r[k], m=r["m"], c=True) for r in recs])
        assert np.allclose(sm["ci"]["r"], cal["selectors"][k]["r_ci"]) and np.allclose(sm["ci"]["d"], cal["selectors"][k]["d_ci"])
        assert np.allclose(sm["ci"]["ratio"], cal["selectors"][k]["ratio_ci"])
    # on the calibration data the prediction equals the observation (identity), so D = 0
    pool = Pool(recs)
    st = stats(*pool.sums())
    cal["draws"] = draws
    pr = predictions_from(cal, {"e1": st["M"]})["e1"]
    for k in NAMES:
        assert abs(pr["cells"][k]["gain_hat"] - st[k]["gain"]) < 1e-9, k
        assert (pr["cells"][k]["decisive"] or pr["cells"][k]["sign"]) == pr["cells"][k]["sign"]
    # copy-majority and perfect selectors
    fake = [dict(r, **{"copy": r["m"], "perfect": 1.0}) for r in recs]
    st2 = stats(*Pool(fake, names=("copy", "perfect")).sums())
    assert abs(st2["copy"]["gain"]) < 1e-9
    assert abs(st2["perfect"]["gain"] - 100 * (1 - st2["M"])) < 1e-9 and abs(st2["perfect"]["r"] - 1) < 1e-12
    # decisive cells follow the registered ratio intervals: at rho = 1 and 4 as in the plan's illustration
    ill = predictions_from(cal, {"lo": 0.5, "hi": 0.8})
    assert [ill["lo"]["cells"][k]["decisive"] for k in NAMES] == ["", "", "+", "+", "+"]
    assert [ill["hi"]["cells"][k]["decisive"] for k in NAMES] == ["-", "-", "", "", "+"]
    assert [f"{ill['lo']['cells'][k]['gain_hat']:+.1f}" for k in NAMES] == ["+3.5", "+5.4", "+6.5", "+16.6", "+31.6"]
    assert [f"{ill['hi']['cells'][k]['gain_hat']:+.1f}" for k in NAMES] == ["-13.2", "-10.3", "-0.7", "+3.4", "+11.0"]
    # two-pool bootstrap: one stream, the first resample of the first draw is the single-pool one
    first = next(boot_indices([5, 7]))
    assert (first[0] == next(boot_indices([5]))[0]).all() and len(first[1]) == 7
    # set checks
    probs = {"p1": dict(source="math_train"), "p2": dict(source="aime_old")}
    good = dict(set_id="x", pid="p1", source="math_train", N=4, ks=[0, 1, 2, 3], cor={"0": True, "1": False, "2": True, "3": False},
                orders={"r0": [], "r1": [], "r2": []})
    check_sets([good], probs, set())
    for bad in (dict(good, cor={"0": True, "1": True, "2": True, "3": True}), dict(good, source="aime_old"),
                dict(good, N=16, ks=list(range(16))), dict(good, orders={"r0": [], "r1": []})):
        try:
            check_sets([bad], probs, set())
        except ValueError:
            continue
        raise AssertionError(f"check_sets accepted {bad}")
    try:
        check_sets([good, dict(good, set_id="y")], probs, set())
        raise AssertionError("duplicate accepted")
    except ValueError:
        pass
    try:
        check_sets([good], probs, {"p1"})
        raise AssertionError("evaluation problem accepted")
    except ValueError:
        pass
    print(f"selftest ok ({len(recs)} E1 sets, {len(pool.pids)} problems)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("calibrate", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--e1-data", type=Path, default=HERE / "out", help="directory with the E1 jsonl files")
    sub.add_parser("predict")
    sub.add_parser("analyze")
    c = sub.add_parser("check")
    c.add_argument("--kind", choices=["gen", "direct", "think", "duels"], required=True)
    c.add_argument("--inp", type=Path, required=True)
    c.add_argument("--smoke", type=int, default=0, help="smoke check: at least this many calls, all read")
    args = ap.parse_args()
    dict(calibrate=calibrate, predict=predict, analyze=analyze, selftest=selftest, check=check)[args.cmd](args)


if __name__ == "__main__":
    main()
