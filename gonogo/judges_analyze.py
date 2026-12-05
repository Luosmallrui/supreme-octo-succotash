"""Queue 29: the duel posterior on judges that took no part in designing it (plan out/judges/judges_plan.md).

Phase 1  E1 natural sets with N in {4, 8} (263 sets): each judge's fix rate r and break rate d for the four selectors
         that do not decode (one call, 3-order vote, listwise posterior, duel posterior); J1 for the new judges;
         predicted gains on the two queue-26 pools, pushed before any call on those pools.
Phase 2  the queue-26 pools (480 sets): observed gains, D = observed - predicted, and the registered verdict
         JUDGES PASS|FAIL a=(sign) b=(size) c=(who benefits).

Every estimator is the one of E1 and queue 26: per-set accuracies from e6_analyze.duel_per_set (5-fold cross-fitting
within (pool, N)), the accounting and bootstrap of oos_analyze.py (problem clusters, 5,000 draws, seed 0).

  python judges_analyze.py calibrate --judge <tag> [--e1-data DIR]   writes out/judges/calibration_<tag>.json
  python judges_analyze.py predict                                    writes out/judges/predictions.{json,md}
  python judges_analyze.py analyze                                    writes out/judges/report_judges.md, judges_results.json
  python judges_analyze.py check --kind e1-direct|e1-duels|oos-direct|oos-duels --inp FILE [--smoke K]
  python judges_analyze.py prompt-check --model-dir DIR [--prefill A|A-nospace]   tokenizer only, no GPU
  python judges_analyze.py selftest [--e1-data DIR] [--oos-dir DIR]

A registered judge that fails to load or fails a quality gate is dropped by writing out/judges/dropped_<tag>.txt
(one line: the reason) before `predict`; `predict` refuses unless every registered judge has a calibration or a
dropped file. A judge read with the no-blank prefill has out/judges/prefill_<tag>.txt containing "A-nospace".
"""
import argparse
import collections
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

import bayes_select as B
import e6_analyze as E6
import oos_analyze as O

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "judges"
OOS = HERE / "out" / "oos"
MODEL = "qwen3-8b"                      # generator of every candidate
NAMES = ("one call", "3-order vote", "listwise posterior", "duel posterior")
COLS = {"one call": "list-raw1", "3-order vote": "list-vote3", "listwise posterior": "list-ours3",
        "duel posterior": "duel-ours"}
DUEL, ONE = "duel posterior", "one call"
POOLS = O.POOLS                         # (math_train, MATH-train), (aime_old, AIME 1983-2023)
E1_NS = (4, 8)
# registered judges: tag -> (model directory on the server, new judge?)
JUDGES = {"qwen3-32b": ("Qwen3-32B", True), "gemma-3-12b": ("gemma-3-12b-it", True),
          "glm-4-9b": ("GLM-4-9B-0414", True), "llama-3.1-8b": ("Llama-3.1-8B-Instruct", False)}
NEW_JUDGES = tuple(j for j, (_, new) in JUDGES.items() if new)
J1_LEVEL = 1 - 0.05 / len(NEW_JUDGES)   # Bonferroni over the new judges: 98.33% two-sided interval
MIN_C_GAP = 3.0                         # (c) enters the verdict only if the predicted top - bottom gap is >= 3 pp
# judges_plan.md, frozen Llama calibration: r [CI], d [CI], r/d [CI] as printed there
FROZEN = {"llama-3.1-8b": {
    "one call": ("0.209", "0.155", "0.268", "0.217", "0.177", "0.258", "0.96", "0.68", "1.34"),
    "3-order vote": ("0.163", "0.098", "0.238", "0.132", "0.087", "0.183", "1.23", "0.65", "2.23"),
    "listwise posterior": ("0.112", "0.059", "0.176", "0.040", "0.023", "0.061", "2.78", "1.22", "6.35"),
    "duel posterior": ("0.184", "0.109", "0.275", "0.060", "0.034", "0.091", "3.07", "1.51", "6.53")}}
FROZEN_PRED = {"llama-3.1-8b": {"math_train": ("-1.6", "-4.7", "+1.4", ""), "aime_old": ("+2.8", "-0.7", "+6.8", "")}}


# ---------------------------------------------------------------- files

def e1_files(j, e1_data, out=OUT):
    """E1 calls and duels of a judge (qwen3-8b only for the self-test)."""
    if j == MODEL:
        return e1_data / f"e1_direct_{MODEL}.jsonl", HERE / "out" / "e6_duels" / f"e6_{MODEL}.jsonl"
    if j == "llama-3.1-8b":
        return (HERE / "out" / f"e1_direct_{j}_on_{MODEL}.jsonl",
                HERE / "out" / "e6_duels" / f"e6_{j}_on_{MODEL}.jsonl")
    return out / f"e1_direct_{j}.jsonl", out / f"e1_duels_{j}.jsonl"


def oos_files(j, out=OUT, oos=OOS):
    if j == MODEL:
        return oos / f"direct_{MODEL}.jsonl", oos / f"duels_{MODEL}.jsonl"
    return out / f"oos_direct_{j}.jsonl", out / f"oos_duels_{j}.jsonl"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def e1_sets(e1_data):
    sets = {s["set_id"]: s for s in B.load(e1_data / f"e1_sets_{MODEL}.jsonl")}
    return {k: s for k, s in sets.items() if s["N"] in E1_NS}


# ---------------------------------------------------------------- per-set accuracies and accounting

def per_set(sets, calls, duels):
    """set_id -> dict(pid, pool, N, m, <selector>: x) for every set duel_per_set covers; plus the ids left out."""
    ps, _, _ = E6.duel_per_set(sets, calls, duels)
    recs = {}
    for sid, v in ps.items():
        s = sets[sid]
        assert O.contested(s), sid
        recs[sid] = dict(pid=s["pid"], pool=B.group(s), N=s["N"], m=float(v["majority"]),
                         **{k: float(v[COLS[k]]) for k in NAMES})
    return recs, sorted(set(sets) - set(recs))


class Pool:
    """Per-problem sums W, Mm, F, B (as oos_analyze.Pool), over a fixed problem list so that several judges share
    one bootstrap index; problems without an analysed set contribute zeros."""

    def __init__(self, recs, pids=None, names=NAMES):
        self.pids = sorted({r["pid"] for r in recs}) if pids is None else list(pids)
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
        sl = (lambda a: a.sum()) if idx is None else (lambda a: a[idx].sum())
        return sl(self.W), sl(self.Mm), {k: (sl(self.F[k]), sl(self.Bk[k])) for k in self.names}


def pct(v, level):
    a = 100 * (1 - level) / 2
    return tuple(float(x) for x in np.nanpercentile(np.asarray(v, float), [a, 100 - a]))


def calibration_from(recs):
    """oos_analyze.calibration_from for the four selectors, plus every selector's gain interval (95% and J1 level)."""
    pool = Pool(recs)
    point = O.stats(*pool.sums())
    draws = {k: dict(r=[], d=[], gain=[]) for k in NAMES}
    for (idx,) in O.boot_indices([len(pool.pids)]):
        st = O.stats(*pool.sums(idx))
        for k in NAMES:
            for q in ("r", "d", "gain"):
                draws[k][q].append(st[k][q])
    sel = {}
    for k in NAMES:
        r, d = point[k]["r"], point[k]["d"]
        sel[k] = dict(r=r, d=d, ratio=O.ratio(r, d), gain=point[k]["gain"], r_ci=O.ci(draws[k]["r"]),
                      d_ci=O.ci(draws[k]["d"]),
                      ratio_ci=O.ci([O.ratio(a, b) for a, b in zip(draws[k]["r"], draws[k]["d"])]),
                      gain_ci=O.ci(draws[k]["gain"]), gain_ci_j1=pct(draws[k]["gain"], J1_LEVEL))
    return dict(n_sets=len(recs), n_problems=len(pool.pids), majority=100 * point["M"], selectors=sel), \
        {k: dict(r=v["r"], d=v["d"]) for k, v in draws.items()}


def table_mismatches(sel, table):
    bad = []
    for k, reg in table.items():
        v = sel[k]
        got = (f"{v['r']:.3f}", f"{v['r_ci'][0]:.3f}", f"{v['r_ci'][1]:.3f}", f"{v['d']:.3f}", f"{v['d_ci'][0]:.3f}",
               f"{v['d_ci'][1]:.3f}", f"{v['ratio']:.2f}", f"{v['ratio_ci'][0]:.2f}", f"{v['ratio_ci'][1]:.2f}")
        if got != reg:
            bad.append((k, got, reg))
    return bad


def predictions_from(cal, M_by_pool):
    """oos_analyze.predictions_from for the four selectors (cal carries 'draws')."""
    out = {}
    for pool, M in M_by_pool.items():
        rho = M / (1 - M)
        cells = {}
        for k in NAMES:
            v, dr = cal["selectors"][k], cal["draws"][k]
            g = O.gain_hat(M, v["r"], v["d"])
            gi = O.ci([O.gain_hat(M, a, b) for a, b in zip(dr["r"], dr["d"])])
            lo, hi = v["ratio_ci"]
            cells[k] = dict(gain_hat=g, gain_hat_ci_e1=gi, sign="+" if g > 0 else "-",
                            decisive="+" if lo > rho else ("-" if hi < rho else ""))
        out[pool] = dict(M=M, rho=rho, cells=cells)
    return out


def describe_calls(calls, duels, set_ids):
    """Readout facts that say nothing about accuracy beyond the duel P(correct): first-slot rate, label mass."""
    fs, n = O.first_slot_rate(calls, set_ids)
    keep = set(set_ids)
    mass = [r.get("p_mass", 1.0) for sid in set_ids for r in calls.get(sid, []) if r["order_name"].startswith("r")]
    dl = [r for r in duels if r["set_id"] in keep]
    mixed = [r for r in dl if r["cor_a"] != r["cor_b"]]
    pc = float(np.mean([r["p"][0] if r["cor_a"] else r["p"][1] for r in mixed])) if mixed else float("nan")
    return dict(first_slot=fs, calls=n, label_mass=float(np.mean(mass)) if mass else float("nan"),
                duel_mass=float(np.mean([r.get("p_mass", 1.0) for r in dl])) if dl else float("nan"),
                duel_p_correct=pc, duel_mixed=len(mixed), duels=len(dl))


# ---------------------------------------------------------------- calibrate (phase 1)

def calibrate_judge(j, e1_data, out=OUT):
    sets = e1_sets(e1_data)
    fd, fu = e1_files(j, e1_data, out)
    calls, duels = B.load_calls(fd), E6.load_duels(fu)
    recs, left = per_set(sets, calls, duels)
    cal, draws = calibration_from(list(recs.values()))
    cal.update(judge=j, source=f"E1, judge {j} on {MODEL} candidates, N in {{4, 8}}", left_out_sets=left,
               files={str(fd.name): sha256(fd), str(fu.name): sha256(fu)},
               readout=describe_calls(calls, duels, sorted(recs)),
               prefill=prefill_of(j, out))
    return cal, draws


def prefill_of(j, out=OUT):
    f = out / f"prefill_{j}.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else "A"


def calibrate(args):
    j = args.judge
    cal, draws = calibrate_judge(j, args.e1_data, args.out_dir)
    sel = cal["selectors"]
    for k in NAMES:
        v = sel[k]
        print(f"{k:20s} r={v['r']:.3f} [{v['r_ci'][0]:.3f}, {v['r_ci'][1]:.3f}] d={v['d']:.3f} "
              f"[{v['d_ci'][0]:.3f}, {v['d_ci'][1]:.3f}] r/d={v['ratio']:.2f} [{v['ratio_ci'][0]:.2f}, {v['ratio_ci'][1]:.2f}]")
    print(f"{cal['n_sets']} sets, {cal['n_problems']} problems, majority {cal['majority']:.1f}%, "
          f"{len(cal['left_out_sets'])} left out")
    if j in FROZEN and table_mismatches(sel, FROZEN[j]):
        raise SystemExit(f"calibration of {j} does not reproduce the frozen table: {table_mismatches(sel, FROZEN[j])}")
    if j == MODEL:
        reg = {k: O.REGISTERED[k] for k in NAMES}
        if table_mismatches(sel, reg):
            raise SystemExit(f"calibration of {MODEL} does not reproduce queue 26: {table_mismatches(sel, reg)}")
    if JUDGES.get(j, ("", False))[1]:
        v = sel[DUEL]
        cal["J1"] = dict(gain=v["gain"], ci_j1=v["gain_ci_j1"], ci95=v["gain_ci"], level=J1_LEVEL,
                         ok=bool(v["gain_ci_j1"][0] > 0))
        print(f"J1 {j}: duel posterior - majority = {v['gain']:+.1f} "
              f"[{v['gain_ci_j1'][0]:+.1f}, {v['gain_ci_j1'][1]:+.1f}] ({100 * J1_LEVEL:.2f}%) -> "
              f"{'pass' if cal['J1']['ok'] else 'fail'}")
    cal["draws"] = {k: {q: [round(x, 9) for x in v] for q, v in d.items()} for k, d in draws.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"calibration_{j}.json"
    path.write_text(json.dumps(cal, indent=0), encoding="utf-8")
    print(f"wrote {path}")


# ---------------------------------------------------------------- predict (end of phase 1)

def registered_m(oos=OOS):
    """M of each pool as registered in queue 26 (predictions.json), after checking the sets file is unchanged."""
    q26 = json.loads((oos / "predictions.json").read_text(encoding="utf-8"))
    if sha256(oos / f"sets_{MODEL}.jsonl") != q26["sets_sha256"]:
        raise SystemExit("the queue-26 sets file differs from the one its predictions were made on")
    return {p: q26["pools"][p]["M"] for p, _ in POOLS}, q26["sets_sha256"]


def judge_status(out=OUT):
    """tag -> ('kept', calibration path) or ('dropped', reason); refuses a judge with neither file."""
    st = {}
    for j in JUDGES:
        drop, cal = out / f"dropped_{j}.txt", out / f"calibration_{j}.json"
        if drop.exists():
            st[j] = ("dropped", drop.read_text(encoding="utf-8").strip())
        elif cal.exists():
            st[j] = ("kept", cal)
        else:
            raise SystemExit(f"{j}: neither {cal.name} nor {drop.name}")
    return st


def load_cal(path):
    cal = json.loads(Path(path).read_text(encoding="utf-8"))
    j = cal["judge"]
    if j in FROZEN and table_mismatches(cal["selectors"], FROZEN[j]):
        raise SystemExit(f"{path} does not match the frozen table")
    return cal


def make_predictions(cals, M_by_pool):
    """cals: tag -> calibration (with draws). Returns per-judge cells, two-pool mean of the duel prediction, top/bottom."""
    res = {}
    for j, cal in cals.items():
        pr = predictions_from(cal, M_by_pool)
        res[j] = dict(pools=pr, G_bar=float(np.mean([pr[p]["cells"][DUEL]["gain_hat"] for p, _ in POOLS])))
    order = sorted(res, key=lambda j: res[j]["G_bar"])
    top, bottom = order[-1], order[0]
    gap = res[top]["G_bar"] - res[bottom]["G_bar"]
    return res, dict(top=top, bottom=bottom, gap=gap, applies=bool(len(res) >= 2 and gap >= MIN_C_GAP))


def predict(args):
    st = judge_status(args.out_dir)
    M, sets_sha = registered_m(args.oos_dir)
    cals = {j: load_cal(v) for j, (kind, v) in st.items() if kind == "kept"}
    if len(cals) < 2:
        raise SystemExit(f"fewer than two judges kept: {st}")
    pred, c = make_predictions(cals, M)
    res = dict(registered_plan="out/judges/judges_plan.md", oos_sets_sha256=sets_sha, M_by_pool=M,
               dropped={j: v for j, (kind, v) in st.items() if kind == "dropped"},
               calibration_sha256={j: sha256(v) for j, (kind, v) in st.items() if kind == "kept"},
               prefill={j: cals[j]["prefill"] for j in cals}, judges=pred, c=c,
               J1={j: cals[j]["J1"] for j in cals if "J1" in cals[j]})
    text = json.dumps(res, indent=1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "predictions.json").write_text(text, encoding="utf-8")
    L = ["# 队列 29 · 登记的预测（第一阶段结束，新题池上任何调用之前）", "",
         "由 `judges_analyze.py predict` 生成，按 `out/judges/judges_plan.md`。Δ̂ = (1 − M) r̂ − M d̂（百分点），"
         "r̂、d̂ 来自各判官的 `calibration_<判官>.json`（E1，N ∈ {4, 8}），M 为队列 26 登记的值。"
         "区间只计 E1 的不确定性；确定格：ρ 落在 r̂/d̂ 的 95% 区间之外。", "",
         "| 池 | M | ρ |", "|---|---:|---:|"]
    for p, lab in POOLS:
        L.append(f"| {lab} | {100 * M[p]:.1f} | {M[p] / (1 - M[p]):.2f} |")
    if res["dropped"]:
        L += ["", "去掉的判官：" + "；".join(f"{j}（{v}）" for j, v in res["dropped"].items()) + "。"]
    L += ["", "## E1 校准与 J1", "",
          "| 判官 | 预填 | 集合 | 对决 r̂/d̂ [95%] | 单次 d̂ | 对决 d̂ | J1：对决 − 多数 [98.33%] | 对决中正确胜出的平均概率 | 单次选第 1 位 |",
          "|---|---|---:|---|---:|---:|---|---:|---:|"]
    for j, cal in cals.items():
        v, o = cal["selectors"][DUEL], cal["selectors"][ONE]
        j1 = cal.get("J1")
        j1s = (f"{j1['gain']:+.1f} [{j1['ci_j1'][0]:+.1f}, {j1['ci_j1'][1]:+.1f}] {'通过' if j1['ok'] else '未通过'}"
               if j1 else "—（旧判官）")
        rd = cal["readout"]
        L.append(f"| {j} | {cal['prefill']} | {cal['n_sets']} | {v['ratio']:.2f} [{v['ratio_ci'][0]:.2f}, "
                 f"{v['ratio_ci'][1]:.2f}] | {o['d']:.3f} | {v['d']:.3f} | {j1s} | {rd['duel_p_correct']:.3f} | "
                 f"{100 * rd['first_slot']:.1f}% |")
    L += ["", "## 对决后验的预测", "",
          "| 判官 | " + " | ".join(f"Δ̂ {lab} [E1 95%] | 确定格" for _, lab in POOLS) + " | 两池平均 Ḡ |",
          "|---|" + "---|---|" * len(POOLS) + "---:|"]
    for j in cals:
        row = f"| {j} | "
        for p, _ in POOLS:
            cl = pred[j]["pools"][p]["cells"][DUEL]
            row += (f"{cl['gain_hat']:+.1f} [{cl['gain_hat_ci_e1'][0]:+.1f}, {cl['gain_hat_ci_e1'][1]:+.1f}] | "
                    f"{cl['decisive'] or '否'} | ")
        L.append(row + f"{pred[j]['G_bar']:+.1f} |")
    L += ["", f"(c)：预测最高 {c['top']}，最低 {c['bottom']}，预测差 {c['gap']:+.1f} pp → "
          f"{'进入判定' if c['applies'] else f'小于 {MIN_C_GAP:.0f} pp，只报告'}。", "",
          "## 其他选择器的预测（只描述）", "",
          "| 判官 | 选择器 | " + " | ".join(f"Δ̂ {lab} | 确定格" for _, lab in POOLS) + " |",
          "|---|---|" + "---:|---|" * len(POOLS)]
    for j in cals:
        for k in NAMES[:-1]:
            L.append(f"| {j} | {k} | " + " | ".join(
                f"{pred[j]['pools'][p]['cells'][k]['gain_hat']:+.1f} | {pred[j]['pools'][p]['cells'][k]['decisive'] or '否'}"
                for p, _ in POOLS) + " |")
    L += ["", f"队列 26 sets 文件 sha256 = `{sets_sha}`。", ""]
    (args.out_dir / "predictions.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"predictions.json sha256 = {hashlib.sha256(text.encode('utf-8')).hexdigest()}")


# ---------------------------------------------------------------- analyze (phase 2)

def analyze_core(judges, sets, c_spec):
    """judges: tag -> dict(cal (with draws), cells: pool -> selector -> registered cell, direct, duels paths).
    Returns the registered tests, the cells and descriptive statistics. One bootstrap stream for all judges."""
    pids = {p: sorted({s["pid"] for s in sets.values() if s["source"] == p}) for p, _ in POOLS}
    sizes = [len(pids[p]) for p, _ in POOLS]
    data = {}
    for j, v in judges.items():
        calls, duels = B.load_calls(v["direct"]), E6.load_duels(v["duels"])
        recs, left = per_set(sets, calls, duels)
        pools = {p: Pool([r for r in recs.values() if r["pool"] == p], pids[p]) for p, _ in POOLS}
        point = {p: O.stats(*pools[p].sums()) for p, _ in POOLS}
        pooled = O.stats(*O.merge(*(pools[p].sums() for p, _ in POOLS)))
        data[j] = dict(pools=pools, point=point, pooled=pooled, left=left, recs=recs,
                       readout=describe_calls(calls, duels, sorted(recs)),
                       pred_now=predictions_from(v["cal"], {p: point[p]["M"] for p, _ in POOLS}))
    bt = collections.defaultdict(list)
    for b, idxs in enumerate(O.boot_indices(sizes)):
        pooled_duel = {}
        for j, v in judges.items():
            parts = {p: data[j]["pools"][p].sums(ix) for (p, _), ix in zip(POOLS, idxs)}
            st = {p: O.stats(*parts[p]) for p, _ in POOLS}
            pst = O.stats(*O.merge(*parts.values()))
            for k in NAMES:
                rb, db = v["cal"]["draws"][k]["r"][b], v["cal"]["draws"][k]["d"][b]
                for p, _ in POOLS:
                    bt[j, p, k, "gain"].append(st[p][k]["gain"])
                    bt[j, p, k, "r"].append(st[p][k]["r"])
                    bt[j, p, k, "d"].append(st[p][k]["d"])
                    bt[j, p, k, "D"].append(st[p][k]["gain"] - O.gain_hat(st[p]["M"], rb, db))
                bt[j, "pooled", k, "gain"].append(pst[k]["gain"])
            bt[j, "pooled", "d_duel-d_one"].append(pst[DUEL]["d"] - pst[ONE]["d"])
            pooled_duel[j] = pst[DUEL]["gain"]
        if c_spec and c_spec["top"] in judges and c_spec["bottom"] in judges:
            bt["c"].append(pooled_duel[c_spec["top"]] - pooled_duel[c_spec["bottom"]])
    C = {key: O.ci(v) for key, v in bt.items()}

    cells = []
    for j, v in judges.items():
        for p, _ in POOLS:
            for k in NAMES:
                reg = v["cells"][p][k]
                obs = data[j]["point"][p][k]["gain"]
                g_now = data[j]["pred_now"][p]["cells"][k]["gain_hat"]
                lo, hi = C[j, p, k, "gain"]
                dec = reg["decisive"]
                cells.append(dict(judge=j, pool=p, selector=k, gain=obs, gain_ci=C[j, p, k, "gain"], gain_hat=g_now,
                                  gain_hat_registered=reg["gain_hat"], D=obs - g_now, D_ci=C[j, p, k, "D"],
                                  decisive=dec,
                                  wrong_ci=bool(dec) and ((dec == "+" and hi < 0) or (dec == "-" and lo > 0)),
                                  wrong_point=bool(dec) and ((dec == "+" and obs <= 0) or (dec == "-" and obs >= 0)),
                                  consistent=bool(C[j, p, k, "D"][0] <= 0 <= C[j, p, k, "D"][1])))
    duel_cells = [c for c in cells if c["selector"] == DUEL]
    n_dec = sum(bool(c["decisive"]) for c in duel_cells)
    wrong_ci = sum(c["wrong_ci"] for c in duel_cells)
    wrong_pt = sum(c["wrong_point"] for c in duel_cells)
    n_cons = sum(c["consistent"] for c in duel_cells)
    need = math.ceil(0.8 * len(duel_cells) - 1e-9)
    a = dict(ok=wrong_ci == 0 and wrong_pt <= 1, decisive=n_dec, wrong_point=wrong_pt, wrong_ci=wrong_ci)
    b = dict(ok=n_cons >= need, consistent=n_cons, cells=len(duel_cells), need=need)
    if c_spec and c_spec["applies"]:
        est = data[c_spec["top"]]["pooled"][DUEL]["gain"] - data[c_spec["bottom"]]["pooled"][DUEL]["gain"]
        c = dict(applies=True, ok=bool(C["c"][0] > 0), est=est, ci=C["c"], top=c_spec["top"], bottom=c_spec["bottom"],
                 gap_hat=c_spec["gap"])
    else:
        c = dict(applies=False, ok=None, top=c_spec and c_spec["top"], bottom=c_spec and c_spec["bottom"],
                 gap_hat=c_spec and c_spec["gap"])
        if "c" in C:
            c.update(est=data[c_spec["top"]]["pooled"][DUEL]["gain"] - data[c_spec["bottom"]]["pooled"][DUEL]["gain"],
                     ci=C["c"])
    verdict = "PASS" if a["ok"] and b["ok"] and (c["ok"] if c["applies"] else True) else "FAIL"
    rep = {}
    for j in judges:
        dec_plus = any(c_["decisive"] == "+" for c_ in duel_cells if c_["judge"] == j)
        rep[j] = dict(d=dict(applies=dec_plus, est=data[j]["pooled"][DUEL]["gain"], ci=C[j, "pooled", DUEL, "gain"],
                             ok=bool(C[j, "pooled", DUEL, "gain"][0] > 0) if dec_plus else None),
                      e=dict(est=data[j]["pooled"][DUEL]["d"] - data[j]["pooled"][ONE]["d"],
                             ci=C[j, "pooled", "d_duel-d_one"], ok=bool(C[j, "pooled", "d_duel-d_one"][1] < 0)))
    return dict(verdict=verdict, a=a, b=b, c=c, replications=rep, cells=cells, data=data, C=C)


def verdict_line(res):
    a, b, c = res["a"], res["b"], res["c"]
    cs = (f"{'pass' if c['ok'] else 'fail'}({c['top']} - {c['bottom']} = {c['est']:+.1f}, CI {c['ci'][0]:+.1f}..{c['ci'][1]:+.1f})"
          if c["applies"] else f"n/a(predicted gap {c['gap_hat']:+.1f} < {MIN_C_GAP:.0f})")
    return (f"JUDGES {res['verdict']} a={'pass' if a['ok'] else 'fail'}({a['decisive']} decisive, {a['wrong_point']} wrong sign, "
            f"{a['wrong_ci']} wrong CI) b={'pass' if b['ok'] else 'fail'}({b['consistent']}/{b['cells']} consistent, need {b['need']}) "
            f"c={cs}")


def analyze(args):
    pred = json.loads((args.out_dir / "predictions.json").read_text(encoding="utf-8"))
    sets_path = args.oos_dir / f"sets_{MODEL}.jsonl"
    if sha256(sets_path) != pred["oos_sets_sha256"]:
        raise SystemExit("the sets file changed after the predictions were written")
    judges = {}
    for j in pred["judges"]:
        cpath = args.out_dir / f"calibration_{j}.json"
        if sha256(cpath) != pred["calibration_sha256"][j]:
            raise SystemExit(f"{cpath.name} changed after the predictions were written")
        cal = load_cal(cpath)
        again = predictions_from(cal, pred["M_by_pool"])
        for p, _ in POOLS:
            for k in NAMES:
                assert abs(again[p]["cells"][k]["gain_hat"] - pred["judges"][j]["pools"][p]["cells"][k]["gain_hat"]) < 1e-9
        fd, fu = oos_files(j, args.out_dir, args.oos_dir)
        judges[j] = dict(cal=cal, cells={p: pred["judges"][j]["pools"][p]["cells"] for p, _ in POOLS}, direct=fd, duels=fu)
    sets = {s["set_id"]: s for s in B.load(sets_path)}
    res = analyze_core(judges, sets, pred["c"])
    line = verdict_line(res)
    D, C = res["data"], res["C"]
    L = ["# 队列 29 · 对决后验在新判官上的推广 · 新题池上的检验", "",
         "由 `judges_analyze.py analyze` 生成，按登记的计划 `out/judges/judges_plan.md`；预测见 `predictions.md`（第一阶段推送）。"
         "区间：池内按题整群重采样 5,000 次（seed 0），各判官共用同一组重采样；D 的区间同时取该判官 E1 校准的一组 (r, d)。", "",
         f"**{line}**", ""]
    if pred["dropped"]:
        L += ["去掉的判官：" + "；".join(f"{j}（{v}）" for j, v in pred["dropped"].items()) + "。", ""]
    L += ["## 对决后验：预测与观测（判定只看这些格子）", "",
          "| 判官 | 池 | 确定格 | 预测 Δ̂ | 观测 Δ [95%] | D [95%] | 区间含 0 |", "|---|---|---|---:|---|---|---|"]
    for c in res["cells"]:
        if c["selector"] != DUEL:
            continue
        L.append(f"| {c['judge']} | {dict(POOLS)[c['pool']]} | {c['decisive'] or '否'} | {c['gain_hat']:+.1f} | "
                 f"{c['gain']:+.1f} [{c['gain_ci'][0]:+.1f}, {c['gain_ci'][1]:+.1f}] | {c['D']:+.1f} "
                 f"[{c['D_ci'][0]:+.1f}, {c['D_ci'][1]:+.1f}] | {'是' if c['consistent'] else '否'} |")
    L += ["", "## 复现检验（不进入判定）", "",
          "| 判官 | (d) 两池合并：对决 − 多数 [95%] | (e) d_对决 − d_单次 [95%] |", "|---|---|---|"]
    for j, r in res["replications"].items():
        d_ = r["d"]
        ds = (f"{d_['est']:+.1f} [{d_['ci'][0]:+.1f}, {d_['ci'][1]:+.1f}] → {'通过' if d_['ok'] else '未通过'}"
              if d_["applies"] else f"{d_['est']:+.1f} [{d_['ci'][0]:+.1f}, {d_['ci'][1]:+.1f}]（无确定正格，不检验）")
        e_ = r["e"]
        L.append(f"| {j} | {ds} | {e_['est']:+.3f} [{e_['ci'][0]:+.3f}, {e_['ci'][1]:+.3f}] → "
                 f"{'通过' if e_['ok'] else '未通过'} |")
    L += ["", "## 其他选择器（只描述）", "",
          "| 判官 | 池 | 选择器 | 预测 Δ̂ | 观测 Δ [95%] | D [95%] |", "|---|---|---|---:|---|---|"]
    for c in res["cells"]:
        if c["selector"] == DUEL:
            continue
        L.append(f"| {c['judge']} | {dict(POOLS)[c['pool']]} | {c['selector']} | {c['gain_hat']:+.1f} | {c['gain']:+.1f} "
                 f"[{c['gain_ci'][0]:+.1f}, {c['gain_ci'][1]:+.1f}] | {c['D']:+.1f} [{c['D_ci'][0]:+.1f}, {c['D_ci'][1]:+.1f}] |")
    L += ["", "## 观测的 r、d 与 E1 校准", "",
          "| 判官 | 选择器 | E1 r | E1 d | " + " | ".join(f"{lab} r | {lab} d" for _, lab in POOLS) + " |",
          "|---|---|---:|---:|" + "---:|---:|" * len(POOLS)]
    for j, v in judges.items():
        for k in NAMES:
            cv = v["cal"]["selectors"][k]
            L.append(f"| {j} | {k} | {cv['r']:.3f} | {cv['d']:.3f} | " + " | ".join(
                f"{D[j]['point'][p][k]['r']:.3f} | {D[j]['point'][p][k]['d']:.3f}" for p, _ in POOLS) + " |")
    L += ["", "## 读出与覆盖", "",
          "| 判官 | 预填 | 分析的集合 | 未覆盖 | 单次选第 1 位 | 编号概率质量 | 对决概率质量 | 对决中正确胜出的平均概率 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for j, v in judges.items():
        rd = D[j]["readout"]
        L.append(f"| {j} | {v['cal']['prefill']} | {len(D[j]['recs'])} | {len(D[j]['left'])} | {100 * rd['first_slot']:.1f}% | "
                 f"{rd['label_mass']:.3f} | {rd['duel_mass']:.3f} | {rd['duel_p_correct']:.3f} |")
    q26 = args.oos_dir / "oos_results.json"
    if q26.exists():
        qc = [c for c in json.loads(q26.read_text(encoding="utf-8"))["cells"] if c["selector"] == DUEL]
        L += ["", "参照（队列 26，Qwen3-8B，已观测，不计入判定）：" + "；".join(
            f"{dict(POOLS)[c['pool']]} 预测 {c['gain_hat']:+.1f}、观测 {c['gain']:+.1f}、D {c['D']:+.1f}" for c in qc) + "。"]
    L.append("")
    text = "\n".join(L)
    (args.out_dir / "report_judges.md").write_text(text, encoding="utf-8")
    out = dict(verdict=res["verdict"], line=line, a=res["a"], b=res["b"], c=res["c"], replications=res["replications"],
               cells=res["cells"], left_out={j: D[j]["left"] for j in judges})
    (args.out_dir / "judges_results.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(text)
    print(line)


# ---------------------------------------------------------------- queue checks (coverage and label mass only)

def check(args):
    rows = B.load(args.inp)
    read = [r for r in rows if r.get("p") is not None]
    mass = float(np.mean([r.get("p_mass", 1.0) for r in read])) if read else float("nan")
    if args.smoke:
        ok = len(rows) >= args.smoke and len(read) == len(rows) and mass >= 0.9
        print(f"{args.kind} smoke: {len(rows)} calls, {len(read)} read, mean label mass {mass:.3f}")
        if not ok:
            raise SystemExit(f"check failed: {args.kind} smoke {args.inp}")
        return
    e1 = args.kind.startswith("e1")
    sets = list(e1_sets(args.e1_data).values()) if e1 else B.load(args.oos_dir / f"sets_{MODEL}.jsonl")
    if args.kind.endswith("duels"):
        from e6_run import duel_calls
        probs = HERE / "data" / ("problems.json" if e1 else "oos_problems.json")
        graded = (HERE / "out" / f"graded_{MODEL}.jsonl") if e1 else (args.oos_dir / f"graded_{MODEL}.jsonl")
        problems = {p["pid"]: p["problem"] for p in json.loads(probs.read_text(encoding="utf-8"))}
        cands = {(r["pid"], r["k"]): "" for r in B.load(graded)}
        want = {c["request_id"] for c in duel_calls(sets, problems, cands)}
        got = [r["request_id"] for r in rows]
        ok = len(got) == len(set(got)) and set(got) == want and len(read) == len(rows) and mass >= 0.9
        print(f"{args.kind}: {len(set(got) & want)} of {len(want)} duels, {len(rows)} rows, {len(read)} read, "
              f"mean label mass {mass:.3f}")
    else:
        want = {(s["set_id"], o) for s in sets for o in ("r0", "r1", "r2")}
        got = collections.Counter((r["set_id"], r["order_name"]) for r in read)
        cover = len(set(got) & want) / len(want)
        full = np.mean([all((s["set_id"], o) in got for o in ("r0", "r1", "r2")) for s in sets])
        ok = (not got or max(got.values()) == 1) and set(got) <= want and cover >= 0.95 and full >= 0.98 and mass >= 0.9
        print(f"{args.kind}: {len(set(got) & want)} of {len(want)} calls read ({100 * cover:.1f}%), "
              f"{100 * full:.1f}% of sets with all three orders, mean label mass {mass:.3f}")
    if not ok:
        raise SystemExit(f"check failed: {args.kind} {args.inp}")


# ---------------------------------------------------------------- prompt check (tokenizer only, before any GPU call)

def prompt_check(args):
    """Render one E1 listwise prompt and one duel prompt the way e1_run.py / e6_run.py do for this judge and check
    that the special tokens the tokenizer adds (as vLLM does for a text prompt) do not double the template's own,
    that the prompt ends in the prefill, and that it reads as the template's own rendering of a reply that starts
    with the prefill (GLM-4-0414 puts a newline after '<|assistant|>')."""
    from transformers import AutoTokenizer
    from common import PREFILL, build_chat, build_user_content, vllm_prompt
    from e6_run import duel_calls
    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    sets = sorted(e1_sets(args.e1_data).values(), key=lambda s: s["set_id"])
    s = next(x for x in sets if x["N"] == 4)
    problems = {p["pid"]: p["problem"] for p in json.loads((HERE / "data" / "problems.json").read_text(encoding="utf-8"))}
    cands = {(r["pid"], r["k"]): r["text"] for r in B.load(HERE / "out" / f"graded_{MODEL}.jsonl") if r["pid"] == s["pid"]}
    listwise, _ = build_user_content(problems[s["pid"]], [cands[(s["pid"], k)] for k in s["orders"]["r0"]], "A")
    duel = duel_calls([s], problems, cands)[0]["content"]
    ok = True
    for name, content in (("listwise", listwise), ("duel", duel)):
        text = build_chat(tok, content, enable_thinking=False, prefill=PREFILL[args.prefill])
        prompt = vllm_prompt(tok, text)
        with_sp = tok(prompt).input_ids
        without = tok(prompt, add_special_tokens=False).input_ids
        added = len(with_sp) - len(without)
        doubled = added > 0 and with_sp[:added] == without[:added]
        ends = prompt.endswith(PREFILL[args.prefill])
        # the prompt must read as the template renders a reply that starts with the prefill (some templates trim it)
        ref = tok.apply_chat_template([{"role": "user", "content": content},
                                       {"role": "assistant", "content": PREFILL[args.prefill]}],
                                      tokenize=False, enable_thinking=False)
        as_reply = ref.startswith(text.rstrip(" "))
        print(f"{name}: {len(with_sp)} tokens, {added} added by the tokenizer, doubled={doubled}, "
              f"ends in prefill={ends}, reads as the template's reply={as_reply}")
        print(f"  head {tok.convert_ids_to_tokens(with_sp[:8])}")
        print(f"  tail {tok.convert_ids_to_tokens(with_sp[-8:])}")
        ok = ok and not doubled and ends and as_reply
    if not ok:
        raise SystemExit(f"prompt check failed for {args.model_dir}")


# ---------------------------------------------------------------- selftest

def selftest(args):
    from e6_run import representatives
    sets = e1_sets(args.e1_data)
    assert len(sets) == 263 and len({s["pid"] for s in sets.values()}) == 157
    assert sum(len(representatives(s)) * (len(representatives(s)) - 1) for s in sets.values()) == 1780
    assert 3 * len(sets) == 789
    assert abs(J1_LEVEL - (1 - 0.05 / 3)) < 1e-12 and NEW_JUDGES == ("qwen3-32b", "gemma-3-12b", "glm-4-9b")

    # 1) the queue-26 calibration of Qwen3-8B, the four selectors, digit for digit
    cal8, dr8 = calibrate_judge(MODEL, args.e1_data)
    assert not table_mismatches(cal8["selectors"], {k: O.REGISTERED[k] for k in NAMES})
    cal8["draws"] = dr8
    # 2) the frozen Llama table and the Llama predictions printed in the plan
    calL, drL = calibrate_judge("llama-3.1-8b", args.e1_data)
    assert not table_mismatches(calL["selectors"], FROZEN["llama-3.1-8b"]), table_mismatches(calL["selectors"], FROZEN["llama-3.1-8b"])
    calL["draws"] = drL
    M, _ = registered_m(args.oos_dir)
    prL = predictions_from(calL, M)
    for p, (g, lo, hi, dec) in FROZEN_PRED["llama-3.1-8b"].items():
        cl = prL[p]["cells"][DUEL]
        assert (f"{cl['gain_hat']:+.1f}", f"{cl['gain_hat_ci_e1'][0]:+.1f}", f"{cl['gain_hat_ci_e1'][1]:+.1f}",
                cl["decisive"]) == (g, lo, hi, dec), (p, cl)
    # 3) analyze_core reproduces queue 26 for Qwen3-8B (direct selectors), with predictions at the registered M
    oos_sets = {s["set_id"]: s for s in B.load(args.oos_dir / f"sets_{MODEL}.jsonl")}
    pr8 = predictions_from(cal8, M)
    fd, fu = oos_files(MODEL, oos=args.oos_dir)
    one = {MODEL: dict(cal=cal8, cells={p: pr8[p]["cells"] for p, _ in POOLS}, direct=fd, duels=fu)}
    res = analyze_core(one, oos_sets, None)
    q26 = {(c["pool"], c["selector"]): c for c in json.loads((args.oos_dir / "oos_results.json").read_text(encoding="utf-8"))["cells"]}
    for c in res["cells"]:
        ref = q26[c["pool"], c["selector"]]
        for key in ("gain", "gain_hat", "gain_hat_registered", "D"):
            assert abs(c[key] - ref[key]) < 1e-9, (c["pool"], c["selector"], key, c[key], ref[key])
        for key in ("gain_ci", "D_ci"):
            assert np.allclose(c[key], ref[key], atol=1e-6), (c["pool"], c["selector"], key, c[key], ref[key])
        assert c["decisive"] == ref["decisive"] and c["consistent"] == ref["consistent"]
    assert not res["data"][MODEL]["left"]
    # 4) on the calibration data the prediction equals the observation
    fd8, fu8 = e1_files(MODEL, args.e1_data)
    recs8, _ = per_set(sets, B.load_calls(fd8), E6.load_duels(fu8))
    st = O.stats(*Pool(list(recs8.values())).sums())
    idp = predictions_from(cal8, {"e1": st["M"]})["e1"]["cells"]
    for k in NAMES:
        assert abs(idp[k]["gain_hat"] - st[k]["gain"]) < 1e-9, k
    # 5) (c) pairing: the same judge under two tags differs by exactly 0 in every draw
    two = {"x": one[MODEL], "y": one[MODEL]}
    r2 = analyze_core(two, oos_sets, dict(top="x", bottom="y", gap=5.0, applies=True))
    assert r2["c"]["est"] == 0 and r2["c"]["ci"] == (0.0, 0.0) and r2["c"]["ok"] is False
    assert r2["b"]["need"] == 4 and r2["b"]["cells"] == 4
    # 6) predict: judge status, drop files, top/bottom
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        try:
            judge_status(td)
            raise AssertionError("judge_status accepted a missing judge")
        except SystemExit:
            pass
        for j in JUDGES:
            (td / f"dropped_{j}.txt").write_text("test", encoding="utf-8")
        assert all(k == "dropped" for k, _ in judge_status(td).values())
        cal8w = dict(cal8, judge="llama-3.1-8b", draws={k: {q: list(v) for q, v in d.items()} for k, d in dr8.items()})
        (td / "dropped_llama-3.1-8b.txt").unlink()
        (td / "calibration_llama-3.1-8b.json").write_text(json.dumps(cal8w), encoding="utf-8")
        try:
            load_cal(td / "calibration_llama-3.1-8b.json")
            raise AssertionError("load_cal accepted a calibration that is not the frozen Llama table")
        except SystemExit:
            pass
    pred, c = make_predictions({MODEL: cal8, "llama-3.1-8b": calL}, M)
    assert c["top"] == MODEL and c["bottom"] == "llama-3.1-8b" and c["applies"]
    assert abs(pred["llama-3.1-8b"]["G_bar"] - np.mean([prL[p]["cells"][DUEL]["gain_hat"] for p, _ in POOLS])) < 1e-12
    print(f"selftest ok: queue-26 calibration and cells reproduced, Llama table and predictions reproduced "
          f"(G_bar qwen3-8b {pred[MODEL]['G_bar']:+.1f}, llama {pred['llama-3.1-8b']['G_bar']:+.1f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {}
    for name in ("calibrate", "predict", "analyze", "check", "prompt-check", "selftest"):
        p = sub.add_parser(name)
        p.add_argument("--e1-data", type=Path, default=HERE / "out", help="directory with e1_sets/e1_direct_qwen3-8b.jsonl")
        p.add_argument("--oos-dir", type=Path, default=OOS, help="queue-26 directory (sets, predictions, Qwen3-8B files)")
        p.add_argument("--out-dir", type=Path, default=OUT)
        cmds[name] = p
    cmds["calibrate"].add_argument("--judge", required=True, choices=list(JUDGES) + [MODEL])
    cmds["check"].add_argument("--kind", choices=["e1-direct", "e1-duels", "oos-direct", "oos-duels"], required=True)
    cmds["check"].add_argument("--inp", type=Path, required=True)
    cmds["check"].add_argument("--smoke", type=int, default=0, help="smoke check: at least this many calls, all read")
    cmds["prompt-check"].add_argument("--model-dir", type=Path, required=True)
    cmds["prompt-check"].add_argument("--prefill", choices=["A", "A-nospace"], default="A")
    args = ap.parse_args()
    dict(calibrate=calibrate, predict=predict, analyze=analyze, check=check, selftest=selftest,
         **{"prompt-check": prompt_check})[args.cmd](args)


if __name__ == "__main__":
    main()
