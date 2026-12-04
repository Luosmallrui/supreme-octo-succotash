"""Queue 27 analysis (plan: out/anchor/anchor_plan.md). Registered tests M1-M3 (masks), S1-S2 (block-1 swap) and the
supporting probe P1; the verdict line decides the paper's thesis.

  python anchor_analyze.py mask --input out/anchor/mask_qwen3-8b.jsonl --e4 out/e4_mask_position/e4_qwen3-8b.jsonl \
      --gate 0.98 --json out/anchor/mask_qwen3-8b.json --output out/anchor/report_mask_qwen3-8b.md
  python anchor_analyze.py swap --sets out/anchor/swap_sets_qwen3-8b.jsonl --input out/anchor/swap_qwen3-8b.jsonl \
      --feats out/anchor/feats_qwen3-8b --json out/anchor/swap_qwen3-8b.json --output out/anchor/report_swap_qwen3-8b.md
  python anchor_analyze.py verdict --primary qwen3-8b --results qwen3-8b=out/anchor/mask_qwen3-8b.json,out/anchor/swap_qwen3-8b.json \
      llama=... --output out/anchor/report_anchor.md
  python anchor_analyze.py selftest      # synthetic data with known effects
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

CONDS = ["causal", "isolated", "anchor_only", "no_anchor", "no_second"]
NAMES = {"causal": "标准（因果）", "isolated": "隔离候选块", "anchor_only": "只看锚点（anchor-only）",
         "no_anchor": "不看锚点（no-anchor）", "no_second": "不看第 2 块（对照）"}
B_MAIN, B_PROBE, SEED = 5000, 2000, 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def boot(pids, X, B=B_MAIN, seed=SEED):
    """Cluster bootstrap of row means: point estimate [d] and B replicate means [B, d] (problems resampled)."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    up, inv = np.unique(np.asarray(pids), return_inverse=True)
    S = np.zeros((len(up), X.shape[1]))
    C = np.zeros(len(up))
    np.add.at(S, inv, X)
    np.add.at(C, inv, 1)
    rng = np.random.default_rng(seed)
    reps = np.empty((B, X.shape[1]))
    for b in range(B):
        i = rng.integers(0, len(up), len(up))
        reps[b] = S[i].sum(0) / C[i].sum()
    return S.sum(0) / C.sum(), reps


def ci(reps):
    return np.percentile(reps, 2.5, axis=0), np.percentile(reps, 97.5, axis=0)


def stat(est, reps, scale=1.0):
    lo, hi = ci(reps)
    return dict(est=float(est) * scale, lo=float(lo) * scale, hi=float(hi) * scale)


def fmt(d, nd=1, sign=True):
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(d['est'])} [{f.format(d['lo'])}, {f.format(d['hi'])}]"


# ---------------------------------------------------------------------------
# Part M: masks on the E2 layouts
# ---------------------------------------------------------------------------

def mask_blocks(rows):
    blocks = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        key = (r["stratum"], r["pid"], r["set_id"], r["probe_slot"], r["a"], r["b"])
        cell = (r["a_first"], r["a_label1"])
        if cell in blocks[r["mask"]][key]:
            raise ValueError(f"duplicate {r['request_id']} {r['mask']}")
        blocks[r["mask"]][key][cell] = r
    return blocks


def block_vec(cells):
    """[slot effect on choosing A, slot effect on P(A), log-odds A vs B, choose A - choose B, slot-1 share,
    slot-2 share] for one complete 2x2 block (pp or log units)."""
    if len(cells) != 4:
        return None
    out = np.zeros((2, 2, 6))
    for (first, lab1), r in cells.items():
        la = r["labels"][r["order"].index(r["a"])]
        lb = r["labels"][r["order"].index(r["b"])]
        pa, pb = max(r["p_label"][la - 1], 1e-9), max(r["p_label"][lb - 1], 1e-9)
        out[int(first), int(lab1)] = [r["choice_candidate"] == r["a"], pa, np.log(pa) - np.log(pb),
                                      (r["choice_candidate"] == r["a"]) - (r["choice_candidate"] == r["b"]),
                                      r["choice_slot"] == 1, r["choice_slot"] == 2]
    slot = out[1].mean(0) - out[0].mean(0)
    mean = out.mean((0, 1))
    return np.array([100 * slot[0], 100 * slot[1], mean[2], 100 * mean[3], 100 * mean[4], 100 * mean[5]])


METRIC_NAMES = ["首位效应 · 选择 A (pp)", "首位效应 · P(A) (pp)", "判别力 D = log P(A) − log P(B)",
                "选 A − 选 B (pp)", "选第 1 位 (%)", "选第 2 位 (%)"]


def analyze_mask(rows, e4_rows, gate, n_expect=None):
    conds = [c for c in CONDS if any(r["mask"] == c for r in rows)]
    if conds != CONDS:
        raise ValueError(f"mask run lacks conditions: has {conds}")
    seen = defaultdict(int)
    for r in rows:
        seen[r["request_id"], r["mask"]] += 1
    ids = {k[0] for k in seen}
    complete = max(seen.values()) == 1 and len(seen) == len(CONDS) * len(ids) and (n_expect is None or len(ids) == n_expect)
    # G2: the re-run causal and isolated conditions reproduce the stored E4 choices
    stored = {(r["request_id"], r["mask"]): r["choice_label"] for r in e4_rows if r["pos"] == "seq"}
    agree = {}
    for c in ("causal", "isolated"):
        pairs = [(r["choice_label"], stored[r["request_id"], c]) for r in rows
                 if r["mask"] == c and (r["request_id"], c) in stored]
        agree[c] = (float(np.mean([a == b for a, b in pairs])) if pairs else float("nan"), len(pairs))
    g2 = all(n > 0 and a >= gate for a, n in agree.values())

    blocks = mask_blocks(rows)
    res = dict(n_prompts=len(ids), complete=complete, gate=gate, agree=agree, g2=g2, strata={})
    for stratum in ("one_correct_pair", "both_correct_pair"):
        keys = sorted(k for k in blocks["causal"] if k[0] == stratum
                      and all(block_vec(blocks[c].get(k, {})) is not None for c in CONDS))
        if not keys:
            continue
        X = np.array([np.concatenate([block_vec(blocks[c][k]) for c in CONDS]) for k in keys])   # [n, 5*6]
        est, reps = boot([k[1] for k in keys], X)
        idx = {(c, m): i * 6 + m for i, c in enumerate(CONDS) for m in range(6)}
        table = {c: [stat(est[idx[c, m]], reps[:, idx[c, m]]) for m in range(6)] for c in CONDS}
        diffs = {c: [stat(est[idx[c, m]] - est[idx["causal", m]], reps[:, idx[c, m]] - reps[:, idx["causal", m]])
                     for m in (0, 1, 2)] for c in CONDS[1:]}
        res["strata"][stratum] = dict(n_blocks=len(keys), table=table, diff_to_causal=diffs)
        if stratum != "one_correct_pair":
            continue
        S = lambda c: (est[idx[c, 0]], reps[:, idx[c, 0]])
        D = lambda c: (est[idx[c, 2]], reps[:, idx[c, 2]])
        (sc, sc_r), (sa, sa_r), (sn, sn_r), (ss, ss_r) = S("causal"), S("anchor_only"), S("no_anchor"), S("no_second")
        (dc, dc_r), (da, da_r) = D("causal"), D("anchor_only")
        t = dict(
            ret_S_anchor=stat(sa / sc, sa_r / sc_r), ret_D_anchor=stat(da / dc, da_r / dc_r),
            S_anchor=stat(sa, sa_r), D_anchor=stat(da, da_r),
            ret_S_noanchor=stat(sn / sc, sn_r / sc_r), drop_S_noanchor=stat(sc - sn, sc_r - sn_r),
            noSecond_minus_noAnchor=stat(ss - sn, ss_r - sn_r),
            ret_S_nosecond=stat(ss / sc, ss_r / sc_r))
        t["M1"] = bool(t["ret_S_anchor"]["est"] >= 0.5 and t["ret_D_anchor"]["est"] >= 0.5
                       and t["S_anchor"]["lo"] > 0 and t["D_anchor"]["lo"] > 0)
        t["M2"] = bool(t["ret_S_noanchor"]["est"] <= 0.5 and t["drop_S_noanchor"]["lo"] > 0)
        t["M3"] = bool(t["noSecond_minus_noAnchor"]["lo"] > 0)
        res["tests"] = t
    # slot shares over all selection rows (descriptive)
    shares = {}
    for c in CONDS:
        ch = [r["choice_slot"] for r in rows if r["mask"] == c]
        shares[c] = [round(100 * float(np.mean([x == s for x in ch])), 1) for s in range(1, 9)]
    res["slot_shares"] = shares
    return res


def report_mask(res, judge):
    L = [f"# 队列 27 · 部分 M：锚点掩码（{judge}）", "",
         "由 `anchor_analyze.py mask` 生成。E2 的 944 个位置 × 编号布局，direct 读出，顺序位置编号。"
         f"区间按题整群重采样 {B_MAIN} 次（seed {SEED}）。D 为四格平均的 log P(A) − log P(B)（A 对 B 错），"
         "位置与编号在 2×2 内抵消。", "",
         f"- 完整性：{res['n_prompts']} 个提示 × 5 个条件，{'完整' if res['complete'] else '**不完整**'}",
         "- G2 复现存档 E4 选择：" + "，".join(f"{c} {100 * a:.1f}%（{n} 行）" for c, (a, n) in res["agree"].items())
         + f"，门槛 {100 * res['gate']:.0f}% → {'通过' if res['g2'] else '**未通过**'}"]
    for stratum, s in res["strata"].items():
        L += ["", f"## {stratum}（{s['n_blocks']} 个区组）", "", "| 条件 | " + " | ".join(METRIC_NAMES) + " |",
              "|---|" + "---|" * len(METRIC_NAMES)]
        for c in CONDS:
            L.append(f"| {NAMES[c]} | " + " | ".join(fmt(d, 2 if m == 2 else 1, m not in (4, 5))
                                                     for m, d in enumerate(s["table"][c])) + " |")
        L += ["", "相对标准条件的配对差：", "", "| 条件 − 标准 | 首位 · 选择 A (pp) | 首位 · P(A) (pp) | D |", "|---|---|---|---|"]
        for c, ds in s["diff_to_causal"].items():
            L.append(f"| {NAMES[c]} | {fmt(ds[0])} | {fmt(ds[1])} | {fmt(ds[2], 2)} |")
    t = res.get("tests")
    if t:
        L += ["", "## 登记的检验（one_correct_pair）", "",
              f"- **M1 锚点足够**：anchor-only 保留首位效应 {fmt(t['ret_S_anchor'], 2, False)}、判别力 "
              f"{fmt(t['ret_D_anchor'], 2, False)}（均须 ≥ 0.5）；首位效应 {fmt(t['S_anchor'])}、D {fmt(t['D_anchor'], 2)}"
              f"（下界须 > 0）→ **{'通过' if t['M1'] else '未通过'}**",
              f"- **M2 锚点必要**：no-anchor 保留首位效应 {fmt(t['ret_S_noanchor'], 2, False)}（须 ≤ 0.5）；"
              f"标准 − no-anchor = {fmt(t['drop_S_noanchor'])}（下界须 > 0）→ **{'通过' if t['M2'] else '未通过'}**",
              f"- **M3 特异于第 1 块**：no-second − no-anchor = {fmt(t['noSecond_minus_noAnchor'])}（下界须 > 0）；"
              f"no-second 保留 {fmt(t['ret_S_nosecond'], 2, False)} → **{'通过' if t['M3'] else '未通过'}**"]
    L += ["", "## 各槽位被选比例（%，全部 944 行，槽位 1→8）", "", "| 条件 | 比例 |", "|---|---|"]
    for c, sh in res["slot_shares"].items():
        L.append(f"| {NAMES[c]} | {' '.join(f'{x:.0f}' for x in sh)} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Part S: block-1 swap; part P: probe
# ---------------------------------------------------------------------------

def swap_table(sets, rows):
    by = defaultdict(dict)
    for r in rows:
        by[r["set_id"]][r["slot"], r["variant"]] = r
    per, bad = [], []
    for s in sets:
        got = by.get(s["set_id"], {})
        if len(got) != 8 or len({r["ctx_hash"] for r in got.values()}) != 1:
            bad.append(s["set_id"])
            continue
        cls = [s["cls"][str(k)] for k in s["context"][1:]]
        ia = np.array([c == s["alpha"] for c in cls], float)
        ib = np.array([c == s["beta"] for c in cls], float)
        v = {}
        for slot in (1, 2):
            q = {}
            for var in ("a1", "a2", "b1", "b2"):
                p = np.array(got[slot, var]["p_label"], float)[2:]
                q[var] = p / p.sum()
            ma = {var: q[var] @ ia for var in q}
            mb = {var: q[var] @ ib for var in q}
            A = 0.5 * (((ma["a1"] + ma["a2"]) - (ma["b1"] + ma["b2"])) / 2 + ((mb["b1"] + mb["b2"]) - (mb["a1"] + mb["a2"])) / 2)
            tv = lambda x, y: 0.5 * np.abs(q[x] - q[y]).sum()
            Bsame = (tv("a1", "a2") + tv("b1", "b2")) / 2
            Cdiff = (tv("a1", "b1") + tv("a1", "b2") + tv("a2", "b1") + tv("a2", "b2")) / 4
            pp = np.mean([got[slot, var]["p_label"][slot - 1] for var in q])          # P(choose the probe)
            v[slot] = [100 * A, 100 * (Cdiff - Bsame), 100 * Cdiff, 100 * Bsame, 100 * pp]
        per.append((s["pid"], s["set_id"], v[1] + v[2]))
    return per, bad


def probe_auroc(sets, rows, feats_dir, n_outer=5, n_inner=3, Cs=(1e-4, 1e-3, 1e-2, 1e-1), seed=SEED):
    """Out-of-fold scores of a linear probe for 'this context block's answer class equals the probe's', separately
    for the probe in slot 1 and in slot 2 and per stored layer. Only context blocks of class alpha or beta are used, so
    every block appears with label 1 for two variants and label 0 for the other two."""
    from threadpoolctl import threadpool_limits
    threadpool_limits(int(os.environ.get("ANCHOR_THREADS", "8")))
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    sid = {s["set_id"]: s for s in sets}
    shards = {}
    data = defaultdict(lambda: ([], [], []))          # slot -> (X list [layers, d], y, pid)
    for r in rows:
        s = sid[r["set_id"]]
        if r["shard"] not in shards:
            shards[r["shard"]] = np.load(Path(feats_dir) / r["shard"])["feats"]
        F = shards[r["shard"]][r["shard_idx"]]       # [layers, 6, d]
        pc = s["cls"][str(s["probes"][r["variant"]])]
        for i, k in enumerate(s["context"][1:]):
            c = s["cls"][str(k)]
            if c in (s["alpha"], s["beta"]):
                data[r["slot"]][0].append(F[:, i])
                data[r["slot"]][1].append(int(c == pc))
                data[r["slot"]][2].append(s["pid"])
    layers = rows[0]["layers"]
    out = {"layers": layers, "n": {}, "oof": {}}
    for slot in (1, 2):
        X = np.stack(data[slot][0]).astype(np.float32)          # [n, layers, d]
        y = np.array(data[slot][1])
        g = np.array(data[slot][2])
        out["n"][slot] = int(len(y))
        oof = np.zeros((len(layers), len(y)))
        for li in range(len(layers)):
            for tr, te in GroupKFold(n_outer).split(X, y, g):
                sc = StandardScaler().fit(X[tr, li])
                inner = list(GroupKFold(n_inner).split(X[tr, li], y[tr], g[tr]))
                clf = LogisticRegressionCV(Cs=list(Cs), cv=inner, scoring="roc_auc", max_iter=2000)
                clf.fit(sc.transform(X[tr, li]), y[tr])
                oof[li, te] = clf.decision_function(sc.transform(X[te, li]))
        out["oof"][slot] = (oof, y, g)
    # AUROC per slot and layer, and the cluster bootstrap of mean_layers AUROC(1) - AUROC(2)
    def aucs(slot, sel=None):
        oof, y, g = out["oof"][slot]
        if sel is None:
            return np.array([roc_auc_score(y, o) for o in oof])
        return np.array([roc_auc_score(y[sel], o[sel]) for o in oof])
    a1, a2 = aucs(1), aucs(2)
    pids = sorted(set(out["oof"][1][2]) | set(out["oof"][2][2]))
    pos = {s: defaultdict(list) for s in (1, 2)}
    for s in (1, 2):
        for i, p in enumerate(out["oof"][s][2]):
            pos[s][p].append(i)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(B_PROBE):
        draw = rng.choice(pids, len(pids))
        sel = {s: np.concatenate([pos[s][p] for p in draw if p in pos[s]]).astype(int) for s in (1, 2)}
        reps.append(np.concatenate([aucs(1, sel[1]), aucs(2, sel[2])]))
    reps = np.array(reps)
    nl = len(layers)
    diff_r = reps[:, :nl].mean(1) - reps[:, nl:].mean(1)
    res = dict(layers=layers, n=out["n"], auc1=a1.tolist(), auc2=a2.tolist(),
               auc1_ci=[list(x) for x in zip(*ci(reps[:, :nl]))], auc2_ci=[list(x) for x in zip(*ci(reps[:, nl:]))],
               diff=stat(a1.mean() - a2.mean(), diff_r))
    res["P1"] = bool(res["diff"]["lo"] > 0)
    return res


def analyze_swap(sets, rows, feats_dir=None):
    per, bad = swap_table(sets, rows)
    pids = [p for p, _, _ in per]
    X = np.array([v for _, _, v in per])                 # [A1, C-B 1, C1, B1, pp1, A2, C-B 2, C2, B2, pp2]
    est, reps = boot(pids, X)
    st = [stat(est[i], reps[:, i]) for i in range(10)]
    a1, a2 = est[0], est[5]
    d = stat(a1 - a2, reps[:, 0] - reps[:, 5])
    res = dict(n_sets=len(per), n_problems=len(set(pids)), incomplete=bad, slot1=st[:5], slot2=st[5:], A1_minus_A2=d,
               ratio_A2_A1=float(a2 / a1) if a1 != 0 else float("nan"),
               cmin_B=stat(est[1] - est[6], reps[:, 1] - reps[:, 6]))
    s1 = st[0]["lo"] > 0 or st[0]["hi"] < 0
    sign = np.sign(a1)
    s2 = bool((d["lo"] > 0 if sign > 0 else d["hi"] < 0) and abs(a2) <= 0.5 * abs(a1))
    res["S1"], res["S2"], res["direction"] = bool(s1), s2, ("positive" if sign > 0 else "negative")
    # breakdown by whether alpha is the correct class (descriptive)
    sid = {s["set_id"]: s for s in sets}
    res["by_alpha_correct"] = {}
    for flag in (True, False):
        sub = [(p, v) for p, s_id, v in per if (sid[s_id]["alpha"] == "CORRECT") == flag]
        if len(sub) >= 10:
            e, r = boot([p for p, _ in sub], [v for _, v in sub])
            res["by_alpha_correct"][str(flag)] = dict(n=len(sub), A1=stat(e[0], r[:, 0]), A2=stat(e[5], r[:, 5]))
    if feats_dir is not None:
        res["probe"] = probe_auroc(sets, [r for r in rows if r["set_id"] not in set(bad)], feats_dir)
    return res


def report_swap(res, judge):
    s1, s2 = res["slot1"], res["slot2"]
    L = [f"# 队列 27 · 部分 S/P：换第 1 块与探针（{judge}）", "",
         "由 `anchor_analyze.py swap` 生成。每个集合固定 7 个上下文候选，探针候选有两个 α 类（a1、a2）和两个 β 类（b1、b2），"
         "放在第 1 位（[p, c1, …, c7]）或第 2 位（[c1, p, c2, …, c7]）。c2…c7 在槽位 3–8，8 个提示里 token 完全相同。"
         "读出分布限制在 c2…c7 上重新归一化。A = 与探针同类的上下文块所得概率的变化（α、β 两个方向平均，pp）。"
         f"区间按题整群重采样 {B_MAIN} 次。", "",
         f"- 集合：{res['n_sets']} 个，{res['n_problems']} 题；不完整或上下文 token 不一致的集合：{len(res['incomplete'])}", "",
         "| 指标 | 探针在第 1 位 | 探针在第 2 位 |", "|---|---|---|",
         f"| A：同类上下文块的概率变化 (pp) | {fmt(s1[0], 2)} | {fmt(s2[0], 2)} |",
         f"| 答案特异的分布移动 C − B (pp) | {fmt(s1[1], 2)} | {fmt(s2[1], 2)} |",
         f"| 换不同答案的分布移动 C (pp，TV) | {fmt(s1[2], 2, False)} | {fmt(s2[2], 2, False)} |",
         f"| 换同答案不同写法的分布移动 B (pp，TV) | {fmt(s1[3], 2, False)} | {fmt(s2[3], 2, False)} |",
         f"| P(选探针) (%) | {fmt(s1[4], 1, False)} | {fmt(s2[4], 1, False)} |", "",
         "## 登记的检验", "",
         f"- **S1**：A(1) = {fmt(s1[0], 2)}，区间须不含 0 → **{'通过' if res['S1'] else '未通过'}**（方向：{res['direction']}，预测为正）",
         f"- **S2**：A(1) − A(2) = {fmt(res['A1_minus_A2'], 2)}，须与 A(1) 同号且区间不含 0；"
         f"|A(2)|/|A(1)| = {abs(res['ratio_A2_A1']):.2f}（须 ≤ 0.5）→ **{'通过' if res['S2'] else '未通过'}**",
         f"- 描述：(C − B)(1) − (C − B)(2) = {fmt(res['cmin_B'], 2)}"]
    for flag, b in res["by_alpha_correct"].items():
        L.append(f"- α 为{'正确' if flag == 'True' else '错误'}类的集合（{b['n']}）：A(1) {fmt(b['A1'], 2)}，A(2) {fmt(b['A2'], 2)}")
    pr = res.get("probe")
    if pr:
        L += ["", "## 探针（支持性证据，不进判定）", "",
              f"线性探针（标准化 + L2 逻辑回归，C 由内层按题 3 折选取），外层按题 5 折，样本 {pr['n']}。"
              "标签 = 该上下文块的答案类是否等于探针的答案类；只用 α、β 类的上下文块，故每块两次为 1、两次为 0，自身内容无法预测标签。", "",
              "| 层 | AUROC，探针在第 1 位 | AUROC，探针在第 2 位 |", "|---|---|---|"]
        for i, l in enumerate(pr["layers"]):
            L.append(f"| {l} | {pr['auc1'][i]:.3f} [{pr['auc1_ci'][i][0]:.3f}, {pr['auc1_ci'][i][1]:.3f}] | "
                     f"{pr['auc2'][i]:.3f} [{pr['auc2_ci'][i][0]:.3f}, {pr['auc2_ci'][i][1]:.3f}] |")
        L += ["", f"- **P1**：四层平均 AUROC(1) − AUROC(2) = {fmt(pr['diff'], 3)}（下界须 > 0）→ **{'通过' if pr['P1'] else '未通过'}**"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def verdict(results, primary):
    lines, flags = [], {}
    for judge, (m, s) in results.items():
        t = m.get("tests", {})
        f = dict(G=bool(m["complete"] and m["g2"] and not s["incomplete"]), M1=t.get("M1", False), M2=t.get("M2", False),
                 M3=t.get("M3", False), S1=s["S1"], S2=s["S2"], P1=s.get("probe", {}).get("P1"))
        flags[judge] = f
        lines.append(f"{judge}: " + " ".join(f"{k}={'pass' if v else ('—' if v is None else 'FAIL')}" for k, v in f.items()))
    p = flags[primary]
    thesis = all(p[k] for k in ("G", "M1", "M2", "M3", "S1", "S2"))
    others = [j for j in flags if j != primary]
    gen = {j: all(flags[j][k] for k in ("G", "M1", "M2", "S1", "S2")) for j in others}
    final = ("ANCHOR THESIS" if thesis else "CARRIER THESIS") + f" ({primary}: " + ",".join(
        f"{k}={'pass' if p[k] else 'FAIL'}" for k in ("G", "M1", "M2", "M3", "S1", "S2")) + "; " + "; ".join(
        f"{j} replicates={'yes' if gen[j] else 'no'}" for j in others) + ")"
    return lines, final


def selftest():
    """Synthetic data: a judge whose later blocks favour candidates agreeing with block 1 only."""
    rng = np.random.default_rng(1)
    sets, rows = [], []
    d = 32
    w = rng.normal(size=d)
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    feats = []
    for i in range(80):
        pid = f"p{i // 2}"
        cls = ["A", "B"] + list(rng.choice(["A", "B", "X"], 6))
        cls[2], cls[3] = "A", "B"
        ctx = list(range(10, 17))
        s = dict(set_id=f"{pid}/swap{i % 2}", pid=pid, alpha="A", beta="B", probes=dict(a1=1, a2=2, b1=3, b2=4),
                 context=ctx, cls={"1": "A", "2": "A", "3": "B", "4": "B", **{str(k): c for k, c in zip(ctx, ["X"] + cls[2:8])}})
        sets.append(s)
        for slot in (1, 2):
            for var in ("a1", "a2", "b1", "b2"):
                pc = "A" if var[0] == "a" else "B"
                agree = np.array([s["cls"][str(k)] == pc for k in ctx[1:]], float)
                logit = rng.normal(0, 0.3, 8)
                logit[2:] += (1.0 if slot == 1 else 0.0) * agree
                p = np.exp(logit) / np.exp(logit).sum()
                F = rng.normal(size=(2, 6, d)) + (1.5 if slot == 1 else 0.0) * (2 * agree - 1)[None, :, None] * w
                feats.append(F.astype(np.float16))
                rows.append(dict(set_id=s["set_id"], pid=pid, slot=slot, variant=var, p_label=p.tolist(),
                                 ctx_hash="h", layers=[1, 2], shard="part.npz", shard_idx=len(feats) - 1))
    np.savez(tmp / "part.npz", feats=np.stack(feats))
    res = analyze_swap(sets, rows, tmp)
    a1, a2 = res["slot1"][0]["est"], res["slot2"][0]["est"]
    pr = res["probe"]
    print(f"A(1) {a1:+.2f}, A(2) {a2:+.2f}, S1 {res['S1']}, S2 {res['S2']}; probe AUROC slot 1 {pr['auc1']}, "
          f"slot 2 {pr['auc2']}, P1 {pr['P1']}")
    ok = res["S1"] and res["S2"] and a1 > 5 and abs(a2) < 2 and pr["P1"] and min(pr["auc1"]) > 0.8 \
        and max(abs(x - 0.5) for x in pr["auc2"]) < 0.08
    # mask part: a fake judge whose primacy needs block 1 to be visible
    mrows, e4 = [], []
    for b in range(60):
        pid = f"q{b}"
        for first in (False, True):
            for lab1 in (False, True):
                order = [0, 1, 2, 3, 4, 5, 6, 7] if first else [3, 1, 2, 0, 4, 5, 6, 7]
                a, bb = 0, 3
                labels = [1, 2, 3, 4, 5, 6, 7, 8]
                for c in CONDS:
                    prim = {"causal": 2.0, "isolated": 0.0, "anchor_only": 1.8, "no_anchor": 0.1, "no_second": 1.9}[c]
                    disc = {"causal": 1.0, "isolated": 0.0, "anchor_only": 0.9, "no_anchor": 0.3, "no_second": 1.0}[c]
                    logit = rng.normal(0, 0.2, 8)
                    logit[0] += prim
                    logit[order.index(a)] += disc / 2
                    logit[order.index(bb)] -= disc / 2
                    p = np.exp(logit) / np.exp(logit).sum()
                    ch = int(np.argmax(p)) + 1
                    rid = f"{pid}/one/{int(first)}{int(lab1)}"
                    r = dict(request_id=rid, stratum="one_correct_pair", pid=pid, set_id=pid, probe_slot=4, a=a, b=bb,
                             a_first=first, a_label1=lab1, order=order, labels=labels, mask=c, pos="seq",
                             p_label=p.tolist(), choice_label=ch, choice_slot=ch, choice_candidate=order[ch - 1])
                    mrows.append(r)
                    if c in ("causal", "isolated"):
                        e4.append(dict(r))
    m = analyze_mask(mrows, e4, 0.98, n_expect=240)
    t = m["tests"]
    print(f"mask: M1 {t['M1']} M2 {t['M2']} M3 {t['M3']}, retention S {t['ret_S_anchor']['est']:.2f}, "
          f"D {t['ret_D_anchor']['est']:.2f}, no-anchor {t['ret_S_noanchor']['est']:.2f}; G2 {m['g2']}, complete {m['complete']}")
    ok &= t["M1"] and t["M2"] and t["M3"] and m["g2"] and m["complete"]
    lines, final = verdict({"fake": (m, res)}, "fake")
    print(*lines, final, sep="\n")
    ok &= final.startswith("ANCHOR THESIS")
    # negative control: agreement counts the same wherever the probe sits (a counting judge) -> S2 must fail
    rows_c = []
    for r in rows:
        s = next(x for x in sets if x["set_id"] == r["set_id"])
        pc = "A" if r["variant"][0] == "a" else "B"
        agree = np.array([s["cls"][str(k)] == pc for k in s["context"][1:]], float)
        logit = rng.normal(0, 0.3, 8)
        logit[2:] += agree
        p = np.exp(logit) / np.exp(logit).sum()
        rows_c.append(dict(r, p_label=p.tolist()))
    res_c = analyze_swap(sets, rows_c)
    print(f"counting judge: A(1) {res_c['slot1'][0]['est']:+.2f}, A(2) {res_c['slot2'][0]['est']:+.2f}, "
          f"S1 {res_c['S1']}, S2 {res_c['S2']}")
    ok &= res_c["S1"] and not res_c["S2"]
    _, final_c = verdict({"fake": (m, res_c)}, "fake")
    ok &= final_c.startswith("CARRIER THESIS")
    report_mask(m, "fake")
    report_swap(res, "fake")
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("mask", "swap", "verdict", "selftest"))
    ap.add_argument("--input", type=Path)
    ap.add_argument("--e4", type=Path, help="stored E4 rows of the same judge (gate G2)")
    ap.add_argument("--gate", type=float, default=0.98)
    ap.add_argument("--n-expect", type=int, default=944)
    ap.add_argument("--sets", type=Path)
    ap.add_argument("--feats", type=Path)
    ap.add_argument("--judge", default="")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--primary", default="qwen3-8b")
    ap.add_argument("--results", nargs="+", help="judge=mask.json,swap.json")
    args = ap.parse_args()
    if args.cmd == "selftest":
        raise SystemExit(0 if selftest() else 1)
    if args.cmd == "mask":
        rows = [r for r in load_jsonl(args.input) if r["pos"] == "seq"]
        res = analyze_mask(rows, load_jsonl(args.e4), args.gate, args.n_expect)
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        args.output.write_text(report_mask(res, args.judge or rows[0].get("judge", rows[0]["model"])), encoding="utf-8")
        t = res.get("tests", {})
        print(f"MASK {args.judge}: complete={res['complete']} G2={res['g2']} M1={t.get('M1')} M2={t.get('M2')} M3={t.get('M3')}")
    elif args.cmd == "swap":
        sets, rows = load_jsonl(args.sets), load_jsonl(args.input)
        res = analyze_swap(sets, rows, args.feats)
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        args.output.write_text(report_swap(res, args.judge or rows[0]["judge"]), encoding="utf-8")
        print(f"SWAP {args.judge}: sets={res['n_sets']} incomplete={len(res['incomplete'])} S1={res['S1']} "
              f"S2={res['S2']} P1={res.get('probe', {}).get('P1')}")
    else:
        results = {}
        for spec in args.results:
            judge, files = spec.split("=", 1)
            m, s = files.split(",")
            results[judge] = (json.loads(Path(m).read_text(encoding="utf-8")), json.loads(Path(s).read_text(encoding="utf-8")))
        lines, final = verdict(results, args.primary)
        text = ["# 队列 27 判定：锚定式比较", "", "由 `anchor_analyze.py verdict` 生成。判定规则见 `anchor_plan.md`。", ""]
        text += [f"- {l}" for l in lines] + ["", f"**{final}**"]
        args.output.write_text("\n".join(text) + "\n", encoding="utf-8")
        print(*lines, sep="\n")
        print(final)


if __name__ == "__main__":
    main()
