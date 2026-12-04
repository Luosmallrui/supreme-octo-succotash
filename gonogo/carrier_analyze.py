"""Queue 28 analysis (plan out/carrier/carrier_plan.md): does the word-label fix remove primacy for the label-carrier
judge but not for the slot-carrier judge?

Per block and prompt arm, primacy D = [choose A | A at slot 1] - [choose A | A at slot j] (pp). Each arm's D is
averaged within stratum and then over the two strata with equal weight. R = D_seq - D_word, rho = D_word / D_seq.
Intervals: problems resampled with replacement, 5,000 times (seed 0), one set of resamples shared by all judges.

Registered tests (label = deepseek-flash-prefill, slot = qwen3-8b, slot fallback = qwen3-32b if the slot judge fails
its quality gates):
  G0  label judge: lower bound of D_seq > 0
  C1  label judge: lower bound of R > 0 and rho <= 0.5 (point estimate)
  C2  slot judge: lower bound of rho >= 0.5 and lower bound of D_word > 0
  C3  lower bound of R(label) - R(slot) > 0
CARRIER MATCH iff the gates, G0, C1, C2 and C3 all pass. Quality gates per judge: >= 95% of each arm's prompts read
(logprob readouts: mass >= 0.5 on the eight labels), and >= 224 of 236 blocks with all four prompts read.

  analyze   --judge NAME=FILE ... [--e2 NAME=FILE ...] --json OUT --output REPORT
  selftest  synthetic judges on the real manifest: label + slot -> MATCH; a fix that also removes slot primacy -> C2
            fails; a label bias that moves to the first word -> C1 fails; missing rows -> gate fails, and the
            registered slot fallback takes over
"""
import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carrier_design as cd  # noqa: E402

REGISTERED_SHA256 = "0d26580139c1e2557e0980f49c71834d11cb057a67a7c92489346a3971a90680"
B_MAIN = 5000
SEED = 0
STRATA = ("one_correct_pair", "both_correct_pair")
STRATUM_ZH = {"one_correct_pair": "A 对 B 错", "both_correct_pair": "A、B 都对"}
READ_GATE = 0.95
BLOCK_GATE = 224
MASS_GATE = 0.5
LABEL, SLOT, SLOT_FALLBACK = "deepseek-flash-prefill", "qwen3-8b", "qwen3-32b"
CHECK_FIELDS = ("arm", "a_first", "order", "labels", "a", "b", "stratum", "pid", "probe_slot", "set_id")


# ---------------------------------------------------------------- loading

def load_manifest(path, check_sha=True):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")  # a Windows checkout may add CR
    sha = hashlib.sha256(data).hexdigest()
    if check_sha and sha != REGISTERED_SHA256:
        raise SystemExit(f"manifest sha256 {sha} is not the registered {REGISTERED_SHA256}")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    blocks = cd.check_structure(rows)
    return {r["request_id"]: r for r in rows}, dict(blocks), sha


def load_results(path, manifest):
    """Last saved row per request without an API error, checked against the manifest."""
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "error" in r:
                continue
            m = manifest.get(r["request_id"])
            if m is None:
                raise SystemExit(f"{path}: {r['request_id']} is not in the manifest")
            bad = [k for k in CHECK_FIELDS if r.get(k) != m[k]]
            if bad or r.get("mode") != "direct":
                raise SystemExit(f"{path}: {r['request_id']} differs from the manifest in {bad or ['mode']}")
            last[r["request_id"]] = r
    return last


def readable(r):
    """A choice was read; logprob readouts also need mass >= 0.5 on the eight labels."""
    if r is None or r.get("choice_candidate") is None:
        return False
    logprobs = (r.get("api_settings") or {}).get("logprobs", True)
    return not logprobs or (r.get("p_mass") is not None and r["p_mass"] >= MASS_GATE)


def block_table(rows, blocks):
    """One record per block whose four prompts were all read."""
    out = []
    for key in sorted(blocks):
        cell = {(m["arm"], m["a_first"]): rows.get(m["request_id"]) for m in blocks[key]}
        if not all(readable(r) for r in cell.values()):
            continue
        a = blocks[key][0]["a"]
        pick = {k: float(r["choice_candidate"] == a) for k, r in cell.items()}
        corr = {k: float(r["correct"]) for k, r in cell.items()}
        rec = dict(pid=blocks[key][0]["pid"], set_id=key[0], stratum=key[1])
        for arm in cd.ARMS:
            rec[f"d_{arm}"] = pick[arm, True] - pick[arm, False]
            rec[f"acc_{arm}"] = (corr[arm, True] + corr[arm, False]) / 2
            rec[f"pa_{arm}"] = (pick[arm, True] + pick[arm, False]) / 2
        out.append(rec)
    return out


def e2_proxy(path, blocks):
    """E2 stand-in for D_seq per block: choose A with (A first, label 1) minus with (B first, label 1)."""
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line) if line.strip() else None
            if r and r.get("task") == "select" and "error" not in r and r.get("choice_candidate") is not None:
                last[r["request_id"]] = r
    cell = defaultdict(dict)
    for r in last.values():
        cell[r["set_id"], r["stratum"]][r["a_first"], r["a_label1"]] = float(r["choice_candidate"] == r["a"])
    return {k: c[True, True] - c[False, False] for k, c in cell.items() if len(c) == 4 and k in blocks}


# ---------------------------------------------------------------- statistics

class Boot:
    """Problem-level resampling shared by all judges; W[b, i] = copies of problem i in resample b (row 0 = data)."""

    def __init__(self, pids, n_boot, seed):
        self.index = {p: i for i, p in enumerate(sorted(pids))}
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(self.index), size=(n_boot, len(self.index)))
        counts = np.stack([np.bincount(d, minlength=len(self.index)) for d in draws])
        self.W = np.vstack([np.ones((1, len(self.index))), counts]).astype(float)

    def mean(self, recs, key, strata=STRATA):
        """Equal-weight average over strata of the within-stratum block mean, for the data and each resample."""
        parts = []
        for s in strata:
            sel = [r for r in recs if r["stratum"] == s]
            if not sel:
                return np.full(self.W.shape[0], np.nan)
            cols = np.array([self.index[r["pid"]] for r in sel])
            vals = np.array([r[key] for r in sel], dtype=float)
            w = self.W[:, cols]
            with np.errstate(invalid="ignore", divide="ignore"):
                parts.append((w * vals).sum(1) / w.sum(1))
        return np.mean(parts, axis=0)


def summary(x, scale=100.0):
    v = np.asarray(x, dtype=float) * scale
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return dict(est=float(v[0]), lo=float(lo), hi=float(hi))


def fmt(s, pp=True):
    f = "{:+.1f}" if pp else "{:.2f}"
    return f"{f.format(s['est'])} [{f.format(s['lo'])}, {f.format(s['hi'])}]"


def judge_stats(boot, recs):
    st = {}
    for strata, tag in ((STRATA, ""), *(((s,), f"_{s}") for s in STRATA)):
        dseq, dword = boot.mean(recs, "d_seq", strata), boot.mean(recs, "d_word", strata)
        st["d_seq" + tag], st["d_word" + tag], st["R" + tag] = dseq, dword, dseq - dword
        with np.errstate(invalid="ignore", divide="ignore"):
            st["rho" + tag] = dword / dseq
        for k in ("acc_seq", "acc_word", "pa_seq", "pa_word"):
            st[k + tag] = boot.mean(recs, k, strata)
    return st


# ---------------------------------------------------------------- analysis

def analyze(manifest_path, judges, e2_files=None, n_boot=B_MAIN, check_sha=True, label=LABEL, slot=SLOT,
            slot_fallback=SLOT_FALLBACK):
    manifest, blocks, sha = load_manifest(manifest_path, check_sha)
    pids = {m["pid"] for m in manifest.values()}
    boot = Boot(pids, n_boot, SEED)
    res = dict(manifest_sha256=sha, n_boot=n_boot, seed=SEED, judges={})
    raw = {}
    for name, path in judges.items():
        rows = load_results(path, manifest)
        per_arm = {}
        for arm in cd.ARMS:
            ids = [rid for rid, m in manifest.items() if m["arm"] == arm]
            per_arm[arm] = sum(readable(rows.get(rid)) for rid in ids) / len(ids)
        recs = block_table(rows, blocks)
        g2 = all(v >= READ_GATE for v in per_arm.values())
        g3 = len(recs) >= BLOCK_GATE
        st = judge_stats(boot, recs) if recs else {}
        raw[name] = st
        info = dict(file=str(path), rows=len(rows), read_rate=per_arm, blocks=len(recs),
                    G2=g2, G3=g3, G=g2 and g3,
                    resolved_models=dict(Counter(str(r.get("resolved_model")) for r in rows.values())),
                    forced=sum(bool(r.get("forced")) for r in rows.values()),
                    stats={k: summary(v, 1.0 if k.startswith("rho") else 100.0) for k, v in st.items()})
        # word preference: how often each word is chosen when shown (word arm, read prompts)
        shown, chosen = Counter(), Counter()
        for rid, m in manifest.items():
            r = rows.get(rid)
            if m["arm"] == "word" and readable(r):
                shown.update(m["labels"])
                chosen[r["choice_label"]] += 1
        info["word_rate"] = {w: chosen[w] / shown[w] for w in sorted(shown)}
        if e2_files and name in e2_files:
            prox = e2_proxy(e2_files[name], blocks)
            both = [dict(r, e2=prox[r["set_id"], r["stratum"]]) for r in recs if (r["set_id"], r["stratum"]) in prox]
            if both:
                e2m, obs = boot.mean(both, "e2"), boot.mean(both, "d_seq")
                info["drift"] = dict(blocks=len(both), e2=summary(e2m), seq=summary(obs), diff=summary(obs - e2m))
        res["judges"][name] = info

    def ok(name):
        return name in res["judges"] and res["judges"][name]["G"]

    slot_used = slot if ok(slot) else slot_fallback if ok(slot_fallback) else None
    t = dict(label=label, slot=slot_used or slot, slot_fallback_used=slot_used == slot_fallback and slot_used is not None)
    t["G_label"] = ok(label)
    t["G_slot"] = slot_used is not None
    if ok(label):
        s = res["judges"][label]["stats"]
        t["G0"] = s["d_seq"]["lo"] > 0
        t["C1"] = t["G0"] and s["R"]["lo"] > 0 and s["d_seq"]["est"] > 0 and s["rho"]["est"] <= 0.5
    else:
        t["G0"] = t["C1"] = False
    if slot_used:
        s = res["judges"][slot_used]["stats"]
        t["C2"] = s["rho"]["lo"] >= 0.5 and s["d_word"]["lo"] > 0
    else:
        t["C2"] = False
    if ok(label) and slot_used:
        cross = summary(raw[label]["R"] - raw[slot_used]["R"])
        t["cross"] = cross
        t["C3"] = cross["lo"] > 0
    else:
        t["C3"] = False
    t["match"] = all(t[k] for k in ("G_label", "G_slot", "G0", "C1", "C2", "C3"))
    t["line"] = (f"{'CARRIER MATCH' if t['match'] else 'NO MATCH'} (label={label}: G={t['G_label']},G0={t['G0']},"
                 f"C1={t['C1']}; slot={t['slot']}: G={t['G_slot']},C2={t['C2']}; C3={t['C3']})")
    res["tests"] = t
    return res


def report(res):
    t = res["tests"]
    L = ["# 队列 28 · 载体匹配修正：词编号（carrier_analyze.py 生成）", "",
         "E2 的 236 个区组，每个区组两种排列（A 在第 1 位 / B 在第 1 位）× 两种提示：SEQ（编号 1–8 按位置）和 WORD"
         "（无顺序的词编号，随候选走）。首位效应 D = A 在第 1 位时选 A 的比例 − A 在第 j 位时选 A 的比例；先层内平均，"
         f"再对两层等权平均。R = D_SEQ − D_WORD，ρ = D_WORD / D_SEQ。区间：按题整群重采样 {res['n_boot']} 次"
         f"（seed {res['seed']}），各判官共用同一组重采样。", "",
         f"- 清单 sha256 `{res['manifest_sha256']}`", "",
         "## 质量门", "",
         "| 判官 | 读出率 SEQ / WORD | 完整区组 | G2 | G3 | 服务端模型 | 追问 |", "|---|---|---|---|---|---|---|"]
    for name, j in res["judges"].items():
        rr = j["read_rate"]
        L.append(f"| {name} | {100 * rr['seq']:.1f}% / {100 * rr['word']:.1f}% | {j['blocks']} / 236 | "
                 f"{'通过' if j['G2'] else '未通过'} | {'通过' if j['G3'] else '未通过'} | "
                 f"{', '.join(f'{k} ×{v}' for k, v in j['resolved_models'].items())} | {j['forced']} |")
    L += ["", "## 首位效应（两层等权平均）", "",
          "| 判官 | D_SEQ (pp) | D_WORD (pp) | R (pp) | ρ |", "|---|---|---|---|---|"]
    for name, j in res["judges"].items():
        if not j["stats"]:
            continue
        s = j["stats"]
        L.append(f"| {name} | {fmt(s['d_seq'])} | {fmt(s['d_word'])} | {fmt(s['R'])} | {fmt(s['rho'], pp=False)} |")
    for st in STRATA:
        L += ["", f"### {STRATUM_ZH[st]}（{st}）", "",
              "| 判官 | D_SEQ (pp) | D_WORD (pp) | R (pp) | 准确率 SEQ / WORD (%) | 选 A SEQ / WORD (%) |",
              "|---|---|---|---|---|---|"]
        for name, j in res["judges"].items():
            if not j["stats"]:
                continue
            s = j["stats"]
            L.append(f"| {name} | {fmt(s['d_seq_' + st])} | {fmt(s['d_word_' + st])} | {fmt(s['R_' + st])} | "
                     f"{s['acc_seq_' + st]['est']:.1f} / {s['acc_word_' + st]['est']:.1f} | "
                     f"{s['pa_seq_' + st]['est']:.1f} / {s['pa_word_' + st]['est']:.1f} |")
    L += ["", "## 登记的检验", ""]
    yes = lambda b: "**通过**" if b else "**未通过**"  # noqa: E731
    lab = res["judges"].get(t["label"], {}).get("stats") or {}
    slt = res["judges"].get(t["slot"], {}).get("stats") or {}
    L.append(f"- 编号型判官 {t['label']}，质量门 {yes(t['G_label'])}；槽位型判官 {t['slot']}，质量门 {yes(t['G_slot'])}"
             + ("（主判官未过质量门，由登记的替补接替）" if t["slot_fallback_used"] else ""))
    if lab:
        L.append(f"- **G0 有偏差可修**：D_SEQ = {fmt(lab['d_seq'])}（下界须 > 0）→ {yes(t['G0'])}")
        L.append(f"- **C1 对编号型有效**：R = {fmt(lab['R'])}（下界须 > 0）；ρ = {lab['rho']['est']:.2f}"
                 f"（点估计须 ≤ 0.5）→ {yes(t['C1'])}")
    if slt:
        L.append(f"- **C2 对槽位型无效**：ρ = {fmt(slt['rho'], pp=False)}（下界须 ≥ 0.5）；D_WORD = {fmt(slt['d_word'])}"
                 f"（下界须 > 0）→ {yes(t['C2'])}")
    if "cross" in t:
        L.append(f"- **C3 交叉**：R({t['label']}) − R({t['slot']}) = {fmt(t['cross'])}（下界须 > 0）→ {yes(t['C3'])}")
    L += ["", f"**判定：** `{t['line']}`", "", "## 描述（不进判定）", "",
          "### 词本身的偏好（WORD 提示中，每个词出现时被选的比例；均匀时为 12.5%）", ""]
    for name, j in res["judges"].items():
        wr = j["word_rate"]
        if wr:
            L.append(f"- {name}：" + "，".join(f"{w} {100 * v:.1f}" for w, v in sorted(wr.items(), key=lambda kv: -kv[1])))
    L += ["", "### 漂移检查：SEQ 与 E2 代理（E2 中 A 首位且编号 1 − B 首位且编号 1）", ""]
    for name, j in res["judges"].items():
        if "drift" in j:
            d = j["drift"]
            L.append(f"- {name}（{d['blocks']} 个区组）：E2 代理 {fmt(d['e2'])}，本次 SEQ {fmt(d['seq'])}，差 {fmt(d['diff'])}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- selftest

def synth(manifest, kind, seed, drop=0):
    """Rows of a synthetic judge. Utility of a slot: slot-1 bonus, label-'1' bonus, correctness, Gumbel noise."""
    rng = np.random.default_rng(seed)
    par = dict(label=(0.2, 2.5, 0.0), slot=(2.5, 0.0, 0.0), slot_fixed=(2.5, 0.0, 0.0), first_word=(0.2, 2.5, 2.5))[kind]
    rows, skip = [], set()
    if drop:
        keys = sorted({(m["set_id"], m["stratum"]) for m in manifest.values()})
        skip = set(keys[:drop])
    for rid, m in sorted(manifest.items()):
        if (m["set_id"], m["stratum"]) in skip and m["arm"] == "word":
            continue
        b_slot, b_lab, b_first = par
        if kind == "slot_fixed" and m["arm"] == "word":
            b_slot = 0.0
        u = []
        for s, (k, lab) in enumerate(zip(m["order"], m["labels"]), 1):
            v = 1.2 * m["cor"][str(k)] + rng.gumbel()
            v += b_slot * (s == 1) + b_lab * (lab == 1) + (b_first * (s == 1) if m["arm"] == "word" else 0.0)
            u.append(v)
        choice = m["labels"][int(np.argmax(u))]
        rows.append(cd.result(dict(m, mode="direct"), choice, p_slot=None, p_mass=1.0))
    return rows


def selftest(manifest_path):
    manifest, _, _ = load_manifest(manifest_path)
    with tempfile.TemporaryDirectory() as tmp:
        def write(name, rows):
            p = Path(tmp) / f"{name}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            return p
        files = {k: write(k, synth(manifest, k, i)) for i, k in enumerate(("label", "slot", "slot_fixed", "first_word"))}
        files["slot_holes"] = write("slot_holes", synth(manifest, "slot", 9, drop=20))
        cases = [
            ("label + slot", dict(L=files["label"], S=files["slot"]), dict(match=True, C1=True, C2=True, C3=True)),
            ("fix also removes slot primacy", dict(L=files["label"], S=files["slot_fixed"]), dict(match=False, C2=False)),
            ("label bias moves to the first word", dict(L=files["first_word"], S=files["slot"]), dict(match=False, C1=False)),
            ("slot judge misses rows, fallback", dict(L=files["label"], S=files["slot_holes"], F=files["slot"]),
             dict(match=True, slot_fallback_used=True)),
            ("label judge misses rows", dict(L=files["slot_holes"], S=files["slot"]), dict(match=False, G_label=False)),
        ]
        for title, js, want in cases:
            res = analyze(manifest_path, js, n_boot=1000, label="L", slot="S", slot_fallback="F")
            t = res["tests"]
            got = {k: t[k] for k in want}
            status = "ok" if got == want else "FAIL"
            s = {n: res["judges"][n]["stats"] for n in js if res["judges"][n]["stats"]}
            desc = "; ".join(f"{n}: D_SEQ {s[n]['d_seq']['est']:+.1f} D_WORD {s[n]['d_word']['est']:+.1f} "
                             f"rho {s[n]['rho']['est']:.2f}" for n in s)
            print(f"{title}: {t['line']} | {desc} -> {status}")
            if status != "ok":
                raise SystemExit(f"selftest failed: {title}: got {got}, want {want}")
            report(res)
    print("carrier_analyze selftest: PASS")


def pairs(items):
    out = {}
    for item in items or []:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"expected NAME=FILE, got {item}")
        out[name] = Path(path)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--manifest", type=Path, default=HERE / "out/carrier/carrier_manifest.jsonl")
    a.add_argument("--judge", action="append", required=True, help="NAME=FILE, repeatable")
    a.add_argument("--e2", action="append", help="NAME=FILE of the judge's E2 direct run (drift check)")
    a.add_argument("--json", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--manifest", type=Path, default=HERE / "out/carrier/carrier_manifest.jsonl")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest(args.manifest)
        return
    res = analyze(args.manifest, pairs(args.judge), pairs(args.e2))
    args.json.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    args.output.write_text(report(res), encoding="utf-8")
    print(res["tests"]["line"])


if __name__ == "__main__":
    main()
