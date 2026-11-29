"""Late-interaction pilot (plan and gate: out/setsel/late_plan.md).

Frozen Qwen3-4B (no LoRA) encodes every candidate on its own, exactly as the isolated arm of queue 20 sees it: the
problem prefix announcing N candidates, then this candidate's block. Two hidden states of its score token (output of
layer 24, final normed state) are cached. A small head then scores the N candidate vectors of a set:
  late-set        2 pre-LN transformer blocks over the N vectors, no positional encoding: permutation-equivariant,
                  the candidates attend to each other
  late-pointwise  the same head with attention restricted to the candidate itself (pointwise scoring)
Both heads see no answer strings; "+answers" sums the softmax probabilities per final answer. Loss as queue 20:
logsumexp(s) - logsumexp(s[correct]). Gate: late-set minus late-pointwise+answers, pooled over N on MATH500 and the
held-out MATH-train problems (Qwen3-4B candidates), at least +2.0 pp with a 95% lower bound above 0.

  python setsel_late.py selftest-head            CPU: equivariance, pointwise isolation, and the set head learns a
                                                 task that needs comparison (synthetic) while the pointwise one cannot
  python setsel_late.py cache                    GPU: feature cache, with two checks (exact token equality with
                                                 setsel_train.encode_set; batched = one-by-one features)
  python setsel_late.py train                    both heads x 3 seeds -> eval_late-<arm>_<gen>.jsonl
  python setsel_late.py analyze                  report_late.md and the gate
All paths are absolute (the server's NFS home makes os.getcwd() unreliable).
"""
import argparse
import copy
import json
import os
import random
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(os.environ.get("SETSEL_ROOT") or Path(__file__).resolve().parent)   # override only for dry runs
sys.path.insert(0, str(HERE))
from common import MODELS, dump_jsonl, load_jsonl  # noqa: E402

D = HERE / "out" / "setsel"
OUT = D / "late"
MID_LAYER = 24                 # output of the 24th of 36 decoder layers
ARMS = ("pointwise", "set")
SEEDS = (0, 1, 2)
GATE_GENS = ("qwen3-4b", "heldout-qwen3-4b")
POOLS = {   # evaluation pool -> (sets, graded candidates, problems, feature source)
    "qwen3-4b": (D / "eval_sets_qwen3-4b.jsonl", HERE / "out" / "graded_qwen3-4b.jsonl", HERE / "data" / "problems.json",
                 "qwen3-4b"),
    "heldout-qwen3-4b": (D / "eval_sets_heldout-qwen3-4b.jsonl", D / "graded_train_qwen3-4b.jsonl",
                         HERE / "data" / "math_train.json", "train"),
    "qwen3-8b": (D / "eval_sets_qwen3-8b.jsonl", HERE / "out" / "graded_qwen3-8b.jsonl", HERE / "data" / "problems.json",
                 "qwen3-8b"),
}
TRAIN = (D / "train_sets.jsonl", D / "graded_train_qwen3-4b.jsonl", HERE / "data" / "math_train.json", "train")


def write_atomic_text(path, text):
    tmp = str(path) + ".writing"
    Path(tmp).write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------- data
def valid_candidates(graded_path):
    by = defaultdict(list)
    for r in load_jsonl(graded_path):
        if r.get("pred") is not None and r.get("correct") is not None:
            by[r["pid"]].append(dict(k=r["k"], cor=bool(r["correct"]), key=r["key"], text=r["text"]))
    return by


def train_problems():
    """Training and validation problems: those queue 20 trained on (held-out and contaminated ones already removed)."""
    pids = sorted({s["pid"] for s in load_jsonl(TRAIN[0])})
    val = [p for p in pids if zlib.crc32(f"val|{p}".encode()) % 10 == 0]
    return [p for p in pids if p not in set(val)], val


def draw_epoch(cands, pids, rng):
    """2 mixed N=4 sets per problem, plus the 8-candidate set where a problem has 8 valid candidates."""
    sets = []
    for pid in pids:
        c = cands[pid]
        seen = set()
        for _ in range(40):
            if len(seen) == 2 or len(c) < 4:
                break
            pick = rng.sample(range(len(c)), 4)
            ks = tuple(sorted(pick))
            cor = [c[i]["cor"] for i in pick]
            if ks in seen or all(cor) or not any(cor):
                continue
            seen.add(ks)
            sets.append((pid, 4, pick))
        if len(c) >= 8:
            pick = rng.sample(range(len(c)), 8)
            if len({c[i]["cor"] for i in pick}) == 2:
                sets.append((pid, 8, pick))
    return sets


# ---------------------------------------------------------------------------- feature cache (GPU)
def needed_entries():
    """(source, pid, k, N) -> problem text, candidate text."""
    need = {}
    sets_path, graded, probs_path, src = TRAIN
    probs = {p["pid"]: p["problem"] for p in json.load(open(probs_path, encoding="utf-8"))}
    cands = valid_candidates(graded)
    tr, val = train_problems()
    for pid in tr + val:
        for N in (4, 8):
            if len(cands[pid]) >= N:
                for c in cands[pid]:
                    need[src, pid, c["k"], N] = (probs[pid], c["text"])
    for gen, (sets_path, graded, probs_path, src) in POOLS.items():
        probs = {p["pid"]: p["problem"] for p in json.load(open(probs_path, encoding="utf-8"))}
        texts = {(r["pid"], r["k"]): r["text"] for r in load_jsonl(graded)}
        for s in load_jsonl(sets_path):
            for k in s["ks"]:
                need[src, s["pid"], k, s["N"]] = (probs[s["pid"]], texts[s["pid"], k])
    return need


def candidate_ids(tok, problem, text, N, max_block=1024):
    """Prefix announcing N candidates + this candidate's block, built by queue 20's own encode_set (exact by
    construction: the blocks after the first do not change the tokens before them)."""
    from setsel_train import encode_set
    ids, bounds, score = encode_set(tok, problem, [text] + [""] * (N - 1), max_block)
    assert score[0] == bounds[1] - 1
    return ids[:bounds[1]]


def cache(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    fpath, ipath = OUT / "feats.npy", OUT / "feats_index.json"
    if fpath.exists() and ipath.exists():
        print(f"cache exists: {fpath}")
        return
    path = MODELS[args.backbone]
    tok = AutoTokenizer.from_pretrained(path)
    need = needed_entries()
    keys = sorted(need)
    t0 = time.time()
    ids = [candidate_ids(tok, *need[key][:2], key[3]) for key in keys]
    print(f"{len(keys)} candidate encodings ({Counter(k[0] for k in keys)}), tokenized in {time.time() - t0:.0f}s; "
          f"tokens median {int(np.median([len(x) for x in ids]))}, max {max(len(x) for x in ids)}", flush=True)
    # check 1: the single-candidate encoding equals the first block of the full set encoding
    from setsel_train import encode_set
    rng = random.Random(0)
    for j in rng.sample(range(len(keys)), min(200, len(keys))):
        prob, text = need[keys[j]]
        N = keys[j][3]
        others = [need[keys[i]][1] for i in rng.sample(range(len(keys)), N - 1)]
        full, bounds, _ = encode_set(tok, prob, [text] + others, 1024)
        assert full[:bounds[1]] == ids[j], f"encoding mismatch for {keys[j]}"
    print("check 1 passed: 200 encodings equal the first block of encode_set with real other candidates", flush=True)

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.eval()
    dec = model.model
    grab = {}
    hook = dec.layers[MID_LAYER - 1].register_forward_hook(
        lambda m, a, o: grab.__setitem__("mid", o[0] if isinstance(o, tuple) else o))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def run(batch):
        L = max(len(x) for x in batch)
        inp = torch.full((len(batch), L), pad, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, x in enumerate(batch):
            inp[i, :len(x)] = torch.tensor(x)
            att[i, :len(x)] = 1
        with torch.no_grad():
            out = dec(input_ids=inp.cuda(), attention_mask=att.cuda(), use_cache=False)
        rows = torch.arange(len(batch), device="cuda")
        last = torch.tensor([len(x) - 1 for x in batch], device="cuda")
        return torch.stack([grab["mid"][rows, last], out.last_hidden_state[rows, last]], 1).float().cpu().numpy()

    # check 2: right-padded batches give the same features as one-by-one forward passes
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    probe = [order[int(q * (len(order) - 1))] for q in (0.0, 0.2, 0.5, 0.8, 0.95, 1.0)]
    single = np.concatenate([run([ids[i]]) for i in probe])
    batched = run([ids[i] for i in probe])
    cos = [float((a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b))
           for a, b in zip(single.reshape(-1, single.shape[-1]), batched.reshape(-1, batched.shape[-1]))]
    print(f"check 2: batched vs one-by-one cosine min {min(cos):.5f} (must be > 0.999)", flush=True)
    if min(cos) <= 0.999:
        raise SystemExit("check 2 FAILED")

    feats = np.zeros((len(keys), 2, dec.config.hidden_size), dtype=np.float32)
    batch, t0, done, shown = [], time.time(), 0, 0
    for n, i in enumerate(order):            # ascending length: the next candidate is the longest in its batch
        batch.append(i)
        nxt = len(ids[order[n + 1]]) if n + 1 < len(order) else None
        if nxt is None or (len(batch) + 1) * nxt > args.batch_tokens:
            feats[batch] = run([ids[j] for j in batch])
            done += len(batch)
            batch = []
            if done - shown >= 2000 or nxt is None:
                shown = done
                print(f"encoded {done}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    hook.remove()
    if not np.isfinite(feats).all():
        raise SystemExit("non-finite features")
    np.save(str(fpath) + ".writing.npy", feats)
    os.replace(str(fpath) + ".writing.npy", fpath)
    write_atomic_text(ipath, json.dumps([list(k) for k in keys]))
    print(f"saved {feats.shape} -> {fpath}")


# ---------------------------------------------------------------------------- heads
def make_head(d_feat, interact, d=256, layers=2, heads=4, mlp=512, p=0.1):
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, dropout=p, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(d, mlp), nn.GELU(), nn.Dropout(p), nn.Linear(mlp, d))
            self.drop = nn.Dropout(p)

        def forward(self, h, mask):
            a = self.ln1(h)
            h = h + self.drop(self.attn(a, a, a, attn_mask=mask, need_weights=False)[0])
            return h + self.drop(self.mlp(self.ln2(h)))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.interact = interact
            self.ln_mid, self.ln_last = nn.LayerNorm(d_feat), nn.LayerNorm(d_feat)
            self.inp = nn.Linear(2 * d_feat, d)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.ln_out, self.out = nn.LayerNorm(d), nn.Linear(d, 1)

        def forward(self, x):                      # x [B, N, 2, d_feat] -> logits [B, N]
            h = self.inp(torch.cat([self.ln_mid(x[:, :, 0]), self.ln_last(x[:, :, 1])], -1))
            N = h.shape[1]
            mask = None if self.interact else ~torch.eye(N, dtype=torch.bool, device=h.device)  # True = blocked
            for b in self.blocks:
                h = b(h, mask)
            return self.out(self.ln_out(h)).squeeze(-1)

    return Head()


def set_loss(logits, cor):
    import torch
    neg = torch.finfo(logits.dtype).min
    return (torch.logsumexp(logits, 1) - torch.logsumexp(logits.masked_fill(~cor, neg), 1)).mean()


def fit(head, batches_for_epoch, val_batches, device, max_epochs=60, patience=8, lr=3e-4, wd=0.01, log=None):
    """Early stopping on validation loss; returns the best state."""
    import torch
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(max_epochs):
        head.train()
        tl = []
        for x, cor in batches_for_epoch(ep):
            loss = set_loss(head(x.to(device)), cor.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item())
        head.eval()
        with torch.no_grad():
            vl, va, vn = 0.0, 0.0, 0
            for x, cor in val_batches:
                lg = head(x.to(device))
                c = cor.to(device)
                vl += float(set_loss(lg, c)) * len(x)
                va += float(c.gather(1, lg.argmax(1, keepdim=True)).float().sum())
                vn += len(x)
        hist.append(dict(epoch=ep, train_loss=float(np.mean(tl)), val_loss=vl / vn, val_acc=va / vn))
        if vl / vn < best - 1e-4:
            best, best_state, bad = vl / vn, copy.deepcopy(head.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    head.load_state_dict(best_state)
    if log is not None:
        log.extend(hist)
    return head


def batches(sets, feat_of, cor_of, size, rng=None):
    """Group sets by N (no padding), shuffle, yield (x [B, N, 2, d], cor [B, N])."""
    import torch
    by = defaultdict(list)
    for s in sets:
        by[s[1]].append(s)
    out = []
    for N, ss in by.items():
        if rng is not None:
            rng.shuffle(ss)
        for i in range(0, len(ss), size):
            chunk = ss[i:i + size]
            out.append((torch.stack([feat_of(s) for s in chunk]), torch.tensor([cor_of(s) for s in chunk])))
    if rng is not None:
        rng.shuffle(out)
    return out


def selftest_head(args):
    import torch
    torch.set_num_threads(min(8, os.cpu_count() or 1))   # tiny tensors: many threads only add contention
    torch.manual_seed(0)
    t0 = time.time()
    ok = True
    for interact in (True, False):
        h = make_head(16, interact).eval()
        x = torch.randn(3, 6, 2, 16)
        perm = torch.randperm(6)
        with torch.no_grad():
            a, b = h(x), h(x[:, perm])
            x2 = x.clone()
            x2[:, 1:] = torch.randn_like(x2[:, 1:])
            c = h(x2)
        d_perm = float((a[:, perm] - b).abs().max())
        d_other = float((a[:, 0] - c[:, 0]).abs().max())
        name = "late-set" if interact else "late-pointwise"
        print(f"[{name}] permuting the candidates permutes the scores: max |diff| {d_perm:.1e} (must be ~0); "
              f"changing the other candidates moves candidate 0 by {d_other:.1e} "
              + ("(must be > 0)" if interact else "(must be ~0)"))
        ok &= d_perm < 1e-5 and ((d_other > 1e-3) if interact else (d_other < 1e-5))
    # synthetic task that needs comparison: the correct candidates are those sharing the set's majority answer, and
    # answer embeddings are redrawn for every set, so no single candidate reveals whether it is correct
    rng = np.random.default_rng(0)

    def synth(n):
        xs, cs = [], []
        for _ in range(n):
            emb = rng.normal(size=(3, 16))
            ans = rng.choice(3, size=6, p=[0.5, 0.3, 0.2])
            while Counter(ans).most_common(2)[0][1] == (Counter(ans).most_common(2) + [(0, 0)])[1][1]:
                ans = rng.choice(3, size=6, p=[0.5, 0.3, 0.2])
            top = Counter(ans).most_common(1)[0][0]
            v = emb[ans] + 0.1 * rng.normal(size=(6, 16))
            xs.append(np.stack([v, v], 1))
            cs.append(ans == top)
        return torch.tensor(np.array(xs), dtype=torch.float32), torch.tensor(np.array(cs))
    xt, ct = synth(3000)
    xv, cv = synth(500)
    acc = {}
    for interact in (True, False):
        torch.manual_seed(0)
        h = make_head(16, interact, d=64, mlp=128)
        tr = [(xt[i:i + 64], ct[i:i + 64]) for i in range(0, 3000, 64)]
        fit(h, lambda ep: tr, [(xv, cv)], "cpu", max_epochs=40, patience=6, lr=1e-3)
        with torch.no_grad():
            lg = h(xv)
        acc[interact] = float(cv.gather(1, lg.argmax(1, keepdim=True)).float().mean())
        print(f"  trained {'late-set' if interact else 'late-pointwise'} on the synthetic task, "
              f"{time.time() - t0:.0f}s", flush=True)
    chance = float(cv.float().mean())
    print(f"synthetic majority task: late-set {acc[True]:.3f}, late-pointwise {acc[False]:.3f}, "
          f"chance {chance:.3f} (set must reach > 0.9, pointwise must stay < chance + 0.1)")
    ok &= acc[True] > 0.9 and acc[False] < chance + 0.1
    print("HEAD SELFTEST", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


# ---------------------------------------------------------------------------- training and scoring
def load_feats():
    import torch
    feats = torch.from_numpy(np.load(OUT / "feats.npy"))
    index = {tuple(k): i for i, k in enumerate(json.load(open(OUT / "feats_index.json")))}
    return feats, index


def train(args):
    import torch
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    feats, index = load_feats()
    feats = feats.to(device)
    cands = valid_candidates(TRAIN[1])
    tr, val = train_problems()
    src = TRAIN[3]

    def feat_of(s):
        pid, N, pick = s
        return feats[[index[src, pid, cands[pid][i]["k"], N] for i in pick]]

    def cor_of(s):
        return [cands[s[0]][i]["cor"] for i in s[2]]

    val_sets = draw_epoch(cands, val, random.Random("val"))
    val_b = batches(val_sets, feat_of, cor_of, 256)
    print(f"{len(tr)} training problems, {len(val)} validation problems ({len(val_sets)} validation sets)", flush=True)
    pools = {g: load_jsonl(POOLS[g][0]) for g in POOLS}
    logs = {}
    scores = {(arm, g): defaultdict(list) for arm in ARMS for g in POOLS}
    for arm in ARMS:
        for seed in SEEDS:
            torch.manual_seed(seed)
            head = make_head(feats.shape[-1], arm == "set").to(device)
            hist = []
            t0 = time.time()
            fit(head, lambda ep: batches(draw_epoch(cands, tr, random.Random(f"{seed}|{ep}")), feat_of, cor_of, 32,
                                         random.Random(f"order|{seed}|{ep}")),
                val_b, device, log=hist)
            best = min(hist, key=lambda h: h["val_loss"])
            logs[f"{arm}-{seed}"] = dict(best=best, epochs=len(hist), seconds=round(time.time() - t0), history=hist)
            print(f"[late-{arm} seed {seed}] {len(hist)} epochs, best epoch {best['epoch']}: val loss "
                  f"{best['val_loss']:.3f}, val acc {best['val_acc']:.3f}, train loss {best['train_loss']:.3f}",
                  flush=True)
            head.eval()
            with torch.no_grad():
                for g, sets in pools.items():
                    gsrc = POOLS[g][3]
                    for s in sets:
                        x = feats[[index[gsrc, s["pid"], k, s["N"]] for k in s["ks"]]][None]
                        scores[arm, g][s["set_id"]].append(head(x)[0].cpu().numpy().round(5).tolist())
    for arm in ARMS:
        for g, sets in pools.items():
            rows = [dict(set_id=s["set_id"], pid=s["pid"], N=s["N"], arm=f"late-{arm}",
                         scores=[np.mean(scores[arm, g][s["set_id"]], 0).round(5).tolist()],
                         seeds=scores[arm, g][s["set_id"]], cor=s["cor"], key=s["key"]) for s in sets]
            dump_jsonl(rows, str(OUT / f"eval_late-{arm}_{g}.jsonl"))
    write_atomic_text(OUT / "train_log.json", json.dumps(logs, indent=1))
    print(f"wrote scores for {len(ARMS)} heads x {len(POOLS)} pools -> {OUT}")


# ---------------------------------------------------------------------------- report and gate
def per_set_late(gen):
    from setsel_analyze import acc_of, answer_acc, softmax
    out = {}
    files = [(f"late-{a}", OUT / f"eval_late-{a}_{gen}.jsonl") for a in ARMS] + [("isolated", D / f"eval_isolated_{gen}.jsonl")]
    for name, path in files:
        if not path.exists():
            continue
        for r in load_jsonl(path):
            d = out.setdefault(r["set_id"], dict(pid=r["pid"], N=r["N"]))
            cnt = Counter(r["key"])
            top = max(cnt.values())
            good = {k for k, c in zip(r["key"], r["cor"]) if c}
            d["random"] = float(np.mean(r["cor"]))
            d["majority"] = float(np.mean([k in good for k, v in cnt.items() if v == top]))
            sc = list(r["scores"][0])
            d[name] = acc_of(sc, r["cor"])
            d[name + "+answers"] = answer_acc(softmax(sc), r["key"], r["cor"])
    return out


def analyze(args):
    from setsel_analyze import acc_rows, boot, cmp_rows, majority_wrong
    methods = ["random", "majority", "isolated", "isolated+answers", "late-pointwise", "late-pointwise+answers",
               "late-set", "late-set+answers"]
    compare = (("late-set", "late-pointwise+answers"), ("late-set", "late-pointwise"),
               ("late-set+answers", "late-pointwise+answers"), ("late-set", "majority"),
               ("late-set", "isolated"), ("late-set", "isolated+answers"), ("late-pointwise", "isolated"))
    lines = ["# 后期交互验证", "",
             "由 `setsel_late.py analyze` 生成，计划与判定标准见 `out/setsel/late_plan.md`。冻结的 Qwen3-4B 逐个编码候选，"
             "late-set 让候选向量互相注意，late-pointwise 只看自己；两者都不看答案字符串，`+answers` 把概率按最终答案求和。"
             "isolated 是队列 20 的 LoRA 组，仅作参照。区间按原题整群重采样 5000 次。", ""]
    logs = json.loads((OUT / "train_log.json").read_text(encoding="utf-8"))
    lines += ["| 比较头 | 种子 | epoch 数 | 最好的 epoch | 验证 loss | 验证准确率 |", "|---|---:|---:|---:|---:|---:|"]
    for name, lg in logs.items():
        b = lg["best"]
        arm, seed = name.rsplit("-", 1)
        lines.append(f"| late-{arm} | {seed} | {lg['epochs']} | {b['epoch']} | {b['val_loss']:.3f} | {b['val_acc']:.3f} |")
    lines.append("")
    gate_sets = {}
    for gen in POOLS:
        ps = per_set_late(gen)
        if not ps:
            continue
        if gen in GATE_GENS:
            gate_sets.update(ps)
        Ns = sorted({v["N"] for v in ps.values()})
        lines += [f"## 候选来自 {gen}（{len(ps)} 个集合，{len({v['pid'] for v in ps.values()})} 道题）", ""]
        lines += acc_rows(ps, Ns, methods) + [""] + cmp_rows(ps, Ns, compare) + [""]
        sub = {i: v for i, v in ps.items() if majority_wrong(v)}
        if sub:
            lines += [f"### 多数投票答错的集合（{len(sub)} 个，{len({v['pid'] for v in sub.values()})} 道题）", ""]
            lines += acc_rows(sub, Ns, methods) + [""] + cmp_rows(sub, Ns, compare[:3]) + [""]
    est, lo, hi, n, p = boot(gate_sets, "late-set", "late-pointwise+answers")
    passed = est >= 2.0 and lo > 0
    lines += ["## 判定（事先登记）", "",
              f"late-set − late-pointwise+answers（{' + '.join(GATE_GENS)}，合并 N）：{est:+.1f} [{lo:+.1f}, {hi:+.1f}] pp，"
              f"{n} 个集合 / {p} 道题。标准：≥ +2.0 且区间下限 > 0。结论：**{'通过' if passed else '未通过'}**。", ""]
    r = boot(gate_sets, "late-set", "late-pointwise")
    lines += [f"次要：late-set − late-pointwise（同一合并池）：{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}] pp。", ""]
    write_atomic_text(OUT / "report_late.md", "\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest-head")
    c = sub.add_parser("cache")
    c.add_argument("--backbone", default="qwen3-4b")
    c.add_argument("--batch-tokens", type=int, default=32768)
    t = sub.add_parser("train")
    t.add_argument("--cpu", action="store_true")
    sub.add_parser("analyze")
    args = ap.parse_args()
    {"selftest-head": selftest_head, "cache": cache, "train": train, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
