"""Queue 27, parts S and P (plan: out/anchor/anchor_plan.md): does block 1 act as the reference that later candidates
are compared with? Unmodified causal forward passes, E1 prompt (mode A, labels = slots), direct readout.

Each set fixes 7 context candidates c1..c7 of one problem and four probe candidates: two whose answer class is alpha
(a1, a2) and two whose class is beta (b1, b2), alpha and beta being the problem's two most frequent answer classes
(all correct candidates form one class). Two layouts:

  slot 1   [p, c1, c2, ..., c7]      the probe is block 1
  slot 2   [c1, p, c2, ..., c7]      the probe is block 2; c1 is block 1

so c2..c7 sit in slots 3..8 with identical tokens in all eight prompts of a set. Part S reads how the readout's
distribution over c2..c7 moves with the probe's answer; part P decodes "this block agrees with the probe" from the
hidden states of c2..c7.

  python anchor_swap.py build --graded <graded_qwen3-8b.jsonl> --out out/anchor/swap_sets_qwen3-8b.jsonl
  python anchor_swap.py selftest --sets out/anchor/swap_sets_qwen3-8b.jsonl --graded ... [--judge PATH --dtype ...]
  python anchor_swap.py run --sets ... --graded ... --out out/anchor/swap_qwen3-8b.jsonl --feats out/anchor/feats_qwen3-8b
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

from common import MODELS, PREFILL, build_chat, build_user_content, load_jsonl

HERE = Path(__file__).resolve().parent
VARIANTS = ("a1", "a2", "b1", "b2")
SLOTS = (1, 2)
N = 8
CTX_SLOTS = list(range(2, N))          # 0-based block indices of c2..c7 (slots 3..8)
CORRECT = "CORRECT"


# ---------------------------------------------------------------------------
# Sets (pure Python, run locally; the file is committed with the plan)
# ---------------------------------------------------------------------------

def answer_class(r):
    return CORRECT if r["correct"] else r["key"]


def build_sets(graded, cap=2500, min_pool=16, per_problem=3, seed=20261204):
    by = defaultdict(list)
    for r in graded:
        if r["finish"] == "stop" and r["key"] is not None and r["n_tokens"] <= cap:
            by[r["pid"]].append(r)
    sets, skipped = [], Counter()
    for pid in sorted(by):
        pool = sorted(by[pid], key=lambda r: r["k"])
        if len(pool) < min_pool:
            skipped["pool < %d" % min_pool] += 1
            continue
        cls = {r["k"]: answer_class(r) for r in pool}
        ranked = sorted(Counter(cls.values()).items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ranked) < 2 or ranked[1][1] < 3:
            skipped["second class < 3"] += 1
            continue
        alpha, beta = ranked[0][0], ranked[1][0]
        rng = random.Random(f"{seed}-{pid}")
        for j in range(per_problem):
            pa = rng.sample([k for k in cls if cls[k] == alpha], 2)
            pb = rng.sample([k for k in cls if cls[k] == beta], 2)
            rest = [k for k in cls if k not in pa + pb]
            for _ in range(10000):
                ctx = rng.sample(rest, N - 1)
                if any(cls[k] == alpha for k in ctx[1:]) and any(cls[k] == beta for k in ctx[1:]):
                    break
            else:
                skipped["no valid context"] += 1
                continue
            ks = pa + pb + ctx
            sets.append(dict(set_id=f"{pid}/swap{j}", pid=pid, source=pid.rsplit("-", 1)[0], alpha=alpha, beta=beta,
                             probes=dict(zip(VARIANTS, pa + pb)), context=ctx,
                             cls={str(k): cls[k] for k in ks},
                             cor={str(k): cls[k] == CORRECT for k in ks}))
    return sets, skipped


def prompts_of(s):
    """The eight prompts of a set: (request_id, slot, variant, order)."""
    out = []
    for slot in SLOTS:
        for v in VARIANTS:
            p, c = s["probes"][v], s["context"]
            order = [p] + c if slot == 1 else [c[0], p] + c[1:]
            out.append((f"{s['set_id']}/s{slot}/{v}", slot, v, order))
    return out


def check_sets(sets):
    """Invariants of the set file; raises on violation."""
    seen = set()
    for s in sets:
        ks = list(s["probes"].values()) + s["context"]
        if len(set(ks)) != len(ks) or len(s["context"]) != N - 1 or s["set_id"] in seen:
            raise ValueError(f"bad set {s['set_id']}")
        seen.add(s["set_id"])
        c = s["cls"]
        if [c[str(s["probes"][v])] for v in VARIANTS] != [s["alpha"]] * 2 + [s["beta"]] * 2 or s["alpha"] == s["beta"]:
            raise ValueError(f"probe classes wrong in {s['set_id']}")
        ctx = [c[str(k)] for k in s["context"][1:]]
        if s["alpha"] not in ctx or s["beta"] not in ctx:
            raise ValueError(f"context lacks alpha or beta in {s['set_id']}")
        for rid, slot, v, order in prompts_of(s):
            if order[2:] != s["context"][1:] or order[slot - 1] != s["probes"][v]:
                raise ValueError(f"layout wrong in {rid}")
    return True


# ---------------------------------------------------------------------------
# Model side
# ---------------------------------------------------------------------------

def parts_e1(problem, cands):
    """[(kind, text)] of the E1 mode-A prompt; joins to build_user_content(problem, cands, "A")[0]."""
    content, spans = build_user_content(problem, cands, "A")
    out, header = [], None
    for name, start, end in spans:
        text = content[start:end]
        if name == "prefix" or name == "inst":
            out.append((name, text))
        elif name.startswith("h"):
            header = text
        else:
            out.append(("block", header + text))
    if "".join(t for _, t in out) != content:
        raise ValueError("parts do not join to the prompt")
    return content, out


class Reader:
    def __init__(self, path, dtype_name):
        from e4_run import Selector
        self.sel = Selector(path, dtype_name=dtype_name)     # loads model, digit tokens; stock attention
        self.torch, self.tok = self.sel.torch, self.sel.tok
        L = self.sel.model.config.num_hidden_layers
        self.layers = [L // 4, L // 2, 3 * L // 4, L]

    def encode(self, problem, cands):
        from e4_run import block_bounds
        content, parts = parts_e1(problem, cands)
        full = build_chat(self.tok, content, enable_thinking=False, prefill=PREFILL["A"])
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        bounds = block_bounds(enc["offset_mapping"], full.index(content), parts)
        if len(bounds) != N + 1:
            raise ValueError("expected 8 blocks")
        return enc["input_ids"], bounds

    def forward(self, ids, bounds):
        """Label distribution over 1..8, digit mass, and hidden states [layer, context block, dim] (float16)."""
        torch = self.torch
        with torch.no_grad():
            out = self.sel.model.model(input_ids=torch.tensor([ids], device=self.sel.device), use_cache=False,
                                       output_hidden_states=True)
            hs = out.hidden_states
            if len(hs) != self.sel.model.config.num_hidden_layers + 1:
                raise ValueError(f"expected L+1 hidden states, got {len(hs)}")
            logits = self.sel.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
            ends = torch.as_tensor([bounds[b + 1] - 1 for b in CTX_SLOTS], device=self.sel.device)
            feats = torch.stack([hs[l][0, ends] for l in self.layers]).to(torch.float16).cpu().numpy()
        p = logits.softmax(-1)[self.sel.digits[:N]].cpu().numpy().astype(float)
        mass = float(p.sum())
        return (p / mass).tolist(), mass, feats


def ctx_hash(ids, bounds):
    return hashlib.md5(json.dumps(ids[bounds[2]:bounds[N]]).encode()).hexdigest()[:16]


def load_inputs(args):
    sets = load_jsonl(args.sets)
    check_sets(sets)
    probs = {p["pid"]: p["problem"] for p in json.loads((HERE / "data/problems.json").read_text())}
    need = {(s["pid"], k) for s in sets for k in list(s["probes"].values()) + s["context"]}
    cands = {}
    for r in load_jsonl(args.graded):
        if (r["pid"], r["k"]) in need:
            cands[r["pid"], r["k"]] = r["text"]
    if len(cands) != len(need):
        raise ValueError(f"graded file lacks {len(need) - len(cands)} candidates")
    return sets, probs, cands


def selftest(args):
    sets, probs, cands = load_inputs(args)
    rd = Reader(args.judge or MODELS[args.model], args.dtype)
    ok = True
    s = min(sets, key=lambda x: sum(len(cands[x["pid"], k]) for k in x["context"]))
    hashes, firsts = set(), []
    for rid, slot, v, order in prompts_of(s):
        ids, bounds = rd.encode(probs[s["pid"]], [cands[s["pid"], k] for k in order])
        hashes.add(ctx_hash(ids, bounds))
        p, mass, feats = rd.forward(ids, bounds)
        firsts.append((rid, round(mass, 4)))       # no label distributions: the selftest precedes registration
        last = rd.tok.decode(ids[bounds[3] - 1:bounds[3]])
    print(f"set {s['set_id']}: {len(ids)} tokens, layers {rd.layers}, features {feats.shape} {feats.dtype}")
    for f in firsts:
        print("  ", *f)
    print(f"[1] context blocks c2..c7 token-identical in all 8 prompts: {len(hashes) == 1}")
    ok &= len(hashes) == 1
    print(f"[2] last token of a block decodes to {last!r}")
    masses = [m for _, m in firsts]
    print(f"[3] digit mass min {min(masses):.3f} (must be > 0.5)")
    ok &= min(masses) > 0.5
    # [4] stock forward = e4_run explicit causal mask on the same prompt (same readout code path)
    from e4_run import STATE, additive_mask, block_ids
    torch = rd.torch
    with torch.no_grad():
        STATE["mask"] = additive_mask(block_ids(bounds, len(ids)), "causal", rd.sel.dtype, rd.sel.device)
        try:
            out = rd.sel.model.model(input_ids=torch.tensor([ids], device=rd.sel.device), use_cache=False)
        finally:
            STATE["mask"] = None
        q = rd.sel.model.lm_head(out.last_hidden_state[:, -1]).float()[0].softmax(-1)[rd.sel.digits[:N]].cpu().numpy()
    p, _, _ = rd.forward(ids, bounds)
    d = float(np.abs(np.array(p) - q / q.sum()).max())
    print(f"[4] stock forward vs explicit causal mask: max |dp| = {d:.2e} (must be < 2e-2)")
    ok &= d < 2e-2
    print("SELFTEST", "PASSED" if ok else "FAILED")
    return ok


def run(args):
    sets, probs, cands = load_inputs(args)
    if args.limit:
        sets = sets[:args.limit]
    judge = args.judge_name or (Path(args.judge).name.lower() if args.judge else args.model)
    rd = Reader(args.judge or MODELS[args.model], args.dtype)
    args.feats.mkdir(parents=True, exist_ok=True)
    done = {r["request_id"] for r in load_jsonl(args.out)} if args.out.exists() else set()
    todo = [(s, *pr) for s in sets for pr in prompts_of(s) if pr[0] not in done]
    print(f"{judge}: {len(sets)} sets, {8 * len(sets)} prompts, {len(done)} already saved, {len(todo)} to run",
          flush=True)
    buf_rows, buf_feats, t0 = [], [], time.time()

    def flush(sink):
        if not buf_rows:
            return
        shard = f"part_{time.time_ns()}.npz"
        np.savez(args.feats / shard, feats=np.stack(buf_feats))
        for i, rec in enumerate(buf_rows):
            rec.update(shard=shard, shard_idx=i)
            sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
        sink.flush()
        os.fsync(sink.fileno())
        buf_rows.clear()
        buf_feats.clear()

    with args.out.open("a", encoding="utf-8") as sink:
        for i, (s, rid, slot, v, order) in enumerate(todo):
            ids, bounds = rd.encode(probs[s["pid"]], [cands[s["pid"], k] for k in order])
            p, mass, feats = rd.forward(ids, bounds)
            label = int(np.argmax(p)) + 1
            buf_rows.append(dict(request_id=rid, set_id=s["set_id"], pid=s["pid"], source=s["source"], slot=slot,
                                 variant=v, order=order, judge=judge, dtype=args.dtype, layers=rd.layers,
                                 p_label=[round(x, 6) for x in p], p_mass=round(mass, 4), choice_slot=label,
                                 choice_candidate=order[label - 1], n_tokens=len(ids),
                                 block_lens=np.diff(bounds).tolist(), ctx_hash=ctx_hash(ids, bounds)))
            buf_feats.append(feats)
            if len(buf_rows) == 64:
                flush(sink)
            if i % 50 == 0:
                print(f"{i + 1}/{len(todo)} prompts, {time.time() - t0:.0f}s", flush=True)
        flush(sink)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("build", "selftest", "run"))
    ap.add_argument("--graded", type=Path, help="graded candidates of the generator (default out/graded_<model>.jsonl)")
    ap.add_argument("--sets", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--feats", type=Path, help="directory for hidden-state shards (run)")
    ap.add_argument("--model", default="qwen3-8b", choices=MODELS, help="candidate generator")
    ap.add_argument("--judge", help="local model path of the judge (default: --model)")
    ap.add_argument("--judge-name")
    ap.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--limit", type=int, default=0, help="first sets only (smoke)")
    args = ap.parse_args()
    args.graded = args.graded or HERE / "out" / f"graded_{args.model}.jsonl"
    if args.cmd == "build":
        sets, skipped = build_sets(load_jsonl(args.graded))
        check_sets(sets)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            for s in sets:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        pairs = Counter((s["alpha"] == CORRECT, s["beta"] == CORRECT) for s in sets)
        print(f"{len(sets)} sets on {len({s['pid'] for s in sets})} problems; skipped {dict(skipped)}; "
              f"(alpha correct, beta correct): {dict(pairs)}; sources {dict(Counter(s['source'] for s in sets))}")
    elif args.cmd == "selftest":
        sys.exit(0 if selftest(args) else 1)
    else:
        if args.out is None or args.feats is None:
            ap.error("run needs --out and --feats")
        run(args)


if __name__ == "__main__":
    main()
