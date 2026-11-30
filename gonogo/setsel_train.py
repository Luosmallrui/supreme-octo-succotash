"""Set-selector pilot: one forward pass scores all N candidates, with no printed labels (label-free pointer readout).

Layout: "Problem: ... Below are N candidate solutions ..." followed by N blocks, each "Candidate solution:\\n<text>" plus a
fixed suffix whose last token is the block's score token. A linear head on the final hidden state of each score token
gives one logit per candidate; the choice is the argmax (softmax over the N logits). The backbone is frozen and adapted
with LoRA; LoRA and the head are trained with a listwise loss that allows several correct candidates,
    loss = logsumexp(s) - logsumexp(s[correct]).

Arms differ only in how candidate blocks see each other (attention inside a block is always causal, the prefix never
sees the blocks):
  isolated   no attention between blocks; shared position ids (every block starts after the prefix). Pointwise
             scoring, order-invariant by construction (as InvariRank / Prism-1).
  symmetric  every block attends to every other block in both directions; shared position ids. Order-invariant by
             construction and the candidates can compare each other.
  interact   as isolated, except that the score tokens of different blocks attend to each other (as Set-Encoder).
  causal     standard causal attention, sequential position ids; trained on shuffled orders, evaluated on --orders
             random orders (scores averaged); the conventional listwise baseline.

Review arms (queue 22, plan out/setsel/review_plan.md): the causal arm's input, token for token, followed by a review
block with one line per distinct final answer (in order of first appearance), "Final answer: <key>\\nIs this final
answer correct? Verdict:"; the score is read at the last token of each line, so every score has seen every candidate.
Stock causal attention (no custom mask), sequential position ids. Each candidate gets its answer line's score.
  review       one random order per set, the same orders as the causal arm's training.
  review-cons  two independent orders per set: mean listwise loss plus LAMBDA_CONS x symmetric KL between the two
               answer distributions (exploratory arm, not part of the gate).

  python setsel_train.py selftest --backbone qwen3-4b --sets ... --graded ... --problems ...
  python setsel_train.py train --arm symmetric --backbone qwen3-4b --sets out/setsel/train_sets.jsonl \\
      --graded out/setsel/graded_train_qwen3-4b.jsonl --problems data/math_train.json --out out/setsel/ckpt/symmetric
  python setsel_train.py eval --arm symmetric --backbone qwen3-4b --ckpt out/setsel/ckpt/symmetric \\
      --sets out/setsel/eval_sets_qwen3-4b.jsonl --graded out/graded_qwen3-4b.jsonl --problems data/problems.json \\
      --out out/setsel/eval_symmetric_qwen3-4b.jsonl
"""
import argparse
import contextlib
import gc
import json
import math
import os
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, dump_jsonl, load_jsonl  # noqa: E402
from e4_run import STATE, block_ids, install_attention, position_ids  # noqa: E402

BLOCK_ARMS = ("isolated", "symmetric", "interact", "causal")       # queue 20: scores at each block's end
REVIEW_ARMS = ("review", "review-cons")
ARMS = BLOCK_ARMS + REVIEW_ARMS
SEQUENTIAL_ARMS = ("causal",) + REVIEW_ARMS      # sequential position ids and several evaluation orders
SCORE_SUFFIX = "\n\nIs this candidate solution correct? Verdict:"
REVIEW_HEAD = "\n\nReview. The candidate solutions above reach the following final answers."
REVIEW_LINE = ("\n\nFinal answer: ", "\nIs this final answer correct? Verdict:")
MAX_ANSWER_TOKENS = 48
LAMBDA_CONS = 1.0
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
HERE = Path(__file__).resolve().parent


def sdpa_guard():
    """Attention kernels allowed: memory-efficient or flash, never the math fallback, which materialises the full
    L x L attention matrix per head; an ineligible call then fails loudly instead of silently running slow and large.
    SETSEL_SDPA=any lifts the restriction."""
    if os.environ.get("SETSEL_SDPA", "") == "any":
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION])


# ---------------------------------------------------------------------------- layout (pure Python)
def encode_set(tok, problem, texts, max_block=1024, head=256):
    """Token ids, block bounds [b_0..b_N] and score-token positions for one ordered set."""
    prefix = (f"Problem:\n{problem.strip()}\n\nBelow are {len(texts)} candidate solutions to this problem, in no "
              f"particular order. Some of them may be incorrect.\n\n")
    ids = tok.encode(prefix, add_special_tokens=False)
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and tok("a").input_ids[:1] == [bos]:   # Llama-style tokenizers expect a BOS token
        ids = [bos] + ids
    bounds, score = [len(ids)], []
    gap = tok.encode(" [...] ", add_special_tokens=False)
    suffix = tok.encode(SCORE_SUFFIX, add_special_tokens=False)
    for t in texts:
        b = tok.encode("Candidate solution:\n" + t.strip(), add_special_tokens=False)
        if len(b) > max_block:
            b = b[:head] + gap + b[-(max_block - head - len(gap)):]
        b = b + suffix
        ids += b
        bounds.append(len(ids))
        score.append(len(ids) - 1)
    return ids, bounds, score


def encode_review(tok, problem, texts, keys, max_block=1024, head=256):
    """encode_set's tokens for the ordered set, then the review block. keys: final-answer key of each block, in the
    same order. Returns ids, block bounds, score positions (one per review line) and the line keys."""
    ids, bounds, _ = encode_set(tok, problem, texts, max_block, head)
    ids = ids + tok.encode(REVIEW_HEAD, add_special_tokens=False)
    pre = tok.encode(REVIEW_LINE[0], add_special_tokens=False)
    post = tok.encode(REVIEW_LINE[1], add_special_tokens=False)
    gap = tok.encode(" [...]", add_special_tokens=False)
    lines, score = [], []
    for k in keys:
        if k in lines:
            continue
        lines.append(k)
        a = tok.encode(k, add_special_tokens=False)
        if len(a) > MAX_ANSWER_TOKENS:
            a = a[:MAX_ANSWER_TOKENS] + gap
        ids = ids + pre + a + post
        score.append(len(ids) - 1)
    return ids, bounds, score, lines


def listwise_loss(torch, logits, cor):
    """Multiple-positive marginal likelihood: logsumexp over all minus logsumexp over the correct entries."""
    return torch.logsumexp(logits, 0) - torch.logsumexp(logits[cor], 0)


def sym_kl(torch, za, zb):
    """Symmetric KL between the softmax distributions of two aligned logit vectors (mean of both directions)."""
    la, lb = torch.log_softmax(za, 0), torch.log_softmax(zb, 0)
    return 0.5 * ((la.exp() * (la - lb)).sum() + (lb.exp() * (lb - la)).sum())


def allowed_arm(bq, bk, qi, ki, arm, sq, sk):
    """Boolean attention pattern (torch tensors): rows = queries, columns = keys."""
    ok = ki[None, :] <= qi[:, None]
    cross = (bq[:, None] >= 0) & (bk[None, :] >= 0) & (bq[:, None] != bk[None, :])
    if arm == "causal":
        return ok
    if arm == "isolated":
        return ok & ~cross
    if arm == "symmetric":
        return ok | cross
    if arm == "interact":
        return (ok & ~cross) | (cross & sq[:, None] & sk[None, :])
    raise ValueError(arm)


def build_mask(blk, score_pos, arm, dtype, device, chunk=4096):
    import torch
    L = len(blk)
    Lp = (L + 7) // 8 * 8
    mask = torch.full((Lp, Lp), torch.finfo(dtype).min, dtype=dtype, device=device)
    b = torch.as_tensor(blk, device=device)
    s = torch.zeros(L, dtype=torch.bool, device=device)
    s[torch.as_tensor(score_pos, device=device)] = True
    idx = torch.arange(L, device=device)
    for c in range(0, L, chunk):
        q = idx[c:c + chunk]
        mask[c:c + len(q), :L].masked_fill_(allowed_arm(b[q], b, q, idx, arm, s[q], s), 0.0)
    return mask[:L, :L][None, None]


# ---------------------------------------------------------------------------- model
class SetSelector:
    def __init__(self, backbone, dtype_name="bfloat16", lora_r=16, ckpt=None, train=False, device="cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model
        install_attention()
        self.torch, self.device = torch, device
        path = MODELS.get(backbone, backbone)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.dtype = torch.float32 if dtype_name == "float32" else torch.bfloat16
        base = AutoModelForCausalLM.from_pretrained(path, torch_dtype=self.dtype, attn_implementation="sdpa")
        if ckpt:
            self.model = PeftModel.from_pretrained(base, os.path.join(ckpt, "lora"), is_trainable=train)
        else:
            cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, target_modules=LORA_TARGETS,
                             bias="none")
            self.model = get_peft_model(base, cfg)
        self.model.to(device)
        hidden = base.config.hidden_size
        self.head = torch.nn.Linear(hidden, 1).to(device=device, dtype=torch.float32)
        if ckpt:
            self.head.load_state_dict(torch.load(os.path.join(ckpt, "head.pt"), map_location=device))
        else:
            torch.nn.init.normal_(self.head.weight, std=0.02)
            torch.nn.init.zeros_(self.head.bias)
        if train:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            base.config.use_cache = False
            self.model.train()
        else:
            self.model.eval()

    def inner(self):
        return self.model.get_base_model().model   # decoder stack (Qwen3Model / LlamaModel), final norm applied

    def forward(self, ids, bounds, score, arm, stock=None):
        """Logits at the score positions. The custom mask is left installed (call clear() after backward).
        Review arms run the stock causal forward (no mask) unless stock=False asks for the explicit causal mask."""
        torch = self.torch
        L = len(ids)
        blk = block_ids(bounds, L)
        pos = position_ids(bounds, L, shared=arm not in SEQUENTIAL_ARMS)
        if stock is None:
            stock = arm in REVIEW_ARMS
        mask_arm = "causal" if arm in REVIEW_ARMS else arm
        STATE["mask"] = None if stock else build_mask(blk, score, mask_arm, self.dtype, self.device)
        out = self.inner()(input_ids=torch.tensor([ids], device=self.device),
                           position_ids=torch.as_tensor(pos[None], device=self.device), use_cache=False)
        h = out.last_hidden_state[0, torch.as_tensor(score, device=self.device)].float()
        return self.head(h).squeeze(-1)

    @staticmethod
    def clear():
        STATE["mask"] = None

    def save(self, out):
        os.makedirs(out, exist_ok=True)
        self.model.save_pretrained(os.path.join(out, "lora"))
        self.torch.save(self.head.state_dict(), os.path.join(out, "head.pt"))


# ---------------------------------------------------------------------------- data
def load_data(args):
    sets = load_jsonl(args.sets)
    texts = {}
    for r in load_jsonl(args.graded):
        texts[r["pid"], r["k"]] = r["text"]
    probs = {}
    for f in args.problems.split(","):
        for p in json.load(open(f, encoding="utf-8")):
            probs[p["pid"]] = p["problem"]
    return sets, texts, probs


def set_texts(s, texts, order):
    return [texts[s["pid"], s["ks"][i]] for i in order]


def review_forward(sel, s, order, texts, probs, arm, max_block, stock=None):
    """Review-arm logits (one per distinct answer, in order of first appearance under `order`), the line keys, which
    lines are correct, and the token counts (all, review block)."""
    keys = [s["key"][j] for j in order]
    ids, bounds, score, lines = encode_review(sel.tok, probs[s["pid"]], set_texts(s, texts, order), keys, max_block)
    good = {k for k, c in zip(s["key"], s["cor"]) if c}
    cor = sel.torch.tensor([k in good for k in lines], device=sel.device)
    return sel.forward(ids, bounds, score, arm, stock=stock), lines, cor, (len(ids), len(ids) - bounds[-1])


def score_set(sel, s, texts, probs, arm, n_orders, max_block):
    """Evaluation record for one set: scores in the set's canonical candidate order for each of n_orders random orders
    (seeded by the set id, so every arm sees the same orders). Review arms give each candidate its answer's score."""
    rng = random.Random(zlib.crc32(s["set_id"].encode()))
    per_order, orders, toks = [], [], []
    for _ in range(n_orders):
        order = list(range(s["N"]))
        rng.shuffle(order)
        if arm in REVIEW_ARMS:
            z, lines, _, n = review_forward(sel, s, order, texts, probs, arm, max_block)
            z = z.cpu().numpy()
            back = np.array([z[lines.index(k)] for k in s["key"]])
            toks.append(list(n))
        else:
            ids, bounds, score = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, order), max_block)
            logits = sel.forward(ids, bounds, score, arm).cpu().numpy()
            back = np.empty(s["N"])
            back[order] = logits            # scores in the set's canonical candidate order
        sel.clear()
        per_order.append(back.round(5).tolist())
        orders.append(order)
    row = dict(set_id=s["set_id"], pid=s["pid"], N=s["N"], arm=arm, scores=per_order, cor=s["cor"], key=s["key"])
    if arm in REVIEW_ARMS:
        row.update(orders=orders, tokens=toks)
    return row


# ---------------------------------------------------------------------------- commands
def train(args):
    torch = __import__("torch")
    sets, texts, probs = load_data(args)
    rng = random.Random(args.seed)
    rng2 = random.Random(args.seed + 1_000_003)    # review-cons' second order; leaves rng's sequence unchanged
    rng.shuffle(sets)
    if args.max_sets:
        sets = sets[:args.max_sets]
    torch.manual_seed(args.seed)
    sel = SetSelector(args.backbone, lora_r=args.lora_r, train=True)
    lora = [p for p in sel.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": sel.head.parameters(), "lr": args.lr_head}],
                            weight_decay=0.0)
    steps = math.ceil(len(sets) * args.epochs / args.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, 1 - s / max(1, steps)))
    log, t0, step, run = [], time.time(), 0, []
    guard = contextlib.ExitStack()
    guard.enter_context(sdpa_guard())       # global backend flags: also hold in the backward and recompute passes
    opt.zero_grad()
    for ep in range(args.epochs):
        for i, s in enumerate(sets):
            order = list(range(s["N"]))
            rng.shuffle(order)
            if args.arm in REVIEW_ARMS:        # stock causal forward: no global mask, so two graphs can coexist
                logits, lines, cor, _ = review_forward(sel, s, order, texts, probs, args.arm, args.max_block)
                loss = listwise_loss(torch, logits, cor)
                if args.arm == "review-cons":
                    order2 = list(range(s["N"]))
                    rng2.shuffle(order2)
                    z2, lines2, _, _ = review_forward(sel, s, order2, texts, probs, args.arm, args.max_block)
                    z2 = z2[[lines2.index(k) for k in lines]]          # aligned to the first order's lines
                    loss = 0.5 * (loss + listwise_loss(torch, z2, cor)) + LAMBDA_CONS * sym_kl(torch, logits, z2)
            else:
                ids, bounds, score = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, order), args.max_block)
                cor = torch.tensor([s["cor"][j] for j in order], device=sel.device)
                logits = sel.forward(ids, bounds, score, args.arm)
                loss = listwise_loss(torch, logits, cor)
            (loss / args.accum).backward()
            sel.clear()                      # after backward: checkpointed layers are recomputed with the mask
            run.append((loss.item(), bool(cor[int(logits.argmax())])))
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(lora + list(sel.head.parameters()), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
                if step % args.log_every == 0:
                    l, a = np.mean([x[0] for x in run]), np.mean([x[1] for x in run])
                    log.append(dict(step=step, loss=float(l), train_acc=float(a), seconds=round(time.time() - t0)))
                    print(f"[{args.arm}] step {step}/{steps} loss {l:.3f} train-acc {a:.3f} {time.time() - t0:.0f}s",
                          flush=True)
                    run = []
    guard.close()
    sel.save(args.out)
    Path(args.out, "train_log.json").write_text(json.dumps(dict(args=vars(args), log=log), indent=1), encoding="utf-8")
    print(f"saved {args.out}")


def evaluate(args):
    torch = __import__("torch")
    sets, texts, probs = load_data(args)
    if args.limit:
        sets = sets[:args.limit]
    sel = SetSelector(args.backbone, ckpt=args.ckpt)
    n_orders = args.orders if args.arm in SEQUENTIAL_ARMS else 1
    rows, t0 = [], time.time()
    with torch.no_grad(), sdpa_guard():
        for i, s in enumerate(sets):
            rows.append(score_set(sel, s, texts, probs, args.arm, n_orders, args.max_block))
            if (i + 1) % 100 == 0:
                print(f"[{args.arm}] scored {i + 1}/{len(sets)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)   # no abspath: getcwd() can fail on the NFS home
    dump_jsonl(rows, args.out)
    print(f"wrote {len(rows)} -> {args.out}")


def longest_set(tok, sets, texts, N, max_block):
    """The N-candidate set with the most block tokens (exact: blocks are capped at max_block, plus the suffix)."""
    suffix = len(tok.encode(SCORE_SUFFIX, add_special_tokens=False))
    cache = {}

    def blen(pid, k):
        if (pid, k) not in cache:
            n = len(tok.encode("Candidate solution:\n" + texts[pid, k].strip(), add_special_tokens=False))
            cache[pid, k] = min(n, max_block) + suffix
        return cache[pid, k]
    cand = [s for s in sets if s["N"] == N]
    lens = np.array([sum(blen(s["pid"], k) for k in s["ks"]) for s in cand])
    return cand[int(lens.argmax())], lens


def load_pool(sets_path, graded_path, problem_paths):
    a = argparse.Namespace(sets=str(sets_path), graded=str(graded_path), problems=",".join(map(str, problem_paths)))
    return load_data(a)


def selftest(args):
    """Order-invariant arms: reversing the blocks must permute the scores; causal: explicit mask = stock forward.
    Then, with the efficient attention kernel only: forward + backward on the longest N=8 training set (training
    configuration: bf16, gradient checkpointing) and forward on the longest N=16 evaluation set, with peak memory."""
    torch = __import__("torch")
    sets, texts, probs = load_data(args)
    s = next(x for x in sets if x["N"] == 4)
    sel = SetSelector(args.backbone, dtype_name="float32")
    sel.model.eval()
    ok = True
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)} {total:.0f} GiB; attention kernels: "
          + ("any (SETSEL_SDPA=any)" if os.environ.get("SETSEL_SDPA") == "any" else "efficient / flash only"))
    # exactness checks in fp32, any kernel (the unmasked stock pass uses GQA, which the efficient kernel may lack)
    with torch.no_grad():
        order = list(range(s["N"]))
        rev = order[::-1]
        ids, bounds, score = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, order), args.max_block)
        print(f"set {s['set_id']}: {len(ids)} tokens, blocks {np.diff(bounds).tolist()}")
        for arm in BLOCK_ARMS:
            a = sel.forward(ids, bounds, score, arm).cpu().numpy()
            ids2, bounds2, score2 = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, rev), args.max_block)
            b = sel.forward(ids2, bounds2, score2, arm).cpu().numpy()[::-1]
            sel.clear()
            d = float(np.abs(a - b).max())
            want = arm != "causal"
            print(f"[{arm}] max |score change| when the blocks are reversed: {d:.2e}"
                  + ("  (must be ~0)" if want else "  (may differ)"))
            ok &= (d < 1e-3) if want else True
        # explicit causal mask vs the stock causal forward pass (no mask installed)
        a = sel.forward(ids, bounds, score, "causal").cpu().numpy()
        sel.clear()
        b = sel.forward(ids, bounds, score, "causal", stock=True).cpu().numpy()
        d = float(np.abs(a - b).max())
        print(f"[causal] explicit mask vs stock forward: max |diff| {d:.2e}  (must be ~0)")
        ok &= d < 1e-3
    del sel
    gc.collect()
    torch.cuda.empty_cache()

    # training configuration on the longest N=8 training set: forward + backward, peak memory, gradients reach LoRA
    sel2 = SetSelector(args.backbone, train=True)
    if Path(args.train_sets).exists():
        tsets, ttexts, tprobs = load_pool(args.train_sets, args.train_graded, [args.train_problems])
        src = "training"
    else:
        tsets, ttexts, tprobs, src = sets, texts, probs, "evaluation (no training sets yet)"
    s8, lens8 = longest_set(sel2.tok, tsets, ttexts, 8, args.max_block)
    print(f"N=8 {src} sets: {len(lens8)}, block tokens median {np.median(lens8):.0f}, "
          f"p99 {np.percentile(lens8, 99):.0f}, max {lens8.max()}")
    ids, bounds, score = encode_set(sel2.tok, tprobs[s8["pid"]], set_texts(s8, ttexts, list(range(8))), args.max_block)
    try:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with sdpa_guard():
            logits = sel2.forward(ids, bounds, score, "symmetric")
            cor = torch.tensor(s8["cor"], device=sel2.device)
            loss = torch.logsumexp(logits, 0) - torch.logsumexp(logits[cor], 0)
            loss.backward()
        sel2.clear()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        g = sum(float(p.grad.abs().sum()) for p in sel2.model.parameters() if p.grad is not None)
        print(f"[train] longest N=8 set {s8['set_id']}: {len(ids)} tokens, symmetric forward+backward "
              f"{time.time() - t:.1f}s, peak {peak:.1f} of {total:.0f} GiB; loss {float(loss):.3f}, "
              f"|grad| on LoRA {g:.3e}")
        ok &= g > 0 and peak < 0.85 * total
    except Exception as e:            # no eligible kernel, or out of memory
        sel2.clear()
        print(f"[train] longest N=8 set {s8['set_id']}: {len(ids)} tokens FAILED: {type(e).__name__}: {e}")
        ok = False
    sel2.model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()

    # evaluation configuration on the longest N=16 set of each MATH500 pool: forward only, peak memory
    sel2.model.eval()
    pools = [(args.sets, args.graded)] + [p.split(":") for p in args.extra_eval.split(",") if p]
    for sp, gp in pools:
        if not (Path(sp).exists() and Path(gp).exists()):
            print(f"[eval] {sp}: not found, skipped")
            continue
        esets, etexts, eprobs = load_pool(sp, gp, [args.problems])
        s16, lens16 = longest_set(sel2.tok, esets, etexts, 16, args.max_block)
        ids, bounds, score = encode_set(sel2.tok, eprobs[s16["pid"]], set_texts(s16, etexts, list(range(16))),
                                        args.max_block)
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            with torch.no_grad(), sdpa_guard():
                sel2.forward(ids, bounds, score, "symmetric")
            sel2.clear()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"[eval] {Path(sp).name}: {len(lens16)} N=16 sets, block tokens max {lens16.max()}; longest "
                  f"{s16['set_id']} {len(ids)} tokens forward {time.time() - t:.1f}s, peak {peak:.1f} GiB")
            ok &= peak < 0.85 * total
        except Exception as e:
            sel2.clear()
            print(f"[eval] {Path(sp).name}: longest N=16 set {len(ids)} tokens FAILED: {type(e).__name__}: {e}")
            ok = False
    print("SELFTEST", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


def review_pools(args):
    """(name, sets, texts, probs) for the training sets and every evaluation pool given."""
    out = []
    if Path(args.train_sets).exists():
        out.append(("train",) + tuple(load_pool(args.train_sets, args.train_graded, [args.train_problems])))
    for spec in [f"{args.sets}:{args.graded}"] + [p for p in args.extra_eval.split(",") if p]:
        sp, gp = spec.split(":")
        out.append((Path(sp).name,) + tuple(load_pool(sp, gp, args.problems.split(","))))
    return out


def selftest_review(args):
    """Queue 22 checks (plan out/setsel/review_plan.md); any failure stops the queue.
    1 the causal path is unchanged: the queue-20 causal checkpoint reproduces its stored scores (first 20 sets, 3 orders)
    2 the review input: causal tokens unchanged, one line per distinct answer in order of first appearance, scores at
      the last token of each line (all pools)
    3 the stock causal forward equals the explicit causal mask on a review input (fp32), and the first review line
      depends on the last candidate
    4 answer alignment across orders: the symmetric KL is 0 for the same distribution, > 0 otherwise
    5 memory with the efficient/flash kernels: review-cons forward+backward (two orders) on the longest N=8 training
      set, review forward on the longest N=16 set of each evaluation pool"""
    torch = __import__("torch")
    from transformers import AutoTokenizer
    ok = True
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)} {total:.0f} GiB; attention kernels: "
          + ("any (SETSEL_SDPA=any)" if os.environ.get("SETSEL_SDPA") == "any" else "efficient / flash only"))

    # 4 (no model needed)
    g = torch.Generator().manual_seed(0)
    keys_a = ["7", "12", "3", "5"]
    za = torch.randn(4, generator=g, dtype=torch.float64)
    perm = [2, 0, 3, 1]
    keys_b = [keys_a[i] for i in perm]
    zb = za[perm]
    aligned = zb[[keys_b.index(k) for k in keys_a]]
    d0, d1 = float(sym_kl(torch, za, aligned)), float(sym_kl(torch, za, zb))
    print(f"[4] symmetric KL after alignment {d0:.2e} (must be ~0); without alignment {d1:.3f} (must be > 0)")
    ok &= d0 < 1e-12 and d1 > 1e-3

    # 2 (tokenizer only)
    tok = AutoTokenizer.from_pretrained(MODELS.get(args.backbone, args.backbone))
    post = tok.encode(REVIEW_LINE[1], add_special_tokens=False)
    pools = review_pools(args)
    rng = random.Random(0)
    for name, sets, texts, probs in pools:
        bad, lens = 0, []
        for s in rng.sample(sets, min(200, len(sets))):
            order = list(range(s["N"]))
            rng.shuffle(order)
            keys = [s["key"][j] for j in order]
            tx = set_texts(s, texts, order)
            base, _, _ = encode_set(tok, probs[s["pid"]], tx, args.max_block)
            ids, bounds, score, lines = encode_review(tok, probs[s["pid"]], tx, keys, args.max_block)
            good = (ids[:len(base)] == base and bounds[-1] == len(base) and lines == list(dict.fromkeys(keys))
                    and len(score) == len(lines) and score == sorted(score) and score[-1] == len(ids) - 1
                    and all(ids[p - len(post) + 1:p + 1] == post for p in score))
            bad += not good
            lens.append(len(ids) - len(base))
        print(f"[2] {name}: {min(200, len(sets))} sets, {bad} malformed review inputs; review block tokens "
              f"median {int(np.median(lens))}, max {max(lens)}")
        ok &= bad == 0

    # 1 the causal path, with the evaluation code itself
    esets, etexts, eprobs = pools[1 if pools[0][0] == "train" else 0][1:]
    stored = {r["set_id"]: r for r in load_jsonl(args.causal_scores)}
    sel = SetSelector(args.backbone, ckpt=args.causal_ckpt)
    worst = 0.0
    with torch.no_grad(), sdpa_guard():
        for s in esets[:20]:
            row = score_set(sel, s, etexts, eprobs, "causal", 3, args.max_block)
            worst = max(worst, float(np.abs(np.array(row["scores"]) - np.array(stored[s["set_id"]]["scores"])).max()))
    print(f"[1] causal checkpoint vs stored scores, 20 sets x 3 orders: max |diff| {worst:.2e} (must be <= 0.05)")
    ok &= worst <= 0.05
    del sel
    gc.collect()
    torch.cuda.empty_cache()

    # 3 stock causal = explicit causal mask on a review input; full context at the first review line (fp32)
    sel = SetSelector(args.backbone, dtype_name="float32")
    sel.model.eval()
    s = next(x for x in esets if x["N"] == 4 and len(set(x["key"])) >= 2)
    order = list(range(4))
    with torch.no_grad():
        za, lines, _, _ = review_forward(sel, s, order, etexts, eprobs, "review", args.max_block, stock=True)
        zm, _, _, _ = review_forward(sel, s, order, etexts, eprobs, "review", args.max_block, stock=False)
        sel.clear()
        d = float((za - zm).abs().max())
        tx = set_texts(s, etexts, order)
        tx[-1] = tx[-1] + "\nNote."
        ids, bounds, score, _ = encode_review(sel.tok, eprobs[s["pid"]], tx, [s["key"][j] for j in order],
                                             args.max_block)
        zc = sel.forward(ids, bounds, score, "review")
        moved = float((zc[0] - za[0]).abs())
    print(f"[3] set {s['set_id']}: {len(lines)} review lines; stock vs explicit causal mask max |diff| {d:.2e} "
          f"(must be ~0); editing the last candidate moves the first line's score by {moved:.2e} (must be > 0)")
    ok &= d < 1e-3 and moved > 1e-5
    del sel
    gc.collect()
    torch.cuda.empty_cache()

    # 5 memory in the training and evaluation configurations
    sel = SetSelector(args.backbone, train=True)

    def longest(sets, texts, probs, N):
        cand = [x for x in sets if x["N"] == N]
        n = [len(encode_review(tok, probs[x["pid"]], set_texts(x, texts, list(range(N))), x["key"], args.max_block)[0])
             for x in cand]
        return cand[int(np.argmax(n))], max(n)

    name, tsets, ttexts, tprobs = pools[0]
    s8, n8 = longest(tsets, ttexts, tprobs, 8)
    try:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        with sdpa_guard():
            o1, o2 = list(range(8)), list(range(8))[::-1]
            z1, l1, cor, _ = review_forward(sel, s8, o1, ttexts, tprobs, "review-cons", args.max_block)
            z2, l2, _, _ = review_forward(sel, s8, o2, ttexts, tprobs, "review-cons", args.max_block)
            z2 = z2[[l2.index(k) for k in l1]]
            loss = 0.5 * (listwise_loss(torch, z1, cor) + listwise_loss(torch, z2, cor)) \
                + LAMBDA_CONS * sym_kl(torch, z1, z2)
            loss.backward()
        sel.clear()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        gsum = sum(float(p.grad.abs().sum()) for p in sel.model.parameters() if p.grad is not None)
        print(f"[5] {name} longest N=8 set {s8['set_id']}: {n8} tokens per order, review-cons forward+backward "
              f"(2 orders) {time.time() - t:.1f}s, peak {peak:.1f} of {total:.0f} GiB; loss {loss.item():.3f}, "
              f"|grad| on LoRA {gsum:.3e}")
        ok &= gsum > 0 and peak < 0.85 * total
    except Exception as e:
        sel.clear()
        print(f"[5] {name} longest N=8 set: FAILED: {type(e).__name__}: {e}")
        ok = False
    sel.model.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    sel.model.eval()
    for name, sets, texts, probs in pools:
        if name == "train" or not any(x["N"] == 16 for x in sets):
            continue
        s16, n16 = longest(sets, texts, probs, 16)
        try:
            torch.cuda.reset_peak_memory_stats()
            t = time.time()
            with torch.no_grad(), sdpa_guard():
                review_forward(sel, s16, list(range(16)), texts, probs, "review", args.max_block)
            sel.clear()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f"[5] {name} longest N=16 set {s16['set_id']}: {n16} tokens, review forward {time.time() - t:.1f}s, "
                  f"peak {peak:.1f} GiB")
            ok &= peak < 0.85 * total
        except Exception as e:
            sel.clear()
            print(f"[5] {name} longest N=16 set: FAILED: {type(e).__name__}: {e}")
            ok = False
    print("SELFTEST-REVIEW", "PASS" if ok else "FAIL")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common_args = argparse.ArgumentParser(add_help=False)
    common_args.add_argument("--backbone", default="qwen3-4b")
    common_args.add_argument("--sets", required=True)
    common_args.add_argument("--graded", required=True)
    common_args.add_argument("--problems", required=True, help="comma-separated problem files")
    common_args.add_argument("--max-block", type=int, default=1024)
    t = sub.add_parser("train", parents=[common_args])
    t.add_argument("--arm", required=True, choices=ARMS)
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-head", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=20)
    t.add_argument("--lora-r", type=int, default=16)
    t.add_argument("--max-sets", type=int, default=0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=10)
    e = sub.add_parser("eval", parents=[common_args])
    e.add_argument("--arm", required=True, choices=ARMS)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--orders", type=int, default=3, help="causal and review arms: random orders scored")
    e.add_argument("--limit", type=int, default=0)
    st = sub.add_parser("selftest", parents=[common_args])
    st.add_argument("--train-sets", default=str(HERE / "out" / "setsel" / "train_sets.jsonl"))
    st.add_argument("--train-graded", default=str(HERE / "out" / "setsel" / "graded_train_qwen3-4b.jsonl"))
    st.add_argument("--train-problems", default=str(HERE / "data" / "math_train.json"))
    st.add_argument("--extra-eval", default=f"{HERE / 'out' / 'setsel' / 'eval_sets_qwen3-8b.jsonl'}:"
                                            f"{HERE / 'out' / 'graded_qwen3-8b.jsonl'}",
                    help="more sets:graded pairs whose longest N=16 set is checked")
    sr = sub.add_parser("selftest-review", parents=[common_args])
    D = HERE / "out" / "setsel"
    sr.add_argument("--train-sets", default=str(D / "train_sets.jsonl"))
    sr.add_argument("--train-graded", default=str(D / "graded_train_qwen3-4b.jsonl"))
    sr.add_argument("--train-problems", default=str(HERE / "data" / "math_train.json"))
    sr.add_argument("--extra-eval", default=f"{D / 'eval_sets_heldout-qwen3-4b.jsonl'}:{D / 'graded_train_qwen3-4b.jsonl'},"
                                            f"{D / 'eval_sets_qwen3-8b.jsonl'}:{HERE / 'out' / 'graded_qwen3-8b.jsonl'}",
                    help="more sets:graded pairs (problems from --problems, comma-separated files)")
    sr.add_argument("--causal-ckpt", default=str(D / "ckpt" / "causal"))
    sr.add_argument("--causal-scores", default=str(D / "eval_causal_qwen3-4b.jsonl"),
                    help="stored scores of the --sets pool from that checkpoint")
    args = ap.parse_args()
    {"train": train, "eval": evaluate, "selftest": selftest, "selftest-review": selftest_review}[args.cmd](args)


if __name__ == "__main__":
    main()
