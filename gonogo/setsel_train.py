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

  python setsel_train.py selftest --backbone qwen3-4b --sets ... --graded ... --problems ...
  python setsel_train.py train --arm symmetric --backbone qwen3-4b --sets out/setsel/train_sets.jsonl \\
      --graded out/setsel/graded_train_qwen3-4b.jsonl --problems data/math_train.json --out out/setsel/ckpt/symmetric
  python setsel_train.py eval --arm symmetric --backbone qwen3-4b --ckpt out/setsel/ckpt/symmetric \\
      --sets out/setsel/eval_sets_qwen3-4b.jsonl --graded out/graded_qwen3-4b.jsonl --problems data/problems.json \\
      --out out/setsel/eval_symmetric_qwen3-4b.jsonl
"""
import argparse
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

ARMS = ("isolated", "symmetric", "interact", "causal")
SCORE_SUFFIX = "\n\nIs this candidate solution correct? Verdict:"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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

    def forward(self, ids, bounds, score, arm, stock=False):
        """Logits for the N candidates. The custom mask is left installed (call clear() after backward)."""
        torch = self.torch
        L = len(ids)
        blk = block_ids(bounds, L)
        pos = position_ids(bounds, L, shared=arm != "causal")
        STATE["mask"] = None if stock else build_mask(blk, score, arm, self.dtype, self.device)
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


# ---------------------------------------------------------------------------- commands
def train(args):
    torch = __import__("torch")
    sets, texts, probs = load_data(args)
    rng = random.Random(args.seed)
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
    opt.zero_grad()
    for ep in range(args.epochs):
        for i, s in enumerate(sets):
            order = list(range(s["N"]))
            rng.shuffle(order)
            ids, bounds, score = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, order), args.max_block)
            cor = torch.tensor([s["cor"][j] for j in order], device=sel.device)
            logits = sel.forward(ids, bounds, score, args.arm)
            loss = torch.logsumexp(logits, 0) - torch.logsumexp(logits[cor], 0)
            (loss / args.accum).backward()
            sel.clear()                      # after backward: checkpointed layers are recomputed with the mask
            run.append((float(loss), bool(cor[int(logits.argmax())])))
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
    sel.save(args.out)
    Path(args.out, "train_log.json").write_text(json.dumps(dict(args=vars(args), log=log), indent=1), encoding="utf-8")
    print(f"saved {args.out}")


def evaluate(args):
    torch = __import__("torch")
    sets, texts, probs = load_data(args)
    if args.limit:
        sets = sets[:args.limit]
    sel = SetSelector(args.backbone, ckpt=args.ckpt)
    n_orders = args.orders if args.arm == "causal" else 1
    rows, t0 = [], time.time()
    with torch.no_grad():
        for i, s in enumerate(sets):
            rng = random.Random(zlib.crc32(s["set_id"].encode()))
            per_order = []
            for _ in range(n_orders):
                order = list(range(s["N"]))
                rng.shuffle(order)
                ids, bounds, score = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, order), args.max_block)
                logits = sel.forward(ids, bounds, score, args.arm).cpu().numpy()
                sel.clear()
                back = np.empty(s["N"])
                back[order] = logits            # scores in the set's canonical candidate order
                per_order.append(back.round(5).tolist())
            rows.append(dict(set_id=s["set_id"], pid=s["pid"], N=s["N"], arm=args.arm, scores=per_order,
                             cor=s["cor"], key=s["key"]))
            if (i + 1) % 100 == 0:
                print(f"[{args.arm}] scored {i + 1}/{len(sets)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dump_jsonl(rows, os.path.abspath(args.out))
    print(f"wrote {len(rows)} -> {args.out}")


def selftest(args):
    """Order-invariant arms: reversing the blocks must permute the scores; causal: explicit mask = stock forward."""
    torch = __import__("torch")
    sets, texts, probs = load_data(args)
    s = next(x for x in sets if x["N"] == 4)
    sel = SetSelector(args.backbone, dtype_name="float32")
    sel.model.eval()
    ok = True
    with torch.no_grad():
        order = list(range(s["N"]))
        rev = order[::-1]
        ids, bounds, score = encode_set(sel.tok, probs[s["pid"]], set_texts(s, texts, order), args.max_block)
        print(f"set {s['set_id']}: {len(ids)} tokens, blocks {np.diff(bounds).tolist()}")
        for arm in ARMS:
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
    # one training step runs (gradients reach LoRA and head with the mask installed)
    sel2 = SetSelector(args.backbone, train=True)
    ids, bounds, score = encode_set(sel2.tok, probs[s["pid"]], set_texts(s, texts, list(range(s["N"]))), args.max_block)
    logits = sel2.forward(ids, bounds, score, "symmetric")
    cor = torch.tensor(s["cor"], device=sel2.device)
    loss = torch.logsumexp(logits, 0) - torch.logsumexp(logits[cor], 0)
    loss.backward()
    sel2.clear()
    g = sum(float(p.grad.abs().sum()) for p in sel2.model.parameters() if p.grad is not None)
    print(f"training step: loss {float(loss):.3f}, |grad| on LoRA {g:.3e}")
    ok &= g > 0
    print("SELFTEST", "PASS" if ok else "FAIL")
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
    e.add_argument("--orders", type=int, default=3, help="causal arm: random orders averaged")
    e.add_argument("--limit", type=int, default=0)
    sub.add_parser("selftest", parents=[common_args])
    args = ap.parse_args()
    {"train": train, "eval": evaluate, "selftest": selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
