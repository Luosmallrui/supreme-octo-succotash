"""Set-selector pilot: sample and grade training candidates on MATH-train problems.

Same sampler as the evaluation candidates (gen_candidates.py): non-thinking mode, temperature 0.7, top-p 0.8, top-k 20,
GEN_SUFFIX prompt, up to 2,048 tokens. Grading as grade_candidates.py: the last \\boxed{} of a finished candidate,
normalised string match first, then math_verify.

  python setsel_gen.py --model qwen3-4b --problems data/math_train.json --n 8 --out out/setsel/graded_train_qwen3-4b.jsonl
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GEN_SUFFIX, MODELS, dump_jsonl, last_boxed, norm_key  # noqa: E402


def grade(pair):
    pred, gold = pair
    if pred is None:
        return None
    if norm_key(pred) == norm_key(gold):
        return True
    try:
        from math_verify import parse, verify
        return bool(verify(parse("$" + gold + "$"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--problems", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    probs = json.load(open(args.problems, encoding="utf-8"))
    if args.limit:
        probs = probs[:args.limit]
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODELS[args.model], max_model_len=8192, gpu_memory_utilization=0.92, enable_prefix_caching=True,
              seed=0)
    tok = llm.get_tokenizer()
    sp = SamplingParams(n=args.n, temperature=0.7, top_p=0.8, top_k=20, max_tokens=args.max_tokens, seed=1234)
    prompts = [tok.apply_chat_template([{"role": "user", "content": p["problem"] + GEN_SUFFIX}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for p in probs]
    t0 = time.time()
    rows = []
    for p, o in zip(probs, llm.generate(prompts, sp)):
        for k, c in enumerate(o.outputs):
            pred = last_boxed(c.text) if c.finish_reason == "stop" else None
            rows.append(dict(pid=p["pid"], k=k, text=c.text, n_tokens=len(c.token_ids), finish=c.finish_reason,
                             pred=pred, key=norm_key(pred), gold=p["answer"]))
    print(f"generated {len(rows)} candidates in {time.time() - t0:.0f}s", flush=True)
    with mp.Pool(min(48, os.cpu_count() or 4)) as pool:
        res = pool.map(grade, [(r["pred"], r["gold"]) for r in rows], chunksize=64)
    for r, c in zip(rows, res):
        r["correct"] = c
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    dump_jsonl(rows, os.path.abspath(args.out))
    valid = [r for r in rows if r["correct"] is not None]
    by = {}
    for r in valid:
        by.setdefault(r["pid"], []).append(r["correct"])
    mixed = sum(any(v) and not all(v) for v in by.values())
    print(f"valid {len(valid)}/{len(rows)}, accuracy {sum(r['correct'] for r in valid) / max(1, len(valid)):.3f}, "
          f"problems with mixed candidates {mixed}/{len(probs)} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
