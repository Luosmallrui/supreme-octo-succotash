"""Queue 28, carrier test, local judge (Qwen3-8B, vLLM): SEQ and WORD prompts of carrier_design.py, read as in E2.

The assistant turn is pre-filled with carrier_design.PREFILL ("The best solution is Solution **") in both arms, and
the label is read from the top-20 log-probabilities of the next token (temperature 0, one token), as e2_run.py
--mode direct reads its digits. A token names the label it starts (carrier_design.token_label); p_slot lists the
label probabilities in slot order.

  selftest  G1 before any formal prompt:
            (1) tokenizer: the first token of every pool word (with and without a leading blank) names that word
                and only it; digits 1..8 are single tokens;
            (2) reproduction: one E2 block (4 prompts, E2 prompt and E2 pre-fill) through this code path matches
                the stored E2 label distributions, max |dp| < 0.02;
            (3) readout: the first SEQ and the first WORD prompt in call order put >= 0.5 of the next-token mass on
                their labels. Only the mass is printed, never a choice.
  run       all manifest rows, appended and resumable (rows are checked against the manifest on restart)
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import carrier_design as cd  # noqa: E402
from common import MODELS, PREFILL, build_chat, load_jsonl, vllm_prompt  # noqa: E402
from e2_run import recover_results, user_prompt as e2_user_prompt  # noqa: E402

MODE = "direct"


def chat(tok, user, prefill=cd.PREFILL):
    return vllm_prompt(tok, build_chat(tok, user, enable_thinking=False, prefill=prefill))


def pairs_of(logprobs):
    """(decoded token, logprob) for every alternative vLLM returned at the first generated position."""
    return [(lp.decoded_token or "", lp.logprob) for lp in logprobs[0].values()]


def score(llm, params, prompts):
    return [pairs_of(o.outputs[0].logprobs) for o in llm.generate(prompts, params, use_tqdm=False)]


def load_inputs(args):
    probs = {p["pid"]: p["problem"] for p in json.loads((HERE / "data/problems.json").read_text(encoding="utf-8"))}
    cands = {(r["pid"], r["k"]): r["text"] for r in load_jsonl(args.cands)}
    return probs, cands


def make_llm(args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=MODELS.get(args.judge, args.judge), dtype=args.dtype, max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_mem, enable_prefix_caching=True, max_num_batched_tokens=32768, seed=0)
    return llm, SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def selftest(args):
    rows = load_jsonl(args.manifest)
    cd.check_structure(rows)
    probs, cands = load_inputs(args)
    llm, params = make_llm(args)
    tok = llm.get_tokenizer()
    ok = True

    # (1) tokenizer
    firsts = {}
    for w in cd.WORDS:
        for text in (w, " " + w):
            first = tok.decode(tok.encode(text, add_special_tokens=False)[:1])
            named = cd.token_label(first, list(cd.WORDS))
            firsts[text] = first
            if named != w:
                print(f"tokenizer: {text!r} starts with {first!r}, which names {named!r}")
                ok = False
    for d in range(1, cd.N + 1):
        if len(tok.encode(str(d), add_special_tokens=False)) != 1:
            print(f"tokenizer: digit {d} is not one token")
            ok = False
    tail = tok.convert_ids_to_tokens(tok.encode(chat(tok, "x"), add_special_tokens=False)[-3:])
    print(f"(1) tokenizer: first tokens {sorted(set(firsts.values()))}; prompt ends with {tail} -> "
          f"{'ok' if ok else 'FAIL'}")

    # (2) E2 reproduction on one block
    e2 = {}
    for r in load_jsonl(args.e2_results):
        if r.get("task") == "select" and r.get("mode") == MODE and r.get("p_label"):
            e2[r["request_id"]] = r
    block = sorted({(r["set_id"], r["stratum"]) for r in rows})[0]
    refs = [r for r in e2.values() if (r["set_id"], r["stratum"]) == block]
    if len(refs) != 4:
        print(f"(2) reproduction: block {block} has {len(refs)} stored E2 rows -> FAIL")
        ok = False
    else:
        got = score(llm, params, [chat(tok, e2_user_prompt(r, probs[r["pid"]], cands), PREFILL["A"]) for r in refs])
        worst = 0.0
        for r, pairs in zip(refs, got):
            p_slot, _ = cd.distribution(pairs, r["labels"])
            p_label = [p_slot[r["labels"].index(k)] for k in range(1, cd.N + 1)]
            worst = max(worst, max(abs(x - y) for x, y in zip(p_label, r["p_label"])))
        good = worst < 0.02
        ok &= good
        print(f"(2) reproduction of E2 block {block[0]}/{block[1]}: max |dp| = {worst:.2e} -> {'ok' if good else 'FAIL'}")

    # (3) readout on the first prompt of each arm
    for arm in cd.ARMS:
        r = next(r for r in rows if r["arm"] == arm)
        pairs = score(llm, params, [chat(tok, cd.prompt(r, probs[r["pid"]], cands))])[0]
        _, mass = cd.distribution(pairs, r["labels"])
        good = mass is not None and mass >= 0.5
        ok &= good
        print(f"(3) readout {arm} {r['request_id']}: label mass {0 if mass is None else mass:.4f} -> "
              f"{'ok' if good else 'FAIL'}")
    print(f"carrier_run selftest {args.judge_name}: {'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        sys.exit(1)


def run(args):
    import fcntl  # Unix only

    rows = load_jsonl(args.manifest)
    cd.check_structure(rows)
    wanted = {r["request_id"]: r for r in rows}
    args.out = args.out.resolve()  # vLLM may change the working directory
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a+b") as sink:
        fcntl.flock(sink, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = recover_results(sink, wanted, MODE)
        pending = [r for r in rows if r["request_id"] not in done]
        print(f"judge {args.judge_name}: {len(done)}/{len(rows)} already saved", flush=True)
        if not pending:
            return
        probs, cands = load_inputs(args)
        llm, params = make_llm(args)
        tok = llm.get_tokenizer()
        for start in range(0, len(pending), args.batch_size):
            chunk = pending[start:start + args.batch_size]
            got = score(llm, params, [chat(tok, cd.prompt(r, probs[r["pid"]], cands)) for r in chunk])
            for r, pairs in zip(chunk, got, strict=True):
                p, mass = cd.distribution(pairs, r["labels"])
                choice = None if p is None else r["labels"][p.index(max(p))]
                row = cd.result(dict(r, mode=MODE, judge=args.judge_name), choice, p_slot=p, p_mass=mass)
                sink.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
            sink.flush()
            os.fsync(sink.fileno())
            print(f"Saved {len(done) + start + len(chunk)}/{len(rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("selftest", "run"))
    ap.add_argument("--manifest", type=Path, default=HERE / "out/carrier/carrier_manifest.jsonl")
    ap.add_argument("--cands", type=Path, default=HERE / "out/graded_qwen3-8b.jsonl")
    ap.add_argument("--e2-results", type=Path, default=HERE / "out/e2_position_label/e2_direct_qwen3-8b.jsonl",
                    help="stored E2 direct results of this judge (selftest reproduction)")
    ap.add_argument("--judge", default="qwen3-8b", help="a key of MODELS or a model path")
    ap.add_argument("--judge-name", default="qwen3-8b")
    ap.add_argument("--dtype", default="auto", help="vLLM dtype; auto = bfloat16 for Qwen3, as in E2")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    args = ap.parse_args()
    args.out = args.out or HERE / f"out/carrier/carrier_{args.judge_name}_{MODE}.jsonl"
    selftest(args) if args.cmd == "selftest" else run(args)


if __name__ == "__main__":
    main()
