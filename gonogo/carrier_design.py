"""Queue 28, carrier-matched correction test: layouts, prompts and label readout (plan out/carrier/carrier_plan.md).

Two prompts per layout, built from the E2 select layouts (Qwen3-8B candidates, N = 8):
  seq   the standard prompt: labels 1..8 in slot order; the E2 select prompt word for word except the label order
  word  order-free word labels drawn per block from WORDS; a candidate keeps its word in both orders of its block;
        the headers read "Solution <word>:" and two instruction sentences are reworded to match

Each block (problem x stratum) has two orders, A at slot 1 with B at slot j and the reverse, as in E2, so one
judge answers 236 x 2 x 2 = 944 prompts.

  build     write the manifest (deterministic: seed 20261205; rows in a fixed shuffled call order)
  check     rebuild and compare, check the structure, and compare every prompt line by line with E2 / SEQ
  selftest  unit tests of the readout and parsing on hand-made tokens and replies
"""
import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import build_user_content, last_boxed  # noqa: E402
from e2_run import user_prompt as e2_user_prompt  # noqa: E402

SEED = 20261205
N = 8
ARMS = ("seq", "word")
# Concrete nouns with distinct initials: a non-blank prefix of a generated token names at most one of them.
# No mathematical terms (kite, bell, ...), no words with an order or a value (alpha, first, best, gold, ...).
WORDS = ("cork", "drum", "fern", "gull", "harp", "jug", "lamp", "moss",
         "nest", "pear", "rope", "sock", "tent", "vase", "wick", "yarn")
assert len({w[0] for w in WORDS}) == len(WORDS)
SEQ_TAIL = ("Labels may appear in any order. Reply with only the printed number in the form \\boxed{k}, "
            f"where k is an integer from 1 to {N}.")
WORD_TAIL = ("Labels are words and have no order. Reply with only the printed word in the form \\boxed{w}, "
             "where w is one of the eight printed labels.")
HEAD = "Which solution is correct? Return the printed Solution label of the best solution. "
WORD_INSTRUCTION = HEAD + WORD_TAIL
WORD_FOLLOW_UP = ("Reply with only your final answer to the question above in the form \\boxed{w}, "
                  "where w is one of the eight printed labels.")
HEADER = re.compile(r"Solution (\S+):")
# Assistant pre-fill for both arms. E2's "The best solution is Solution " ends in a lone blank token; Qwen3 splits the
# blank off a digit, but a word token carries its own blank, so after E2's pre-fill a word prompt is answered with an
# ordinal digit or "**" (GPU selftest, toy prompt: 0.0004 of the mass on the word labels). The model's own format is
# "Solution **rope**": after "Solution **" the label mass is 1.0 for words and for digits alike.
PREFILL = "The best solution is Solution **"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dumps(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


# ---------------------------------------------------------------- layouts

def build(e2_rows, seed=SEED):
    rows = [r for r in e2_rows if r["model"] == "qwen3-8b" and r["task"] == "select"]
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["set_id"], r["stratum"]].append(r)
    rng = random.Random(seed)
    out = []
    for key in sorted(blocks):
        b = blocks[key]
        if len(b) != 4 or {(r["a_first"], r["a_label1"]) for r in b} != {(x, y) for x in (0, 1) for y in (0, 1)}:
            raise ValueError(f"E2 block {key} is not a complete 2x2")
        orders = {}
        for r in b:
            if orders.setdefault(r["a_first"], r["order"]) != r["order"]:
                raise ValueError(f"E2 block {key}: the order depends on the label cell")
        ref = b[0]
        cands = sorted(orders[True])
        if sorted(orders[False]) != cands or len(cands) != N:
            raise ValueError(f"E2 block {key}: the two orders hold different candidates")
        word_of = dict(zip(cands, rng.sample(WORDS, N)))
        for arm in ARMS:
            for a_first in (True, False):
                order = orders[a_first]
                e2_ref = next(r for r in b if r["a_first"] == a_first and r["a_label1"])
                out.append(dict(
                    model=ref["model"], set_id=ref["set_id"], pid=ref["pid"], source=ref["source"], N=N,
                    stratum=ref["stratum"], task="select", probe_slot=ref["probe_slot"], a_first=a_first, arm=arm,
                    order=order, labels=list(range(1, N + 1)) if arm == "seq" else [word_of[k] for k in order],
                    a=ref["a"], b=ref["b"], cor=ref["cor"], lookup_slot=None,
                    request_id=f"{ref['set_id']}/{ref['stratum']}/{arm}/{int(a_first)}",
                    e2_request_id=e2_ref["request_id"]))
    rng.shuffle(out)  # the call order: arms and blocks interleaved
    return out


def check_structure(rows):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["set_id"], r["stratum"]].append(r)
    if len({r["request_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate request IDs")
    for key, b in blocks.items():
        cells = sorted((r["arm"], r["a_first"]) for r in b)
        if cells != sorted((arm, f) for arm in ARMS for f in (False, True)):
            raise ValueError(f"block {key} lacks a cell: {cells}")
        words = {}
        for r in b:
            o, lab, j = r["order"], r["labels"], r["probe_slot"]
            first, other = (r["a"], r["b"]) if r["a_first"] else (r["b"], r["a"])
            if o[0] != first or o[j - 1] != other or len(set(o)) != N or not 2 <= j <= N:
                raise ValueError(f"{r['request_id']}: A/B are not at slots 1 and {j}")
            if r["arm"] == "seq":
                if lab != list(range(1, N + 1)):
                    raise ValueError(f"{r['request_id']}: SEQ labels are not 1..{N}")
            else:
                if len(set(lab)) != N or not set(lab) <= set(WORDS):
                    raise ValueError(f"{r['request_id']}: WORD labels are not {N} distinct pool words")
                for k, w in zip(o, lab):
                    if words.setdefault(k, w) != w:
                        raise ValueError(f"{r['request_id']}: candidate {k} changes its word between orders")
        orders = {(r["arm"], r["a_first"]): r["order"] for r in b}
        if any(orders["seq", f] != orders["word", f] for f in (False, True)):
            raise ValueError(f"block {key}: SEQ and WORD orders differ")
    return blocks


# ---------------------------------------------------------------- prompts

def prompt(row, problem, candidates):
    """The user prompt of a carrier row. SEQ is the E2 select prompt with labels 1..8 in slot order."""
    labels = row["labels"]
    if row["task"] != "select" or row["N"] != N:
        raise ValueError(f"not a carrier select row: {row['request_id']}")
    if row["arm"] == "seq":
        if labels != list(range(1, N + 1)):
            raise ValueError(f"{row['request_id']}: SEQ labels are not 1..{N}")
        return e2_user_prompt(row, problem, candidates)
    if row["arm"] != "word" or len(set(labels)) != N or not set(labels) <= set(WORDS):
        raise ValueError(f"{row['request_id']}: invalid WORD labels")
    content, spans = build_user_content(problem, [candidates[(row["pid"], k)] for k in row["order"]], "A")
    parts = []
    for name, start, end in spans:
        if name.startswith("h"):
            parts.append(f"Solution {labels[int(name[1:]) - 1]}:\n")
        elif name == "inst":
            parts.append(WORD_INSTRUCTION)
        else:
            parts.append(content[start:end])
    return "".join(parts)


def compare_lines(base, new, allow_last):
    """Line indices where two prompts differ; only header lines (and the last line if allowed) may differ."""
    a, b = base.split("\n"), new.split("\n")
    if len(a) != len(b):
        raise ValueError("prompts have different line counts")
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    for i in diff:
        if allow_last and i == len(a) - 1:
            continue
        if not (HEADER.fullmatch(a[i]) and HEADER.fullmatch(b[i])):
            raise ValueError(f"line {i} differs outside a header: {a[i][:60]!r} vs {b[i][:60]!r}")
    return diff


def check_prompts(rows, e2_rows, probs, cands):
    e2 = {r["request_id"]: r for r in e2_rows}
    by_cell = {(r["set_id"], r["stratum"], r["arm"], r["a_first"]): r for r in rows}
    n_head = Counter()
    for r in rows:
        p = prompt(r, probs[r["pid"]], cands)
        heads = [m.group(1) for m in map(HEADER.fullmatch, p.split("\n")) if m]
        if r["arm"] == "seq":
            ref = e2[r["e2_request_id"]]
            if ref["order"] != r["order"]:
                raise ValueError(f"{r['request_id']}: order differs from {ref['request_id']}")
            base = e2_user_prompt(ref, probs[r["pid"]], cands)
            diff = compare_lines(base, p, allow_last=False)
            if not p.endswith(HEAD + SEQ_TAIL):
                raise ValueError(f"{r['request_id']}: SEQ instruction differs from E2")
        else:
            seq = by_cell[r["set_id"], r["stratum"], "seq", r["a_first"]]
            base = prompt(seq, probs[r["pid"]], cands)
            diff = compare_lines(base, p, allow_last=True)
            if not p.endswith("\n" + WORD_INSTRUCTION) or diff[-1] != len(p.split("\n")) - 1:
                raise ValueError(f"{r['request_id']}: WORD instruction is not the last line")
        # the labels the model sees, in slot order
        want = [str(x) for x in r["labels"]]
        if [h for h in heads if h in want] != want:
            raise ValueError(f"{r['request_id']}: printed headers {heads} do not match labels")
        n_head[r["arm"], len([i for i in diff if i != len(p.split("\n")) - 1])] += 1
    return n_head


# ---------------------------------------------------------------- readout

def token_label(token, labels):
    """The label that a generated token starts, or None.

    Digits (SEQ): the token, without blanks and braces, is the label number. Words (WORD): the token, without blanks
    and braces and lower-cased, is a non-empty prefix of exactly one of the row's labels."""
    t = token.strip().lstrip("{").rstrip("}").strip()
    if not t:
        return None
    if isinstance(labels[0], int):
        return int(t) if re.fullmatch(r"\d+", t) and int(t) in labels else None
    t = t.lower()
    hits = [w for w in labels if w.startswith(t)]
    return hits[0] if len(hits) == 1 else None


def distribution(pairs, labels):
    """(p over slots 1..N, raw mass) from (token, logprob) pairs at the readout position, or (None, None)."""
    p = [0.0] * len(labels)
    for tok, lp in pairs:
        lab = token_label(tok, labels)
        if lab is not None:
            p[labels.index(lab)] += math.exp(lp)
    mass = sum(p)
    if not math.isfinite(mass) or mass <= 0:
        return None, None
    return [x / mass for x in p], mass


WORD_AFTER_PREFILL = re.compile(r"\s*(?:\$?\\boxed\{|\{)?\s*([A-Za-z]+)(?![A-Za-z])")
WORD_STATED = re.compile(r"\W*(?:(?:the\s+)?(?:best|correct)\s+(?:solution|one)\s+is\s+)?(?:solution\s*)?([A-Za-z]+)\**"
                         r"(?:\s*$|\s*[.)]?\s*$|\s+(?:is|was)\b|\s*[.,]\s)", re.I)
WORD_LIST = re.compile(r"\W*(?:solution\s*)?([A-Za-z]+)\s*(?:,|and\b|or\b|&)\s*(?:solution\s*)?([A-Za-z]+)", re.I)


def boxed_word(text, labels):
    b = last_boxed(text or "")
    if b is None:
        return None
    m = re.fullmatch(r"\s*(?:\\text\{)?\s*(?:Solution\s*)?([A-Za-z]+)\s*\}?\s*", b)
    w = m.group(1).lower() if m else None
    return w if w in labels else None


def word_choice(text, labels, after_prefill, lenient):
    """The word label a greedy reply names, or None (lists of labels name no choice)."""
    text = text or ""
    m = WORD_LIST.match(text)
    if lenient and m and m.group(1).lower() in labels and m.group(2).lower() in labels:
        return None
    if after_prefill:
        m = WORD_AFTER_PREFILL.match(text)
        if m and m.group(1).lower() in labels:
            return m.group(1).lower()
        if not lenient:
            return None
    w = boxed_word(text, labels)
    if w is None and lenient:
        m = WORD_STATED.match(text)
        w = m.group(1).lower() if m and m.group(1).lower() in labels else None
    return w


def result(row, choice_label, **meta):
    """A saved row: the manifest row plus the choice (None when no label was read)."""
    if choice_label is None:
        return dict(row, choice_label=None, choice_slot=None, choice_candidate=None, correct=False, **meta)
    slot = row["labels"].index(choice_label) + 1
    cand = row["order"][slot - 1]
    return dict(row, choice_label=choice_label, choice_slot=slot, choice_candidate=cand,
                correct=bool(row["cor"][str(cand)]), **meta)


# ---------------------------------------------------------------- selftest

def selftest():
    words = ["moss", "fern", "cork", "yarn", "tent", "gull", "pear", "jug"]
    digits = list(range(1, N + 1))
    cases = [("moss", words, "moss"), (" m", words, "moss"), ("Fern", words, "fern"), ("{c", words, "cork"),
             ("yarn}", words, "yarn"), ("j", words, "jug"), ("x", words, None), ("", words, None),
             ("mosses", words, None), ("3", words, None), ("3", digits, 3), (" 8", digits, 8), ("9", digits, None),
             ("12", digits, None), ("moss", digits, None), ("w", words, None)]
    for tok, labels, want in cases:
        got = token_label(tok, labels)
        assert got == want, (tok, got, want)
    p, mass = distribution([("moss", math.log(0.5)), ("m", math.log(0.1)), ("f", math.log(0.2)), ("The", math.log(0.2))],
                           words)
    assert abs(mass - 0.8) < 1e-9 and abs(p[0] - 0.75) < 1e-9 and abs(p[1] - 0.25) < 1e-9, (p, mass)
    assert distribution([("The", 0.0)], words) == (None, None)
    replies = [("moss", True, False, "moss"), ("moss**", True, False, "moss"), ("Moss.", True, False, "moss"), ("\\boxed{fern}", True, False, "fern"),
               ("{cork}", True, False, "cork"), ("mosses", True, False, None), ("moss, fern", True, True, None),
               ("The best solution is Solution yarn.", False, True, "yarn"), ("\\boxed{Solution tent}", False, False, "tent"),
               ("\\boxed{3}", False, True, None), ("Solution pear is correct", False, True, "pear"),
               ("Solution pear is correct", False, False, None), ("We compute 2+2", True, True, None),
               ("\\boxed{harp}", False, False, None)]
    for text, after, lenient, want in replies:
        got = word_choice(text, words, after, lenient)
        assert got == want, (text, got, want)
    row = dict(labels=words, order=[10, 11, 12, 13, 14, 15, 16, 17], cor={str(k): k == 12 for k in range(10, 18)})
    r = result(row, "cork")
    assert (r["choice_slot"], r["choice_candidate"], r["correct"]) == (3, 12, True)
    assert result(row, None)["choice_candidate"] is None
    print("carrier_design selftest: PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--e2", type=Path, default=HERE / "out/e2_position_label/manifest_qwen3-8b.jsonl")
    b.add_argument("--out", type=Path, default=HERE / "out/carrier/carrier_manifest.jsonl")
    c = sub.add_parser("check")
    c.add_argument("--manifest", type=Path, default=HERE / "out/carrier/carrier_manifest.jsonl")
    c.add_argument("--e2", type=Path, default=HERE / "out/e2_position_label/manifest_qwen3-8b.jsonl")
    c.add_argument("--cands", type=Path, default=HERE / "out/graded_qwen3-8b.jsonl")
    c.add_argument("--problems", type=Path, default=HERE / "data/problems.json")
    sub.add_parser("selftest")
    args = ap.parse_args()
    if args.cmd == "selftest":
        selftest()
        return
    e2_rows = load_jsonl(args.e2)
    if args.cmd == "build":
        rows = build(e2_rows)
        check_structure(rows)
        data = dumps(rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(data)
        print(f"{len(rows)} prompts, {Counter((r['stratum'], r['arm']) for r in rows)}")
        print(f"sha256 {hashlib.sha256(data).hexdigest()}  {args.out}")
        return
    data = args.manifest.read_bytes().replace(b"\r\n", b"\n")  # a Windows checkout may add CR
    if dumps(build(e2_rows)) != data:
        raise SystemExit("the manifest differs from a rebuild with the registered seed")
    rows = load_jsonl(args.manifest)
    blocks = check_structure(rows)
    strata = Counter(k[1] for k in blocks)
    probs = {p["pid"]: p["problem"] for p in json.loads(args.problems.read_text(encoding="utf-8"))}
    cands = {(r["pid"], r["k"]): r["text"] for r in load_jsonl(args.cands)}
    n_head = check_prompts(rows, e2_rows, probs, cands)
    chars = sum(len(prompt(r, probs[r["pid"]], cands)) for r in rows)
    used = Counter(w for r in rows if r["arm"] == "word" and r["a_first"] for w in r["labels"])
    print(f"sha256 {hashlib.sha256(data).hexdigest()}  rebuild identical")
    print(f"{len(rows)} prompts in {len(blocks)} blocks {dict(strata)}; {len({k for k in blocks})} complete 2x2")
    print(f"changed header lines per prompt (arm, count): {dict(sorted(n_head.items()))}")
    print(f"word use over blocks: min {min(used.values())}, max {max(used.values())} of {len(blocks)}")
    print(f"prompt size ~{chars / 4 / 1e6:.2f}M tokens (chars/4)")
    print("carrier_design check: PASS")


if __name__ == "__main__":
    main()
