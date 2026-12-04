#!/usr/bin/env bash
# Queue 27: is comparison anchored on block 1? (plan out/anchor/anchor_plan.md, registered before any data)
#   part M  E2 layouts under five attention masks (e4_run.py): causal, isolated, anchor_only, no_anchor, no_second
#   part S  block-1 swap with a slot-2 control, unmodified forward passes (anchor_swap.py), hidden states for part P
# Judges: Qwen3-8B (primary), then Llama-3.1-8B-Instruct, both bfloat16. If Llama's bf16 causal pass agrees with the
# stored float32 E4 choices in fewer than 90% of layouts, part M for Llama is re-run in float32 on the 520 one-correct
# layouts, as registered. Refuses to start unless the plan and the swap sets are committed and on origin/main.
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q27 "bash $Q/run_queue27.sh >>$Q/logs/queue27.log 2>&1"
#
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export ANCHOR_THREADS="${ANCHOR_THREADS:-8}"
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
LLAMA="${LLAMA:-/data/home/202412012250/models/Llama-3.1-8B-Instruct}"
O="$ROOT/out/anchor"
L="$ROOT/logs"
E2="$ROOT/out/e2_position_label/manifest_qwen3-8b.jsonl"
SETS="$O/swap_sets_qwen3-8b.jsonl"
GRADED="$ROOT/out/graded_qwen3-8b.jsonl"
AA="$ROOT/anchor_analyze.py"
CONDS="causal:seq,isolated:seq,anchor_only:seq,no_anchor:seq,no_second:seq"
REPO="$(dirname "$ROOT")"
mkdir -p "$O" "$L"
WORK="$(mktemp -d /tmp/queue27.XXXXXX)"
cd "$WORK"
exec 9>"$O/queue27.lock"
flock -n 9 || { echo "queue 27 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 27 from $ROOT, working directory $WORK"

# the plan and the sets must be on origin/main, unchanged, before any forward pass
G=(git --git-dir="$REPO/.git" --work-tree="$REPO")
"${G[@]}" fetch -q origin
for f in gonogo/out/anchor/anchor_plan.md gonogo/out/anchor/swap_sets_qwen3-8b.jsonl gonogo/anchor_analyze.py \
         gonogo/anchor_swap.py; do
    "${G[@]}" ls-files --error-unmatch "$f" >/dev/null || { echo "refusing: $f is not committed"; exit 1; }
    "${G[@]}" diff --quiet HEAD -- "$f" || { echo "refusing: $f differs from HEAD"; exit 1; }
done
"${G[@]}" merge-base --is-ancestor HEAD origin/main || { echo "refusing: HEAD is not on origin/main"; exit 1; }
echo "[$(date -Is)] plan committed at $("${G[@]}" log -1 --format='%h %cI' -- gonogo/out/anchor/anchor_plan.md)"
"$PY" -m py_compile "$ROOT/e4_run.py" "$ROOT/anchor_swap.py" "$AA"
"$PY" "$AA" selftest >>"$L/anchor_analyze_selftest.log" 2>&1

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

check_mask() {   # file, expected prompts
    "$PY" - "$1" "$2" <<'PY'
import json, sys
from collections import Counter
path, n = sys.argv[1], int(sys.argv[2])
seen = Counter((json.loads(l)["request_id"], json.loads(l)["mask"]) for l in open(path) if l.strip())
if max(seen.values()) != 1 or len({k[0] for k in seen}) != n or len(seen) != 5 * n:
    raise SystemExit(f"mask output incomplete: {len(seen)} rows for {n} prompts")
print(f"Verified {n} layouts x 5 masks")
PY
}

mask_part() {   # name, stored E4 file, gate, judge args...
    local name="$1" e4="$2" gate="$3" out="$O/mask_$1.jsonl"
    shift 3
    if [[ ! -e "$out.done" ]]; then
        wait_gpu "mask selftest $name"
        echo "[$(date -Is)] SELFTEST mask $name"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e4_run.py" --manifest "$E2" --model qwen3-8b "$@" --selftest \
            --conditions "$CONDS" >>"$L/anchor_mask_selftest_$name.log" 2>&1
        echo "[$(date -Is)] START mask $name"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e4_run.py" --manifest "$E2" --model qwen3-8b "$@" \
            --conditions "$CONDS" --out "$out" >>"$L/anchor_mask_$name.log" 2>&1
        check_mask "$out" 944
        touch "$out.done"
    fi
    echo "[$(date -Is)] OK mask $name"
}

swap_part() {   # name, judge args...
    local name="$1" out="$O/swap_$1.jsonl"
    shift
    if [[ ! -e "$out.done" ]]; then
        wait_gpu "swap selftest $name"
        echo "[$(date -Is)] SELFTEST swap $name"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/anchor_swap.py" selftest --sets "$SETS" --graded "$GRADED" "$@" \
            >>"$L/anchor_swap_selftest_$name.log" 2>&1
        echo "[$(date -Is)] START swap $name"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/anchor_swap.py" run --sets "$SETS" --graded "$GRADED" "$@" \
            --out "$out" --feats "$O/feats_$name" >>"$L/anchor_swap_$name.log" 2>&1
        "$PY" - "$SETS" "$out" <<'PY'
import json, sys
sets, data = sys.argv[1:]
want = 8 * sum(1 for l in open(sets) if l.strip())
got = [json.loads(l)["request_id"] for l in open(data) if l.strip()]
if len(got) != len(set(got)) or len(got) != want:
    raise SystemExit(f"swap output incomplete: {len(set(got))} of {want}")
print(f"Verified {want} swap prompts")
PY
        echo ok >"$out.done"
    fi
    echo "[$(date -Is)] OK swap $name"
}

analyze() {   # name, mask file, stored E4 file, gate, expected prompts
    local name="$1"
    "$PY" "$AA" mask --input "$2" --e4 "$3" --gate "$4" --n-expect "$5" --judge "$name" \
        --json "$O/mask_$name.json" --output "$O/report_mask_$name.md"
    "$PY" "$AA" swap --sets "$SETS" --input "$O/swap_$name.jsonl" --feats "$O/feats_$name" --judge "$name" \
        --json "$O/swap_$name.json" --output "$O/report_swap_$name.md" >>"$L/anchor_probe_$name.log" 2>&1
    tail -n 1 "$L/anchor_probe_$name.log"
}

# Qwen3-8B (primary), bfloat16 as in E4
Q8=qwen3-8b
Q8E4="$ROOT/out/e4_mask_position/e4_qwen3-8b.jsonl"
mask_part "$Q8" "$Q8E4" 0.98 --dtype bfloat16
swap_part "$Q8" --model qwen3-8b --dtype bfloat16
analyze "$Q8" "$O/mask_$Q8.jsonl" "$Q8E4" 0.98 944

# Llama-3.1-8B-Instruct, bfloat16; float32 fallback for part M if it does not reproduce the stored float32 choices
LL=llama-3.1-8b-instruct
LLE4="$ROOT/out/e4_mask_position/judges/e4_${LL}_on_qwen3-8b.jsonl"
mask_part "$LL" "$LLE4" 0.90 --judge "$LLAMA" --judge-name "$LL" --dtype bfloat16
swap_part "$LL" --judge "$LLAMA" --judge-name "$LL" --dtype bfloat16
AGREE="$("$PY" - "$O/mask_$LL.jsonl" "$LLE4" <<'PY'
import json, sys
new, old = sys.argv[1:]
ref = {json.loads(l)["request_id"]: json.loads(l)["choice_label"] for l in open(old)
       if l.strip() and json.loads(l)["mask"] == "causal" and json.loads(l)["pos"] == "seq"}
pairs = [(r["choice_label"], ref[r["request_id"]]) for r in map(json.loads, filter(str.strip, open(new)))
         if r["mask"] == "causal" and r["request_id"] in ref]
print(f"{sum(a == b for a, b in pairs) / len(pairs):.4f}")
PY
)"
echo "[$(date -Is)] Llama bf16 causal choices agree with stored float32 E4 in $AGREE of layouts"
if "$PY" -c "import sys; sys.exit(0 if float('$AGREE') >= 0.90 else 1)"; then
    analyze "$LL" "$O/mask_$LL.jsonl" "$LLE4" 0.90 944
else
    out32="$O/mask_${LL}_fp32.jsonl"
    if [[ ! -e "$out32.done" ]]; then
        wait_gpu "mask $LL float32"
        echo "[$(date -Is)] START mask $LL float32, one-correct layouts (fallback)"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e4_run.py" --manifest "$E2" --model qwen3-8b --judge "$LLAMA" \
            --judge-name "$LL" --dtype float32 --stratum one_correct_pair --conditions "$CONDS" --out "$out32" \
            >>"$L/anchor_mask_${LL}_fp32.log" 2>&1
        check_mask "$out32" 520
        touch "$out32.done"
    fi
    analyze "$LL" "$out32" "$LLE4" 0.98 520
fi

# verdict
"$PY" "$AA" verdict --primary "$Q8" --results "$Q8=$O/mask_$Q8.json,$O/swap_$Q8.json" \
    "$LL=$O/mask_$LL.json,$O/swap_$LL.json" --output "$O/report_anchor.md" | tee -a "$L/anchor_verdict.log"
echo "[$(date -Is)] QUEUE27_DONE"
