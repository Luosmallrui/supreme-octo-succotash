#!/usr/bin/env bash
# Queue 23: can the selector learn to spot a correct answer that is outvoted? Plan and gates:
# out/setsel/curve_plan.md (registered a893909 before any code). Q1: isolated arm on nested subsets of the training
# problems (quarter-a/b = 131, half-a/b = 262/263; the full 525 is queue 20's isolated). Q2: causal arm trained on
# count-balanced sets (setsel_curve.py balance), compared with queue 20's isolated on the minority sets.
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q23 "bash $Q/run_queue23.sh >>$Q/logs/queue23.log 2>&1"
#
# Starts by waiting for queue 22 to release its lock, then: data + self-checks -> quarter-a, quarter-b -> report ->
# causal-bal -> report -> half-a, half-b -> final report. Expected ~7.5 h on one A800.
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
D="$ROOT/out/setsel"
C="$D/curve"
L="$ROOT/logs"
DATA="$ROOT/data"
PROBS="$DATA/problems.json,$DATA/math_train.json"
GATE="qwen3-4b heldout-qwen3-4b"
mkdir -p "$C/ckpt" "$L"
WORK="$(mktemp -d /tmp/queue23.XXXXXX)"
cd "$WORK"
exec 9>"$C/queue23.lock"
flock -n 9 || { echo "queue 23 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 23 from $ROOT, working directory $WORK"
"$PY" -m py_compile "$ROOT/setsel_train.py" "$ROOT/setsel_curve.py"

# queue 22 holds this lock for its whole run
if [[ -e "$D/review/queue22.lock" ]]; then
    echo "[$(date -Is)] waiting for queue 22 to finish"
    flock "$D/review/queue22.lock" true
    echo "[$(date -Is)] queue 22 has finished"
fi

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

train_arm() {   # arm sets name
    [[ -s "$C/ckpt/$3/head.pt" ]] && return 0
    wait_gpu "train $3"
    echo "[$(date -Is)] START train $3"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" train --arm "$1" --seed 0 --backbone qwen3-4b \
        --sets "$2" --graded "$D/graded_train_qwen3-4b.jsonl" --problems "$PROBS" \
        --out "$C/ckpt/$3" >>"$L/setsel_train_$3.log" 2>&1
}

eval_arm() {    # arm name "pools"
    local g out graded
    for g in $3; do
        out="$C/eval_$2_$g.jsonl"
        [[ -s "$out" ]] && continue
        graded="$ROOT/out/graded_$g.jsonl"
        [[ "$g" == heldout-* ]] && graded="$D/graded_train_qwen3-4b.jsonl"
        wait_gpu "eval $2 $g"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" eval --arm "$1" --orders 1 --backbone qwen3-4b \
            --ckpt "$C/ckpt/$2" --sets "$D/eval_sets_$g.jsonl" --graded "$graded" --problems "$PROBS" \
            --out "$out.tmp" >>"$L/setsel_eval_$2.log" 2>&1
        mv "$out.tmp" "$out"
    done
}

report() {
    "$PY" "$ROOT/setsel_curve.py" analyze --output "$C/report_curve.md" | tail -n 4
}

# 0) data and self-checks (any failure stops the queue)
echo "[$(date -Is)] DATA"
"$PY" "$ROOT/setsel_curve.py" subsets
"$PY" "$ROOT/setsel_curve.py" balance
wait_gpu selfcheck
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" eval --arm isolated --orders 1 --limit 20 \
    --backbone qwen3-4b --ckpt "$D/ckpt/isolated" --sets "$D/eval_sets_qwen3-4b.jsonl" \
    --graded "$ROOT/out/graded_qwen3-4b.jsonl" --problems "$PROBS" --out "$C/selfcheck_isolated.jsonl" \
    >>"$L/setsel_curve_selfcheck.log" 2>&1
"$PY" "$ROOT/setsel_curve.py" check-iso --new "$C/selfcheck_isolated.jsonl"

# 1) Q1, main contrast: the two quarters
for s in quarter-a quarter-b; do
    train_arm isolated "$C/train_sets_$s.jsonl" "iso-$s"
    eval_arm isolated "iso-$s" "$GATE"
    echo "[$(date -Is)] OK iso-$s"
done
report

# 2) Q2: causal on count-balanced sets
train_arm causal "$C/train_sets_bal.jsonl" causal-bal
eval_arm causal causal-bal "$GATE qwen3-8b"
echo "[$(date -Is)] OK causal-bal"
report

# 3) Q1 shape: the two halves
for s in half-a half-b; do
    train_arm isolated "$C/train_sets_$s.jsonl" "iso-$s"
    eval_arm isolated "iso-$s" "$GATE"
    echo "[$(date -Is)] OK iso-$s"
done
report
echo "[$(date -Is)] QUEUE23_DONE"
