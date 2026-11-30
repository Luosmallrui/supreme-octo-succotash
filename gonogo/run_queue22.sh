#!/usr/bin/env bash
# Review-readout pilot. Plan and gate: out/setsel/review_plan.md (registered 87e77cc before any code); novelty check:
# out/setsel/review_novelty.md. The causal arm's input plus a review block, one line per distinct final answer, scored
# at the end of each line (setsel_train.py, arms review / review-cons).
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q22 "bash $Q/run_queue22.sh >>$Q/logs/queue22.log 2>&1"
#
# Default: self-test -> review (train; 3 orders on the three pools) -> report with the gate -> review-cons (exploratory)
# -> report again. EXTEND=1 runs only the plan's single pre-set extension, to be started only if the report says
# so: seeds 1 and 2 of causal and review, order 0 on the two gate pools, then the report re-tests the gate on logits
# averaged over seeds 0-2.
# Expected time on one A800: self-test ~10 min, review ~4 h, review-cons ~6 h; the extension ~9 h.
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
D="$ROOT/out/setsel"
R="$D/review"
L="$ROOT/logs"
DATA="$ROOT/data"
PROBS="$DATA/problems.json,$DATA/math_train.json"
mkdir -p "$R/ckpt" "$L"
WORK="$(mktemp -d /tmp/queue22.XXXXXX)"
cd "$WORK"
exec 9>"$R/queue22.lock"
flock -n 9 || { echo "queue 22 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 22 from $ROOT, working directory $WORK, EXTEND=${EXTEND:-0}"
"$PY" -m py_compile "$ROOT/setsel_train.py" "$ROOT/setsel_review_analyze.py" "$ROOT/setsel_analyze.py"

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

train_arm() {   # arm seed name
    [[ -s "$R/ckpt/$3/head.pt" ]] && return 0
    wait_gpu "train $3"
    echo "[$(date -Is)] START train $3"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" train --arm "$1" --seed "$2" --backbone qwen3-4b \
        --sets "$D/train_sets.jsonl" --graded "$D/graded_train_qwen3-4b.jsonl" --problems "$PROBS" \
        --out "$R/ckpt/$3" >>"$L/setsel_train_$3.log" 2>&1
}

eval_arm() {    # arm name orders "pools"
    local g out graded
    for g in $4; do
        out="$R/eval_$2_$g.jsonl"
        [[ -s "$out" ]] && continue
        graded="$ROOT/out/graded_$g.jsonl"
        [[ "$g" == heldout-* ]] && graded="$D/graded_train_qwen3-4b.jsonl"
        wait_gpu "eval $2 $g"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" eval --arm "$1" --orders "$3" --backbone qwen3-4b \
            --ckpt "$R/ckpt/$2" --sets "$D/eval_sets_$g.jsonl" --graded "$graded" --problems "$PROBS" \
            --out "$out.tmp" >>"$L/setsel_eval_$2.log" 2>&1
        mv "$out.tmp" "$out"
    done
}

report() {
    "$PY" "$ROOT/setsel_review_analyze.py" --output "$R/report_review.md" | tail -n 4
}

if [[ "${EXTEND:-0}" == 1 ]]; then
    for s in 1 2; do
        train_arm causal "$s" "causal-s$s"
        eval_arm causal "causal-s$s" 1 "qwen3-4b heldout-qwen3-4b"
        train_arm review "$s" "review-s$s"
        eval_arm review "review-s$s" 1 "qwen3-4b heldout-qwen3-4b"
        echo "[$(date -Is)] OK seed $s"
    done
    report
    echo "[$(date -Is)] QUEUE22_EXTEND_DONE"
    exit 0
fi

# 1) self-test (any failure stops the queue): causal path unchanged, review inputs well formed, stock = explicit
#    causal mask, answer alignment, memory with the efficient/flash kernels
wait_gpu selftest
echo "[$(date -Is)] SELFTEST"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" selftest-review --backbone qwen3-4b \
    --sets "$D/eval_sets_qwen3-4b.jsonl" --graded "$ROOT/out/graded_qwen3-4b.jsonl" --problems "$PROBS" \
    >>"$L/setsel_selftest_review.log" 2>&1
tail -n 1 "$L/setsel_selftest_review.log"

# 2) review: the gate arm
train_arm review 0 review
eval_arm review review 3 "qwen3-4b heldout-qwen3-4b qwen3-8b"
echo "[$(date -Is)] OK review"
report

# 3) review-cons: exploratory, reported only
train_arm review-cons 0 review-cons
eval_arm review-cons review-cons 3 "qwen3-4b heldout-qwen3-4b qwen3-8b"
echo "[$(date -Is)] OK review-cons"
report
echo "[$(date -Is)] QUEUE22_DONE"
