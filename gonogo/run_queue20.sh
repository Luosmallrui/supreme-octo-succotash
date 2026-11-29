#!/usr/bin/env bash
# Set-selector pilot (route 1 go/no-go): does attention between candidates help a trained, order-invariant selector?
# Qwen3-4B backbone + LoRA + one score head per candidate, no printed labels; four arms that differ only in how the
# candidate blocks see each other (isolated / symmetric / interact / causal). Plan and gate: out/setsel/pilot_plan.md.
#
#   tmux new-session -d -s attention_q20 'bash run_queue20.sh >>logs/queue20.log 2>&1'
# Optional: MATH_DIR=/path/to/MATH/train (original release) if the Hugging Face dataset cannot be downloaded;
#           ARMS="symmetric isolated" to run a subset; GPU=0.
# Expected time on one A800: candidates ~1.7 h, ~1-2 h training per arm, ~15 min evaluation per arm.
#
# Every path below is absolute and the jobs run from a local directory: on the server's NFS home, getcwd() fails
# with ENOENT now and then (relative access keeps working), and a Python os.path.abspath() of a relative path then
# crashes the job (the first run lost 1.7 h of finished candidates this way). Candidate generation also writes one
# part file per 500 problems, so a rerun resumes.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="$HOME/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
ARMS="${ARMS:-isolated symmetric interact causal}"
D="$ROOT/out/setsel"
L="$ROOT/logs"
DATA="$ROOT/data"
mkdir -p "$D" "$L" "$DATA"
WORK="$(mktemp -d /tmp/queue20.XXXXXX)"
cd "$WORK"
exec 9>"$D/queue20.lock"
flock -n 9 || { echo "queue 20 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 20 from $ROOT, working directory $WORK"
"$PY" -m py_compile "$ROOT"/setsel_data.py "$ROOT"/setsel_gen.py "$ROOT"/setsel_train.py "$ROOT"/setsel_analyze.py
"$PY" -c "import peft, transformers; print('peft', peft.__version__, 'transformers', transformers.__version__)"

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

# 1) MATH-train problems (levels 3-5, 3,000 shuffled problems)
if [[ ! -s "$DATA/math_train.json" ]]; then
    echo "[$(date -Is)] PROBLEMS"
    "$PY" "$ROOT/setsel_data.py" problems --out "$DATA/math_train.json" --levels 3,4,5 --limit 3000 \
        ${MATH_DIR:+--from-dir "$MATH_DIR"}
fi

# 2) training candidates: Qwen3-4B, 8 per problem, graded (resumes from part files)
if [[ ! -s "$D/graded_train_qwen3-4b.jsonl" ]]; then
    wait_gpu candidates
    echo "[$(date -Is)] START candidates"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_gen.py" --model qwen3-4b --problems "$DATA/math_train.json" --n 8 \
        --out "$D/graded_train_qwen3-4b.jsonl.tmp" >>"$L/setsel_gen.log" 2>&1
    mv "$D/graded_train_qwen3-4b.jsonl.tmp" "$D/graded_train_qwen3-4b.jsonl"
fi

# 3) sets: training sets + held-out MATH-train evaluation sets (training problems that duplicate an evaluation
#    problem are dropped); MATH500 evaluation sets for both generators
echo "[$(date -Is)] SETS"
"$PY" "$ROOT/setsel_data.py" train-sets --graded "$D/graded_train_qwen3-4b.jsonl" --out "$D/train_sets.jsonl" \
    --holdout-out "$D/eval_sets_heldout-qwen3-4b.jsonl" --problems "$DATA/math_train.json" \
    --exclude "$DATA/problems.json"
for g in qwen3-4b qwen3-8b; do
    "$PY" "$ROOT/setsel_data.py" eval-sets --graded "$ROOT/out/graded_$g.jsonl" --out "$D/eval_sets_$g.jsonl"
done

# 4) self-test: order-invariant arms are exactly equivariant, the explicit causal mask equals the stock forward pass;
#    the longest N=8 training set (forward+backward) and N=16 evaluation sets (forward) fit with the efficient kernel
wait_gpu selftest
echo "[$(date -Is)] SELFTEST"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" selftest --backbone qwen3-4b \
    --sets "$D/eval_sets_qwen3-4b.jsonl" --graded "$ROOT/out/graded_qwen3-4b.jsonl" --problems "$DATA/problems.json" \
    >>"$L/setsel_selftest.log" 2>&1
tail -n 1 "$L/setsel_selftest.log"

# 5) train and evaluate every arm
PROBS="$DATA/problems.json,$DATA/math_train.json"
for arm in $ARMS; do
    if [[ ! -s "$D/ckpt/$arm/head.pt" ]]; then
        wait_gpu "train $arm"
        echo "[$(date -Is)] START train $arm"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" train --arm "$arm" --backbone qwen3-4b \
            --sets "$D/train_sets.jsonl" --graded "$D/graded_train_qwen3-4b.jsonl" --problems "$PROBS" \
            --out "$D/ckpt/$arm" >>"$L/setsel_train_$arm.log" 2>&1
    fi
    for g in qwen3-4b heldout-qwen3-4b qwen3-8b; do
        out="$D/eval_${arm}_$g.jsonl"
        [[ -s "$out" ]] && continue
        graded="$ROOT/out/graded_$g.jsonl"
        [[ "$g" == heldout-* ]] && graded="$D/graded_train_qwen3-4b.jsonl"
        wait_gpu "eval $arm $g"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_train.py" eval --arm "$arm" --backbone qwen3-4b \
            --ckpt "$D/ckpt/$arm" --sets "$D/eval_sets_$g.jsonl" --graded "$graded" --problems "$PROBS" \
            --out "$out.tmp" >>"$L/setsel_eval_$arm.log" 2>&1
        mv "$out.tmp" "$out"
    done
    echo "[$(date -Is)] OK $arm"
done

# 6) report and gate
"$PY" "$ROOT/setsel_analyze.py" --gen qwen3-4b --gen heldout-qwen3-4b --gen qwen3-8b --output "$D/report_pilot.md" \
    | tail -n 3
echo "[$(date -Is)] QUEUE20_DONE"
