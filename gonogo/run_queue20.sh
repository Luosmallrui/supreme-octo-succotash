#!/usr/bin/env bash
# Set-selector pilot (route 1 go/no-go): does attention between candidates help a trained, order-invariant selector?
# Qwen3-4B backbone + LoRA + one score head per candidate, no printed labels; four arms that differ only in how the
# candidate blocks see each other (isolated / symmetric / interact / causal). Plan and gate: out/setsel/pilot_plan.md.
#
#   tmux new-session -d -s attention_q20 'bash run_queue20.sh >>logs/queue20.log 2>&1'
# Optional: MATH_DIR=/path/to/MATH/train (original release) if the Hugging Face dataset cannot be downloaded;
#           ARMS="symmetric isolated" to run a subset; GPU=0.
# Expected time on one A800: candidates ~1-1.5 h, ~1-2 h training per arm, ~15 min evaluation per arm.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="$HOME/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
ARMS="${ARMS:-isolated symmetric interact causal}"
D=out/setsel
mkdir -p "$D" logs data
exec 9>"$D/queue20.lock"
flock -n 9 || { echo "queue 20 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
"$PY" -m py_compile setsel_data.py setsel_gen.py setsel_train.py setsel_analyze.py
"$PY" -c "import peft, transformers; print('peft', peft.__version__, 'transformers', transformers.__version__)"

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

# 1) MATH-train problems (levels 3-5, 3,000 shuffled problems)
if [[ ! -s data/math_train.json ]]; then
    echo "[$(date -Is)] PROBLEMS"
    "$PY" setsel_data.py problems --out data/math_train.json --levels 3,4,5 --limit 3000 ${MATH_DIR:+--from-dir "$MATH_DIR"}
fi

# 2) training candidates: Qwen3-4B, 8 per problem, graded
if [[ ! -s "$D/graded_train_qwen3-4b.jsonl" ]]; then
    wait_gpu candidates
    echo "[$(date -Is)] START candidates"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" setsel_gen.py --model qwen3-4b --problems data/math_train.json --n 8 \
        --out "$D/graded_train_qwen3-4b.jsonl.tmp" >>logs/setsel_gen.log 2>&1
    mv "$D/graded_train_qwen3-4b.jsonl.tmp" "$D/graded_train_qwen3-4b.jsonl"
fi

# 3) sets: training sets + held-out MATH-train evaluation sets; MATH500 evaluation sets for both generators
"$PY" setsel_data.py train-sets --graded "$D/graded_train_qwen3-4b.jsonl" --out "$D/train_sets.jsonl" \
    --holdout-out "$D/eval_sets_heldout-qwen3-4b.jsonl"
for g in qwen3-4b qwen3-8b; do
    "$PY" setsel_data.py eval-sets --graded "out/graded_$g.jsonl" --out "$D/eval_sets_$g.jsonl"
done

# 4) self-test: order-invariant arms are exactly equivariant, the explicit causal mask equals the stock forward pass,
#    and a training step reaches the LoRA weights
wait_gpu selftest
CUDA_VISIBLE_DEVICES="$GPU" "$PY" setsel_train.py selftest --backbone qwen3-4b --sets "$D/eval_sets_qwen3-4b.jsonl" \
    --graded out/graded_qwen3-4b.jsonl --problems data/problems.json >>logs/setsel_selftest.log 2>&1
tail -n 1 logs/setsel_selftest.log

# 5) train and evaluate every arm
PROBS=data/problems.json,data/math_train.json
for arm in $ARMS; do
    if [[ ! -s "$D/ckpt/$arm/head.pt" ]]; then
        wait_gpu "train $arm"
        echo "[$(date -Is)] START train $arm"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" setsel_train.py train --arm "$arm" --backbone qwen3-4b \
            --sets "$D/train_sets.jsonl" --graded "$D/graded_train_qwen3-4b.jsonl" --problems "$PROBS" \
            --out "$D/ckpt/$arm" >>"logs/setsel_train_$arm.log" 2>&1
    fi
    for g in qwen3-4b heldout-qwen3-4b qwen3-8b; do
        out="$D/eval_${arm}_$g.jsonl"
        [[ -s "$out" ]] && continue
        graded="out/graded_$g.jsonl"
        [[ "$g" == heldout-* ]] && graded="$D/graded_train_qwen3-4b.jsonl"
        wait_gpu "eval $arm $g"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" setsel_train.py eval --arm "$arm" --backbone qwen3-4b --ckpt "$D/ckpt/$arm" \
            --sets "$D/eval_sets_$g.jsonl" --graded "$graded" --problems "$PROBS" --out "$out.tmp" \
            >>"logs/setsel_eval_$arm.log" 2>&1
        mv "$out.tmp" "$out"
    done
    echo "[$(date -Is)] OK $arm"
done

# 6) report and gate
"$PY" setsel_analyze.py --gen qwen3-4b --gen heldout-qwen3-4b --gen qwen3-8b --output "$D/report_pilot.md" | tail -n 3
echo "[$(date -Is)] QUEUE20_DONE"
