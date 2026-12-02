#!/usr/bin/env bash
# Queue 26, phase A: fresh candidates, sets and the registered predictions of the out-of-sample test of r/d > rho.
# Plan: out/oos/oos_plan.md (registered bbc6819 before any code or data). No selector call runs here. The phase
# ends with out/oos/predictions.json; commit and push it (with the sets) before starting phase B (run_queue26b.sh).
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q26a "bash $Q/run_queue26a.sh >>$Q/logs/queue26a.log 2>&1"
#
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
M=qwen3-8b
O="$ROOT/out/oos"
L="$ROOT/logs"
OA="$ROOT/oos_analyze.py"
PROBS="$ROOT/data/oos_problems.json"
GRADED="$O/graded_$M.jsonl"
SETS="$O/sets_$M.jsonl"
mkdir -p "$O" "$L"
WORK="$(mktemp -d /tmp/queue26a.XXXXXX)"
cd "$WORK"
exec 9>"$O/queue26.lock"
flock -n 9 || { echo "queue 26 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 26 phase A from $ROOT, working directory $WORK"
for f in "$PROBS" "$O/calibration.json" "$ROOT/out/e1_sets_$M.jsonl" "$ROOT/out/e1_direct_$M.jsonl" \
         "$ROOT/out/e1_think_$M.jsonl" "$ROOT/out/e6_duels/e6_$M.jsonl"; do
    [[ -s "$f" ]] || { echo "refusing: $f is missing"; exit 1; }
done
[[ ! -e "$O/direct_$M.jsonl" && ! -e "$O/think_$M.jsonl" && ! -e "$O/duels_$M.jsonl" ]] \
    || { echo "refusing: selector outputs already exist"; exit 1; }
"$PY" -m py_compile "$OA" "$ROOT/gen_candidates.py" "$ROOT/grade_candidates.py" "$ROOT/e1_sets.py"
"$PY" "$OA" selftest --e1-data "$ROOT/out"

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

# 0) smoke: 2 AIME problems x 2 samples (the longer budget), graded, at least one final answer
if [[ ! -s "$GRADED" ]]; then
    rm -f "$O/smoke_cands_$M.jsonl" "$O/smoke_graded_$M.jsonl"
    wait_gpu smoke
    echo "[$(date -Is)] START smoke"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/gen_candidates.py" --model "$M" --problems "$PROBS" --sources aime_old \
        --limit 2 --first 2 --n_comp 2 --max_tokens_comp 4096 --out "$O/smoke_cands_$M.jsonl" >>"$L/oos_smoke.log" 2>&1
    "$PY" "$ROOT/grade_candidates.py" --problems "$PROBS" --inp "$O/smoke_cands_$M.jsonl" \
        --out "$O/smoke_graded_$M.jsonl" >>"$L/oos_smoke.log" 2>&1
    "$PY" "$OA" check --kind gen --inp "$O/smoke_graded_$M.jsonl"
fi

# 1) candidates as in E1: 8 per problem, then up to 32 for problems not all correct; one run per pool
gen() {   # pool, max_tokens
    local out="$O/cands_$1_$M.jsonl"
    if [[ ! -s "$out" ]]; then
        wait_gpu "gen $1"
        echo "[$(date -Is)] START gen $1"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/gen_candidates.py" --model "$M" --problems "$PROBS" --sources "$1" \
            --n_comp 32 --max_tokens_comp "$2" --out "$out.tmp" >>"$L/oos_gen.log" 2>&1
        mv "$out.tmp" "$out"
    fi
    "$PY" "$ROOT/grade_candidates.py" --problems "$PROBS" --inp "$out" --out "$O/graded_$1_$M.jsonl" \
        | tee -a "$L/oos_grade.log"
}
if [[ ! -s "$GRADED" ]]; then
    gen math_train 2048
    gen aime_old 4096
    cat "$O/graded_math_train_$M.jsonl" "$O/graded_aime_old_$M.jsonl" >"$GRADED.tmp"
    mv "$GRADED.tmp" "$GRADED"
fi
echo "[$(date -Is)] OK candidates: $(wc -l <"$GRADED") graded rows"

# 2) sets as in E1: N in {4, 8}, one per problem, at most 120 problems per (pool, N), orders r0-r2 only
"$PY" "$ROOT/e1_sets.py" --model "$M" --problems "$PROBS" --graded "$GRADED" --K 3 --cyc_sets 0 \
    --plan "math_train:4:120:1,math_train:8:120:1,aime_old:4:120:1,aime_old:8:120:1" --out "$SETS" \
    | tee -a "$L/oos_sets.log"

# 3) registered predictions (no selector output exists yet)
"$PY" "$OA" predict | tee -a "$L/oos_predict.log"
echo "[$(date -Is)] QUEUE26A_DONE: commit and push out/oos/{sets_$M.jsonl,predictions.json,predictions.md} before phase B"
