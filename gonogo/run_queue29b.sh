#!/usr/bin/env bash
# Queue 29, phase 2 (plan out/judges/judges_plan.md): every judge kept in out/judges/predictions.json on the 480
# queue-26 sets (1,440 listwise calls and 3,710 answer duels each), then the registered analysis and the line
# JUDGES PASS|FAIL. Refuses to start unless the predictions, the calibrations and the prefill/dropped files are
# committed, unchanged and contained in origin/main, i.e. the predictions were pushed before any call on these pools.
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q29b "bash $Q/run_queue29b.sh >>$Q/logs/queue29b.log 2>&1"
#
# GPU, TP32 as in run_queue29a.sh. Finished files are reused when the queue is started again.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
MODELS_DIR="/data/home/202412012250/models"
GPU="${GPU:-0}"
O="$ROOT/out/judges"
Q26="$ROOT/out/oos"
L="$ROOT/logs"
JA="$ROOT/judges_analyze.py"
REPO="$(dirname "$ROOT")"
mkdir -p "$O" "$L"
WORK="$(mktemp -d /tmp/queue29b.XXXXXX)"
cd "$WORK"
exec 9>"$O/queue29.lock"
flock -n 9 || { echo "queue 29 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 29 phase 2 from $ROOT, working directory $WORK"

# predictions, calibrations, prefill and dropped files: committed, unchanged, on origin/main
G=(git --git-dir="$REPO/.git" --work-tree="$REPO")
"${G[@]}" fetch -q origin
EXTRA=()
while IFS= read -r x; do EXTRA+=("gonogo/out/judges/$(basename "$x")"); done < <(
    find "$O" -maxdepth 1 \( -name 'calibration_*.json' -o -name 'prefill_*.txt' -o -name 'dropped_*.txt' \) | sort)
for f in gonogo/out/judges/judges_plan.md gonogo/out/judges/predictions.json gonogo/out/oos/sets_qwen3-8b.jsonl "${EXTRA[@]}"; do
    "${G[@]}" ls-files --error-unmatch "$f" >/dev/null || { echo "refusing: $f is not committed"; exit 1; }
    "${G[@]}" diff --quiet HEAD -- "$f" || { echo "refusing: $f differs from HEAD"; exit 1; }
done
"${G[@]}" merge-base --is-ancestor HEAD origin/main || { echo "refusing: HEAD is not on origin/main"; exit 1; }
echo "[$(date -Is)] predictions committed at $("${G[@]}" log -1 --format='%h %cI' -- gonogo/out/judges/predictions.json)"
"$PY" -m py_compile "$JA" "$ROOT/e1_run.py" "$ROOT/e6_run.py"

declare -A DIR=([qwen3-32b]=Qwen3-32B [gemma-3-12b]=gemma-3-12b-it [glm-4-9b]=GLM-4-9B-0414 [llama-3.1-8b]=Llama-3.1-8B-Instruct)
declare -A OPTS=([qwen3-32b]="--max_model_len 32768 --gpu_util 0.95 --max_num_batched_tokens 8192 --tp ${TP32:-1}"
                 [gemma-3-12b]="--max_model_len 32768" [glm-4-9b]="--max_model_len 32768" [llama-3.1-8b]="")
KEPT="$("$PY" -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["judges"]))' "$O/predictions.json")"
echo "[$(date -Is)] judges: $KEPT"
COMMON=(--model qwen3-8b --sets "$Q26/sets_qwen3-8b.jsonl" --problems "$ROOT/data/oos_problems.json"
        --graded "$Q26/graded_qwen3-8b.jsonl")

wait_gpu() {
    local g busy
    while :; do
        busy=""
        for g in ${GPU//,/ }; do
            [[ -n "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]] && busy="$g"
        done
        [[ -z "$busy" ]] && return
        echo "[$(date -Is)] waiting for GPU $busy before $1"
        sleep 60
    done
}

for j in $KEPT; do
    m="$MODELS_DIR/${DIR[$j]}"
    [[ -s "$m/config.json" ]] || { echo "missing weights: $m"; exit 1; }
    pf=A
    [[ -s "$O/prefill_$j.txt" ]] && pf="$(cat "$O/prefill_$j.txt")"
    # 0) smoke on the new pools with the prefill fixed in phase 1: 8 listwise calls, 16 duels
    if [[ ! -s "$O/oos_direct_$j.jsonl" || ! -s "$O/oos_duels_$j.jsonl" ]]; then
        "$PY" "$JA" prompt-check --model-dir "$m" --prefill "$pf"
        wait_gpu "smoke $j"
        echo "[$(date -Is)] START smoke $j (prefill $pf)"
        rm -f "$O/smoke_oos_$j"_{direct,duels}.jsonl
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e1_run.py" "${COMMON[@]}" --judge "$m" --mode direct --orders r --limit 8 \
            --prefill "$pf" ${OPTS[$j]} --out "$O/smoke_oos_${j}_direct.jsonl" >>"$L/judges_smoke_$j.log" 2>&1
        "$PY" "$JA" check --kind oos-direct --smoke 8 --inp "$O/smoke_oos_${j}_direct.jsonl"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e6_run.py" "${COMMON[@]}" --judge "$m" --limit 16 --prefill "$pf" \
            ${OPTS[$j]} --out "$O/smoke_oos_${j}_duels.jsonl" >>"$L/judges_smoke_$j.log" 2>&1
        "$PY" "$JA" check --kind oos-duels --smoke 16 --inp "$O/smoke_oos_${j}_duels.jsonl"
    fi
    # 1) listwise calls, three random orders per set
    out="$O/oos_direct_$j.jsonl"
    if [[ ! -s "$out" ]]; then
        wait_gpu "oos direct $j"
        echo "[$(date -Is)] START oos direct $j"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e1_run.py" "${COMMON[@]}" --judge "$m" --mode direct --orders r \
            --prefill "$pf" ${OPTS[$j]} --out "$out.tmp" >>"$L/judges_oos_$j.log" 2>&1
        "$PY" "$JA" check --kind oos-direct --inp "$out.tmp"
        mv "$out.tmp" "$out"
    fi
    echo "[$(date -Is)] OK oos direct $j"
    # 2) answer duels, both orders
    out="$O/oos_duels_$j.jsonl"
    if [[ ! -s "$out" ]]; then
        wait_gpu "oos duels $j"
        echo "[$(date -Is)] START oos duels $j"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e6_run.py" "${COMMON[@]}" --judge "$m" --prefill "$pf" ${OPTS[$j]} \
            --out "$out.tmp" >>"$L/judges_oos_$j.log" 2>&1
        "$PY" "$JA" check --kind oos-duels --inp "$out.tmp"
        mv "$out.tmp" "$out"
    fi
    echo "[$(date -Is)] OK oos duels $j"
done

# 3) the registered analysis
VERDICT="$("$PY" "$JA" analyze | tail -n 1)"
echo "[$(date -Is)] $VERDICT"
echo "[$(date -Is)] QUEUE29B_DONE"
