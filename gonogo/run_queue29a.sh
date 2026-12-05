#!/usr/bin/env bash
# Queue 29, phase 1 (plan out/judges/judges_plan.md, registered fcedee7 before any code or data): the three new
# judges on the E1 natural sets with N in {4, 8} (789 listwise calls and 1,780 answer duels each), then the
# calibration of every registered judge (Llama from its queue 18/19 files, checked against the frozen table), J1
# and the predictions for the queue-26 pools. Stops there: commit and push out/judges/ before phase 2.
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q29a "bash $Q/run_queue29a.sh >>$Q/logs/queue29a.log 2>&1"
#
# GPU      GPUs to use, default 0 ("0,1" with TP32=2 to split Qwen3-32B over two GPUs)
# TP32     tensor-parallel size for Qwen3-32B, default 1
# ONLY     run phase-1 calls for these judge tags only (default: all three new judges); calibration and
#          predictions still need every registered judge
#
# A judge whose smoke calls do not reach label mass 0.9 with either prefill is dropped automatically (the plan's
# only readout fix). Any other failure (a model that does not load, a coverage gate) stops the queue: fix it or
# drop the judge by hand with out/judges/dropped_<tag>.txt, then start the queue again; finished files are reused.
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
MODELS_DIR="/data/home/202412012250/models"
GPU="${GPU:-0}"
O="$ROOT/out/judges"
L="$ROOT/logs"
JA="$ROOT/judges_analyze.py"
REPO="$(dirname "$ROOT")"
mkdir -p "$O" "$L"
WORK="$(mktemp -d /tmp/queue29a.XXXXXX)"
cd "$WORK"
exec 9>"$O/queue29.lock"
flock -n 9 || { echo "queue 29 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 29 phase 1 from $ROOT, working directory $WORK"

# the plan must be committed, unchanged and on origin/main before any judge call
G=(git --git-dir="$REPO/.git" --work-tree="$REPO")
"${G[@]}" fetch -q origin
f=gonogo/out/judges/judges_plan.md
"${G[@]}" ls-files --error-unmatch "$f" >/dev/null || { echo "refusing: $f is not committed"; exit 1; }
"${G[@]}" diff --quiet HEAD -- "$f" || { echo "refusing: $f differs from HEAD"; exit 1; }
"${G[@]}" merge-base --is-ancestor HEAD origin/main || { echo "refusing: HEAD is not on origin/main"; exit 1; }
"$PY" -m py_compile "$JA" "$ROOT/e1_run.py" "$ROOT/e6_run.py"
"$PY" "$JA" selftest

declare -A DIR=([qwen3-32b]=Qwen3-32B [gemma-3-12b]=gemma-3-12b-it [glm-4-9b]=GLM-4-9B-0414)
declare -A OPTS=([qwen3-32b]="--max_model_len 32768 --gpu_util 0.95 --max_num_batched_tokens 8192 --tp ${TP32:-1}"
                 [gemma-3-12b]="--max_model_len 32768" [glm-4-9b]="--max_model_len 32768")
E1F='s["N"] in (4, 8)'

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

smoke() {   # judge tag, model dir, prefill -> 0 if both smoke files read with label mass >= 0.9
    local j="$1" m="$2" pf="$3" s="$O/smoke_e1_$1_$3"
    rm -f "$s"_{direct,duels}.jsonl
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e1_run.py" --model qwen3-8b --judge "$m" --sets "$ROOT/out/e1_sets_qwen3-8b.jsonl" \
        --mode direct --orders r --filter "$E1F" --limit 8 --prefill "$pf" ${OPTS[$j]} --out "$s"_direct.jsonl \
        >>"$L/judges_smoke_$j.log" 2>&1 || { echo "e1_run failed for $j (see $L/judges_smoke_$j.log)"; exit 1; }
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e6_run.py" --model qwen3-8b --judge "$m" --filter "$E1F" --limit 16 \
        --prefill "$pf" ${OPTS[$j]} --out "$s"_duels.jsonl >>"$L/judges_smoke_$j.log" 2>&1 \
        || { echo "e6_run failed for $j (see $L/judges_smoke_$j.log)"; exit 1; }
    "$PY" "$JA" check --kind e1-direct --smoke 8 --inp "$s"_direct.jsonl && \
        "$PY" "$JA" check --kind e1-duels --smoke 16 --inp "$s"_duels.jsonl
}

for j in ${ONLY:-qwen3-32b gemma-3-12b glm-4-9b}; do
    [[ -n "${DIR[$j]:-}" ]] || { echo "unknown judge tag $j"; exit 1; }
    if [[ -e "$O/dropped_$j.txt" ]]; then echo "[$(date -Is)] SKIP $j (dropped: $(cat "$O/dropped_$j.txt"))"; continue; fi
    m="$MODELS_DIR/${DIR[$j]}"
    [[ -s "$m/config.json" ]] || { echo "missing weights: $m (download first, or drop the judge)"; exit 1; }
    # 0) prompt check and smoke; the no-blank prefill is the only readout fix the plan allows
    if [[ ! -s "$O/e1_direct_$j.jsonl" || ! -s "$O/e1_duels_$j.jsonl" ]]; then
        pf=A
        [[ -s "$O/prefill_$j.txt" ]] && pf="$(cat "$O/prefill_$j.txt")"
        "$PY" "$JA" prompt-check --model-dir "$m" --prefill "$pf"
        wait_gpu "smoke $j"
        echo "[$(date -Is)] START smoke $j (prefill $pf)"
        if ! smoke "$j" "$m" "$pf"; then
            if [[ "$pf" == A ]]; then
                echo "[$(date -Is)] $j: label mass < 0.9 with prefill A, trying A-nospace"
                "$PY" "$JA" prompt-check --model-dir "$m" --prefill A-nospace
                if smoke "$j" "$m" A-nospace; then
                    echo A-nospace >"$O/prefill_$j.txt"
                else
                    echo "label mass < 0.9 in the smoke calls with both prefills" >"$O/dropped_$j.txt"
                    echo "[$(date -Is)] DROP $j: $(cat "$O/dropped_$j.txt")"
                    continue
                fi
            else
                echo "smoke failed for $j with its recorded prefill $pf"; exit 1
            fi
        fi
    fi
    pf=A
    [[ -s "$O/prefill_$j.txt" ]] && pf="$(cat "$O/prefill_$j.txt")"
    # 1) E1 listwise calls, three random orders per set
    out="$O/e1_direct_$j.jsonl"
    if [[ ! -s "$out" ]]; then
        wait_gpu "e1 direct $j"
        echo "[$(date -Is)] START e1 direct $j"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e1_run.py" --model qwen3-8b --judge "$m" --sets "$ROOT/out/e1_sets_qwen3-8b.jsonl" \
            --mode direct --orders r --filter "$E1F" --prefill "$pf" ${OPTS[$j]} --out "$out.tmp" >>"$L/judges_e1_$j.log" 2>&1
        "$PY" "$JA" check --kind e1-direct --inp "$out.tmp"
        mv "$out.tmp" "$out"
    fi
    echo "[$(date -Is)] OK e1 direct $j"
    # 2) E1 answer duels, both orders
    out="$O/e1_duels_$j.jsonl"
    if [[ ! -s "$out" ]]; then
        wait_gpu "e1 duels $j"
        echo "[$(date -Is)] START e1 duels $j"
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e6_run.py" --model qwen3-8b --judge "$m" --filter "$E1F" --prefill "$pf" \
            ${OPTS[$j]} --out "$out.tmp" >>"$L/judges_e1_$j.log" 2>&1
        "$PY" "$JA" check --kind e1-duels --inp "$out.tmp"
        mv "$out.tmp" "$out"
    fi
    echo "[$(date -Is)] OK e1 duels $j"
done

# 3) calibration of every registered judge that is not dropped, then the predictions
for j in qwen3-32b gemma-3-12b glm-4-9b; do
    if [[ ! -e "$O/dropped_$j.txt" && ( ! -s "$O/e1_direct_$j.jsonl" || ! -s "$O/e1_duels_$j.jsonl" ) ]]; then
        echo "[$(date -Is)] QUEUE29A_PARTIAL: $j has no E1 files yet; run the remaining judges before the predictions"
        exit 0
    fi
done
for j in qwen3-32b gemma-3-12b glm-4-9b llama-3.1-8b; do
    [[ -e "$O/dropped_$j.txt" ]] && continue
    "$PY" "$JA" calibrate --judge "$j"
done
"$PY" "$JA" predict
echo "[$(date -Is)] QUEUE29A_DONE: commit and push out/judges/ (calibrations, predictions, prefill/dropped files) before phase 2"
