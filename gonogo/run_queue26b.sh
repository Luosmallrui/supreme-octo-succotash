#!/usr/bin/env bash
# Queue 26, phase B: the five Qwen3-8B selectors on the fresh sets, then the registered tests (plan
# out/oos/oos_plan.md). Refuses to start unless out/oos/predictions.json and the sets are committed, unchanged, and
# contained in origin/main, i.e. the predictions were pushed before any selector call.
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q26b "bash $Q/run_queue26b.sh >>$Q/logs/queue26b.log 2>&1"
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
REPO="$(dirname "$ROOT")"
mkdir -p "$O" "$L"
WORK="$(mktemp -d /tmp/queue26b.XXXXXX)"
cd "$WORK"
exec 9>"$O/queue26.lock"
flock -n 9 || { echo "queue 26 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 26 phase B from $ROOT, working directory $WORK"

# the predictions and the sets must be on origin/main, unchanged, before any selector call
G=(git --git-dir="$REPO/.git" --work-tree="$REPO")
"${G[@]}" fetch -q origin
for f in gonogo/out/oos/predictions.json gonogo/out/oos/sets_$M.jsonl gonogo/out/oos/calibration.json; do
    "${G[@]}" ls-files --error-unmatch "$f" >/dev/null || { echo "refusing: $f is not committed"; exit 1; }
    "${G[@]}" diff --quiet HEAD -- "$f" || { echo "refusing: $f differs from HEAD"; exit 1; }
done
"${G[@]}" merge-base --is-ancestor HEAD origin/main || { echo "refusing: HEAD is not on origin/main"; exit 1; }
echo "[$(date -Is)] predictions committed at $("${G[@]}" log -1 --format='%h %cI' -- gonogo/out/oos/predictions.json)"
"$PY" -m py_compile "$OA" "$ROOT/e1_run.py" "$ROOT/e6_run.py"

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}
COMMON=(--model "$M" --sets "$SETS" --problems "$PROBS" --graded "$GRADED")

# 0) smoke: 8 direct calls, 3 thinking calls, 16 duels; every call must read a label distribution
if [[ ! -s "$O/direct_$M.jsonl" ]]; then
    rm -f "$O"/smoke_{direct,think,duels}_$M.jsonl*
    wait_gpu smoke
    echo "[$(date -Is)] START smoke"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e1_run.py" "${COMMON[@]}" --mode direct --orders r --limit 8 \
        --out "$O/smoke_direct_$M.jsonl" >>"$L/oos_smoke_b.log" 2>&1
    "$PY" "$OA" check --kind direct --smoke 8 --inp "$O/smoke_direct_$M.jsonl"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e1_run.py" "${COMMON[@]}" --mode think --orders r --limit 3 \
        --max_think_tokens 12288 --out "$O/smoke_think_$M.jsonl" >>"$L/oos_smoke_b.log" 2>&1
    "$PY" "$OA" check --kind think --smoke 3 --inp "$O/smoke_think_$M.jsonl"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/e6_run.py" "${COMMON[@]}" --limit 16 \
        --out "$O/smoke_duels_$M.jsonl" >>"$L/oos_smoke_b.log" 2>&1
    "$PY" "$OA" check --kind duels --smoke 16 --inp "$O/smoke_duels_$M.jsonl"
fi

run() {   # name, then the command's arguments
    local name="$1" out="$O/$1_$M.jsonl"
    shift
    if [[ ! -s "$out" ]]; then
        wait_gpu "$name"
        echo "[$(date -Is)] START $name"
        CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$@" --out "$out.tmp" >>"$L/oos_$name.log" 2>&1
        "$PY" "$OA" check --kind "$name" --inp "$out.tmp"
        mv "$out.tmp" "$out"
    fi
    echo "[$(date -Is)] OK $name"
}
# 1) single direct calls, three random orders per set (one call, 3-order vote, listwise posterior)
run direct "$ROOT/e1_run.py" "${COMMON[@]}" --mode direct --orders r
# 2) order-balanced answer duels (duel posterior)
run duels "$ROOT/e6_run.py" "${COMMON[@]}"
# 3) thinking-mode single calls, three random orders per set (resume from $O/think_$M.jsonl.tmp.gen.jsonl by hand)
run think "$ROOT/e1_run.py" "${COMMON[@]}" --mode think --orders r --max_think_tokens 12288

# 4) the registered analysis
VERDICT="$("$PY" "$OA" analyze | tail -n 1)"
echo "[$(date -Is)] $VERDICT"
echo "[$(date -Is)] QUEUE26B_DONE"
