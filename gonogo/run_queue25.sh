#!/usr/bin/env bash
# Queue 25: agreement-gated thinking-mode selection on the queue 24 samples. Plan and gate:
# out/headroom/gated_plan.md (registered b1a8bc5 before any code). Gate: Delta = gated selection - maj@8 >= +2.0 pp
# with the 95% interval above 0. After the verdict: ungated subsets, one order each (descriptive only).
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q25 "bash $Q/run_queue25.sh >>$Q/logs/queue25.log 2>&1"
#
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
H="$ROOT/out/headroom"
L="$ROOT/logs"
GS="$ROOT/gated_select.py"
GRADED="$H/graded_think_qwen3-4b.jsonl"
SMOKE="$H/smoke_gated_qwen3-4b.jsonl"
SELG="$H/gated_sel_qwen3-4b.jsonl"
SELO="$H/open_sel_qwen3-4b.jsonl"
REPORT="$H/report_gated.md"
mkdir -p "$H" "$L"
WORK="$(mktemp -d /tmp/queue25.XXXXXX)"
cd "$WORK"
exec 9>"$H/queue25.lock"
flock -n 9 || { echo "queue 25 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 25 from $ROOT, working directory $WORK"
[[ -s "$GRADED" ]] || { echo "refusing: $GRADED is missing"; exit 1; }
"$PY" -m py_compile "$GS"
"$PY" "$GS" selftest

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

# 0) smoke run: the first 4 gated calls must give at least 2 parsed choices
if [[ ! -s "$SELG" ]]; then
    rm -f "$SMOKE"
    wait_gpu smoke
    echo "[$(date -Is)] START smoke"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$GS" select --phase gated --limit 4 --graded "$GRADED" --out "$SMOKE" \
        >>"$L/gated_smoke.log" 2>&1
    "$PY" "$GS" smoke-check --inp "$SMOKE"
fi

# 1) gated subsets: first 4 per problem, two orders (resumable by call)
wait_gpu gated
echo "[$(date -Is)] START gated"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$GS" select --phase gated --graded "$GRADED" --out "$SELG" >>"$L/gated_select.log" 2>&1
tail -n 2 "$L/gated_select.log"
VERDICT="$("$PY" "$GS" analyze --graded "$GRADED" --gated "$SELG" --output "$REPORT" | tee /dev/stderr | tail -n 1)"
echo "[$(date -Is)] $VERDICT"

# 2) ungated subsets, one order (descriptive; does not change the verdict)
wait_gpu open
echo "[$(date -Is)] START open"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$GS" select --phase open --graded "$GRADED" --out "$SELO" >>"$L/gated_select.log" 2>&1
"$PY" "$GS" analyze --graded "$GRADED" --gated "$SELG" --open "$SELO" --output "$REPORT" | tail -n 1
echo "[$(date -Is)] QUEUE25_DONE"
