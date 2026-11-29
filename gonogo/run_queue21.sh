#!/usr/bin/env bash
# Late-interaction pilot (plan and gate: out/setsel/late_plan.md): frozen Qwen3-4B encodes each candidate as the
# isolated arm does; a permutation-equivariant head over the cached score-token vectors (late-set) is compared with
# the same head restricted to self-attention (late-pointwise).
#
#   tmux new-session -d -s attention_q21 "bash /data/home/202412012250/supreme-octo-succotash/gonogo/run_queue21.sh \
#       >>/data/home/202412012250/supreme-octo-succotash/gonogo/logs/queue21.log 2>&1"
# Waits for queue 20 to finish (its lock) and for a free GPU. Expected time on one A800: feature cache ~20-30 min,
# heads a few minutes. Absolute paths only and a local working directory (see run_queue20.sh).
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
D="$ROOT/out/setsel"
L="$ROOT/logs"
mkdir -p "$D/late" "$L"
WORK="$(mktemp -d /tmp/queue21.XXXXXX)"
cd "$WORK"
exec 9>"$D/late/queue21.lock"
flock -n 9 || { echo "queue 21 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 21 from $ROOT, working directory $WORK"
"$PY" -m py_compile "$ROOT/setsel_late.py"

echo "[$(date -Is)] waiting for queue 20 to finish"
exec 8>"$D/queue20.lock"
flock 8                                   # blocks while queue 20 holds its lock
exec 8>&-
wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

# 1) head self-test on CPU: equivariance, pointwise isolation, a synthetic task that needs comparison
echo "[$(date -Is)] HEAD SELFTEST"
CUDA_VISIBLE_DEVICES="" "$PY" "$ROOT/setsel_late.py" selftest-head >>"$L/setsel_late.log" 2>&1
tail -n 1 "$L/setsel_late.log"

# 2) feature cache (frozen Qwen3-4B), with the encoding and batching checks
wait_gpu cache
echo "[$(date -Is)] START cache"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_late.py" cache >>"$L/setsel_late.log" 2>&1

# 3) both heads x 3 seeds, scores on the three evaluation pools
wait_gpu heads
echo "[$(date -Is)] START heads"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/setsel_late.py" train >>"$L/setsel_late.log" 2>&1

# 4) report and gate
"$PY" "$ROOT/setsel_late.py" analyze | tail -n 4
echo "[$(date -Is)] QUEUE21_DONE"
