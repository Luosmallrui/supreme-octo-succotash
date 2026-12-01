#!/usr/bin/env bash
# Queue 24: is there selection headroom once the candidates are thinking-mode samples? Plan and gate:
# out/headroom/headroom_plan.md (registered c0c92b9 before any code). Qwen3-4B thinking, 16 samples on the 90
# AIME24/AIME25/HMMT25 problems; gate H(8) = pass@8 - maj@8 >= 8.0 pp. Only on PASS: zero-shot listwise selection in
# thinking mode on 8-candidate subsets (stage 2, descriptive).
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q24 "bash $Q/run_queue24.sh >>$Q/logs/queue24.log 2>&1"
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
TH="$ROOT/think_headroom.py"
GEN="$H/gen_think_qwen3-4b.jsonl"
GRADED="$H/graded_think_qwen3-4b.jsonl"
SEL="$H/sel_think_qwen3-4b.jsonl"
REPORT="$H/report_headroom.md"
mkdir -p "$H" "$L"
WORK="$(mktemp -d /tmp/queue24.XXXXXX)"
cd "$WORK"
exec 9>"$H/queue24.lock"
flock -n 9 || { echo "queue 24 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 24 from $ROOT, working directory $WORK"
"$PY" -m py_compile "$TH"
"$PY" "$TH" selftest

wait_gpu() {
    while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
        echo "[$(date -Is)] waiting for GPU $GPU before $1"
        sleep 60
    done
}

# 0) smoke run: 2 problems x 2 samples must end their thinking with a boxed answer
if [[ ! -s "$GEN" ]]; then
    rm -f "$H/smoke_think_qwen3-4b.jsonl"
    wait_gpu smoke
    echo "[$(date -Is)] START smoke"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$TH" gen --limit 2 --n 2 --out "$H/smoke_think_qwen3-4b.jsonl" \
        >>"$L/headroom_smoke.log" 2>&1
    "$PY" "$TH" smoke-check --inp "$H/smoke_think_qwen3-4b.jsonl"
fi

# 1) 16 thinking-mode samples per problem (resumable by problem)
wait_gpu gen
echo "[$(date -Is)] START gen"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$TH" gen --out "$GEN" >>"$L/headroom_gen.log" 2>&1
tail -n 3 "$L/headroom_gen.log"
echo "[$(date -Is)] OK gen"

# 2) grade and report the gate
"$PY" "$TH" grade --inp "$GEN" --out "$GRADED.tmp" | tee -a "$L/headroom_grade.log"
mv "$GRADED.tmp" "$GRADED"
VERDICT="$("$PY" "$TH" headroom --graded "$GRADED" --output "$REPORT" | tee /dev/stderr | tail -n 1)"
echo "[$(date -Is)] $VERDICT"

# 3) stage 2 only on PASS
if [[ "$VERDICT" == "HEADROOM PASS"* ]]; then
    wait_gpu select
    echo "[$(date -Is)] START select"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$TH" select --graded "$GRADED" --out "$SEL" >>"$L/headroom_select.log" 2>&1
    "$PY" "$TH" analyze-select --graded "$GRADED" --sel "$SEL" --output "$REPORT"
    echo "[$(date -Is)] OK select"
else
    echo "[$(date -Is)] gate failed: stage 2 skipped, as registered"
fi
echo "[$(date -Is)] QUEUE24_DONE"
