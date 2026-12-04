#!/usr/bin/env bash
# Queue 28: carrier-matched correction test, GPU part (plan out/carrier/carrier_plan.md, registered before any data).
# Qwen3-8B, the slot-carrier judge, answers the 944 SEQ / WORD prompts of out/carrier/carrier_manifest.jsonl, read as
# in E2 direct (carrier_run.py). The label-carrier judge (deepseek-flash, prefill) and the secondary judge (qwen3-32b)
# run from the workstation with api_select.py --exp carrier; carrier_analyze.py analyze then gives the verdict.
# Waits for queue 27 to end. Refuses to start unless the plan, the manifest and the scripts are committed, unchanged,
# and on origin/main.
#
#   Q=/data/home/202412012250/supreme-octo-succotash/gonogo
#   tmux new-session -d -s attention_q28 "bash $Q/run_queue28.sh >>$Q/logs/queue28.log 2>&1"
#
# Absolute paths only and a local working directory: on the NFS home, getcwd() fails now and then.
set -eEuo pipefail
ROOT="${ROOT:-$(cd "$(dirname "$0")" && pwd)}"
[[ "$ROOT" == /* ]] || { echo "ROOT must be absolute: $ROOT"; exit 1; }
export PYTHONPATH="$ROOT/pylib${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
PY="/data/home/202412012250/venvs/vllm/bin/python3"
GPU="${GPU:-0}"
O="$ROOT/out/carrier"
L="$ROOT/logs"
GRADED="$ROOT/out/graded_qwen3-8b.jsonl"
OUT="$O/carrier_qwen3-8b_direct.jsonl"
REPO="$(dirname "$ROOT")"
mkdir -p "$O" "$L"
WORK="$(mktemp -d /tmp/queue28.XXXXXX)"
cd "$WORK"
exec 9>"$O/queue28.lock"
flock -n 9 || { echo "queue 28 is already running"; exit 1; }
trap 'echo "[$(date -Is)] FAIL at line $LINENO"' ERR
echo "[$(date -Is)] queue 28 from $ROOT, working directory $WORK"

# the plan, the manifest and the scripts must be on origin/main, unchanged, before any formal prompt
G=(git --git-dir="$REPO/.git" --work-tree="$REPO")
"${G[@]}" fetch -q origin
for f in gonogo/out/carrier/carrier_plan.md gonogo/out/carrier/carrier_manifest.jsonl gonogo/carrier_design.py \
         gonogo/carrier_analyze.py gonogo/carrier_run.py gonogo/api_select.py gonogo/run_queue28.sh; do
    "${G[@]}" ls-files --error-unmatch "$f" >/dev/null || { echo "refusing: $f is not committed"; exit 1; }
    "${G[@]}" diff --quiet HEAD -- "$f" || { echo "refusing: $f differs from HEAD"; exit 1; }
done
"${G[@]}" merge-base --is-ancestor HEAD origin/main || { echo "refusing: HEAD is not on origin/main"; exit 1; }
echo "[$(date -Is)] plan committed at $("${G[@]}" log -1 --format='%h %cI' -- gonogo/out/carrier/carrier_plan.md)"
"$PY" -m py_compile "$ROOT/carrier_design.py" "$ROOT/carrier_analyze.py" "$ROOT/carrier_run.py"
"$PY" "$ROOT/carrier_design.py" selftest >>"$L/carrier_selftest.log" 2>&1
"$PY" "$ROOT/carrier_design.py" check --cands "$GRADED" >>"$L/carrier_selftest.log" 2>&1
"$PY" "$ROOT/carrier_analyze.py" selftest >>"$L/carrier_selftest.log" 2>&1
echo "[$(date -Is)] design check and analysis selftest passed"

while tmux has-session -t attention_q27 2>/dev/null; do
    echo "[$(date -Is)] waiting for queue 27 to end"
    sleep 600
done
while [[ -n "$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader)" ]]; do
    echo "[$(date -Is)] waiting for GPU $GPU"
    sleep 60
done

if [[ ! -e "$OUT.done" ]]; then
    echo "[$(date -Is)] SELFTEST qwen3-8b"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/carrier_run.py" selftest --cands "$GRADED" \
        >>"$L/carrier_run_selftest.log" 2>&1
    tail -n 1 "$L/carrier_run_selftest.log"
    echo "[$(date -Is)] START qwen3-8b"
    CUDA_VISIBLE_DEVICES="$GPU" "$PY" "$ROOT/carrier_run.py" run --cands "$GRADED" --out "$OUT" \
        >>"$L/carrier_run.log" 2>&1
    "$PY" - "$OUT" "$O/carrier_manifest.jsonl" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
want = {json.loads(l)["request_id"] for l in open(sys.argv[2]) if l.strip()}
got = [r["request_id"] for r in rows]
if len(got) != len(set(got)) or set(got) != want:
    raise SystemExit(f"output incomplete: {len(set(got))} of {len(want)} prompts, {len(got)} rows")
print(f"Verified {len(want)} prompts")
PY
    touch "$OUT.done"
fi
echo "[$(date -Is)] OK qwen3-8b"
echo "[$(date -Is)] QUEUE28_GPU_DONE"
