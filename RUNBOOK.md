# Experiment collaboration and runbook

GitHub `main` is the shared source for code and results. The GPU server has two project directories. `~/attnbasin_gonogo` is the original run directory where E3 v1 is currently running. `~/supreme-octo-succotash/gonogo` is the Git working copy for later experiments. Outputs do not sync automatically between them.

## Start of each work session

Run `git pull --ff-only origin main` in the local repository. On the GPU server, update the Git working copy with:

```bash
cd ~/supreme-octo-succotash
git status --short --branch
git pull --ff-only origin main
```

Commit and push changes from the working copy where they were made. Pull remote updates before pushing, and resolve any conflicts. The collaborators share one GPU. Check `tmux ls`, `nvidia-smi`, and the queue logs before starting a job.

## Current job and result locations

At 17:09 China Standard Time on November 26, 2026, `attention_e3` was running the final E3 v1 step, `e3_think_qwen3-8b`, in the original directory. About 2,832 of 3,514 requests had been saved. Use the server logs for the current status.

```bash
ssh gpu
cd ~/attnbasin_gonogo
tmux ls
tail -12 logs/queue11.log
tail -5 logs/e3_think_qwen3-8b.log
nvidia-smi
```

Queue 11 writes raw results and reports to `~/attnbasin_gonogo/out/e3_readout/`. Step logs are in `~/attnbasin_gonogo/logs/e3_*.log`. Its completion marker is `QUEUE11_DONE` in `logs/queue11.log`. Wait for the writer to finish before copying the active JSONL file.

| Experiment | Entry point | Raw results and reports | Queue log |
|---|---|---|---|
| E1 candidate selection and calibration | `e1_run.py`, `e1_analyze.py` | `gonogo/out/e1_*`, `gonogo/results/report_e1_*.md` | `gonogo/logs/queue.log`, `queue9.log` |
| E2 physical order and printed labels | `run_queue10.sh` | `gonogo/out/e2_position_label/` | `gonogo/logs/queue10.log` |
| E3 v1, currently finishing | `run_queue11.sh` | Original directory `out/e3_readout/` | Original directory `logs/queue11.log` |
| E3 v2 | `run_queue12.sh` | Git working copy `gonogo/out/e3v2_readout/` | Git working copy `gonogo/logs/queue12.log` |
| E4 attention and position intervention | `run_queue13.sh` | Git working copy `gonogo/out/e4_mask_position/` | Git working copy `gonogo/logs/queue13.log` |
| E5 decoy in slot 1, E6 order-balanced answer duels | `run_queue14.sh` | Git working copy `gonogo/out/e5_decoy/`, `gonogo/out/e6_duels/` | Git working copy `gonogo/logs/queue14.log` |
| Qwen3 cross-judging (E2) and bidirectional E4 conditions | `run_queue15.sh` | Git working copy `gonogo/out/e2_position_label/cross/`, `gonogo/out/e4_mask_position/e4_bidir_*` | Git working copy `gonogo/logs/queue15.log` |
| Other judges (E2, E4), label→answer lookup (E7), sampled thinking readouts (E3) | `run_queue16.sh` | Git working copy `gonogo/out/e7_label_answer/`, `gonogo/out/e2_position_label/cross/`, `gonogo/out/e4_mask_position/judges/`, `gonogo/out/e3v2_readout/e3_think_sampled_*` | Git working copy `gonogo/logs/queue16.log` |

Figures and summary reports are in `gonogo/results/`. The `run_queue*.sh` scripts specify inputs, outputs, and parameters for each queue.

## After E3 v1 finishes in the original directory

Confirm `QUEUE11_DONE`, then copy its final data to the Git working copy. These commands copy E3 v1 data and its queue log. They leave the newer code in the Git working copy intact.

```bash
grep QUEUE11_DONE ~/attnbasin_gonogo/logs/queue11.log
rsync -a ~/attnbasin_gonogo/out/e3_readout/ ~/supreme-octo-succotash/gonogo/out/e3_readout/
mkdir -p ~/supreme-octo-succotash/gonogo/logs
cp ~/attnbasin_gonogo/logs/queue11.log ~/supreme-octo-succotash/gonogo/logs/
```

E3 v2 reuses the complete E3 v1 generations. Once the data is in place, start queue 12 from the Git working copy. Start each queue only once. Queue 12 checks before using the GPU that both `out/e3_readout/e3_think_*.jsonl` files contain every request in their manifests, and stops with a message if one is incomplete. Set `E3V2_ALLOW_PARTIAL_REUSE=1` only to regenerate the missing rows on purpose.

```bash
cd ~/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_e3v2 'bash run_queue12.sh >>logs/queue12.log 2>&1'
tail -f logs/queue12.log
```

After queue 12 reports `QUEUE12_DONE`, start queue 13. Queue 13 runs a self-test for each model before the main experiment.

```bash
cd ~/supreme-octo-succotash/gonogo
grep QUEUE12_DONE logs/queue12.log
tmux new-session -d -s attention_e4 'bash run_queue13.sh >>logs/queue13.log 2>&1'
tail -f logs/queue13.log
```

Queue 13 reports `QUEUE13_DONE` on success. For failed steps, inspect `logs/e3v2_*.log` or `logs/e4_*.log`, fix the problem, and follow the relevant script's resume behavior.

## Queue 14: E5 decoy and E6 answer duels

Both experiments use the E1 sets and candidates already in `gonogo/out/` (`e1_sets_<model>.jsonl`, `graded_<model>.jsonl`) and the E1 pre-filled readout without reasoning. Design and pre-registered success criteria: `gonogo/out/method_bayes_select/run_designs_2026-11-27.md`. Expected GPU time per model: E6 10–15 minutes (3,962 two-candidate prompts for Qwen3-8B), E5 20–30 minutes (about 2,600 prompts). The queue waits until GPU 0 is free.

Pull the code, then run a short smoke test that checks vLLM and the readout on 16 prompts:

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/pylib" ~/venvs/vllm/bin/python3 e6_run.py --model qwen3-8b --limit 16 --out /tmp/e6_smoke.jsonl
head -c 600 /tmp/e6_smoke.jsonl
```

Each row should have `p` with two probabilities that sum to about 1 and `p_mass` close to 1. Then start the queue:

```bash
tmux new-session -d -s attention_e56 'bash run_queue14.sh >>logs/queue14.log 2>&1'
tail -f logs/queue14.log
```

The queue verifies each output and reports `QUEUE14_DONE`. Step logs are `logs/e6_<model>.log` and `logs/e5_<model>.log`. Outputs are written as `.tmp` files and renamed only after the check passes. Then commit and push the results:

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/e5_decoy gonogo/out/e6_duels gonogo/logs/queue14.log gonogo/logs/e5_*.log gonogo/logs/e6_*.log
git commit -m 'Add E5 decoy and E6 duel results'
git pull --rebase origin main
git push origin main
```

The analyses (`e5_analyze.py`, `e6_analyze.py`) run locally after the results are pulled.

## Queue 15: cross-judging inside Qwen3 and bidirectional inter-candidate attention

Reviewer follow-ups, all without reasoning on the E2 layouts. Qwen3-4B judges Qwen3-8B's candidates and Qwen3-8B judges Qwen3-4B's (`e2_run.py --judge`), which separates self- from other-judging within one family. E4 gains two conditions in which candidate blocks attend to each other in both directions (PINE-style), with sequential and with shared position ids (`e4_run.py --conditions bidir:seq,bidir:shared`); the self-test checks that the shared-position version is order-invariant. The queue starts after queue 14 has finished and takes about 2.5 hours.

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
tmux new-session -d -s attention_q15 'bash run_queue15.sh >>logs/queue15.log 2>&1'
tail -f logs/queue15.log
```

To also run a larger judge on Qwen3-8B's candidates, start the queue with its model path, for example `LARGE_JUDGE=/data/home/202412012250/models/Qwen3-14B`. Qwen3-32B in bf16 needs an 80 GB GPU. The queue reports `QUEUE15_DONE`; step logs are `logs/e2_cross_*.log`, `logs/e4_bidir_*.log` and `logs/e4_bidir_selftest_*.log`. Then commit:

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/e2_position_label/cross gonogo/out/e4_mask_position/e4_bidir_*.jsonl \
    gonogo/out/e4_mask_position/report_e4_with_bidir_*.md gonogo/logs/queue15.log gonogo/logs/e2_cross_*.log gonogo/logs/e4_bidir_*.log
git commit -m 'Add Qwen3 cross-judging and bidirectional E4 results'
git pull --rebase origin main
git push origin main
```

## Queue 16: other model families, label binding, sampled thinking readouts

Reviewer follow-ups (`run_queue16.sh`). They run after queue 15, without reasoning unless noted:
1. **E7:** the label→answer lookup (`e7_label_answer.py`) asks for the final answer of the candidate printed as "Solution L".
2. **E2 crossed design:** run with judges from other families and a larger Qwen3 on Qwen3-8B's layouts.
3. **E4 intervention:** the 2×2 plus the bidirectional conditions, on one Llama-architecture judge.
4. **E3 thinking-mode readouts:** label, answer and solo, rerun with Qwen3's recommended sampling instead of greedy decoding.

Expected GPU time:
- E7: a few minutes per model.
- E2: about 15 minutes per 8–12B judge, about 40 minutes for Qwen3-32B.
- E4: about 3 hours for an 8B judge.
- E3 resample: 1–2 hours per model.

Download the judges first, about 105 GB in total (Qwen3-32B in bf16 needs an 80 GB GPU). The `modelscope` CLI is `pip install modelscope`; Llama and Gemma may ask you to accept their licence on the model page first.

```bash
df -h /data/home/202412012250/models
cd /data/home/202412012250/models
modelscope download --model LLM-Research/Meta-Llama-3.1-8B-Instruct --local_dir Llama-3.1-8B-Instruct
modelscope download --model LLM-Research/gemma-3-12b-it --local_dir gemma-3-12b-it
modelscope download --model Qwen/Qwen3-32B --local_dir Qwen3-32B
```

Then start the queue. Every judge is optional: leave a path out of `JUDGES`, or unset `E4_JUDGE`, to skip it. `E3_SAMPLE=0` skips the resampling.

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
M=/data/home/202412012250/models
tmux new-session -d -s attention_q16 "JUDGES='$M/Llama-3.1-8B-Instruct $M/gemma-3-12b-it $M/Qwen3-32B' E4_JUDGE=$M/Llama-3.1-8B-Instruct bash run_queue16.sh >>logs/queue16.log 2>&1"
tail -f logs/queue16.log
```

The queue reports `QUEUE16_DONE`. Step logs are `logs/e7_*.log`, `logs/e2_cross_*.log`, `logs/e4_selftest_*.log`, `logs/e4_*.log` and `logs/e3_think_sampled_*.log`. If the E4 selftest fails, the queue stops before the E4 run; send the selftest log. Then commit:

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/e7_label_answer gonogo/out/e2_position_label/cross gonogo/out/e4_mask_position/judges \
    gonogo/out/e4_mask_position/report_e4_checks.md gonogo/out/e3v2_readout/e3_think_sampled_*.jsonl \
    gonogo/out/e3v2_readout/report_e3_think_sampled_*.md gonogo/out/e3v2_readout/report_e3_checks.md \
    gonogo/logs/queue16.log gonogo/logs/e7_*.log gonogo/logs/e2_cross_*.log gonogo/logs/e4_*.log gonogo/logs/e3_think_sampled_*.log
git commit -m 'Add queue 16: other judges, label lookup, sampled thinking readouts'
git pull --rebase origin main
git push origin main
```

## Queue 17: count-free duel matrices (route-2 check)

Full order-balanced duel matrices over individual candidates (no grouping by answer) on the 130 E1 sets with N = 8, 7,280 two-candidate prompts per model (`e6_run.py --all-candidates --n 8`). Sparse duel schedules are simulated offline from these matrices. The queue waits for queue 16 and for GPU 0; about 15–25 minutes per model.

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
tmux new-session -d -s attention_q17 'bash run_queue17.sh >>logs/queue17.log 2>&1'
```

It reports `QUEUE17_DONE`. Then commit:

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/e6_duels/e6_allcand_N8_*.jsonl gonogo/logs/queue17.log gonogo/logs/e6_allcand_*.log
git commit -m 'Add count-free duel matrices (queue 17)'
git pull --rebase origin main
git push origin main
```

## Queue 18: Llama-3.1-8B duels for the pre-registered confirmation

Llama-3.1-8B-Instruct judges Qwen3-8B's natural sets through order-balanced duels: 3,962 answer duels (as E6) and 7,280 all-candidate duels on the N = 8 sets (as queue 17). These data confirm the selection rules on a second family, so **do not analyse them** until the analysis plan `gonogo/out/e6_duels/prereg_llama.md` is committed. About 30–60 minutes on GPU 0. Set `LLAMA` to the local model directory used for the Llama E4 run.

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
LLAMA=/path/to/Llama-3.1-8B-Instruct tmux new-session -d -s attention_q18 'bash run_queue18.sh >>logs/queue18.log 2>&1'
```

It reports `QUEUE18_DONE`. Then commit:

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/e6_duels/e6_llama-3.1-8b_on_qwen3-8b.jsonl gonogo/out/e6_duels/e6_allcand_N8_llama-3.1-8b_on_qwen3-8b.jsonl \
    gonogo/logs/queue18.log gonogo/logs/e6_llama-*.log
git commit -m 'Add Llama-3.1-8B duels (queue 18)'
git pull --rebase origin main
git push origin main
```

## Queue 19: Llama-3.1-8B listwise selection on the natural sets

The listwise half of the same confirmation: Llama-3.1-8B-Instruct selects on Qwen3-8B's 443 natural sets (E1 design, direct; 6,224 calls: three random orderings, the majority-first ordering and the cyclic shifts). `e1_run.py --judge` reads the labels from single label tokens, since Llama 3 encodes 1–32 as one token each. A 16-call smoke test on N ≥ 16 sets runs first and must read label tokens with at least 0.9 mean probability mass. The queue waits for queue 18 and GPU 0; about 1.5–3 hours. As for queue 18, do not analyse the output yourself; the analysis is `confirm_rules.py` as registered in `gonogo/out/e6_duels/prereg_llama.md`.

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
LLAMA=/path/to/Llama-3.1-8B-Instruct tmux new-session -d -s attention_q19 'bash run_queue19.sh >>logs/queue19.log 2>&1'
```

It reports `QUEUE19_DONE`. Then commit:

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/e1_direct_llama-3.1-8b_on_qwen3-8b.jsonl gonogo/out/e1_smoke_llama-3.1-8b.jsonl \
    gonogo/logs/queue19.log gonogo/logs/e1_llama-3.1-8b.log
git commit -m 'Add Llama-3.1-8B listwise natural-set calls (queue 19)'
git pull --rebase origin main
git push origin main
```

## Queue 20: set-selector pilot (route 1 go/no-go)

Does attention between candidates help a trained, order-invariant selector? Four arms on a Qwen3-4B backbone with LoRA and one score head per candidate (no printed labels) differ only in how candidate blocks see each other: isolated (pointwise), symmetric (bidirectional between candidates, shared positions), interact (only score tokens see each other) and causal (shuffled training). Plan and the single registered gate are in `gonogo/out/setsel/pilot_plan.md`. The queue builds MATH-train problems (Hugging Face `EleutherAI/hendrycks_math`, or set `MATH_DIR` to the original MATH `train/` folder), samples 8 Qwen3-4B candidates for 3,000 problems, builds the sets, runs a GPU self-test (it stops if the order-invariant arms are not exactly equivariant), trains and evaluates every arm, and writes `gonogo/out/setsel/report_pilot.md`. Needs `peft` in the vLLM environment. About 6-10 hours on one A800.

```bash
cd ~/supreme-octo-succotash && git pull --ff-only origin main
cd gonogo
tmux new-session -d -s attention_q20 'bash run_queue20.sh >>logs/queue20.log 2>&1'
```

It reports `QUEUE20_DONE`. Then commit the report, logs, evaluation scores and training logs (not the checkpoints):

```bash
cd ~/supreme-octo-succotash
git add gonogo/out/setsel/report_pilot.md gonogo/out/setsel/eval_*.jsonl gonogo/out/setsel/*sets*.jsonl \
    gonogo/out/setsel/train_sets.jsonl.excluded.json gonogo/out/setsel/ckpt/*/train_log.json \
    gonogo/out/setsel/run2_small/*.jsonl gonogo/out/setsel/run2_small/ckpt_isolated/train_log.json \
    gonogo/logs/queue20.log gonogo/logs/setsel_*.log gonogo/data/math_train.json
git commit -m 'Add set-selector pilot results (queue 20)'
git pull --rebase origin main
git push origin main
```

## Queue 21: late-interaction pilot

Plan and gate: `gonogo/out/setsel/late_plan.md`. Run it only after the plan's go-ahead. It waits for queue 20's lock and a free GPU, so it can be started while queue 20 is still running. All paths are absolute and the jobs run from `/tmp`: on the NFS home, `os.getcwd()` fails now and then.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q21 "bash $Q/run_queue21.sh >>$Q/logs/queue21.log 2>&1"
```

It reports `QUEUE21_DONE` and writes `out/setsel/late/report_late.md`. Commit the report, the score files and the training log. Do not commit the feature cache (`feats.npy`, about 0.5 GB):

```bash
cd /data/home/202412012250/supreme-octo-succotash
git add gonogo/out/setsel/late/report_late.md gonogo/out/setsel/late/eval_late-*.jsonl \
    gonogo/out/setsel/late/train_log.json gonogo/out/setsel/late/feats_index.json gonogo/logs/queue21.log \
    gonogo/logs/setsel_late.log
git commit -m 'Add late-interaction pilot results (queue 21)'
git pull --rebase origin main
git push origin main
```

## Queue 22: review-readout pilot

Plan and gate: `gonogo/out/setsel/review_plan.md` (registered before any code). Novelty check: `gonogo/out/setsel/review_novelty.md`. Start it only with the user's go-ahead. It waits for a free GPU. All paths are absolute and the jobs run from `/tmp`.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q22 "bash $Q/run_queue22.sh >>$Q/logs/queue22.log 2>&1"
```

It runs the self-test, then the review arm, then the gate report, then the exploratory review-cons arm and the report again. It ends with `QUEUE22_DONE`, and the report is `out/setsel/review/report_review.md`. The last line of the analysis prints `GATE PASS`, `GATE FAIL` or `GATE EXTEND`.

Only on `GATE EXTEND` (estimate at least +2 but a lower bound at or below 0), run the plan's single extension: seeds 1 and 2 of causal and review, about 9 h. The report then re-tests the gate on seed-averaged logits.

```bash
tmux new-session -d -s attention_q22x "EXTEND=1 bash $Q/run_queue22.sh >>$Q/logs/queue22.log 2>&1"
```

Commit the report, the scores, the training logs and the logs. Do not commit the checkpoints:

```bash
cd /data/home/202412012250/supreme-octo-succotash
git add gonogo/out/setsel/review/report_review.md gonogo/out/setsel/review/eval_*.jsonl \
    gonogo/out/setsel/review/ckpt/*/train_log.json gonogo/logs/queue22.log gonogo/logs/setsel_selftest_review.log \
    gonogo/logs/setsel_train_review*.log gonogo/logs/setsel_eval_review*.log
git commit -m 'Add review-readout pilot results (queue 22)'
git pull --rebase origin main
git push origin main
```

With the extension, also add `gonogo/logs/setsel_train_causal-s*.log gonogo/logs/setsel_eval_causal-s*.log`.

## Queue 23: learning curve and count-balanced training

Plan and gates: `gonogo/out/setsel/curve_plan.md` (registered before any code; thresholds raised before any result, see its addendum). The question is whether a selector can learn to spot the correct answer when a wrong answer has more votes.
- Q1: the isolated arm trained on 131 and 262 of the 525 training problems.
- Q2: the causal arm trained on sets where the vote count gives nothing away.

Start it only with the user's go-ahead. It first waits until queue 22 releases its lock, then for a free GPU. It takes about 7.5 h.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q23 "bash $Q/run_queue23.sh >>$Q/logs/queue23.log 2>&1"
```

It runs in this order:
1. builds the subsets and the balanced sets;
2. checks that queue 20's isolated checkpoint reproduces its stored scores;
3. trains quarter-a and quarter-b, then reports;
4. trains causal-bal, then reports;
5. trains half-a and half-b, then reports.

It ends with `QUEUE23_DONE`, and the report is `out/setsel/curve/report_curve.md`. The last line of the analysis prints `Q1 RISING|FLAT; Q2 WORKS|FAILS`.

Commit the report, the scores, the training sets and splits, the training logs and the logs. Do not commit the checkpoints:

```bash
git add gonogo/out/setsel/curve/report_curve.md gonogo/out/setsel/curve/eval_*.jsonl \
    gonogo/out/setsel/curve/train_sets_*.jsonl gonogo/out/setsel/curve/splits.json \
    gonogo/out/setsel/curve/selfcheck_isolated.jsonl gonogo/out/setsel/curve/ckpt/*/train_log.json \
    gonogo/logs/queue23.log gonogo/logs/setsel_curve_selfcheck.log \
    gonogo/logs/setsel_train_iso-*.log gonogo/logs/setsel_eval_iso-*.log \
    gonogo/logs/setsel_train_causal-bal.log gonogo/logs/setsel_eval_causal-bal.log
```

## Queue 24: selection headroom with thinking-mode samples

Plan and gate: `gonogo/out/headroom/headroom_plan.md` (registered before any code). The question is whether there is anything left for a selector to win once the candidates are Qwen3-4B thinking-mode samples on the 90 AIME24/AIME25/HMMT25 problems. Gate: H(8) = pass@8 − maj@8 ≥ 8.0 pp.

Start it only with the user's go-ahead. It waits for a free GPU. Stage 1 takes about 3–4 h; stage 2 takes about 1.5–2 h and runs only if the gate passes.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q24 "bash $Q/run_queue24.sh >>$Q/logs/queue24.log 2>&1"
```

It runs in this order:
1. the offline selftest;
2. a smoke run of 2 problems × 2 samples, which must end their thinking with a boxed answer;
3. 16 samples per problem;
4. grading and the gate report;
5. on PASS only, zero-shot listwise selection in thinking mode: 4 subsets of 8 per problem, two orders each.

It ends with `QUEUE24_DONE`. The report is `out/headroom/report_headroom.md`, and the gate line reads `HEADROOM PASS|FAIL`.

Commit the report, the graded samples (writeups included, thinking text left out), the selection outputs and the logs. Do not commit `gen_think_qwen3-4b.jsonl`, which holds the full thinking text:

```bash
git add gonogo/out/headroom/report_headroom.md gonogo/out/headroom/graded_think_qwen3-4b.jsonl \
    gonogo/out/headroom/sel_think_qwen3-4b.jsonl gonogo/out/headroom/smoke_think_qwen3-4b.jsonl \
    gonogo/logs/queue24.log gonogo/logs/headroom_*.log
```

## Queue 25: agreement-gated selection in thinking mode

Plan and gate: `gonogo/out/headroom/gated_plan.md` (registered before any code). It reuses the queue 24 samples; nothing is generated anew. On the registered 200 random 8-subsets per problem, a subset passes the gate when the leading answer has at most 3 votes. There, Qwen3-4B in thinking mode reads the candidates and picks one; elsewhere the majority vote stands. Gate: Δ = gated selection − maj@8 ≥ +2.0 pp with the 95% interval above 0.

Start it only with the user's go-ahead. It waits for a free GPU and needs `out/headroom/graded_think_qwen3-4b.jsonl` (committed in d4e4e3e). The gated phase (294 calls) takes about 3 h; the ungated phase (166 calls, descriptive) takes about 1 h more.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q25 "bash $Q/run_queue25.sh >>$Q/logs/queue25.log 2>&1"
```

It runs in this order:
1. the offline selftest;
2. a smoke run of 4 selection calls, at least 2 of which must yield a choice;
3. the gated subsets: the first 4 per problem, in both orders, followed by the verdict line `GATED PASS|FAIL D=...`;
4. the ungated subsets: the first 2 per problem, in one order, after which the report is rewritten with the ungated sel@8.

It ends with `QUEUE25_DONE`. The report is `out/headroom/report_gated.md`.

Commit the report, the selection outputs and the logs:

```bash
git add gonogo/out/headroom/report_gated.md gonogo/out/headroom/gated_sel_qwen3-4b.jsonl \
    gonogo/out/headroom/open_sel_qwen3-4b.jsonl gonogo/out/headroom/smoke_gated_qwen3-4b.jsonl \
    gonogo/logs/queue25.log gonogo/logs/gated_*.log
```

## Queue 26: out-of-sample test of the r/d > ρ rule

Plan and verdict: `gonogo/out/oos/oos_plan.md` (registered bbc6819 before any code or data). This is a test of the paper's §9 rule, not a method pilot. A selector beats majority voting iff its fix/break ratio r/d exceeds ρ = M/(1 − M). The gains of five Qwen3-8B selectors are predicted on fresh problems from two inputs:
- ρ of the fresh candidates;
- r and d frozen on E1 (`out/oos/calibration.json`, written by `oos_analyze.py calibrate`, which must reproduce the plan's table digit for digit).

The selectors are a single direct call, a 3-order vote, the listwise posterior, the duel posterior, and a single thinking-mode call.

The two problem pools are in `data/oos_problems.json`, built by `oos_data.py`:
- 600 MATH-train problems (high ρ);
- 400 AIME 1983–2023 problems (low ρ), from the Hugging Face dataset `di-zhang-fdu/AIME_1983_2024` (MIT), kept in `data/aime_1983_2023.json`.

Duplicates of E1 problems were dropped with the `setsel_data.contaminated` rule (`data/oos_problems.json.meta.json`). Candidates and sets follow E1: Qwen3-8B non-thinking, up to 32 samples, sets with N ∈ {4, 8} and three random orders. As in E1, `gen_candidates.py` hands 1234/4321 to `sample()`, but vLLM samples with the engine seed 0.

There are two phases. Start each only with the user's go-ahead.

**Phase A** takes about 2–3 h. It runs the offline selftest, then:
1. a smoke run (2 AIME problems × 2 samples);
2. generation and grading per pool;
3. the sets;
4. `oos_analyze.py predict`.

No selector call runs. It ends with `QUEUE26A_DONE`.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q26a "bash $Q/run_queue26a.sh >>$Q/logs/queue26a.log 2>&1"
```

Then commit and push from the local clone, as for earlier results. Bring the files over the tunnel and check their md5s first.
- Commit `gonogo/out/oos/{sets_qwen3-8b.jsonl,predictions.json,predictions.md}` and `gonogo/logs/{queue26a,oos_*}.log`.
- Commit the graded candidate files only if each is under 50 MB.
- Then reset the server checkout onto that commit (mixed).

**Phase B** takes about 2 h. It refuses to start unless the predictions, the sets and the calibration are committed, unchanged, and on `origin/main`. It then runs:
1. a smoke run (8 direct calls, 3 thinking calls, 16 duels);
2. the direct calls (`--orders r`);
3. the duels;
4. the thinking-mode calls.

Each output is checked to cover every call exactly once. Finally `oos_analyze.py analyze` writes `out/oos/report_oos.md` and the verdict line `OOS PASS|FAIL a=... b=... c=...`. The phase ends with `QUEUE26B_DONE`. Do not analyse the outputs by hand before the registered analysis has run.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q26b "bash $Q/run_queue26b.sh >>$Q/logs/queue26b.log 2>&1"
```

Commit `gonogo/out/oos/{report_oos.md,oos_results.json,direct_qwen3-8b.jsonl,duels_qwen3-8b.jsonl,think_qwen3-8b.jsonl}` and `gonogo/logs/{queue26b,oos_*}.log`.

## Queue 27: is comparison anchored on block 1?

Plan and decision rule: `gonogo/out/anchor/anchor_plan.md`, registered before any data. It decides the paper's thesis: `ANCHOR THESIS` or `CARRIER THESIS`. The plan's verdict is final. No experiment is added afterwards, except the one registered API test in the CARRIER branch.

There are three parts. Judges are Qwen3-8B (primary) and Llama-3.1-8B-Instruct, both in bf16.
- **Part M** (`e4_run.py`, new masks `anchor_only`, `no_anchor` and `no_second`). It reads the 944 E2 layouts under five masks; causal and isolated are re-run. Gate G2: the re-run must reproduce the stored E4 choices, at least 98% for Qwen3-8B and at least 90% for Llama in bf16 against the stored float32 rows. If Llama misses that, the queue re-runs part M for Llama in float32 on the 520 one-correct layouts (about 7–8 h).
- **Part S** (`anchor_swap.py`). It runs 372 block-1 swap sets with a slot-2 control: 2,976 unmodified forward passes. The sets are `out/anchor/swap_sets_qwen3-8b.jsonl`, built locally and committed with the plan.
- **Part P**. A linear probe runs on the part-S hidden states. They are kept in `out/anchor/feats_<judge>/`, about 0.6 GB per judge. Do not commit them.

Before each part, every judge passes a selftest: the explicit causal mask equals the stock forward, and the scramble test shows the new masks hide exactly the intended block. `run_queue27.sh` refuses to start unless the plan, the sets, `anchor_analyze.py` and `anchor_swap.py` are committed, unchanged, and on `origin/main`. The run takes about 4–5 h. It ends with the verdict line from `anchor_analyze.py verdict` and `QUEUE27_DONE`. Do not analyse the outputs by hand before the registered analysis has run.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q27 "bash $Q/run_queue27.sh >>$Q/logs/queue27.log 2>&1"
```

Then commit:
- `gonogo/out/anchor/{mask_*.jsonl,swap_*.jsonl,*.json,report_*.md}` (not `feats_*`);
- `gonogo/logs/{queue27,anchor_*}.log`.

## Queue 28: carrier-matched correction (word labels)

Plan and decision rule: `gonogo/out/carrier/carrier_plan.md`, registered before any data. This is the one API test of the CARRIER branch of queue 27. Its verdict is `CARRIER MATCH` or `NO MATCH`. No experiment is added afterwards.

Every E2 layout is asked twice: once with labels 1–8 in slot order (SEQ, the E2 prompt word for word except the label order) and once with order-free word labels that travel with the candidates (WORD). The manifest is `out/carrier/carrier_manifest.jsonl`: 944 prompts per judge, built by `carrier_design.py build` (seed 20261205, sha256 `0d265801…`). `carrier_design.py check` rebuilds it and compares every prompt line by line with E2 and SEQ.

Judges:
- **deepseek-flash** (label carrier, primary): run from the workstation, off-peak, with E2's settings.
- **Qwen3-8B** (slot carrier, primary): GPU queue 28, after queue 27.
- **qwen3-32b** on OpenRouter (secondary; slot fallback): only if the credit allows.

Every judge passes a selftest first; it prints whether a label was read and its mass, never a choice.

```bash
# GPU part (waits for queue 27 to end)
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q28 "bash $Q/run_queue28.sh >>$Q/logs/queue28.log 2>&1"
```

```bash
# API judges, from the local clone's gonogo/ (the graded candidates and the keys stay in the snapshot folder)
S=/c/Users/DELL/Downloads/attention/attention
DS="--exp carrier --model deepseek-flash --mode direct --prefill --top-logprobs 20 --max-tokens-param max_tokens \
    --base-url https://api.deepseek.com --key-file $S/deepseek.txt --cands $S/gonogo/out/graded_qwen3-8b.jsonl"
PYTHONUTF8=1 python api_select.py $DS --selftest
PYTHONUTF8=1 python api_select.py $DS --max-in-m 12 2>&1 | tee -a logs/carrier_deepseek.log
# secondary judge, E2's OpenRouter settings
QW="--exp carrier --model qwen/qwen3-32b --tag qwen3-32b --mode direct --base-url https://openrouter.ai/api/v1 \
    --key-file $S/openrouter.txt --provider deepinfra --prefill --prefill-style plain --effort omit --forced-effort omit \
    --logprobs off --temperature 0 --max-tokens 16 --max-tokens-param max_tokens --lenient --follow-up \
    --extra-body {\"reasoning\":{\"enabled\":false}} --concurrency 2 --max-in-m 12 --cands $S/gonogo/out/graded_qwen3-8b.jsonl"
PYTHONUTF8=1 python api_select.py $QW --selftest
PYTHONUTF8=1 python api_select.py $QW 2>&1 | tee -a logs/carrier_qwen3-32b.log
```

Both arms pre-fill `The best solution is Solution **` (`carrier_design.PREFILL`). E2's pre-fill ends in a lone blank token, after which Qwen3 answers a word-label prompt with an ordinal digit; see the plan's "预填" section.

Once all judges are in:

```bash
python carrier_analyze.py analyze --judge deepseek-flash-prefill=out/carrier/carrier_deepseek-flash-prefill_direct.jsonl \
    --judge qwen3-8b=out/carrier/carrier_qwen3-8b_direct.jsonl \
    --e2 deepseek-flash-prefill=out/e2_position_label/api/e2_deepseek-flash-prefill_direct.jsonl \
    --e2 qwen3-8b=out/e2_position_label/e2_direct_qwen3-8b.jsonl \
    --json out/carrier/carrier_result.json --output out/carrier/report_carrier.md
```

Add `--judge qwen3-32b=…` and `--e2 qwen3-32b=…` if it ran. Then commit:
- `gonogo/out/carrier/{carrier_*_direct.jsonl,carrier_result.json,report_carrier.md}`;
- `gonogo/logs/{queue28,carrier_*}.log`.

## Queue 29: the duel posterior on new judges

Plan and verdict: `gonogo/out/judges/judges_plan.md` (registered fcedee7 before any code or data). The paper's main method, the duel posterior, is run unchanged by judges that took no part in designing it. Each judge's fix and break rates r and d are measured on E1 and used to predict its gain on the two queue-26 pools. Those predictions are pushed before any call on the pools. The verdict line is `JUDGES PASS|FAIL a=… b=… c=…`; no experiment is added afterwards.

Judges are local vLLM in bf16, each with its own chat template, non-thinking, read from the label distribution after the pre-fill:
- new: Qwen3-32B, gemma-3-12b-it, GLM-4-9B-0414 (`$M/Qwen3-32B`, `$M/gemma-3-12b-it`, `$M/GLM-4-9B-0414`);
- old: Llama-3.1-8B-Instruct, whose E1 data come from queues 18/19 and whose calibration is frozen in the plan.

Download a missing judge first, with the user's OK (`modelscope download --model Qwen/Qwen3-32B --local_dir Qwen3-32B`, `--model LLM-Research/gemma-3-12b-it --local_dir gemma-3-12b-it`, `--model ZhipuAI/GLM-4-9B-0414 --local_dir GLM-4-9B-0414`, from `$M`). Qwen3-32B runs with `--max_model_len 32768 --gpu_util 0.95 --max_num_batched_tokens 8192` on one 80 GB GPU. With two free GPUs, start the queue with `GPU=0,1 TP32=2` instead.

`e1_run.py` and `e6_run.py` gained `--prefill A|A-nospace`, `--max_model_len`, `--gpu_util`, `--max_num_batched_tokens` and `--tp`, and `e6_run.py` gained `--filter`. The defaults reproduce the earlier runs.

There are two phases. Start each only with the user's go-ahead.

**Phase 1** (`run_queue29a.sh`) takes about 2–3 h. It refuses to start unless the plan is committed, unchanged, and on `origin/main`. It runs `judges_analyze.py selftest`, which must reproduce queue 26's calibration and cells for Qwen3-8B and the plan's Llama table. Then, per new judge:
1. `judges_analyze.py prompt-check`: tokenizer only, no doubled BOS, the prompt ends in the pre-fill;
2. a smoke run (8 listwise calls, 16 duels). If the label mass is below 0.9, the smoke is repeated with `--prefill A-nospace`, which is then written to `out/judges/prefill_<tag>.txt`. If that also fails, the judge is dropped (`out/judges/dropped_<tag>.txt`);
3. the E1 listwise calls (`--orders r`, N ∈ {4, 8}: 789 calls) and the answer duels (1,780), each checked for coverage and label mass only.

A model that fails to load stops the queue. Fix the settings, or drop it by hand with a one-line reason in `out/judges/dropped_<tag>.txt`, then start the queue again; finished files are reused. `ONLY="glm-4-9b"` restricts the calls to some judges. Finally `judges_analyze.py calibrate` runs for every kept judge (including Llama) and `judges_analyze.py predict` writes `out/judges/predictions.{json,md}` with J1. The phase ends with `QUEUE29A_DONE`.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q29a "bash $Q/run_queue29a.sh >>$Q/logs/queue29a.log 2>&1"
```

Then commit and push from the local clone, after checking md5s over the tunnel:
- `gonogo/out/judges/{calibration_*.json,predictions.json,predictions.md}`, any `prefill_*.txt` and `dropped_*.txt`;
- `gonogo/out/judges/e1_{direct,duels}_*.jsonl` and `gonogo/logs/{queue29a,judges_*}.log`.

Then reset the server checkout onto that commit (mixed).

**Phase 2** (`run_queue29b.sh`) takes about 5–8 h, most of it Qwen3-32B. It refuses to start unless the predictions, the calibrations and the prefill/dropped files are committed, unchanged, and on `origin/main`. For every kept judge it runs a smoke run, then the 1,440 listwise calls and 3,710 duels on `out/oos/sets_qwen3-8b.jsonl`. Finally `judges_analyze.py analyze` writes `out/judges/report_judges.md`, `judges_results.json` and the verdict line, and the phase ends with `QUEUE29B_DONE`. Do not analyse the outputs by hand before the registered analysis has run.

```bash
Q=/data/home/202412012250/supreme-octo-succotash/gonogo
tmux new-session -d -s attention_q29b "bash $Q/run_queue29b.sh >>$Q/logs/queue29b.log 2>&1"
```

Commit `gonogo/out/judges/{report_judges.md,judges_results.json,oos_direct_*.jsonl,oos_duels_*.jsonl}` and `gonogo/logs/{queue29b,judges_*}.log`.

## Sync new results

In the GPU Git working copy, review, commit, and push the completed outputs. Raw results can take several minutes to push.

```bash
cd ~/supreme-octo-succotash
git status --short
git add gonogo/out/e3_readout gonogo/out/e3v2_readout gonogo/out/e4_mask_position gonogo/logs
git commit -m 'Update experiment results'
git pull --rebase origin main
git push origin main
```

Then run `git pull --ff-only origin main` locally. Check `git status` before committing and add only code and results you have reviewed. Do not commit a JSONL file while a job is still writing it.
