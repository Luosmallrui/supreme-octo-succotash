# 预注册确认：llama-3.1-8b 评 qwen3-8b 的候选

由 `confirm_rules.py` 生成，计划见 `out/e6_duels/prereg_llama.md`。差值单位为百分点；“校正区间”为对 8 项检验做 Bonferroni 校正后的 99.375% 区间（按原题整群重采样 20000 次），落在预测一侧的阈值之外即为确认。

## 数据

- 列表调用：6224 次，覆盖 443 个集合；编号概率质量均值 0.999，低于 0.5 的 1 次。
- 列表方法可评估的集合 443，答案对决 443，全候选对决 130（N = 8）。
- 等 token 预算下的双序对数：中位数 5；预算规则的 token 为 3 顺序投票的 0.88 倍。

## 登记的检验

| 编号 | 主张 | 比较 | 差值 | 95% 区间 | 校正区间 | 阈值 | 集合 / 原题 | 结论 |
|---|---|---|---:|---|---|---|---|---|
| L1 | calibration by the slot prior hurts (N >= 8) | pride1 − raw1 | +2.3 | [-0.7, +5.2] | [-2.0, +6.5] | < +0 | 310 / 153 | 未确认 |
| L2 | cyclic-shift voting collapses (N >= 16) | cycsum − vote3 | -7.1 | [-15.4, +1.4] | [-18.6, +4.8] | < +0 | 140 / 105 | 未确认 |
| L3 | listwise posterior repairs cyclic voting | ours-cyc − cycsum | +6.5 | [+1.8, +11.1] | [-0.1, +12.9] | > +0 | 403 / 164 | 未确认 |
| D1 | duel posterior beats the listwise posterior | duel_re − list_ours3 | +0.0 | [-2.6, +2.6] | [-3.7, +3.6] | > +0 | 443 / 164 | 未确认 |
| D2 | duel posterior beats majority voting | duel_re − majority | +0.4 | [-1.9, +2.7] | [-2.9, +3.6] | > +0 | 443 / 164 | 未确认 |
| D3 | label-free EM beats majority voting | em_shared − majority | -0.3 | [-3.3, +2.8] | [-4.5, +3.9] | > +0 | 443 / 164 | 未确认 |
| D4 | label-free EM within 3 pp of supervised | em_shared − duel_re | -0.7 | [-3.0, +1.6] | [-4.0, +2.6] | > -3 | 443 / 164 | 未确认 |
| C1 | count-free duels beat the per-candidate vote | budget − vote3c | -0.1 | [-7.0, +6.9] | [-9.7, +9.5] | > +0 | 130 / 130 | 未确认 |

确认 0 / 8 项。

## 描述性准确率（%）

| 来源 | 方法 | 准确率 | 集合 |
|---|---|---:|---:|
| list | majority | 74.1 | 443 |
| list | raw1 | 64.8 | 443 |
| list | pride1 | 65.8 | 443 |
| list | vote3 | 71.3 | 443 |
| list | cycsum | 68.0 | 403 |
| list | ours-cyc | 74.4 | 403 |
| list | ours3 | 74.5 | 443 |
| duel | majority | 74.1 | 443 |
| duel | list_ours3 | 74.5 | 443 |
| duel | duel_prereg | 74.5 | 443 |
| duel | duel_re | 74.5 | 443 |
| duel | em_group | 74.0 | 443 |
| duel | em_shared | 73.8 | 443 |
| allcand | random | 57.3 | 130 |
| allcand | majority | 69.7 | 130 |
| allcand | raw1 | 58.7 | 130 |
| allcand | vote3 | 62.3 | 130 |
| allcand | vote3c | 59.2 | 130 |
| allcand | budget | 59.1 | 130 |
| allcand | full56 | 61.5 | 130 |
| allcand | knockout14 | 59.1 | 130 |

EM（共享对决参数）：δ = 0.47，τ² = 0.90，σ²ε = 0.21；γ 按组 = comp-4 12.00，comp-8 12.00，math500-4 12.00，math500-8 0.62，math500-16 0.18，math500-32 0.04。
