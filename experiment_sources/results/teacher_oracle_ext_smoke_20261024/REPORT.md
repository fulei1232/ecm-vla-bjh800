# Teacher Oracle 第 3 步：BinFill + VideoUnmaskSwap 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/teacher_oracle_extension_protocol_20261024.md`；生成于 2026-10-24T01:24:03.050221+00:00。完成 2/2 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G0 无干扰（S0 = U0） | 是 |
| G1 分支起点 | 是 |
| G2 打分审计 | 是 |
| G3 工程错误 | 是 |
| G4 专家可用率 | 是 |
| G5 同进程 | 是 |

工程错误率 0.0%；专家可用率 100.0%；S0/U0 配对 2 组，不一致 0 组。

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 替换率 | 执行步数中位数 | 未替换原因 |
|---|---|---|---|---|---|---|
| U0 | 1/1 | 100.0% | 16 | 0.0% | 253 | — |
| S0 | 1/1 | 100.0% | 16 | 0.0% | 253 | no_candidates 3 |
| TO | 1/1 | 100.0% | 16 | 75.0% | 254 | below_threshold 1，no_candidates 3 |
| AO | 1/1 | 100.0% | 17 | 82.4% | 262 | no_candidates 3 |
| RS | 1/1 | 100.0% | 16 | 75.0% | 253 | — |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 替换率 | 执行步数中位数 | 未替换原因 |
|---|---|---|---|---|---|---|
| U0 | 1/1 | 0.0% | 7 | 0.0% | 98 | — |
| S0 | 1/1 | 0.0% | 7 | 0.0% | 98 | — |
| TO | 1/1 | 0.0% | 7 | 57.1% | 100 | below_threshold 3 |
| AO | 1/1 | 0.0% | 7 | 42.9% | 101 | below_threshold 4 |
| RS | 1/1 | 0.0% | 7 | 57.1% | 100 | — |


## 诊断（不参与判定）

- 被接受的替换：{"TO": {"n": 16, "median_gain": 0.007191140000941232, "median_gain_over_se": 3.265111878867879, "demo_frames": 1, "median_slot": 8.0}, "AO": {"n": 17, "median_gain": -0.0029608765617012978, "median_gain_over_se": -3.8973305666275833, "demo_frames": 2, "median_slot": 15}, "RS": {"n": 16, "median_gain": null, "median_gain_over_se": null, "demo_frames": 3, "median_slot": 9.5}}
- S0 上的潜在替换：{"decisions": 20, "TO_would_swap": 16, "AO_would_swap": 16}
- 专家状态：{"ok": 70}
- 分支耗时中位数 3.3845 s；打分耗时中位数 14.387 s；缓存与完整前向最大相对误差 0.0
- 策略前 16 步与专家块的关节 L2 中位数：{"AO": 0.1195196168790201, "S0": 0.10824205557570958, "TO": 0.13815632051768953}
- 与 S0 的首次分叉：{"TO": {"identical": 0, "median_first": 2.0}, "AO": {"identical": 0, "median_first": 2.5}, "RS": {"identical": 0, "median_first": 2.0}}
