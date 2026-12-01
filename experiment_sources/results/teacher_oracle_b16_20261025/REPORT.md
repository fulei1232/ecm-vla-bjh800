# Teacher Oracle（16 帧记忆预算）：PatternLock 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/teacher_oracle_budget16_protocol_20261025.md`；生成于 2026-10-24T21:14:19.071971+00:00。完成 60/60 组。

判定：**没有可见空间**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G0 无干扰（S0 = U0） | 是 |
| G1 分支起点 | 是 |
| G2 打分审计 | 是 |
| G3 工程错误 | 是 |
| G4 专家可用率 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；专家可用率 99.0%；S0/U0 配对 60 组，不一致 0 组。

选帧审计 3439 个决策，不一致 0 个。

## 主对比（成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| C1 = TO − S0 | +1.7 | [+0.0, +5.0] | [+0.0, +5.0] | 1.000 | 小于界限 δ |
| C2 = TO − RS | -1.7 | [-8.3, +3.3] | [-6.7, +3.3] | 1.000 | 小于界限 δ |
| C3 = AO − S0 | -1.7 | [-5.0, +0.0] | [-5.0, +0.0] | 1.000 | 小于界限 δ |

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 替换率 | 执行步数中位数 | 未替换原因 |
|---|---|---|---|---|---|---|
| U0 | 60/60 | 1.7% | 689 | 0.0% | 55.0 | — |
| S0 | 60/60 | 1.7% | 689 | 0.0% | 55.0 | no_expert:unavailable:stuck 1，no_expert:unavailable:timeout 9 |
| TO | 60/60 | 3.3% | 776 | 87.2% | 63.5 | below_threshold 95，no_expert:unavailable:timeout 4 |
| AO | 60/60 | 0.0% | 720 | 85.3% | 36.5 | below_threshold 98，no_expert:unavailable:stuck 3，no_expert:unavailable:timeout 5 |
| RS | 60/60 | 5.0% | 565 | 69.2% | 55.0 | — |


## 诊断（不参与判定）

- 被接受的替换：{"TO": {"n": 677, "median_gain": 0.0069549549371004105, "median_gain_over_se": 4.372807923760809, "demo_frames": 251, "median_slot": 4}, "AO": {"n": 614, "median_gain": -0.005952033796347678, "median_gain_over_se": -4.870303674044712, "demo_frames": 236, "median_slot": 5.0}, "RS": {"n": 391, "median_gain": null, "median_gain_over_se": null, "demo_frames": 182, "median_slot": 5}}
- S0 上的潜在替换：{"decisions": 679, "TO_would_swap": 602, "AO_would_swap": 591}
- 专家状态：{"ok": 2163, "unavailable:stuck": 4, "unavailable:timeout": 18}
- 分支耗时中位数 14.905 s；打分耗时中位数 11.221 s；缓存与完整前向最大相对误差 0.0
- 策略前 16 步与专家块的关节 L2 中位数：{"AO": 0.12446553255621826, "S0": 0.12134650500007907, "TO": 0.10637135269216563}
- 与 S0 的首次分叉：{"TO": {"identical": 0, "median_first": 0.0}, "AO": {"identical": 2, "median_first": 0.0}, "RS": {"identical": 0, "median_first": 0.0}}
