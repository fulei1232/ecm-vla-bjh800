# 事件记忆反事实消融：PatternLock + BinFill + VideoUnmaskSwap 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/event_memory_protocol_20261025.md`；生成于 2026-10-25T02:48:16.878365+00:00。完成 180/180 组。

判定：**PatternLock：没有可见提升；BinFill：事件记忆差于官方选择；VideoUnmaskSwap：没有可见提升**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 14428 个决策，不一致 0 个。

## 主对比（各任务分别，6 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| PatternLock E1 = EV − U0 | -3.3 | [-8.3, +0.0] | [-6.7, +0.0] | 0.978 | 小于界限 δ |
| PatternLock E2 = EV − EVU | +3.3 | [+0.0, +8.3] | [+0.0, +6.7] | 0.978 | 小于界限 δ |
| BinFill E1 = EV − U0 | -10.0 | [-16.7, -3.3] | [-15.0, -5.0] | 0.008 | 退化 |
| BinFill E2 = EV − EVU | -16.7 | [-28.3, -6.7] | [-26.7, -8.3] | 0.001 | 退化 |
| VideoUnmaskSwap E1 = EV − U0 | -1.7 | [-6.7, +3.3] | [-6.7, +3.3] | 1.000 | 小于界限 δ |
| VideoUnmaskSwap E2 = EV − EVU | +0.0 | [-5.0, +5.0] | [-3.3, +3.3] | 1.000 | 小于界限 δ |

## 次要对比（单独一族，6 项 Holm 校正，不改变判定）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| PatternLock E3 = EV − EVR | +11.7 | [+1.7, +23.3] | [+3.3, +21.7] | 0.181 | 未定 |
| PatternLock E4 = EVA − U0 | +1.7 | [-5.0, +8.3] | [-5.0, +8.3] | 1.000 | 小于界限 δ |
| BinFill E3 = EV − EVR | -8.3 | [-18.3, +0.0] | [-16.7, -1.7] | 0.395 | 未定 |
| BinFill E4 = EVA − U0 | +5.0 | [-8.3, +20.0] | [-6.7, +18.3] | 1.000 | 未定 |
| VideoUnmaskSwap E3 = EV − EVR | -1.7 | [-6.7, +3.3] | [-6.7, +3.3] | 1.000 | 小于界限 δ |
| VideoUnmaskSwap E4 = EVA − U0 | +0.0 | [-5.0, +5.0] | [-3.3, +3.3] | 1.000 | 小于界限 δ |

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 60/60 | 71.7% | 333 | 78.0 | fail 17，success 43 |
| EV | 60/60 | 68.3% | 335 | 71.0 | fail 19，success 41 |
| EVU | 60/60 | 65.0% | 322 | 69.0 | fail 21，success 39 |
| EVR | 60/60 | 56.7% | 321 | 64.0 | fail 26，success 34 |
| EVA | 60/60 | 73.3% | 318 | 68.0 | fail 16，success 44 |

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 60/60 | 35.0% | 2029 | 515.5 | fail 39，success 21 |
| EV | 60/60 | 25.0% | 1876 | 457.0 | fail 45，success 15 |
| EVU | 60/60 | 41.7% | 2106 | 516.5 | fail 34，success 25，timeout 1 |
| EVR | 60/60 | 33.3% | 1951 | 502.5 | fail 39，success 20，timeout 1 |
| EVA | 60/60 | 40.0% | 2056 | 519.0 | fail 36，success 24 |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 60/60 | 26.7% | 565 | 109.0 | fail 44，success 16 |
| EV | 60/60 | 25.0% | 551 | 107.5 | fail 45，success 15 |
| EVU | 60/60 | 25.0% | 552 | 110.0 | fail 45，success 15 |
| EVR | 60/60 | 26.7% | 564 | 108.0 | fail 44，success 16 |
| EVA | 60/60 | 26.7% | 549 | 108.0 | fail 44，success 16 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"EV": {"changed": 23.0, "near": 18.0, "near_uniform": 11.0}, "EVA": {"changed": 24, "near": 8, "near_uniform": 12}, "EVR": {"changed": 23.0, "near": 11.0, "near_uniform": 11.0}, "EVU": {"changed": 23.0, "near": 11.0, "near_uniform": 11.0}, "U0": {"changed": 0, "near": 12, "near_uniform": 12}}
- 选帧审计：{"decisions": 14428, "mismatches": 0, "examples": []}
- 与 U0 的首次分叉：{"EV": {"identical": 0, "median_first": 0.0}, "EVU": {"identical": 0, "median_first": 0.0}, "EVR": {"identical": 0, "median_first": 0.0}, "EVA": {"identical": 0, "median_first": 0.0}}
