# 记忆消融诊断：PatternLock + BinFill + VideoUnmaskSwap 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/memory_ablation_protocol_20261024.md`；生成于 2026-10-24T15:54:16.968921+00:00。完成 180/180 组。

判定：**BinFill：未定（按预先写定的扩展加种子 10、11）；VideoUnmaskSwap：未定（按预先写定的扩展加种子 10、11）**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 13081 个决策，不一致 0 个。

## 主对比（各任务分别，6 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| PatternLock A1 = NH − U0 | -65.0 | [-81.7, -46.7] | [-80.0, -50.0] | 0.000 | 退化 |
| PatternLock A2 = NM − U0 | -66.7 | [-83.3, -48.3] | [-81.7, -51.7] | 0.000 | 退化 |
| BinFill A1 = NH − U0 | -10.0 | [-23.3, +1.7] | [-21.7, +0.0] | 0.151 | 未定 |
| BinFill A2 = NM − U0 | -11.7 | [-23.3, -1.7] | [-21.7, -1.7] | 0.123 | 未定 |
| VideoUnmaskSwap A1 = NH − U0 | -13.3 | [-26.7, -1.7] | [-23.3, -3.3] | 0.123 | 未定 |
| VideoUnmaskSwap A2 = NM − U0 | -11.7 | [-20.0, -3.3] | [-18.3, -5.0] | 0.006 | 退化 |

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 60/60 | 66.7% | 335 | 70.0 | fail 20，success 40 |
| NH | 60/60 | 1.7% | 330 | 54.0 | fail 59，success 1 |
| NM | 60/60 | 0.0% | 446 | 48.0 | fail 58，timeout 2 |

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 60/60 | 36.7% | 1947 | 486.5 | fail 38，success 22 |
| NH | 60/60 | 26.7% | 2226 | 521.5 | fail 41，success 16，timeout 3 |
| NM | 60/60 | 25.0% | 2071 | 493.0 | fail 42，success 15，timeout 3 |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 60/60 | 28.3% | 583 | 109.0 | fail 43，success 17 |
| NH | 60/60 | 15.0% | 2572 | 419.5 | fail 27，success 9，timeout 24 |
| NM | 60/60 | 16.7% | 2571 | 429.5 | fail 27，success 10，timeout 23 |


## 诊断（不参与判定）

- 选帧审计：{"decisions": 13081, "mismatches": 0, "examples": []}
- 与 U0 的首次分叉：{"NH": {"identical": 0, "median_first": 0.0}, "NM": {"identical": 0, "median_first": 0.0}}
