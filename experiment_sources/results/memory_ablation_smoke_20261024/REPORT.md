# 记忆消融诊断：PatternLock + BinFill + VideoUnmaskSwap 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/memory_ablation_protocol_20261024.md`；生成于 2026-10-24T15:03:17.238647+00:00。完成 3/3 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 234 个决策，不一致 0 个。

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 0.0% | 2 | 31 | fail 1 |
| NH | 1/1 | 0.0% | 3 | 40 | fail 1 |
| NM | 1/1 | 0.0% | 2 | 27 | fail 1 |

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 100.0% | 16 | 253 | success 1 |
| NH | 1/1 | 100.0% | 20 | 309 | success 1 |
| NM | 1/1 | 100.0% | 20 | 319 | success 1 |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 0.0% | 7 | 98 | fail 1 |
| NH | 1/1 | 0.0% | 82 | 1301 | timeout 1 |
| NM | 1/1 | 0.0% | 82 | 1301 | timeout 1 |


## 诊断（不参与判定）

- 选帧审计：{"decisions": 234, "mismatches": 0, "examples": []}
- 与 U0 的首次分叉：{"NH": {"identical": 0, "median_first": 0}, "NM": {"identical": 0, "median_first": 0}}
