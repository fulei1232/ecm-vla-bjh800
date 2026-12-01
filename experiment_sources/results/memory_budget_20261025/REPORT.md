# 记忆预算标定：PatternLock 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/memory_budget_calibration_protocol_20261025.md`；生成于 2026-10-24T16:39:44.282678+00:00。完成 90/90 组。

判定：**选定 16 帧（B16）：U0 64.4%，B16 26.7%**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 1789 个决策，不一致 0 个。

## 主对比（各任务分别，2 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| PatternLock B1 = B16 − U0 | -37.8 | [-54.4, -22.2] | [-51.1, -24.4] | 0.000 | 退化 |
| PatternLock B2 = B8 − U0 | -41.1 | [-56.7, -25.6] | [-54.4, -27.8] | 0.000 | 退化 |

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 90/90 | 64.4% | 346 | 38.0 | fail 32，success 58 |
| B16 | 90/90 | 26.7% | 937 | 35.0 | fail 59，success 24，timeout 7 |
| B8 | 90/90 | 23.3% | 506 | 32.0 | fail 67，success 21，timeout 2 |


## 诊断（不参与判定）

- 选帧审计：{"decisions": 1789, "mismatches": 0, "examples": []}
- 与 U0 的首次分叉：{"B16": {"identical": 0, "median_first": 0.0}, "B8": {"identical": 0, "median_first": 0.0}}
