# 记忆预算标定：PatternLock 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/memory_budget_calibration_protocol_20261025.md`；生成于 2026-10-24T16:18:56.389365+00:00。完成 1/1 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 6 个决策，不一致 0 个。

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 100.0% | 2 | 25 | success 1 |
| B16 | 1/1 | 100.0% | 2 | 26 | success 1 |
| B8 | 1/1 | 100.0% | 2 | 27 | success 1 |


## 诊断（不参与判定）

- 选帧审计：{"decisions": 6, "mismatches": 0, "examples": []}
- 与 U0 的首次分叉：{"B16": {"identical": 0, "median_first": 0}, "B8": {"identical": 0, "median_first": 0}}
