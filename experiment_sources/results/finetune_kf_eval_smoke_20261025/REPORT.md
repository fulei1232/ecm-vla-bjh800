# 事件关键帧微调：PatternLock + BinFill + VideoUnmaskSwap 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/finetune_kf_protocol_20261025.md`；生成于 2026-10-25T04:32:37.381635+00:00。完成 3/3 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 166 个决策，不一致 0 个。

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 1/1 | 100.0% | 2 | 26 | success 1 |
| K4 | 1/1 | 100.0% | 2 | 26 | success 1 |
| K8 | 1/1 | 100.0% | 2 | 26 | success 1 |
| K12 | 1/1 | 100.0% | 2 | 26 | success 1 |
| B16 | 1/1 | 100.0% | 2 | 26 | success 1 |

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 1/1 | 100.0% | 20 | 320 | success 1 |
| K4 | 1/1 | 0.0% | 27 | 423 | fail 1 |
| K8 | 1/1 | 100.0% | 20 | 320 | success 1 |
| K12 | 1/1 | 0.0% | 20 | 317 | fail 1 |
| B16 | 1/1 | 100.0% | 20 | 320 | success 1 |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 1/1 | 100.0% | 7 | 108 | success 1 |
| K4 | 1/1 | 100.0% | 8 | 128 | success 1 |
| K8 | 1/1 | 100.0% | 8 | 118 | success 1 |
| K12 | 1/1 | 100.0% | 7 | 108 | success 1 |
| B16 | 1/1 | 100.0% | 19 | 304 | success 1 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"B16": {"changed": 0, "near": 4, "near_uniform": 4}, "K0": {"changed": 0, "near": 4, "near_uniform": 4}, "K12": {"changed": 12, "near": 4, "near_uniform": 4}, "K4": {"changed": 14, "near": 4, "near_uniform": 3}, "K8": {"changed": 12.0, "near": 4.0, "near_uniform": 4.0}}
- 选帧审计：{"decisions": 166, "mismatches": 0, "examples": []}
- 与 K0 的首次分叉：{"K4": {"identical": 0, "median_first": 0}, "K8": {"identical": 0, "median_first": 0}, "K12": {"identical": 0, "median_first": 0}, "B16": {"identical": 0, "median_first": 0}}
