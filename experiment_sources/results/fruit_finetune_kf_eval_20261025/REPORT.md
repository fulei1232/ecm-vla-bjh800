# 采摘事件关键帧微调（RM75-B）：FruitCount + FruitOccludedRipe 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/fruit_finetune_kf_protocol_20261025.md`；生成于 2026-10-26T15:22:14.962124+00:00。完成 300/300 组。

判定：**FruitCount：地板效应，所有条件成功率都 ≤ 5%，无法比较；FruitOccludedRipe：地板效应，所有条件成功率都 ≤ 5%，无法比较**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 53501 个决策，不一致 0 个。

## 主对比（各任务分别，4 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| FruitCount G1 = K4 − K0 | +0.0 | [+0.0, +0.0] | [+0.0, +0.0] | 1.000 | 小于界限 δ |
| FruitCount G2 = K8 − K0 | +0.0 | [+0.0, +0.0] | [+0.0, +0.0] | 1.000 | 小于界限 δ |
| FruitOccludedRipe G1 = K4 − K0 | -0.7 | [-2.0, +0.0] | [-2.0, +0.0] | 1.000 | 小于界限 δ |
| FruitOccludedRipe G2 = K8 − K0 | -0.7 | [-2.0, +0.0] | [-2.0, +0.0] | 1.000 | 小于界限 δ |

## 各条件：FruitCount

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 150/150 | 0.0% | 8932 | 1301.0 | fail 53，timeout 97 |
| K4 | 150/150 | 0.0% | 7522 | 1092.5 | fail 76，timeout 74 |
| K8 | 150/150 | 0.0% | 8143 | 1301.0 | fail 64，timeout 86 |

## 各条件：FruitOccludedRipe

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 150/150 | 0.7% | 10112 | 1301.0 | fail 34，success 1，timeout 115 |
| K4 | 150/150 | 0.0% | 9068 | 1301.0 | fail 50，timeout 100 |
| K8 | 150/150 | 0.0% | 9724 | 1301.0 | fail 40，timeout 110 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"K0": {"changed": 0.0, "near": 0.0, "near_uniform": 0.0}, "K4": {"changed": 0.0, "near": 0.0, "near_uniform": 0.0}, "K8": {"changed": 0, "near": 0, "near_uniform": 0}}
- 选帧审计：{"decisions": 53501, "mismatches": 0, "examples": []}
- 与 K0 的首次分叉：{"K4": {"identical": 0, "median_first": 0.0}, "K8": {"identical": 0, "median_first": 0.0}}
