# 采摘事件关键帧微调，DART 示范（RM75-B）：FruitCount + FruitOccludedRipe 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/fruit_dart_protocol_20261027.md`；生成于 2026-10-29T15:43:27.026198+00:00。完成 300/300 组。

判定：**FruitCount：地板效应，所有条件成功率都 ≤ 5%，无法比较；FruitOccludedRipe：地板效应，所有条件成功率都 ≤ 5%，无法比较。次要对比 D1 = K0 − C0：FruitCount 小于界限 δ，FruitOccludedRipe 小于界限 δ**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 76856 个决策，不一致 0 个。

## 主对比（各任务分别，4 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| FruitCount G1 = K4 − K0 | -1.3 | [-4.0, +1.3] | [-3.3, +0.7] | 1.000 | 小于界限 δ |
| FruitCount G2 = K8 − K0 | -1.3 | [-3.3, +0.0] | [-2.7, +0.0] | 1.000 | 小于界限 δ |
| FruitOccludedRipe G1 = K4 − K0 | +0.0 | [+0.0, +0.0] | [+0.0, +0.0] | 1.000 | 小于界限 δ |
| FruitOccludedRipe G2 = K8 − K0 | +0.7 | [+0.0, +2.0] | [+0.0, +2.0] | 1.000 | 小于界限 δ |

## 次要对比（单独一族，2 项 Holm 校正，不改变判定）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| FruitCount D1 = K0 − C0 | +2.0 | [+0.0, +4.7] | [+0.7, +4.0] | 0.187 | 小于界限 δ |
| FruitOccludedRipe D1 = K0 − C0 | +0.0 | [+0.0, +0.0] | [+0.0, +0.0] | 1.000 | 小于界限 δ |

## 各条件：FruitCount

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 150/150 | 2.0% | 9782 | 1301.0 | fail 46，success 3，timeout 101 |
| K4 | 150/150 | 0.7% | 10161 | 1301.0 | fail 39，success 1，timeout 110 |
| K8 | 150/150 | 0.7% | 10053 | 1301.0 | fail 38，success 1，timeout 111 |
| C0 | 150/150 | 0.0% | 8292 | 1301.0 | fail 65，timeout 85 |

## 各条件：FruitOccludedRipe

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 150/150 | 0.0% | 9717 | 1301.0 | fail 42，timeout 108 |
| K4 | 150/150 | 0.0% | 9792 | 1301.0 | fail 40，timeout 110 |
| K8 | 150/150 | 0.7% | 9693 | 1301.0 | fail 42，success 1，timeout 107 |
| C0 | 150/150 | 0.0% | 9366 | 1301.0 | fail 47，timeout 103 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"C0": {"changed": 0.0, "near": 0.0, "near_uniform": 0.0}, "K0": {"changed": 0, "near": 0, "near_uniform": 0}, "K4": {"changed": 0, "near": 0, "near_uniform": 0}, "K8": {"changed": 0.0, "near": 0.0, "near_uniform": 0.0}}
- 选帧审计：{"decisions": 76856, "mismatches": 0, "examples": []}
- 与 K0 的首次分叉：{"K4": {"identical": 0, "median_first": 0.0}, "K8": {"identical": 0, "median_first": 0.0}, "C0": {"identical": 0, "median_first": 0.0}}
