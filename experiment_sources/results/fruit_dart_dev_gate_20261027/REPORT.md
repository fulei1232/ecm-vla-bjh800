# Teacher Oracle 第 3 步：FruitCount + FruitOccludedRipe 闭环结果

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/fruit_dart_protocol_20261027.md`；生成于 2026-10-29T01:02:55.085906+00:00。完成 40/40 组。

判定：**FruitCount：未定；FruitOccludedRipe：地板效应，所有条件成功率都 ≤ 5%，无法比较**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 5041 个决策，不一致 0 个。

## 主对比（各任务分别，2 项 Holm 校正；成功率差，百分点）

| 对比 | 差值 | 95% CI | 90% CI | Holm p | 状态 |
|---|---|---|---|---|---|
| FruitCount D1 = K0 − C0 | +10.0 | [+0.0, +25.0] | [+0.0, +20.0] | 0.475 | 未定 |
| FruitOccludedRipe D1 = K0 − C0 | +5.0 | [+0.0, +15.0] | [+0.0, +15.0] | 0.716 | 未定 |

## 各条件：FruitCount

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 20/20 | 10.0% | 1190 | 1301.0 | fail 7，success 2，timeout 11 |
| C0 | 20/20 | 0.0% | 1210 | 1301.0 | fail 7，timeout 13 |

## 各条件：FruitOccludedRipe

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 20/20 | 5.0% | 1310 | 1301.0 | fail 5，success 1，timeout 14 |
| C0 | 20/20 | 0.0% | 1331 | 1301.0 | fail 5，timeout 15 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"C0": {"changed": 0, "near": 0, "near_uniform": 0}, "K0": {"changed": 0.0, "near": 0.0, "near_uniform": 0.0}}
- 选帧审计：{"decisions": 5041, "mismatches": 0, "examples": []}
- 与 K0 的首次分叉：{"C0": {"identical": 0, "median_first": 0.0}}
