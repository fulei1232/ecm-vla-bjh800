# Teacher Oracle 第 3 步：FruitCount + FruitOccludedRipe 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/fruit_dart_protocol_20261027.md`；生成于 2026-10-28T14:24:04.247260+00:00。完成 2/2 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 269 个决策，不一致 0 个。

## 各条件：FruitCount

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 1/1 | 0.0% | 82 | 1301 | timeout 1 |
| C0 | 1/1 | 0.0% | 82 | 1301 | timeout 1 |

## 各条件：FruitOccludedRipe

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| K0 | 1/1 | 0.0% | 82 | 1301 | timeout 1 |
| C0 | 1/1 | 0.0% | 23 | 357 | fail 1 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"C0": {"changed": 0, "near": 0, "near_uniform": 0}, "K0": {"changed": 0.0, "near": 0.0, "near_uniform": 0.0}}
- 选帧审计：{"decisions": 269, "mismatches": 0, "examples": []}
- 与 K0 的首次分叉：{"C0": {"identical": 0, "median_first": 0.0}}
