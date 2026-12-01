# 事件记忆反事实消融：PatternLock + BinFill + VideoUnmaskSwap 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/event_memory_protocol_20261025.md`；生成于 2026-10-25T01:07:48.234974+00:00。完成 3/3 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G3 工程错误 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；选帧审计 124 个决策，不一致 0 个。

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 0.0% | 2 | 31 | fail 1 |
| EV | 1/1 | 0.0% | 2 | 31 | fail 1 |
| EVU | 1/1 | 0.0% | 2 | 31 | fail 1 |
| EVR | 1/1 | 0.0% | 3 | 33 | fail 1 |
| EVA | 1/1 | 0.0% | 2 | 31 | fail 1 |

## 各条件：BinFill

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 100.0% | 16 | 253 | success 1 |
| EV | 1/1 | 100.0% | 15 | 234 | success 1 |
| EVU | 1/1 | 100.0% | 16 | 253 | success 1 |
| EVR | 1/1 | 100.0% | 16 | 243 | success 1 |
| EVA | 1/1 | 100.0% | 17 | 263 | success 1 |

## 各条件：VideoUnmaskSwap

| 条件 | 有效 episode | 成功率 | 决策数 | 执行步数中位数 | 结局 |
|---|---|---|---|---|---|
| U0 | 1/1 | 0.0% | 7 | 98 | fail 1 |
| EV | 1/1 | 0.0% | 6 | 93 | fail 1 |
| EVU | 1/1 | 0.0% | 7 | 99 | fail 1 |
| EVR | 1/1 | 0.0% | 7 | 103 | fail 1 |
| EVA | 1/1 | 0.0% | 6 | 94 | fail 1 |


## 诊断（不参与判定）

- 事件记忆（每决策中位数：相对 U 换掉的帧数、距目标 ≤ τ 的帧数；ES/TE 的配对收益）：{"EV": {"changed": 21, "near": 7, "near_uniform": 5}, "EVA": {"changed": 22, "near": 6, "near_uniform": 9}, "EVR": {"changed": 21.5, "near": 7.5, "near_uniform": 7.0}, "EVU": {"changed": 21, "near": 4, "near_uniform": 4}, "U0": {"changed": 0, "near": 4, "near_uniform": 4}}
- 选帧审计：{"decisions": 124, "mismatches": 0, "examples": []}
- 与 U0 的首次分叉：{"EV": {"identical": 0, "median_first": 0}, "EVU": {"identical": 0, "median_first": 0}, "EVR": {"identical": 0, "median_first": 0}, "EVA": {"identical": 0, "median_first": 0}}
