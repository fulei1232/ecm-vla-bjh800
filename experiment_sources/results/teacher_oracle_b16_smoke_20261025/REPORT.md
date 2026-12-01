# Teacher Oracle（16 帧记忆预算）：PatternLock 闭环结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/teacher_oracle_budget16_protocol_20261025.md`；生成于 2026-10-24T16:52:37.564178+00:00。完成 1/1 组。

判定：**冒烟，不解读**

## 有效性门槛

| 门槛 | 通过 |
|---|---|
| G0 无干扰（S0 = U0） | 是 |
| G1 分支起点 | 是 |
| G2 打分审计 | 是 |
| G3 工程错误 | 是 |
| G4 专家可用率 | 是 |
| G5 同进程 | 是 |
| GA 选帧审计 | 是 |

工程错误率 0.0%；专家可用率 100.0%；S0/U0 配对 1 组，不一致 0 组。

选帧审计 20 个决策，不一致 0 个。

## 各条件：PatternLock

| 条件 | 有效 episode | 成功率 | 决策数 | 替换率 | 执行步数中位数 | 未替换原因 |
|---|---|---|---|---|---|---|
| U0 | 1/1 | 0.0% | 4 | 0.0% | 60 | — |
| S0 | 1/1 | 0.0% | 4 | 0.0% | 60 | — |
| TO | 1/1 | 0.0% | 4 | 50.0% | 59 | below_threshold 2 |
| AO | 1/1 | 0.0% | 4 | 25.0% | 60 | below_threshold 3 |
| RS | 1/1 | 0.0% | 4 | 50.0% | 60 | — |


## 诊断（不参与判定）

- 被接受的替换：{"TO": {"n": 2, "median_gain": 0.006233649328351021, "median_gain_over_se": 2.8063379778375594, "demo_frames": 2, "median_slot": 2.5}, "AO": {"n": 1, "median_gain": -0.014174659037962556, "median_gain_over_se": -3.1938640626404102, "demo_frames": 1, "median_slot": 10}, "RS": {"n": 2, "median_gain": null, "median_gain_over_se": null, "demo_frames": 1, "median_slot": 4.5}}
- S0 上的潜在替换：{"decisions": 4, "TO_would_swap": 2, "AO_would_swap": 1}
- 专家状态：{"ok": 12}
- 分支耗时中位数 4.055 s；打分耗时中位数 8.9145 s；缓存与完整前向最大相对误差 0.0
- 策略前 16 步与专家块的关节 L2 中位数：{"AO": 0.1532272489968744, "S0": 0.15297284281621742, "TO": 0.15259736075427446}
- 与 S0 的首次分叉：{"TO": {"identical": 0, "median_first": 2}, "AO": {"identical": 0, "median_first": 2}, "RS": {"identical": 0, "median_first": 2}}
