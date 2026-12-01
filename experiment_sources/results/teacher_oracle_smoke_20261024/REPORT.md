# Teacher Oracle 第 3 步：PatternLock 闭环试跑结果

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/teacher_oracle_pilot_protocol_20261024.md`；生成于 2026-10-23T17:42:29.638964+00:00。完成 1/1 组。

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

工程错误率 0.0%；专家可用率 100.0%；S0/U0 配对 1 组，不一致 0 组。

## 各条件

| 条件 | 有效 episode | 成功率 | 决策数 | 替换率 | 执行步数中位数 | 未替换原因 |
|---|---|---|---|---|---|---|
| U0 | 1/1 | 100.0% | 4 | 0.0% | 60 | — |
| S0 | 1/1 | 100.0% | 4 | 0.0% | 60 | — |
| TO | 1/1 | 100.0% | 4 | 75.0% | 60 | below_threshold 1 |
| AO | 1/1 | 100.0% | 4 | 25.0% | 61 | below_threshold 3 |
| RS | 1/1 | 100.0% | 4 | 75.0% | 60 | — |

## 诊断（不参与判定）

- 被接受的替换：{"TO": {"n": 3, "median_gain": 0.0002740375348366797, "median_gain_over_se": 3.5676446522659893, "demo_frames": 2, "median_slot": 24}, "AO": {"n": 1, "median_gain": -0.003645030374173075, "median_gain_over_se": -6.524609077766758, "demo_frames": 1, "median_slot": 26}, "RS": {"n": 3, "median_gain": null, "median_gain_over_se": null, "demo_frames": 3, "median_slot": 19}}
- S0 上的潜在替换：{"decisions": 4, "TO_would_swap": 2, "AO_would_swap": 1}
- 专家状态：{"ok": 12}
- 分支耗时中位数 3.936 s；打分耗时中位数 14.3895 s；缓存与完整前向最大相对误差 0.0
- 策略前 16 步与专家块的关节 L2 中位数：{"AO": 0.0534385929933639, "S0": 0.04807427739443814, "TO": 0.04184232777037639}
- 与 S0 的首次分叉：{"TO": {"identical": 0, "median_first": 0}, "AO": {"identical": 0, "median_first": 2}, "RS": {"identical": 0, "median_first": 0}}
