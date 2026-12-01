# 按阶段续接专家的分支测试结果（Teacher Oracle 第 2b 步）

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/phase_expert_preflight_protocol_20261024.md`；生成于 2026-10-23T16:53:07.649446+00:00。

可进入第 3 步的任务：BinFill、VideoUnmaskSwap。

| 任务 | P0 分支起点 | P1 动作块可用 | P2 T-full 胜任 | P3 T-rh 胜任 | P4 确定性 | 可用 |
|---|---|---|---|---|---|---|
| BinFill | 是 | 是 | 是 | 是 | 是 | 是 |
| VideoUnmaskSwap | 是 | 是 | 是 | 是 | 是 | 是 |

| 任务 | 决策点 | 动作块可用率 | 成功 episode 上 T-full 成功率 | 成功 episode 上 T-rh 成功率 | 可比重复对 |
|---|---|---|---|---|---|
| BinFill | 3 | 100.0% | 100.0% | 100.0% | 5/6 |
| VideoUnmaskSwap | 3 | 100.0% | 100.0% | 100.0% | 6/6 |

## BinFill

- 结局分布：
  - success_episode/full：success 3
  - success_episode/rh：success 3
  - fail_episode/full：无样本
  - fail_episode/rh：无样本
- planner：用到 RRT* 的分支 16.7%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.021 秒，每次专家运行 3.9 秒
- 夹爪初始化 110 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 阶段专家：退化移动 0 次，换目标 0 次，回退原版 solve 0 次，触及原语上限 0 次；阶段判断：button:approach 36，pickup_cube:reach 26，drop_bin:release 24，pickup_cube:descend 22，pickup_cube:lift 12，button:close_press 12，button:press 12
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 1 个，其中逐位相同 1 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| success/fresh | 0.138 (1) | 0.063 (1) | 0.987 (1) | 3.456 (1) | 0.000 (1) | 1.000 (1) |
| success/mid | 0.219 (2) | 0.395 (2) | 0.979 (2) | 0.094 (2) | 0.000 (2) | 1.000 (2) |

## VideoUnmaskSwap

- 结局分布：
  - success_episode/full：success 3
  - success_episode/rh：success 3
  - fail_episode/full：无样本
  - fail_episode/rh：无样本
- planner：用到 RRT* 的分支 0.0%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.008 秒，每次专家运行 1.6 秒
- 夹爪初始化 62 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 阶段专家：退化移动 0 次，换目标 0 次，回退原版 solve 0 次，触及原语上限 0 次；阶段判断：pickup_bin:reach 32，pickup_bin:descend 26，pickup_bin:lift 24
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 0 个，其中逐位相同 0 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| success/fresh | 0.130 (1) | 0.059 (1) | 0.999 (1) | 2.955 (1) | 0.000 (1) | 1.000 (1) |
| success/mid | 0.284 (2) | 0.475 (2) | 0.994 (2) | 0.085 (2) | 0.000 (2) | 1.000 (2) |
