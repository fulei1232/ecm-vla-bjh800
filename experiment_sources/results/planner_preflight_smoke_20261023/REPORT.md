# 分支内 planner 可用性测试结果（Teacher Oracle 第 2 步）

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/planner_branch_preflight_protocol_20261023.md`；生成于 2026-10-23T16:08:51.624077+00:00。

可进入第 3 步的任务：PatternLock。

| 任务 | P0 分支起点 | P1 动作块可用 | P2 T-full 胜任 | P3 T-rh 胜任 | P4 确定性 | 可用 |
|---|---|---|---|---|---|---|
| BinFill | 是 | 是 | 是 | 否 | 是 | 否 |
| VideoUnmaskSwap | 是 | 是 | 是 | 否 | 是 | 否 |
| PatternLock | 是 | 是 | 是 | 是 | 是 | 是 |

| 任务 | 决策点 | 动作块可用率 | 成功 episode 上 T-full 成功率 | 成功 episode 上 T-rh 成功率 | 可比重复对 |
|---|---|---|---|---|---|
| BinFill | 3 | 100.0% | 100.0% | 0.0% | 6/6 |
| VideoUnmaskSwap | 3 | 100.0% | 100.0% | 0.0% | 5/6 |
| PatternLock | 3 | 100.0% | 100.0% | 100.0% | 6/6 |

## BinFill

- 结局分布：
  - success_episode/full：success 3
  - success_episode/rh：stuck 2，exception 1
  - fail_episode/full：
  - fail_episode/rh：
- planner：用到 RRT* 的分支 0.0%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.007 秒，每次专家运行 5.5 秒
- 夹爪初始化 136 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 0 个，其中逐位相同 0 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| success/fresh | 0.007 (1) | 0.063 (1) | 0.999 (1) | 0.000 (1) | 6.000 (1) | 1.000 (1) |
| success/mid | 0.331 (2) | 0.395 (2) | 0.968 (2) | 0.000 (2) | 6.000 (2) | 1.000 (2) |
- 专家异常 t=0 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=0 rh：`RuntimeError: Fail to parameterize path`

## VideoUnmaskSwap

- 结局分布：
  - success_episode/full：success 3
  - success_episode/rh：stuck 3
  - fail_episode/full：
  - fail_episode/rh：
- planner：用到 RRT* 的分支 16.7%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.016 秒，每次专家运行 4.0 秒
- 夹爪初始化 156 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 1 个，其中逐位相同 1 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| success/fresh | 0.004 (1) | 0.059 (1) | 1.000 (1) | 0.000 (1) | 6.000 (1) | 1.000 (1) |
| success/mid | 0.411 (2) | 0.475 (2) | 0.985 (2) | 0.000 (2) | 6.000 (2) | 1.000 (2) |

## PatternLock

- 结局分布：
  - success_episode/full：success 3
  - success_episode/rh：success 3
  - fail_episode/full：
  - fail_episode/rh：
- planner：用到 RRT* 的分支 0.0%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.007 秒，每次专家运行 1.0 秒
- 夹爪初始化 0 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 0 个，其中逐位相同 0 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| success/fresh | 0.031 (3) | 0.147 (3) | 1.000 (3) | 0.517 (3) | 0.000 (3) | — (0) |
