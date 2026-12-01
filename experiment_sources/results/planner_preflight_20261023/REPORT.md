# 分支内 planner 可用性测试结果（Teacher Oracle 第 2 步）

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/planner_branch_preflight_protocol_20261023.md`；生成于 2026-10-23T16:36:39.000182+00:00。

可进入第 3 步的任务：PatternLock。

| 任务 | P0 分支起点 | P1 动作块可用 | P2 T-full 胜任 | P3 T-rh 胜任 | P4 确定性 | 可用 |
|---|---|---|---|---|---|---|
| BinFill | 是 | 是 | 否 | 否 | 是 | 否 |
| VideoUnmaskSwap | 是 | 是 | 是 | 否 | 是 | 否 |
| PatternLock | 是 | 是 | 是 | 是 | 是 | 是 |

| 任务 | 决策点 | 动作块可用率 | 成功 episode 上 T-full 成功率 | 成功 episode 上 T-rh 成功率 | 可比重复对 |
|---|---|---|---|---|---|
| BinFill | 270 | 93.7% | 85.2% | 0.0% | 45/48 |
| VideoUnmaskSwap | 69 | 100.0% | 100.0% | 0.0% | 46/48 |
| PatternLock | 46 | 100.0% | 100.0% | 100.0% | 45/46 |

## BinFill

- 结局分布：
  - success_episode/full：success 98，stuck 17
  - success_episode/rh：stuck 113，exception 2
  - fail_episode/full：success 80，fail 29，stuck 46
  - fail_episode/rh：fail 7，stuck 147，exception 1
- planner：用到 RRT* 的分支 16.0%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 13.4%，每次运动规划 0.497 秒，每次专家运行 20.5 秒
- 夹爪初始化 7582 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 35 个
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 3 个，其中逐位相同 3 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| fail/fresh | 0.155 (23) | 0.196 (23) | 0.903 (23) | 0.082 (23) | 0.000 (23) | 1.000 (23) |
| fail/mid | 0.181 (132) | 0.196 (132) | 0.448 (132) | 0.000 (132) | 6.000 (132) | 1.000 (132) |
| success/fresh | 0.118 (20) | 0.188 (20) | 0.972 (20) | 0.113 (20) | 0.000 (20) | 1.000 (20) |
| success/mid | 0.144 (95) | 0.191 (95) | 0.825 (95) | 0.000 (95) | 6.000 (95) | 1.000 (95) |

失败 episode 的可挽回性（每个决策点的 T-full / T-rh 结局）：

- BinFill_ep00_seed7（516 步）：T-full 可挽回 97.0%，最后可挽回 t=496；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/stuc 80:succ/stuc 96:succ/stuc 112:succ/stuc 128:succ/stuc 144:succ/stuc 160:succ/stuc 176:succ/stuc 192:succ/stuc 208:succ/stuc 224:succ/stuc 240:succ/stuc 256:succ/stuc 272:succ/stuc 288:succ/stuc 304:succ/stuc 320:succ/stuc 336:succ/stuc 352:succ/stuc 368:succ/stuc 384:succ/stuc 400:succ/stuc 416:succ/stuc 432:succ/stuc 448:succ/stuc 464:succ/stuc 480:succ/stuc 496:succ/stuc 512:fail/fail
- BinFill_ep02_seed7（834 步）：T-full 可挽回 64.2%，最后可挽回 t=816；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/stuc 80:succ/stuc 96:succ/stuc 112:succ/stuc 128:stuc/stuc 144:stuc/stuc 160:stuc/stuc 176:stuc/stuc 192:stuc/stuc 208:stuc/stuc 224:stuc/stuc 240:stuc/stuc 256:stuc/stuc 272:stuc/stuc 288:stuc/stuc 304:stuc/stuc 320:stuc/stuc 336:stuc/stuc 352:stuc/stuc 368:stuc/stuc 384:stuc/stuc 400:stuc/stuc 416:succ/stuc 432:succ/stuc 448:succ/stuc 464:succ/stuc 480:succ/stuc 496:succ/stuc 512:succ/stuc 528:succ/stuc 544:succ/stuc 560:succ/stuc 576:succ/stuc 592:succ/stuc 608:succ/stuc 624:succ/stuc 640:succ/stuc 656:succ/stuc 672:succ/stuc 688:succ/stuc 704:succ/stuc 720:succ/stuc 736:succ/stuc 752:succ/stuc 768:succ/stuc 784:succ/stuc 800:succ/stuc 816:succ/stuc 832:fail/fail
- BinFill_ep03_seed7（559 步）：T-full 可挽回 20.0%，最后可挽回 t=96；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/stuc 80:succ/stuc 96:succ/stuc 112:stuc/stuc 128:stuc/stuc 144:stuc/stuc 160:stuc/stuc 176:stuc/stuc 192:stuc/stuc 208:stuc/stuc 224:stuc/stuc 240:stuc/stuc 256:stuc/stuc 272:stuc/stuc 288:stuc/stuc 304:stuc/stuc 320:stuc/stuc 336:stuc/stuc 352:stuc/stuc 368:stuc/stuc 384:stuc/stuc 400:stuc/stuc 416:stuc/stuc 432:stuc/stuc 448:stuc/stuc 464:stuc/stuc 480:stuc/stuc 496:stuc/stuc 512:stuc/stuc 528:stuc/stuc 544:stuc/stuc
- BinFill_ep06_seed7（531 步）：T-full 可挽回 20.6%，最后可挽回 t=96；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/exce 48:succ/stuc 64:succ/stuc 80:succ/stuc 96:succ/stuc 112:fail/stuc 128:fail/stuc 144:fail/stuc 160:fail/stuc 176:fail/stuc 192:fail/stuc 208:fail/stuc 224:fail/stuc 240:fail/stuc 256:fail/stuc 272:fail/stuc 288:fail/stuc 304:fail/stuc 320:fail/stuc 336:fail/stuc 352:fail/stuc 368:fail/stuc 384:fail/stuc 400:fail/stuc 416:fail/stuc 432:fail/stuc 448:fail/stuc 464:fail/fail 480:fail/fail 496:fail/fail 512:fail/fail 528:fail/fail
- 专家异常 t=0 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=0 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=80 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=32 rh：`RuntimeError: Fail to parameterize path`

## VideoUnmaskSwap

- 结局分布：
  - success_episode/full：success 29
  - success_episode/rh：stuck 23，exception 6
  - fail_episode/full：success 40
  - fail_episode/rh：stuck 36，exception 4
- planner：用到 RRT* 的分支 3.2%，动作块内用到 RRT* 1.4%，出现 exhausted 的分支 0.0%，每次运动规划 0.009 秒，每次专家运行 4.6 秒
- 夹爪初始化 2332 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 2 个，其中逐位相同 2 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| fail/fresh | 0.025 (6) | 0.075 (6) | 0.951 (6) | 0.000 (6) | 6.000 (6) | 1.000 (6) |
| fail/mid | 0.175 (34) | 0.206 (34) | 0.351 (34) | 0.000 (34) | 6.000 (34) | 1.000 (34) |
| success/fresh | 0.011 (4) | 0.054 (4) | 1.000 (4) | 0.000 (4) | 6.000 (4) | 1.000 (4) |
| success/mid | 0.183 (25) | 0.247 (25) | 0.976 (25) | 0.000 (25) | 6.000 (25) | 1.000 (25) |

失败 episode 的可挽回性（每个决策点的 T-full / T-rh 结局）：

- VideoUnmaskSwap_ep00_seed7（105 步）：T-full 可挽回 100.0%，最后可挽回 t=96；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/stuc 80:succ/exce 96:succ/exce
- VideoUnmaskSwap_ep01_seed7（115 步）：T-full 可挽回 100.0%，最后可挽回 t=112；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/exce 80:succ/stuc 96:succ/exce 112:succ/stuc
- VideoUnmaskSwap_ep02_seed7（108 步）：T-full 可挽回 100.0%，最后可挽回 t=96；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/stuc 80:succ/stuc 96:succ/stuc
- VideoUnmaskSwap_ep03_seed7（276 步）：T-full 可挽回 100.0%，最后可挽回 t=272；T-rh 可挽回 0.0%，最后可挽回 t=None
  - 0:succ/stuc 16:succ/stuc 32:succ/stuc 48:succ/stuc 64:succ/stuc 80:succ/stuc 96:succ/stuc 112:succ/stuc 128:succ/stuc 144:succ/stuc 160:succ/stuc 176:succ/stuc 192:succ/stuc 208:succ/stuc 224:succ/stuc 240:succ/stuc 256:succ/stuc 272:succ/stuc
- 专家异常 t=64 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=96 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=112 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=64 rh：`RuntimeError: Fail to parameterize path`
- 专家异常 t=112 rh：`RuntimeError: Fail to parameterize path`

## PatternLock

- 结局分布：
  - success_episode/full：success 20
  - success_episode/rh：success 20
  - fail_episode/full：success 26
  - fail_episode/rh：success 26
- planner：用到 RRT* 的分支 1.4%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.010 秒，每次专家运行 1.7 秒
- 夹爪初始化 0 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 1 个，其中逐位相同 1 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| fail/fresh | 0.091 (15) | 0.155 (15) | 0.996 (15) | 0.488 (15) | 0.000 (15) | — (0) |
| fail/mid | 0.082 (11) | 0.125 (11) | 0.962 (11) | 0.189 (11) | 0.000 (11) | — (0) |
| success/fresh | 0.034 (14) | 0.142 (14) | 0.998 (14) | 0.545 (14) | 0.000 (14) | — (0) |
| success/mid | 0.059 (6) | 0.143 (6) | 0.994 (6) | 0.170 (6) | 0.000 (6) | — (0) |

失败 episode 的可挽回性（每个决策点的 T-full / T-rh 结局）：

- PatternLock_ep03_seed7（31 步）：T-full 可挽回 100.0%，最后可挽回 t=16；T-rh 可挽回 100.0%，最后可挽回 t=16
  - 0:succ/succ 16:succ/succ
- PatternLock_ep07_seed7（183 步）：T-full 可挽回 100.0%，最后可挽回 t=176；T-rh 可挽回 100.0%，最后可挽回 t=176
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:succ/succ 128:succ/succ 144:succ/succ 160:succ/succ 176:succ/succ
- PatternLock_ep10_seed7（35 步）：T-full 可挽回 100.0%，最后可挽回 t=32；T-rh 可挽回 100.0%，最后可挽回 t=32
  - 0:succ/succ 16:succ/succ 32:succ/succ
- PatternLock_ep11_seed7（137 步）：T-full 可挽回 100.0%，最后可挽回 t=128；T-rh 可挽回 100.0%，最后可挽回 t=128
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:succ/succ 128:succ/succ
