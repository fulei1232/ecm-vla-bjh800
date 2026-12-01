# 按阶段续接专家的分支测试结果（Teacher Oracle 第 2b 步）

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/phase_expert_preflight_protocol_20261024.md`；生成于 2026-10-23T17:28:27.477834+00:00。

可进入第 3 步的任务：BinFill、VideoUnmaskSwap。

| 任务 | P0 分支起点 | P1 动作块可用 | P2 T-full 胜任 | P3 T-rh 胜任 | P4 确定性 | 可用 |
|---|---|---|---|---|---|---|
| BinFill | 是 | 是 | 是 | 是 | 是 | 是 |
| VideoUnmaskSwap | 是 | 是 | 是 | 是 | 是 | 是 |

| 任务 | 决策点 | 动作块可用率 | 成功 episode 上 T-full 成功率 | 成功 episode 上 T-rh 成功率 | 可比重复对 |
|---|---|---|---|---|---|
| BinFill | 270 | 100.0% | 100.0% | 100.0% | 47/48 |
| VideoUnmaskSwap | 69 | 100.0% | 100.0% | 100.0% | 47/48 |

## BinFill

- 结局分布：
  - success_episode/full：success 115
  - success_episode/rh：success 115
  - fail_episode/full：success 80，fail 75
  - fail_episode/rh：success 80，fail 75
- planner：用到 RRT* 的分支 6.8%，动作块内用到 RRT* 0.0%，出现 exhausted 的分支 0.0%，每次运动规划 0.015 秒，每次专家运行 9.8 秒
- 夹爪初始化 6785 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 35 个
- 阶段专家：退化移动 0 次，换目标 1280 次，回退原版 solve 0 次，触及原语上限 0 次；阶段判断：drop_bin:release 2459，pickup_cube:reach 1753，pickup_cube:descend 1489，button:approach 1197，pickup_cube:lift 1059，button:press 446，button:close_press 386，drop_bin:retreat 140，pickup_cube:open 40，pickup_cube:finish_close 29
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 1 个，其中逐位相同 1 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| fail/fresh | 0.149 (23) | 0.196 (23) | 0.901 (23) | 0.331 (23) | 0.000 (23) | 1.000 (23) |
| fail/mid | 0.200 (132) | 0.196 (132) | 0.657 (132) | 0.160 (132) | 0.000 (132) | 1.000 (132) |
| success/fresh | 0.138 (20) | 0.188 (20) | 0.968 (20) | 0.396 (20) | 0.000 (20) | 1.000 (20) |
| success/mid | 0.113 (95) | 0.191 (95) | 0.970 (95) | 0.202 (95) | 0.000 (95) | 1.000 (95) |

失败 episode 的可挽回性（每个决策点的 T-full / T-rh 结局）：

- BinFill_ep00_seed7（516 步）：T-full 可挽回 97.0%，最后可挽回 t=496；T-rh 可挽回 97.0%，最后可挽回 t=496
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:succ/succ 128:succ/succ 144:succ/succ 160:succ/succ 176:succ/succ 192:succ/succ 208:succ/succ 224:succ/succ 240:succ/succ 256:succ/succ 272:succ/succ 288:succ/succ 304:succ/succ 320:succ/succ 336:succ/succ 352:succ/succ 368:succ/succ 384:succ/succ 400:succ/succ 416:succ/succ 432:succ/succ 448:succ/succ 464:succ/succ 480:succ/succ 496:succ/succ 512:fail/fail
- BinFill_ep02_seed7（834 步）：T-full 可挽回 64.2%，最后可挽回 t=816；T-rh 可挽回 64.2%，最后可挽回 t=816
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:succ/succ 128:fail/fail 144:fail/fail 160:fail/fail 176:fail/fail 192:fail/fail 208:fail/fail 224:fail/fail 240:fail/fail 256:fail/fail 272:fail/fail 288:fail/fail 304:fail/fail 320:fail/fail 336:fail/fail 352:fail/fail 368:fail/fail 384:fail/fail 400:fail/fail 416:succ/succ 432:succ/succ 448:succ/succ 464:succ/succ 480:succ/succ 496:succ/succ 512:succ/succ 528:succ/succ 544:succ/succ 560:succ/succ 576:succ/succ 592:succ/succ 608:succ/succ 624:succ/succ 640:succ/succ 656:succ/succ 672:succ/succ 688:succ/succ 704:succ/succ 720:succ/succ 736:succ/succ 752:succ/succ 768:succ/succ 784:succ/succ 800:succ/succ 816:succ/succ 832:fail/fail
- BinFill_ep03_seed7（559 步）：T-full 可挽回 20.0%，最后可挽回 t=96；T-rh 可挽回 20.0%，最后可挽回 t=96
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:fail/fail 128:fail/fail 144:fail/fail 160:fail/fail 176:fail/fail 192:fail/fail 208:fail/fail 224:fail/fail 240:fail/fail 256:fail/fail 272:fail/fail 288:fail/fail 304:fail/fail 320:fail/fail 336:fail/fail 352:fail/fail 368:fail/fail 384:fail/fail 400:fail/fail 416:fail/fail 432:fail/fail 448:fail/fail 464:fail/fail 480:fail/fail 496:fail/fail 512:fail/fail 528:fail/fail 544:fail/fail
- BinFill_ep06_seed7（531 步）：T-full 可挽回 20.6%，最后可挽回 t=96；T-rh 可挽回 20.6%，最后可挽回 t=96
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:fail/fail 128:fail/fail 144:fail/fail 160:fail/fail 176:fail/fail 192:fail/fail 208:fail/fail 224:fail/fail 240:fail/fail 256:fail/fail 272:fail/fail 288:fail/fail 304:fail/fail 320:fail/fail 336:fail/fail 352:fail/fail 368:fail/fail 384:fail/fail 400:fail/fail 416:fail/fail 432:fail/fail 448:fail/fail 464:fail/fail 480:fail/fail 496:fail/fail 512:fail/fail 528:fail/fail

## VideoUnmaskSwap

- 结局分布：
  - success_episode/full：success 29
  - success_episode/rh：success 29
  - fail_episode/full：success 40
  - fail_episode/rh：success 40
- planner：用到 RRT* 的分支 3.2%，动作块内用到 RRT* 1.4%，出现 exhausted 的分支 0.0%，每次运动规划 0.013 秒，每次专家运行 2.1 秒
- 夹爪初始化 754 次，与上一步动作符号不一致 0 次；目标已移出场景的决策点 0 个
- 阶段专家：退化移动 0 次，换目标 0 次，回退原版 solve 0 次，触及原语上限 0 次；阶段判断：pickup_bin:descend 363，pickup_bin:reach 332，pickup_bin:lift 294，putdown:release 75，pickup_bin:open 20，pickup_bin:finish_close 1
- 重复性：不一致的可比对 0 个；用到 RRT* 的重复对 1 个，其中逐位相同 1 个

动作块与策略动作块对比（中位数，括号内为样本数）：

| 分组 | 专家-策略 L2 | 不动-策略 L2 | 方向余弦 | 起步速度比 | 夹爪开合步数 | 夹爪一致率 |
|---|---|---|---|---|---|---|
| fail/fresh | 0.163 (6) | 0.075 (6) | 0.928 (6) | 3.369 (6) | 0.000 (6) | 1.000 (6) |
| fail/mid | 0.234 (34) | 0.206 (34) | 0.436 (34) | 0.174 (34) | 0.000 (34) | 1.000 (34) |
| success/fresh | 0.147 (4) | 0.054 (4) | 0.994 (4) | 3.045 (4) | 0.000 (4) | 1.000 (4) |
| success/mid | 0.101 (25) | 0.215 (25) | 0.995 (25) | 0.164 (25) | 0.000 (25) | 1.000 (25) |

失败 episode 的可挽回性（每个决策点的 T-full / T-rh 结局）：

- VideoUnmaskSwap_ep00_seed7（105 步）：T-full 可挽回 100.0%，最后可挽回 t=96；T-rh 可挽回 100.0%，最后可挽回 t=96
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ
- VideoUnmaskSwap_ep01_seed7（115 步）：T-full 可挽回 100.0%，最后可挽回 t=112；T-rh 可挽回 100.0%，最后可挽回 t=112
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:succ/succ
- VideoUnmaskSwap_ep02_seed7（108 步）：T-full 可挽回 100.0%，最后可挽回 t=96；T-rh 可挽回 100.0%，最后可挽回 t=96
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ
- VideoUnmaskSwap_ep03_seed7（276 步）：T-full 可挽回 100.0%，最后可挽回 t=272；T-rh 可挽回 100.0%，最后可挽回 t=272
  - 0:succ/succ 16:succ/succ 32:succ/succ 48:succ/succ 64:succ/succ 80:succ/succ 96:succ/succ 112:succ/succ 128:succ/succ 144:succ/succ 160:succ/succ 176:succ/succ 192:succ/succ 208:succ/succ 224:succ/succ 240:succ/succ 256:succ/succ 272:succ/succ
