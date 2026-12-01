# 仿真分支复现测试结果（Teacher Oracle 第 1 步）

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/branch_replay_preflight_protocol_20261023.md`；生成于 2026-10-23T15:13:42.547714+00:00。

结论：第 1 步通过。推荐分支方法：R。

| episode | G0a 物理 | G0b 渲染 | G0c 跨进程 | R | F | S | 扰动对照 | 少一步对照 | S 对照 | 空 fork 安全 | F0 无渲染 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoUnmaskSwap_ep16_seed7 | 是 | 是 | 是 | 是 | 否 | 否 | 是 | 是 | 是 | 是 | 否 |

各方法的分项检查（全部 episode 都为“是”才算该方法通过）：

| episode | R_start_equal | R_load_deterministic | R_fresh_process_equal | F_parent_unchanged | F_child_start_equal | F_load_deterministic | F_agrees_with_R | S_L0_restored | S_L0_replay_equal | S_L1_restored | S_L1_replay_equal | G0c_render |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoUnmaskSwap_ep16_seed7 | 是 | 是 | 是 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 是 |

## 细节

### VideoUnmaskSwap_ep16_seed7
- g0_A：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- g0_B：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- f：115 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`TypeError: 'NoneType' object is not subscriptable`
  - fork 2 次，状态 ['error']，单次最长 1.061 秒
  - 首个子进程异常：`TypeError: 'NoneType' object is not subscriptable`
- f_l0：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - fork 16 次，状态 ['ok']，单次最长 0.049 秒
- s_L0：368 帧，物理不一致 253，渲染不一致 253；首个物理不一致 {"frame_id": 115, "control_step": 1, "keys": ["gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_L1：368 帧，物理不一致 253，渲染不一致 253；首个物理不一致 {"frame_id": 115, "control_step": 1, "keys": ["gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_nopy：228 帧，物理不一致 1，渲染不一致 1；首个物理不一致 {"frame_id": 227, "control_step": 113, "keys": ["gt.current_task_index", "gt.current_task_name", "gt.elapsed_steps", "gt.info", "gt.selected_bins", "gt.spawned_bins", "gt.task_phase", "gt.tcp_position", "state_sha256"]}
  - 首个未完全恢复的分支点 t=112：sim 差异 ['articulations/panda_wristcam']，Python 差异 ['controller.arm._start_qpos', 'controller.arm._target_qpos', 'controller.gripper._start_qpos', 'controller.gripper._target_qpos', 'env._elapsed_steps']，RNG 一致=True
- perturb：368 帧，物理不一致 141，渲染不一致 141；首个物理不一致 {"frame_id": 227, "control_step": 113, "keys": ["gt.selected_bins", "gt.spawned_bins", "gt.tcp_position", "state_sha256"]}
- F0 无渲染影子：不可运行（`IndexError: too many indices for tensor of dimension 2`）
- 后端：{'sim_backend': 'physx_cpu', 'render_backend': 'sapien_cuda', 'gpu_sim_enabled': False}
