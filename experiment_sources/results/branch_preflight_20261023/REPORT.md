# 仿真分支复现测试结果（Teacher Oracle 第 1 步）

状态：正式运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/branch_replay_preflight_protocol_20261023.md`；生成于 2026-10-23T15:24:08.293053+00:00。

结论：第 1 步通过。推荐分支方法：R。

| episode | G0a 物理 | G0b 渲染 | G0c 跨进程 | R | F | S | 扰动对照 | 少一步对照 | S 对照 | 空 fork 安全 | F0 无渲染 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BinFill_ep05_seed7 | 是 | 是 | 是 | 是 | 否 | 否 | 是 | 是 | 是 | 是 | 否 |
| BinFill_ep02_seed7 | 是 | 是 | 是 | 是 | 否 | 否 | 是 | 是 | 是 | 是 | 否 |
| VideoUnmaskSwap_ep16_seed7 | 是 | 是 | 是 | 是 | 否 | 否 | 是 | 是 | 是 | 是 | 否 |
| VideoUnmaskSwap_ep03_seed7 | 是 | 是 | 是 | 是 | 否 | 否 | 是 | 是 | 是 | 是 | 否 |

各方法的分项检查（全部 episode 都为“是”才算该方法通过）：

| episode | R_start_equal | R_load_deterministic | R_fresh_process_equal | F_parent_unchanged | F_child_start_equal | F_load_deterministic | F_agrees_with_R | S_L0_restored | S_L0_replay_equal | S_L1_restored | S_L1_replay_equal | G0c_render |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BinFill_ep05_seed7 | 是 | 是 | 是 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 是 |
| BinFill_ep02_seed7 | 是 | 是 | 是 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 是 |
| VideoUnmaskSwap_ep16_seed7 | 是 | 是 | 是 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 是 |
| VideoUnmaskSwap_ep03_seed7 | 是 | 是 | 是 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 是 |

## 细节

### BinFill_ep05_seed7
- g0_A：702 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- g0_B：702 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- f：1 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`TypeError: 'NoneType' object is not subscriptable`
  - fork 2 次，状态 ['error']，单次最长 1.29 秒
  - 首个子进程异常：`TypeError: 'NoneType' object is not subscriptable`
- f_l0：702 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - fork 44 次，状态 ['ok']，单次最长 0.062 秒
- s_L0：702 帧，物理不一致 701，渲染不一致 616；首个物理不一致 {"frame_id": 1, "control_step": 1, "keys": ["gt.all_cubes", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_L1：702 帧，物理不一致 701，渲染不一致 622；首个物理不一致 {"frame_id": 1, "control_step": 1, "keys": ["gt.all_cubes", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_nopy：702 帧，物理不一致 685，渲染不一致 432；首个物理不一致 {"frame_id": 17, "control_step": 17, "keys": ["gt.all_cubes", "gt.elapsed_steps", "state_sha256"]}
  - 首个未完全恢复的分支点 t=16：sim 差异 ['articulations/panda_wristcam']，Python 差异 ['controller.arm._start_qpos', 'controller.arm._target_qpos', 'controller.gripper._start_qpos', 'controller.gripper._target_qpos', 'env._elapsed_steps']，RNG 一致=True
- perturb：702 帧，物理不一致 413，渲染不一致 247；首个物理不一致 {"frame_id": 289, "control_step": 289, "keys": ["gt.all_cubes", "gt.tcp_position", "state_sha256"]}
- F0 无渲染影子：不可运行（`IndexError: too many indices for tensor of dimension 2`）
- 后端：{'sim_backend': 'physx_cpu', 'render_backend': 'sapien_cuda', 'gpu_sim_enabled': False}

### BinFill_ep02_seed7
- g0_A：835 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- g0_B：835 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- f：1 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`TypeError: 'NoneType' object is not subscriptable`
  - fork 2 次，状态 ['error']，单次最长 1.056 秒
  - 首个子进程异常：`TypeError: 'NoneType' object is not subscriptable`
- f_l0：835 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - fork 53 次，状态 ['ok']，单次最长 0.066 秒
- s_L0：835 帧，物理不一致 834，渲染不一致 742；首个物理不一致 {"frame_id": 1, "control_step": 1, "keys": ["gt.all_cubes", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_L1：835 帧，物理不一致 834，渲染不一致 742；首个物理不一致 {"frame_id": 1, "control_step": 1, "keys": ["gt.all_cubes", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_nopy：835 帧，物理不一致 818，渲染不一致 553；首个物理不一致 {"frame_id": 17, "control_step": 17, "keys": ["gt.all_cubes", "gt.elapsed_steps", "state_sha256"]}
  - 首个未完全恢复的分支点 t=16：sim 差异 ['articulations/panda_wristcam']，Python 差异 ['controller.arm._start_qpos', 'controller.arm._target_qpos', 'controller.gripper._start_qpos', 'controller.gripper._target_qpos', 'env._elapsed_steps']，RNG 一致=True
- perturb：835 帧，物理不一致 418，渲染不一致 242；首个物理不一致 {"frame_id": 417, "control_step": 417, "keys": ["gt.all_cubes", "gt.tcp_position", "state_sha256"]}
- F0 无渲染影子：不可运行（`IndexError: too many indices for tensor of dimension 2`）
- 后端：{'sim_backend': 'physx_cpu', 'render_backend': 'sapien_cuda', 'gpu_sim_enabled': False}

### VideoUnmaskSwap_ep16_seed7
- g0_A：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- g0_B：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- f：115 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`TypeError: 'NoneType' object is not subscriptable`
  - fork 2 次，状态 ['error']，单次最长 1.158 秒
  - 首个子进程异常：`TypeError: 'NoneType' object is not subscriptable`
- f_l0：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - fork 16 次，状态 ['ok']，单次最长 0.054 秒
- s_L0：368 帧，物理不一致 253，渲染不一致 253；首个物理不一致 {"frame_id": 115, "control_step": 1, "keys": ["gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_L1：368 帧，物理不一致 253，渲染不一致 253；首个物理不一致 {"frame_id": 115, "control_step": 1, "keys": ["gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_nopy：368 帧，物理不一致 237，渲染不一致 237；首个物理不一致 {"frame_id": 131, "control_step": 17, "keys": ["gt.elapsed_steps", "gt.selected_bins", "gt.spawned_bins", "gt.tcp_position", "state_sha256"]}
  - 首个未完全恢复的分支点 t=16：sim 差异 ['articulations/panda_wristcam']，Python 差异 ['controller.arm._start_qpos', 'controller.arm._target_qpos', 'controller.gripper._start_qpos', 'controller.gripper._target_qpos', 'env._elapsed_steps']，RNG 一致=True
- perturb：368 帧，物理不一致 73，渲染不一致 42；首个物理不一致 {"frame_id": 259, "control_step": 145, "keys": ["gt.tcp_position", "state_sha256"]}
- F0 无渲染影子：不可运行（`IndexError: too many indices for tensor of dimension 2`）
- 后端：{'sim_backend': 'physx_cpu', 'render_backend': 'sapien_cuda', 'gpu_sim_enabled': False}

### VideoUnmaskSwap_ep03_seed7
- g0_A：493 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- g0_B：493 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- f：217 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`TypeError: 'NoneType' object is not subscriptable`
  - fork 2 次，状态 ['error']，单次最长 1.059 秒
  - 首个子进程异常：`TypeError: 'NoneType' object is not subscriptable`
- f_l0：493 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - fork 18 次，状态 ['ok']，单次最长 0.051 秒
- s_L0：493 帧，物理不一致 276，渲染不一致 276；首个物理不一致 {"frame_id": 217, "control_step": 1, "keys": ["gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_L1：493 帧，物理不一致 276，渲染不一致 276；首个物理不一致 {"frame_id": 217, "control_step": 1, "keys": ["gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=0：sim 差异 ['articulations/panda_wristcam']，Python 差异 []，RNG 一致=True
- s_nopy：493 帧，物理不一致 260，渲染不一致 260；首个物理不一致 {"frame_id": 233, "control_step": 17, "keys": ["gt.elapsed_steps", "gt.selected_bins", "gt.spawned_bins", "state_sha256"]}
  - 首个未完全恢复的分支点 t=16：sim 差异 ['articulations/panda_wristcam']，Python 差异 ['controller.arm._start_qpos', 'controller.arm._target_qpos', 'controller.gripper._start_qpos', 'env._elapsed_steps', 'env._last_obs']，RNG 一致=True
- perturb：493 帧，物理不一致 91，渲染不一致 60；首个物理不一致 {"frame_id": 361, "control_step": 145, "keys": ["gt.tcp_position", "state_sha256"]}
- F0 无渲染影子：不可运行（`IndexError: too many indices for tensor of dimension 2`）
- 后端：{'sim_backend': 'physx_cpu', 'render_backend': 'sapien_cuda', 'gpu_sim_enabled': False}
