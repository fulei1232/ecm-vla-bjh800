# 仿真分支复现测试结果（Teacher Oracle 第 1 步）

状态：冒烟（非正式）运行；协议 `/media/fulei/fuleivla/ecm_vla/reports/branch_replay_preflight_protocol_20261023.md`；生成于 2026-10-23T15:07:13.792947+00:00。

结论：第 1 步通过。推荐分支方法：R。

| episode | G0a 物理 | G0b 渲染 | G0c 跨进程 | R | F | S | 扰动对照 | 少一步对照 | S 对照 | F0 无渲染 |
|---|---|---|---|---|---|---|---|---|---|---|
| VideoUnmaskSwap_ep16_seed7 | 是 | 是 | 是 | 是 | 否 | 否 | 是 | 是 | 否 | 否 |

各方法的分项检查（全部 episode 都为“是”才算该方法通过）：

| episode | R_start_equal | R_load_deterministic | R_fresh_process_equal | F_parent_unchanged | F_child_start_equal | F_load_deterministic | F_agrees_with_R | S_L0_restored | S_L0_replay_equal | S_L1_restored | S_L1_replay_equal | G0c_render |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VideoUnmaskSwap_ep16_seed7 | 是 | 是 | 是 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 否 | 是 |

## 细节

### VideoUnmaskSwap_ep16_seed7
- 未完成的 job：f
- g0_A：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- g0_B：368 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
- s_L0：115 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 2 dimensions. The detected shape was (1, 5) + inhomogeneous part.`
- s_L1：115 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 2 dimensions. The detected shape was (1, 5) + inhomogeneous part.`
- s_nopy：227 帧，物理不一致 0，渲染不一致 0；首个物理不一致 null
  - 异常：`ValueError: setting an array element with a sequence. The requested array has an inhomogeneous shape after 2 dimensions. The detected shape was (1, 5) + inhomogeneous part.`
- perturb：368 帧，物理不一致 141，渲染不一致 141；首个物理不一致 {"frame_id": 227, "control_step": 113, "keys": ["gt.selected_bins", "gt.spawned_bins", "gt.tcp_position", "state_sha256"]}
- F0 无渲染影子：不可运行（`IndexError: too many indices for tensor of dimension 2`）
- job f 失败（exit=-6）：`  what():  vk::Device::waitIdle: ErrorDeviceLost`
