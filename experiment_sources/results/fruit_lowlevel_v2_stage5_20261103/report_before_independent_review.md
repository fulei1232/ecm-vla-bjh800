阶段5停点A已到达：K4/K8训练、有效性和dev200冒烟全部完成。
K0直接复用11999；K4/K8计划依次从79999训练12000步，沿用同一份数据、统计、种子42和8卡FSDP；实际完成见T1。
T1：K0=True；K4=True；K8=True。
有效性：K4工程错误0/40 (0.00%)、记忆审计40/40；K8工程错误0/40 (0.00%)、记忆审计40/40。
协议为未封存草案；没有访问val布局或启动正式/敏感性评测。按§12.5停点A等待用户审阅。

## 训练与T1

来源：`/media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/plan.json`、`protocol.json`、`arms/`及`gate_t1_k4.json`、`gate_t1_k8.json`。
K0来源：`/media/fulei/fuleivla/ecm_vla/runs/fruit_k0v2_lowlevel_rescue_20261102/gate_t1_k0.json`；数据/统计/源码保全摘要见`/media/fulei/fuleivla/ecm_vla/results/fruit_lowlevel_v2_stage5_20261103/plan.json`。

| 条件 | 日志区间 | 全部有限 | 首/末区间损失 | 统计匹配 |
|---|---:|---|---|---|
| K0 | 240/240 | True | 0.1543/0.0029 | True |
| K4 | 240/240 | True | 0.1543/0.0029 | True |
| K8 | 240/240 | True | 0.1543/0.0029 | True |

## 开发集有效性与性能记录

只用dev200–219、两个任务、种子7；性能只记录，不调整设置。每项完整统一指标均在配套summary.json/validity/<条件>/performance中，含合计与分任务分母。

| 条件/任务 | 成功 | 首颗入篮 | 腕偏离执行/输出 | 工程错误 |
|---|---:|---:|---|---:|
| K4/合计 | 18/40 (45.00%) | 31/40 (77.50%) | 0/40 (0.00%)/0/40 (0.00%) | 0/40 (0.00%) |
| K4/FruitCount | 13/20 (65.00%) | 18/20 (90.00%) | 0/20 (0.00%)/0/20 (0.00%) | 0/20 (0.00%) |
| K4/FruitOccludedRipe | 5/20 (25.00%) | 13/20 (65.00%) | 0/20 (0.00%)/0/20 (0.00%) | 0/20 (0.00%) |
| K8/合计 | 18/40 (45.00%) | 31/40 (77.50%) | 0/40 (0.00%)/0/40 (0.00%) | 0/40 (0.00%) |
| K8/FruitCount | 14/20 (70.00%) | 20/20 (100.00%) | 0/20 (0.00%)/0/20 (0.00%) | 0/20 (0.00%) |
| K8/FruitOccludedRipe | 4/20 (20.00%) | 11/20 (55.00%) | 0/20 (0.00%)/0/20 (0.00%) | 0/20 (0.00%) |

## 逐回合事件触发

contact为原算法近区事件；detach关键帧为原算法release，即第一次离开近区，是脱果代理。真值实际脱果另列；不把代理与物理事件混同。事件槽占比的分母为所有决策的有效帧槽，排除padding；另报告均匀帧偶然包含的事件帧。事件选择逐决策按当时可见历史重算。

| 条件/任务/布局 | contact | detach代理 | 实际脱果 | 事件槽/有效槽 | 零事件解释 |
|---|---:|---:|---:|---:|---|
| K4/FruitCount/200 | 3 | 3 | 3 | 72/416 (17.31%) | — |
| K4/FruitCount/201 | 2 | 2 | 2 | 42/384 (10.94%) | — |
| K4/FruitCount/202 | 5 | 5 | 5 | 151/752 (20.08%) | — |
| K4/FruitCount/203 | 2 | 2 | 2 | 36/272 (13.24%) | — |
| K4/FruitCount/204 | 3 | 3 | 3 | 104/544 (19.12%) | — |
| K4/FruitCount/205 | 4 | 4 | 5 | 137/736 (18.61%) | — |
| K4/FruitCount/206 | 2 | 2 | 2 | 60/464 (12.93%) | — |
| K4/FruitCount/207 | 1 | 1 | 1 | 2/80 (2.50%) | — |
| K4/FruitCount/208 | 2 | 2 | 2 | 22/224 (9.82%) | — |
| K4/FruitCount/209 | 2 | 2 | 2 | 42/304 (13.82%) | — |
| K4/FruitCount/210 | 3 | 3 | 3 | 80/464 (17.24%) | — |
| K4/FruitCount/211 | 0 | 0 | 1 | 0/80 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K4/FruitCount/212 | 5 | 5 | 5 | 142/720 (19.72%) | — |
| K4/FruitCount/213 | 2 | 2 | 2 | 71/512 (13.87%) | — |
| K4/FruitCount/214 | 2 | 2 | 3 | 38/432 (8.80%) | — |
| K4/FruitCount/215 | 2 | 2 | 2 | 44/336 (13.10%) | — |
| K4/FruitCount/216 | 5 | 5 | 5 | 121/608 (19.90%) | — |
| K4/FruitCount/217 | 4 | 4 | 4 | 106/544 (19.49%) | — |
| K4/FruitCount/218 | 2 | 2 | 2 | 51/384 (13.28%) | — |
| K4/FruitCount/219 | 3 | 3 | 4 | 100/544 (18.38%) | — |
| K4/FruitOccludedRipe/200 | 2 | 2 | 2 | 60/464 (12.93%) | — |
| K4/FruitOccludedRipe/201 | 2 | 2 | 3 | 85/496 (17.14%) | — |
| K4/FruitOccludedRipe/202 | 1 | 1 | 1 | 152/1280 (11.88%) | — |
| K4/FruitOccludedRipe/203 | 1 | 1 | 2 | 20/208 (9.62%) | — |
| K4/FruitOccludedRipe/204 | 1 | 1 | 1 | 150/1280 (11.72%) | — |
| K4/FruitOccludedRipe/205 | 1 | 1 | 2 | 130/1104 (11.78%) | — |
| K4/FruitOccludedRipe/206 | 3 | 3 | 3 | 116/592 (19.59%) | — |
| K4/FruitOccludedRipe/207 | 1 | 1 | 1 | 154/1280 (12.03%) | — |
| K4/FruitOccludedRipe/208 | 0 | 0 | 1 | 0/272 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K4/FruitOccludedRipe/209 | 2 | 2 | 3 | 125/720 (17.36%) | — |
| K4/FruitOccludedRipe/210 | 2 | 2 | 2 | 284/1280 (22.19%) | — |
| K4/FruitOccludedRipe/211 | 1 | 1 | 1 | 154/1280 (12.03%) | — |
| K4/FruitOccludedRipe/212 | 0 | 0 | 1 | 0/64 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K4/FruitOccludedRipe/213 | 0 | 0 | 1 | 0/64 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K4/FruitOccludedRipe/214 | 1 | 1 | 1 | 4/96 (4.17%) | — |
| K4/FruitOccludedRipe/215 | 2 | 2 | 2 | 56/496 (11.29%) | — |
| K4/FruitOccludedRipe/216 | 0 | 0 | 0 | 0/1280 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K4/FruitOccludedRipe/217 | 3 | 3 | 3 | 107/768 (13.93%) | — |
| K4/FruitOccludedRipe/218 | 1 | 1 | 1 | 149/1280 (11.64%) | — |
| K4/FruitOccludedRipe/219 | 2 | 2 | 2 | 62/464 (13.36%) | — |
| K8/FruitCount/200 | 3 | 3 | 3 | 78/400 (19.50%) | — |
| K8/FruitCount/201 | 3 | 3 | 3 | 87/448 (19.42%) | — |
| K8/FruitCount/202 | 5 | 5 | 5 | 223/752 (29.65%) | — |
| K8/FruitCount/203 | 2 | 2 | 2 | 71/512 (13.87%) | — |
| K8/FruitCount/204 | 3 | 3 | 3 | 72/384 (18.75%) | — |
| K8/FruitCount/205 | 4 | 4 | 4 | 480/1280 (37.50%) | — |
| K8/FruitCount/206 | 2 | 2 | 2 | 54/416 (12.98%) | — |
| K8/FruitCount/207 | 2 | 2 | 2 | 56/416 (13.46%) | — |
| K8/FruitCount/208 | 3 | 3 | 3 | 85/432 (19.68%) | — |
| K8/FruitCount/209 | 2 | 2 | 2 | 44/320 (13.75%) | — |
| K8/FruitCount/210 | 3 | 3 | 3 | 79/416 (18.99%) | — |
| K8/FruitCount/211 | 2 | 2 | 2 | 43/496 (8.67%) | — |
| K8/FruitCount/212 | 5 | 5 | 5 | 247/880 (28.07%) | — |
| K8/FruitCount/213 | 2 | 2 | 2 | 66/496 (13.31%) | — |
| K8/FruitCount/214 | 1 | 1 | 2 | 102/880 (11.59%) | — |
| K8/FruitCount/215 | 1 | 1 | 1 | 152/1280 (11.88%) | — |
| K8/FruitCount/216 | 4 | 4 | 4 | 508/1280 (39.69%) | — |
| K8/FruitCount/217 | 4 | 4 | 4 | 104/464 (22.41%) | — |
| K8/FruitCount/218 | 2 | 2 | 2 | 49/368 (13.32%) | — |
| K8/FruitCount/219 | 4 | 4 | 4 | 121/528 (22.92%) | — |
| K8/FruitOccludedRipe/200 | 1 | 1 | 2 | 26/272 (9.56%) | — |
| K8/FruitOccludedRipe/201 | 3 | 3 | 3 | 79/432 (18.29%) | — |
| K8/FruitOccludedRipe/202 | 1 | 1 | 1 | 153/1280 (11.95%) | — |
| K8/FruitOccludedRipe/203 | 2 | 2 | 2 | 42/352 (11.93%) | — |
| K8/FruitOccludedRipe/204 | 1 | 1 | 1 | 4/80 (5.00%) | — |
| K8/FruitOccludedRipe/205 | 2 | 2 | 2 | 79/592 (13.34%) | — |
| K8/FruitOccludedRipe/206 | 1 | 1 | 1 | 152/1280 (11.88%) | — |
| K8/FruitOccludedRipe/207 | 1 | 1 | 1 | 154/1280 (12.03%) | — |
| K8/FruitOccludedRipe/208 | 0 | 0 | 1 | 0/608 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K8/FruitOccludedRipe/209 | 2 | 2 | 2 | 260/1280 (20.31%) | — |
| K8/FruitOccludedRipe/210 | 3 | 3 | 3 | 174/1264 (13.77%) | — |
| K8/FruitOccludedRipe/211 | 1 | 1 | 2 | 42/384 (10.94%) | — |
| K8/FruitOccludedRipe/212 | 3 | 3 | 3 | 108/672 (16.07%) | — |
| K8/FruitOccludedRipe/213 | 1 | 1 | 1 | 4/96 (4.17%) | — |
| K8/FruitOccludedRipe/214 | 2 | 2 | 2 | 41/528 (7.77%) | — |
| K8/FruitOccludedRipe/215 | 2 | 2 | 3 | 128/640 (20.00%) | — |
| K8/FruitOccludedRipe/216 | 1 | 1 | 2 | 43/400 (10.75%) | — |
| K8/FruitOccludedRipe/217 | 0 | 0 | 1 | 0/368 (0.00%) | No distance<=0.03m event was observed before a policy decision; the policy did not reach the near region, or its first contact occurred only after the final decision. |
| K8/FruitOccludedRipe/218 | 1 | 1 | 2 | 113/992 (11.39%) | — |
| K8/FruitOccludedRipe/219 | 1 | 1 | 2 | 136/1152 (11.81%) | — |

逐决策证据：`/media/fulei/fuleivla/ecm_vla/results/fruit_lowlevel_v2_stage5_20261103/validity/<条件>/<任务>/ep<ID>/event_statistics.json`；汇总和所有零事件解释见相邻`event_summary.json`。

## 冒烟（dev200）

| 条件 | 完整回合 | 记忆审计 | 审计决策 | 工程错误 |
|---|---:|---:|---:|---:|
| K0 | 2/2 | 2/2 | 31 | 0/2 (0.00%) |
| K4 | 2/2 | 2/2 | 40 | 0/2 (0.00%) |
| K8 | 2/2 | 2/2 | 42 | 0/2 (0.00%) |

冒烟来源：`/media/fulei/fuleivla/ecm_vla/results/fruit_lowlevel_v2_stage5_20261103/smoke`；每个任务的三个条件在同一服务会话内，环境种子及模型随机数重置相同。

## 平台与模型SHA256

| 文件 | SHA256 |
|---|---|
| /media/fulei/fuleivla/ecm_vla/results/fruit_lowlevel_v2_stage5_20261103/platform_identity.json | 0aec2ee6035113edb0af802335ef384a56ff4521f47c4356318b3f929fe7f8cb |
| /media/fulei/fuleivla/ecm_vla/results/fruit_k0v2_gate_20261102/guard_v2.json | 899c15bbd9927396b68cac063ab8b72dd2ef0f654b58bc3a4a7d79efe350a092 |
| /media/fulei/fuleivla/ecm_vla/results/fruit_k0v2_gate_20261102/guard_choice.json | e7ae2ab456885d83fa5030b8065022f0b6c96e0b02b92344f8e50ff1d613466b |
| /media/fulei/fuleivla/ecm_vla/results/fruit_k0v2_gate_20261102/expert_profile.json | fc6a547c24e89a12c73765022e4365d89d310595288408142bf7f16fd190f56a |
| /media/fulei/fuleivla/ecm_vla/src/memory_management/fruit_rescue_platform.py | 62131ece3a41995f0cd3e4e05c24a549e9dc01e46a4639450bbf294fc05120f3 |
| /media/fulei/fuleivla/ecm_vla/scripts/evaluate_fruit_rescue_episode.py | cbf0cd6887ef97ed70449a24ca19645184c09cddca6eca87510c719d1caa0300 |
| /media/fulei/fuleivla/ecm_vla/scripts/evaluate_fruit_lowlevel_v2_episode.py | 57e2d5958c8e2930221614a805685dde04defa0f7cdd4ca947c12217628abd8c |
| /media/fulei/fuleivla/ecm_vla/scripts/audit_fruit_rescue_memory.py | 2b9e3f2e0e8d47669e73934fc60c0d7f18fdd9a38426c803e7080b4aeb0c5a26 |
| /media/fulei/fuleivla/ecm_vla/scripts/run_fruit_diagnosis.py | a412d00e621aa65ca72c9a3131a6ddc01a610007aef9cf3c1841a7093193d585 |
| /media/fulei/fuleivla/ecm_vla/scripts/serve_teacher_policy.py | 6d2043b30b3ce5775eef598867dc4bb6fe267e4a0feb97e120bfb6490b305f07 |
| /media/fulei/fuleivla/ecm_vla/src/memory_management/fruit_eval.py | d567b0ec5cc8dd778600c23ed45d3b8ee59616ad5cdbee6c8383297836d886d8 |
| /media/fulei/fuleivla/ecm_vla/src/memory_management/fruit_distance.py | df4af894320d411089ab405e9208156e6e089a51b8a56337a3c24f6ba264d592 |
| /media/fulei/fuleivla/ecm_vla/src/memory_management/event_keyframes.py | d554086f2112a3c443879f4e81164b770e941fa78d8439af7b2a280080c76161 |
| /media/fulei/fuleivla/ecm_vla/src/memory_management/validation/teacher_oracle.py | 5d935f63ccefb06b1bd9be30220806c49621d5f3ce480f1f4af7a9112b881f8a |
| /media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning/examples/robomme/eval.py | ae6b2d4f451476113c95e5356e75271b8a1db3f3c65b5b0f5a082b200acee349 |
| /media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning/examples/robomme/subgoal_predictor.py | ad982b1434d10558fce1f8acf0a9825ed38bb178dc68693584c0697e323e0ae3 |
| /media/fulei/fuleivla/acm_vla/vendor/robomme_policy_learning/scripts/serve_policy.py | 8174f5ba7dd8a0e84c0ad39315ec6617c1f30a1911b154c590f5d486a620163f |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_k0v2_lowlevel_rescue_20261102/ckpt/mme_vla_suite/k0/11999/params/manifest.ocdbt | ab4732b24bc9085c1772fa715d7181f30cf5d25618d4eb67325071b25324b24c |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_k0v2_lowlevel_rescue_20261102/ckpt/mme_vla_suite/k0/11999/assets/robomme/norm_stats.json | 6da229fba3c9c2564ddacdc2f7093cb69c672a0ddd651cb6b18665ec57e08568 |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_k0v2_lowlevel_rescue_20261102/ckpt/mme_vla_suite/k0/11999/_CHECKPOINT_METADATA | cc3fdb97b6a3e33e787177d27ee8252d5e19c50a703f2bb37a61bc5e2f5c5ce8 |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/ckpt/mme_vla_suite/k4/11999/params/manifest.ocdbt | a8e10c40048026939b558d0250d57b04711f003737f119c2bcdd5a7e08e68aef |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/ckpt/mme_vla_suite/k4/11999/assets/robomme/norm_stats.json | 6da229fba3c9c2564ddacdc2f7093cb69c672a0ddd651cb6b18665ec57e08568 |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/ckpt/mme_vla_suite/k4/11999/_CHECKPOINT_METADATA | c2aad80e3062d9697cf11ca0eaf92d39f5e464cccf471650cb700f43a98b7978 |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/ckpt/mme_vla_suite/k8/11999/params/manifest.ocdbt | c9ea8c0808a312c69698086e9c7a1c23de996a27086757e8d2fbfb6da5a3f258 |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/ckpt/mme_vla_suite/k8/11999/assets/robomme/norm_stats.json | 6da229fba3c9c2564ddacdc2f7093cb69c672a0ddd651cb6b18665ec57e08568 |
| /media/fulei/fuleivla/ecm_vla/runs/fruit_lowlevel_v2_k4k8_20261103/ckpt/mme_vla_suite/k8/11999/_CHECKPOINT_METADATA | ee33b1a83ba05cec2b4df1038fdc8ae1e37e42086f8479fdca60d6fcfaf2cf7f |

## 决策与下一步

按§12.5到达停点A，交付T1、有效性、冒烟及协议草案；等待用户审阅后再封存。
协议：`/media/fulei/fuleivla/ecm_vla/reports/fruit_lowlevel_v2_protocol_20261103.md`；目前未封存。主检验4项Holm、布局聚类bootstrap10000次、失败分类和不开包络敏感性分析均已预定义。

当前未执行val100–149；未启动正式900条或敏感性300条评测，未写入论文。
