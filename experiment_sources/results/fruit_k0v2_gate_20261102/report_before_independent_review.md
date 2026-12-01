阶段3完成：G1通过，按§4.3汇报后等待确认。
专家为canonical_v3.1_20261102；400条干净+DART全部重新生成，observe30帧只作历史。
K0沿用旧训练配方12000步，T1通过；只改变数据、归一化统计和8卡布局。
G1整任务成功41/80，首颗入篮61/80，腕偏离0/80。
平台已在G1前冻结：A0+30步固定保持，保持计入1300步总预算。

## 做了什么

按§11.5选择专家，按§11.6重新生成干净train0–99与DART100–199各双任务；OU噪声σ=.04rad、τ=10步，reach/pull/carry全幅、approach半幅、其他阶段关闭。标签仍为干净专家目标。所有帧保留，前30帧历史，不对release/done去监督。训练构建使用原官方处理器，重新计算归一化统计。

来源：/media/fulei/fuleivla/ecm_vla/runs/fruit_k0v2_lowlevel_rescue_20261102/plan.json、protocol.json、gate_t1_k0.json；训练与日志保留在/media/fulei/fuleivla/ecm_vla/runs/fruit_k0v2_lowlevel_rescue_20261102。

## G1指标

| 范围 | 成功 | 首颗入篮 | 腕偏离 | 工程错误 |
|---|---:|---:|---:|---:|
| 合计 | 41/80 | 61/80 | 0/80 | 0/80 |
| FruitCount | 29/40 | 37/40 | 0/40 | 0/40 |
| FruitOccludedRipe | 12/40 | 24/40 | 0/40 | 0/40 |

门槛判定：{'overall_success': True, 'each_task_success': True, 'first_target_in_basket': True, 'wrist_deviation': True, 'engineering_errors': True}。全部§5及§9.5指标、分任务分母、偏离起始上下文及逐关节clip见summary.json/G1和analysis/G1。

## 开发集、包络v2与参考检查

包络决定：{'guard': 'v2', 'expert_clip_validation': {'clipped_steps': 626, 'all_steps': 164639, 'fraction': 0.003802258274163473, 'projection_steps': 55, 'passed': True}, 'guard_memory_audits_passed': True, 'fixed_before_G1_utc': '2026-11-03T02:15:35.220200+00:00', 'rule': 'expert clip<.5%, first basket no lower, wrist deviation strictly lower; no engineering/memory errors', 'dev_comparison': {'A0': {'success': {'numerator': 16, 'denominator': 40, 'fraction': 0.4}, 'first_target_in_basket': {'numerator': 29, 'denominator': 40, 'fraction': 0.725}, 'wrist_deviation_executed': {'numerator': 5, 'denominator': 40, 'fraction': 0.125}, 'engineering_error': {'numerator': 0, 'denominator': 40, 'fraction': 0.0}}, 'v2': {'success': {'numerator': 15, 'denominator': 40, 'fraction': 0.375}, 'first_target_in_basket': {'numerator': 29, 'denominator': 40, 'fraction': 0.725}, 'wrist_deviation_executed': {'numerator': 0, 'denominator': 40, 'fraction': 0.0}, 'engineering_error': {'numerator': 0, 'denominator': 40, 'fraction': 0.0}}}, 'dev_summary_sha256': {'A0': '22dd655af8b135aa05e58e03c5c798ebd2eef27b86bd0e053872c3f6d34ad63d', 'v2': '7c3f817148bbd5a17ace0c28352154997c1b09d1a4733b9c84587001623a7920'}, 'note': 'Total-task success is reported but is not an additional guard-adoption criterion.'}。

dev200–219的全部指标与不超过60步离家参考、放下后冻结对照均在summary.json/dev及D1_A0_comparison。包络采用仅在专家裁剪率<.5%、首颗入篮不降低且腕偏离更低时；否则保持off，非阻塞。G1之前固定该选择，G1只使用dev220–259、模型种子7一次，不用val。

## 选定专家新数据的3×2失败位置分布

| 数据/任务/格子 | 目标尝试数 | 失败数 |
|---|---:|---:|
| clean/count/left/upper | 75 | 1 |
| clean/count/left/lower | 77 | 0 |
| clean/count/middle/upper | 62 | 0 |
| clean/count/middle/lower | 53 | 1 |
| clean/count/right/upper | 11 | 0 |
| clean/count/right/lower | 16 | 0 |
| clean/occluded_ripe/left/upper | 41 | 0 |
| clean/occluded_ripe/left/lower | 41 | 0 |
| clean/occluded_ripe/middle/upper | 43 | 0 |
| clean/occluded_ripe/middle/lower | 53 | 0 |
| clean/occluded_ripe/right/upper | 38 | 0 |
| clean/occluded_ripe/right/lower | 38 | 0 |
| DART/count/left/upper | 130 | 26 |
| DART/count/left/lower | 124 | 17 |
| DART/count/middle/upper | 96 | 14 |
| DART/count/middle/lower | 74 | 11 |
| DART/count/right/upper | 10 | 2 |
| DART/count/right/lower | 16 | 3 |
| DART/occluded_ripe/left/upper | 38 | 4 |
| DART/occluded_ripe/left/lower | 68 | 15 |
| DART/occluded_ripe/middle/upper | 69 | 8 |
| DART/occluded_ripe/middle/lower | 60 | 7 |
| DART/occluded_ripe/right/upper | 39 | 4 |
| DART/occluded_ripe/right/lower | 54 | 3 |

分母为实际reach规划目标尝试，失败归于导致整回合失败的目标；位置是布局中的初始xyz，具体边界和逐条失败源见summary.json/training_data_failure_coverage。

## 决策与下一步

G1结果已交付，按§4.3等待用户确认；通过后拟进入阶段5，未通过拟进入阶段4。本流程没有自动启动后续阶段。

分析器物理前缀对齐修复及原始日志未改动的哈希证据见physical_prefix_fix/validation.json；训练和开发集物理回放均复用原产物。
