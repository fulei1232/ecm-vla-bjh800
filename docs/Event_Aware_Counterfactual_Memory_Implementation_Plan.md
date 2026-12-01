# Event-Aware and Counterfactual Value-Guided Memory Management for Long-Horizon VLA Policies

**中文名称：面向长时序 VLA 策略的事件感知与反事实价值引导记忆管理**  
**文档性质：实施设计 v1.1 / 面向编码 AI 的工程规范与实验协议**  
**日期：2026-10-22（v1.0：2026-10-21）**  
**当前进度（2026-10-23）：V-A 正式闭环 1260/1260 场完成，有效性及选帧审计通过，C3/C4 在预注册 ±12pp 界限内等价，无需追加 seed；V-B 正式 111/111 边界验收通过，k=1 满足四任务 P2/P3。联合决策为 Go。Milestone 1 有界组件、FIFO/随机与实例级策略接入已实现，CPU 检查通过；真实 checkpoint 动作回归及6场GPU闭环待执行，尚不能标记M1整体验收通过。尚未证明成功率提升。**

> **v1.1 变更摘要**
>
> 1. 新增 §0A 前置验证 Milestone V：V-A 平衡选帧闭环对照、V-B 反事实 teacher 信噪比与正收益可实现性。二者先于 Milestone 1 执行；通过前不开发价值预测器和完整记忆管理器。V-A 区分"非劣""等价""未能判定"三种表述；V-B 的正收益用交叉拟合判定（§0A.4、§0A.6）。
> 2. 不预先认定"选择器锁定"存在或不存在。ACM-VLA 的 D2–D4 闭环受 `fill()` 删除近期上下文的混杂，不作为证据；策略适配改为由 §0A.6 决策表触发的条件阶段。
> 3. 统一记忆分区：受保护锚点 + 受保护近期窗口（FrameSamp 均匀采样结果中最后 4 个槽位）+ 可替换历史槽；含演示视频的任务记录演示/执行阶段槽数（§0A.2、§6.1）。
> 4. Teacher 的未来评估改为"冻结历史槽 + 同步刷新近期窗口"，未来窗口改为带有效性 mask 的折扣损失（§7.2–§7.4）。
> 5. 记忆库在第 31 帧之后始终满载，有效帧数与 FrameSamp 一致；新增 4/8/16/32 槽预算消融与补充基线（§6.1、§16）。
> 6. 前置验证与超参选择只使用 `val` split，`test` split 只用于最终结果（§16.2、§17）。
> 7. Teacher 一律以专家示范动作为目标，loss 只计真实的 8 个动作维度；利用 modulation 模式下前缀不含记忆这一事实复用前缀 KV cache，使 27 个历史槽的穷举标注可承受（§7.5、§8.2、§13.1）。

> **本文件的目的**：在不重新设计已复现的动作生成架构的前提下，给出可直接施工、可测试、可逐步验收的事件候选生成、固定预算持久记忆、反事实标签生成、价值预测器训练、线上策略接入及消融实验方案。除非明确标明“原代码/论文参数”，本文列出的数值均为**建议初值**，不是原论文的实验结论；必须经数据诊断及验证集校准。当前用户仓库的具体改动未知，编码 AI 应先审查实际仓库再按下述接口适配，不能盲目覆盖已经复现的代码。

---

## 0. 总体结论：固定以下设计，不再并行探索多套主方案

### 0.1 采用的主线

1. **完全保留现有 MME-VLA 主干**：SigLIP / PaliGemma、Action Expert、Memory-as-Modulator 和原生 Flow Matching 目标不改；以已验证 checkpoint 作为起点。
2. **将历史读取分成两种运行模式**：`baseline_framesamp` 保留原始全历史均匀重采样；`managed_memory` 使用新建的固定预算持久记忆。二者共用下游 `static_*` 张量格式与同一策略权重。
3. **混合候选**：以每隔固定步长产生周期候选作底座；事件候选第一版严格采用**KEMO 式运动减速显著性 → 因果峰值确认 → 冻结视觉编码器余弦去重**。接触、滑移、夹爪和任务阶段信号列为后续可开关的增强项，v1 不把传感器假设写死。
4. **事件只提议、不直接入库**。所有普通候选需经过价值管理器，防止“视觉变化大 = 记忆高价值”的错误前提。
5. **反事实标签使用相同未来示范片段、相同策略参数、相同 Flow Matching 随机数，对照相同预算的替换前后动作预测损失**。这是离线预测效用监督，不是闭环因果回报。
6. **预测“候选 × 被替换槽位”的条件增益**。主输出为带有效性 mask 的折扣未来收益，逐偏移辅助头可选（v1.0 的短/中/长三窗口超出多数任务的轨迹长度，见 §7.3）；结合轻量覆盖损失和冗余惩罚决定 `replace / reject`。记忆库在第 31 帧之后始终满载，不再有 insert 决策（§6.1）。
7. **模型部署阶段绝不计算未来损失或跑 K 个 VLA 替换评估**；部署只运行事件检测、候选编码、轻量价值预测器、决策与记忆打包。
8. **先完成 §0A 的两个前置验证，再做可运行闭环管线和价值预测器训练**。Memory-as-Modulator 的适配只在 §0A.6 决策表或 Milestone 6 的结果要求时进行，不预设为必经阶段。前一阶段未达验收门槛，不进入下一阶段。

### 0.2 非目标（第一版不做）

- 不增加独立在线 VLM、任务分解器、触觉大模型、独立视觉重建目标或奖励模型。
- 不重写 `π₀.₅` 动作采样器、不替换 Memory-as-Modulator 为 KEMO 的门控融合。
- 不引入任意长度记忆、可变 token 数的比较、不让未来观测进入在线 predictor。
- 不在第一版实现多帧事件包、事件前后多图捆绑、可学习事件检测器、在线强化学习或基于真实回报的 Q-learning。
- 不把“缓存所有历史特征但只给策略 512 token”称为严格有界记忆；必须分别报告策略 token 预算与后台缓存开销。

### 0.3 一张文字级数据流图

```mermaid
flowchart LR
  O[当前观测 o_d / 语言 l / 状态 s_d] --> V[冻结 VLA + Memory-as-Modulator]
  M[固定预算记忆 M_d] --> V
  V --> A[动作块 A_d]
  A --> E[环境执行与新观测流]
  E --> B[短期事件缓冲]
  B --> P[周期候选]
  B --> K[KEMO 式事件候选]
  P --> C[合并/去重/编码]
  K --> C
  C --> Q[折扣未来价值预测器]
  M --> Q
  Q --> S[覆盖 + 冗余 + 阈值]
  S --> U[插入 / 替换 / 拒绝]
  U --> N[下次决策记忆 M_d+1]
  N -.下一步.-> V
```

离线另一路为 `示范轨迹 → 合法时刻的 M_d 与 c → 等容量干预 → 冻结 VLA 的未来动作损失（冻结历史槽、同步刷新近期窗口）→ 折扣未来收益标签 → 轻量 predictor 监督训练`。**该路在在线推理中不存在。**

---

## 0A. 前置验证 Milestone V（v1.1 新增，先于 Milestone 1 执行）

### 0A.1 为什么先做

本计划依赖两个尚未验证的前提：

- **P1**：在不破坏近期覆盖和阶段覆盖的前提下，冻结策略能在非均匀记忆上正常工作。
- **P2**：冻结策略的专家动作预测损失能稳定区分不同记忆替换的价值。
- **P3（正收益可实现性）**：在固定预算下，确实存在能降低专家动作预测损失的替换，而且能在独立样本上复现。

P2 只说明 teacher 能稳定判断哪些替换"更差"。只有 P3 也成立，研究才能从"记忆敏感性分析"走向"主动提高记忆质量的学习型管理器"。因此 P3 是与 P2 并列的核心验收条件，不是附带指标。

ACM-VLA（`/media/fulei/fuleivla/acm_vla`）的旧结果不能回答 P1，原因有三：

- D2–D4 闭环使用的 `fill()` 先保留证据，再按升序取均匀帧，预算用尽时挤掉的是最近的均匀帧。实际选帧日志中，被挤掉的帧有 87%–100% 正好是当前帧之前最近的均匀帧；VideoUnmaskSwap 的 D4 中，当前帧到上一张记忆帧的间隔中位数从 16 帧变为 142 帧。
- D0 只跑了一次，且没有与干预同批。D2 在 PatternLock 上每次决策的输入都与 D0 逐帧相同，成功数却是 9/20 对 11–12/20，即每个任务 20 场中 2–3 场的差异只是运行噪声。
- 冻结反事实实验以模型自身的 D0 动作为目标，任何记忆改动都会使 loss 变大。

因此，选择器锁定既不能认定存在，也不能认定不存在。V-A 回答 P1，V-B 回答 P2 和 P3，二者可以并行。两者都给出结论之前，不开发价值预测器和完整记忆管理器；策略适配只在 §0A.6 决策表要求时进行。

### 0A.2 共同约定

- **数据划分**：两项实验都只用 `val` split（每任务 50 个 episode 配置），`test` split 留给最终论文结果，不参与任何设计选择。ACM 的 M2/M3/M4 已多次使用 test ID 0–19，这些旧结果此后不再用于调参。
- **模型与预算**：checkpoint79999（`perceptual-framesamp-modul`），512 token、32 槽、每帧 16 token、单视角 front；action horizon 20，每次执行 16 步。
- **任务**：主任务为 BinFill、VideoUnmaskSwap、PatternLock。PickHighlight 为可选第 4 任务（M4 中每次只替换 1 帧，信息量低）。
- **记忆分区**（两项实验与后续记忆库统一使用）：对任一决策时刻的 D0 索引 `U = even_sampling_indices(F, 32)`，分为三部分。
  - 锚点 `A = {U[0]}`：受保护。
  - 近期窗口 `R = U[-4:]`：受保护，含当前帧 `F`。它保护的是 FrameSamp 均匀采样结果中最近的 4 个槽位，不是最近 4 张连续原始帧。ACM 的 `balanced_fill` 已按这个语义保护 `uniform[0]` 和 `uniform[-4:]`。
  - 历史槽 `H = U[1:-4]`：27 槽，可替换。
  - `F < 32` 时 D0 已包含全部历史帧，不存在替换问题，两项实验都跳过这类决策。
- **阶段记账**：对含演示视频的任务（`exec_start_idx > 0`），每次决策记录三项：D0 的演示槽数与执行槽数、干预记忆的演示槽数与执行槽数、被删除 D0 帧所属的阶段。
- **工程纪律**：沿用 ACM 的哈希与因果审计。只在同进程、同一编译函数内要求逐位一致；跨进程差异只报告，不设为门槛（ACM 曾因 autotune 内核差异在跨进程逐位一致上卡住多日）。

### 0A.3 实验 V-A：平衡选帧闭环对照

**目的**：分别回答三个问题。

- Q1：近期历史被删除是否造成退化。
- Q2：事件内容是否比随机内容更有价值。
- Q3：非均匀记忆本身是否引起策略分布适配问题。

**条件**：每次决策都在服务端选帧，再经官方 `prepare_frame_sampling` 打包；接入方式沿用 ACM 的 `PolicyLogger.select`（替换 `mem_buffer.get_frame_sampling_indices`）。

| 条件 | 选帧规则 | 用途 |
|---|---|---|
| D0a | 官方 FrameSamp | 基线 |
| D0b | 官方 FrameSamp，与 D0a 同 seed、同 ID 再跑一份 | 配对结构下的 A/A 对照，测量记忆完全相同时的差异 |
| D4L | Oracle 证据 pin + 旧 `fill()` | 复现旧混杂 |
| D4B | 同一组 pin + 分阶段平衡填充（保护 A 与 R） | 主干预 |
| RNDB | 删除与 D4B 完全相同的 D0 帧，新增帧换成时间邻近的非证据随机帧 | 槽位严格匹配的内容对照 |
| RNDC | 与 RNDB 相同的随机帧，但删除集合由 `phase_balanced_fill` 重新计算 | 覆盖匹配的内容对照（主 C2） |
| JITB | D0 每个历史槽在 ±⌊s/2⌋ 帧内随机抖动，A 与 R 不动，不加证据 | 几乎不丢信息的非均匀分布对照 |

**pin 规则**

- 每个必要证据组取 1 张代表帧：采用 Oracle-v2 视觉充分标准，即现有 `representative()`（取 `support_clip` 的中点），事件与保留两类都取。这与本计划的单帧候选一致，并避免连续片段带来的密度问题。
- pin 数不设固定上限，只受分阶段槽数约束（见下文 `phase_balanced_fill` 第 3 步）。按 M4 的 D4 日志，每次决策的去重代表帧数如下：
  - BinFill ≤ 6；
  - PickHighlight ≤ 1；
  - VideoUnmaskSwap ≤ 10，其中 55% 的决策 > 8；
  - PatternLock ≤ 18，其中 85% 的决策 > 8。
  
  因此 v1.1 初稿中"最多 8 个 pin"的上限会让 VUS 与 PatternLock 的大多数决策回退为 D0，已废弃。
- 若某次决策的 pin 加保护槽超出可用槽位，借槽后仍放不下，则该决策回退为 D0，并记录 `pin_overflow`。D4L、D4B、RNDB 与 RNDC 使用同一判定。
- 每任务报告 pin 数和实际替换数（不在 D0 中的 pin 数）的分布。
- pin 只依赖已发生的帧，首次出现后在后续决策中保持不变。

**D4B 的分阶段平衡填充**（新函数 `phase_balanced_fill`，在 ACM `balanced_fill` 的基础上扩展）

1. 按 `exec_start_idx` 把 D0 帧和 pin 分到演示段与执行段。每段的槽数固定为 D0 在该段的槽数。
2. 每段内必须保留该段的 pin 和落在该段的 A/R 槽。在剩余的 D0 帧中沿用 `balanced_fill` 的两阶段动态规划：先最小化最大间隔，再最小化相对 D0 的平方位移。
3. 若某段的 pin 与保护槽超过该段槽数，允许向另一段借槽，并记录 `phase_borrow`。借槽后仍不够，则按 `pin_overflow` 处理。按 M3 回放审计，VideoUnmaskSwap 约 20% 的满记忆决策需要借槽（演示段 pin 多于 D0 演示槽数），其余三任务为 0，所以阶段守恒的检查必须排除借槽决策，并单独报告借槽率。
4. 这样插入事件候选时，不会挤掉另一阶段的帧。旧 D4 在 VideoUnmaskSwap 和 PatternLock 上执行阶段帧数分别从 19 降到 12、从 10 降到 3，正是缺少这条约束造成的。

**RNDB 的随机替换**

- **删除集合**：每次决策直接复制 D4B 在该决策删除的 D0 帧集合，保证被替换槽位的数量、位置和保护规则完全一致。
- **新增帧**：每个 pin `p` 对应一个随机帧 `r(p)`，要求同时满足：
  - 与 `p` 属于同一阶段；
  - 不在当前 D0 集合中，也不与本次其他新增帧重合；
  - 不落在任务 GT 证据窗口 ±4 帧内；
  - 时间上尽量靠近 `p`：记合法帧到 `p` 的最小距离为 `d_min`，在距离不超过 `d_min + max(2, ⌊s/2⌋)` 的合法帧中均匀抽取。
  
  初稿使用"同一时间分箱（每阶段 8 箱）"。实现后的回放审计显示，分箱宽度远大于 FrameSamp 步长，随机帧离 pin 太远，覆盖明显变差，所以改为就近规则。改后仍有 57–79% 的随机帧与 pin 同箱，记录为 `same_time_bin_now`。
- **持久性**：`r(p)` 在 `p` 首次出现时抽取，种子为 `hash(task, episode, annotation_group_id, model_seed)`，此后保持不变。随机帧与 pin 一样持久，避免逐决策闪烁带来额外差异。
- **碰撞处理**：若 `r(p)` 在某次决策与 D0 帧重合，该决策按同一规则临时重抽，并记录 `rnd_collision_redraw`。
- **放宽规则**：若排除证据窗口后同阶段没有可用帧，就放宽为只排除 `p` 本身 ±2 帧，并记录 `evidence_overlap=true`；分析时按是否重叠分层报告。

**RNDB 与 RNDC：槽位匹配和覆盖匹配不能同时满足**

D4B 删除的正是 pin 附近、被 pin 覆盖掉的 D0 帧。随机帧必须避开证据窗口，于是离开了 pin 的位置。若删除集合仍与 D4B 完全相同，pin 原来所在的区域就会出现空洞。M3 回放审计（test split，只用于刻画干预，不作结论）的每次决策最大间隔中位数如下：

| 任务 | D4B | RNDB（删除集合同 D4B） | RNDC（重新平衡） |
|---|---|---|---|
| BinFill | 12 | 22 | 13 |
| VideoUnmaskSwap | 13 | 22 | 13 |
| PatternLock | 7 | 9 | 7 |
| PickHighlight | 9 | 12 | 9 |

RNDB 的最大间隔是 D4B 的 1.3–1.8 倍，D4B − RNDB 因此同时包含"内容"和"覆盖"两种差异，正是旧 D4L 那类混杂。所以增加 RNDC：

- 随机帧与 RNDB 完全相同（同一持久抽样）；
- 把随机帧当作 pin，交给同一个 `phase_balanced_fill` 计算删除集合；
- 替换数与 D4B 严格相等，覆盖与 D4B 匹配，但删除位置不同（与 D4B 删除集合的 Jaccard 中位数为 0.2–0.33）。

主 C2 使用 RNDC，RNDB 作为次要对比 C2e 保留；RNDC − RNDB 单独报告覆盖本身的效应。

**C2 的任务适用范围**：PatternLock 的证据组覆盖整个演示段，所有随机帧都与证据重叠（`evidence_overlap` = 100%），C2 在该任务上只比较"代表帧与同段相邻帧"，不能解释为"事件与随机"。C2 的合并估计因此只用 BinFill 与 VideoUnmaskSwap，证据重叠率均为 0；PatternLock 单列报告。

**JITB 的抖动**

- 对 `H` 中每个 D0 帧 `u_i`，改用 `u_i + δ_i`。`δ_i` 在 `[-⌊s/2⌋, ⌊s/2⌋]` 内均匀取整数，`s = F/31`。
- 抖动后的帧要求同阶段、严格递增，且不与 A/R 冲突；冲突时取最近的合法帧。种子为 `hash(task, episode, decision, slot, model_seed)`。
- JITB 的覆盖率与 D0 几乎相同（最大间隔不超过 2s），只破坏规则间隔，用来检测"非均匀本身"是否伤害冻结策略。RNDB 与 D0 之差同时包含删除槽位的信息损失和分布变化，回答不了 Q3，所以需要 JITB 单独回答。

**规模与调度**

- 3 个主任务 × val ID 0–19 × model seed {7, 8, 9} × 7 个条件 = 1260 场；加入 PickHighlight 再增加 420 场。
- 每个 seed 起 2 个策略服务副本，共 6 个服务，分布在 4 张 GPU 上（服务持有记忆缓存，一个服务同一时间只能跑一场）。服务在每场 `reset()` 时把 RNG 重置为该 seed（已核对 `policy.reset()` 中的 `jax.random.key(self._seed)`），所以同一 (ID, seed) 下的不同条件共享动作采样噪声序列，构成配对。
- 所有条件同批混合排队：(task, ID, seed) 块按固定种子打乱，块内条件顺序也打乱，每个 seed 的两个副本从同一队列取任务。不复用 ACM 的旧结果。
- 运行器：`ecm_vla/scripts/run_v_a_closed_loop.py`。封存时写入 plan、各服务配置和全部代码的 SHA，恢复运行时逐项校验。

**每次决策的必记字段**（在 ACM `policy_decisions.jsonl` 的基础上增加）

`condition`、`pins`、`deleted_d0_frames`、`added_frames`、`n_demo_slots_d0`、`n_exec_slots_d0`、`n_demo_slots`、`n_exec_slots`、`max_gap`、`current_to_prev_gap`、`protected_present`、`phase_borrow`、`pin_overflow`、`evidence_overlap`、`rnd_collision_redraw`、`rnd_deleted_set_equals_d4b`；RNDC 另记 `d4b_deleted_d0_frames` 与 `deleted_jaccard_vs_d4b`。这些字段写在 `policy_decisions.jsonl` 每行的 `v_a` 键下。

**配置**：`ecm_vla/configs/memory_management/validation/v_a_closed_loop.yaml`（摘录）

```yaml
v_a:
  split: val
  tasks: [BinFill, VideoUnmaskSwap, PatternLock]   # PickHighlight 可选
  episode_ids: {start: 0, stop: 20}
  model_seeds: [7, 8, 9]
  extension_seeds: [10, 11]          # 仅用于预注册追加
  conditions: [D0a, D0b, D4L, D4B, RNDB, RNDC, JITB]
  checkpoint: perceptual-framesamp-modul/79999
  memory: {budget_tokens: 512, slots: 32, tokens_per_frame: 16, views: [front]}
  protection: {anchor_slots: 1, recent_d0_slots: 4}
  pins:
    source: oracle_v2_representative
    kinds: [event, retention]
    max_pins_per_decision: null      # 只受分阶段槽数约束
    persistent_per_group: true       # 首次充分出现时固定代表帧
    on_overflow: fallback_d0_for_decision
  phase_balance: {enabled: true, allow_borrow: true}
  rndb:
    deleted_set: copy_from_D4B
    new_frame: same_phase_nearest_legal   # d_min + max(2, s/2) 内均匀抽取
    exclude_evidence_window_frames: 4
    fallback_exclude_pin_frames: 2
    persistent_per_pin: true
  rndc:
    random_frames: same_as_RNDB
    deleted_set: phase_balanced_fill
  jitb: {max_offset: half_stride, same_phase: true}
  execution_horizon: 16
  max_steps: 1300
  schedule: {interleave: by_id_seed_block, shuffle_seed: 20261022}
  runtime: {servers_per_seed: 2, gpus: [0, 1, 2, 3], episode_wall_timeout_s: 2400}
  stats:
    bootstrap_draws: 20000
    contrasts: {C1: [D4B, D4L], C2: [D4B, RNDC], C3: [JITB, D0a], C4: [D4B, D0a]}
    secondary_contrasts: {C2e: [D4B, RNDB], COV: [RNDC, RNDB]}
    c2_pooled_tasks: [BinFill, VideoUnmaskSwap]
    aa_contrast: [D0b, D0a]
    multiplicity: holm
    margin_pp: 12                    # 非劣与等价共用
    noninferiority_ci: 0.90          # 下界 > -margin
    equivalence: tost_90ci           # 整体落在 (-margin, +margin)
    degradation_ci: 0.95             # 上界 < 0，Holm 后
    validity: {max_error_rate: 0.02, max_abs_aa_pp: 6}
```

**统计方法**

- **分析单位**：一场 (task, ID, seed, condition)。主结局为官方 success；timeout 计为失败，但单独报告 timeout 率（ACM 的 D1 中 timeout 是主要失败形式）。工程错误单列，对应的 (ID, seed) 从涉及它的对比中成对剔除。
- **主对比**（预注册）：

  | 对比 | 回答的问题 |
  |---|---|
  | C1 = D4B − D4L | Q1：近期历史删除 |
  | C2 = D4B − RNDC | Q2：事件内容的价值（覆盖匹配） |
  | C3 = JITB − D0a | Q3：非均匀本身 |
  | C4 = D4B − D0a | 综合效应 |
  | C0 = D0b − D0a | A/A 对照 |

  次要对比（不进 Holm 族）：C2e = D4B − RNDB（槽位严格匹配），COV = RNDC − RNDB（覆盖本身）。

- **估计量**：三任务等权平均的成功率差 Δ；另报每任务的 Δ。C2 与 C2e 的合并估计只用 BinFill 与 VideoUnmaskSwap（见上文"C2 的任务适用范围"）。
- **置信区间**：分层配对 bootstrap，20000 次。在任务内对 ID 有放回重采样，保留被抽中 ID 的全部 seed 与条件配对。报告 95% CI 与 90% CI。
- **次要分析**：
  - logistic GLMM `success ~ condition * task + (1|task:ID) + (1|task:ID:seed)`；
  - 子任务进度（`current_task_index` 终值 / 子任务总数）；
  - 成功场次的完成步数。
- **多重比较**：C1–C4 用 Holm 校正。
- **判定与表述**：界限 δ = 12 个百分点（三任务合并），运行前写入 `protocol.json`。下表中的"CI"均为分层配对 bootstrap 区间。"不显著低于 D0"不等于"与 D0 等价"，报告必须使用表中对应的表述。

  | 判定 | 条件 | 允许的表述 |
  |---|---|---|
  | 退化 | 95% CI 上界 < 0（Holm 校正后） | "显著低于 D0" |
  | 非劣 | 90% CI 下界 > −δ | "非劣于 D0（界限 δ）" |
  | 等价 | 90% CI 整体落在 (−δ, +δ) 内（TOST） | "与 D0 等价（界限 δ）" |
  | 未能判定 | 以上都不满足 | "未检测到差异，但不能排除 δ 以内的退化" |

  "非劣"只排除大于 δ 的退化，不能写成"等价"或"无差异"。§0A.6 的"无明显退化"要求达到非劣；"有退化"要求达到退化。
- **功效声明**：合并后每个条件 180 场，90% CI 半宽约 8–9 个百分点。只有点估计不低于约 −3 至 −4 个百分点，才可能判为非劣；等价还要求点估计在 ±3–4 个百分点以内。合并后小于约 10 个百分点、单任务小于约 18 个百分点的效应不可检测。
- **预注册追加**：若 C1–C4 中某项为"未能判定"，只对该项涉及的条件追加 seed {10, 11} 一次，此后不再追加。追加后仍未能判定的，按 §0A.6 的保守规则处理。

**有效性门槛**：任一项不满足，本轮结果判为无效，先排查原因。

1. 工程错误率 ≤ 2%。
2. C0 的 95% CI 包含 0，且 |C0| ≤ 6 个百分点。
3. 选帧审计 100% 通过：
   - 每次决策帧数 = `min(F+1, 32)`，有序、唯一、因果；
   - D4B、RNDB、RNDC、JITB 中 A 与 R 完整；
   - D4L、D4B、RNDB、RNDC 的 pin 判定相同（按各自轨迹的已发生帧计算）；
   - RNDB 的删除集合与"在 RNDB 自身轨迹上计算的 D4B 删除集合"逐决策相同，RNDC 的删除数与之相同（闭环中各条件轨迹不同，比较只能在同一轨迹内进行）；
   - D4B、RNDB、RNDC 的阶段槽数与 D0 相同（`phase_borrow` 除外）。
4. 报告各条件的选帧统计表：替换数、最大间隔、当前帧到上一张记忆帧的间隔、演示/执行槽数、证据重叠率。

**输出**：`results/V_A_<run_id>/{protocol.json, per_episode.csv, decisions/*.jsonl, selection_stats.csv, analysis.json, REPORT.md}`

**正式运行准备（2026-10-23）**：`ecm_vla/results/V_A_formal_20261023` 已封存 1260 场主计划、6 个服务配置及源码/外部依赖 SHA；实际 0 场，尚无正式结论。新增 `scripts/complete_v_a.py` 串联运行、因果选帧重放审计、统计、一次性 seed 10/11 追加和联合决策；CPU validation 35 项通过、1 项跳过。工具沙箱在创建本地 socket 时拒绝启动，需在 GPU 终端执行 `bash /media/fulei/fuleivla/ecm_vla/run_v_a_formal_20261023.sh`。准备范围、限制与日志路径见 `ecm_vla/reports/v_a_formal_readiness_20261023.md`。次要 GLMM 尚缺依赖，自动报告仅给出主 bootstrap 推断及已有次要指标。

**正式验收（2026-10-23）**：`ecm_vla/results/V_A_formal_20261023` 已完成 1260/1260 场，工程错误 0、选帧审计失败 0，C0 为 −0.56pp，95% CI [−2.78, 1.67]pp，有效性通过。C3 为 −1.67pp，90% CI [−5.00, 1.11]pp；C4 为 −3.33pp，90% CI [−6.67, −0.56]pp，均在预注册 ±12pp 界限内等价，不能解释为成功率改善。C1 为 +13.89pp，95% CI [5.56, 21.67]pp，Holm p=0.004；C2 为 −1.67pp，95% CI [−7.50, 4.17]pp，未体现事件内容高于随机内容的闭环价值。四个主对比均已判定，不触发追加 seed。结合 V-B，联合路由 `go_value_predictor`，从 Milestone 1 顺序推进。原始证据见该目录 `REPORT.md`、`analysis.json`、`JOINT_REPORT.md`。已复核封存代码/依赖/计划/服务配置 SHA、1260 唯一记录及联合决策绑定的分析/V-B SHA。次要 GLMM 尚未拟合。

### 0A.4 实验 V-B：反事实 Teacher 信噪比

**实施进度（2026-10-22）**：FP32 计算、BF16 checkpoint 恢复、`matmul_precision=highest` 配置下，G0b 已通过：同一 VideoUnmaskSwap ep00/F216 观测的 50 组随机 noise/time，最大相对误差 `2.97949e-5 < 1e-3`，真实动作维最大相对误差 `2.39364e-5`，缓存重复检查逐位一致。结果为 `ecm_vla/results/V_B_cached_loss_g0b_fp32.json`。原 BF16 计算的验证仍失败，不能将 FP32 结论推广到 BF16。完整运行与分析入口已接入 `scripts/run_v_b_teacher_probe.py`、`scripts/analyze_v_b.py`；尚需实际 GPU 单边界 smoke 和正式运行。数据预检查得到 111 个合法边界，PatternLock ep20/25/28 因不足三个合法决策而排除，51 个边界候选不足 6 个，按实际数量记录。运行说明与验证范围见 `ecm_vla/reports/v_b_fp32_readiness_20261022.md`。此记录不代表其他 G0 门槛或正式 P2/P3 已通过。

**批量路径更新（2026-10-22）**：旧 GPU smoke 在 VideoUnmaskSwap ep20/F184 的 batch=4 cached/full 检查失败（`0.002269 > 0.001`）。GPU 诊断确认 B=1 前缀广播与 B=4 前向存在数值差异；改为 B=4 编码前缀后，该观测全部 16 个 seed、4 种参考记忆的三项损失误差均为 0。runner 已接入同 batch 前缀编码，阈值不变；新协议为 `ecm_vla/results/V_B_fp32_smoke_batch4/protocol.json`，复用经校验的旧帧特征，待 GPU smoke 验证完整运行与落盘，之后再启动正式 V-B。

**Smoke 验收（2026-10-22）**：上述修复后的 GPU smoke 已完成并核对落盘：1 边界、9 变体、16 seed、144 行原始损失，identity/repeat/CRN/causal 全通过，batch cached/full 最大相对误差为 0。`formal=false`，尚无正式 P2/P3 结论。下一步使用 `ecm_vla/results/V_B_fp32_full_20261022/protocol.json` 运行四任务的 111 个合法边界，完成后自动分析；各边界仍执行正确性门。

**全量验收（2026-10-23）**：`ecm_vla/results/V_B_fp32_full_20261022` 已完成 111/111 边界、37 条示范、1,629,264 行原始损失，源码/协议/原始 shard 校验与运行正确性审计通过，已执行的 batch cached/full 检查最大误差为 0。按封存阈值，k=1、k=2 在四任务均通过 P2/P3；最小通过 k=1，V-B 结论为“稳定且存在正收益替换”。k=4 仅两任务通过，另两任务可加性不足。显著性与价值相关弱，简单启发式跨 episode CV 表现有限。详见 `ecm_vla/reports/v_b_report.md`；相对收益不是成功率提升。V-A 正式闭环尚待完成，当前未作联合 Go 决策。

**目的**：回答"冻结策略能否产生稳定、可区分、具有预测意义的记忆替换收益标签"，同时测量事件显著性与实际收益的关系。

**数据**

- **首选**：用 benchmark 内置 planner（各任务环境中的 `solve` 序列 + `RecordWrapper`）在 `val` split 上生成专家示范，每个任务 10 条，使用 val ID 20–29，与 V-A 的闭环 ID 0–19 不重叠。这些示范不在 checkpoint 的训练集中：val 与 train 的环境 seed 完全不相交（四个任务均已核对）。
  - **已验证（2026-10-22）**：生成脚本为 `ecm_vla/scripts/generate_val_demos.py`，仿照官方 `tests/_shared/dataset_generation.py`，但关闭失败恢复模式。四个任务的 val ID 0 都在首个 seed 上生成成功，字段与训练 h5 一致。
  - **注意**：`RecordWrapper` 只在 `save_video=True` 的分支里缓存时间步，必须打开该选项，否则 h5 为空。
- **备选**：HF `Yinpei/robomme_data_h5` 中的训练示范，每任务 10 条。结论必须标注"训练分布内，可能受记忆化影响"。时间允许时两种来源各做一半，比较信噪比。
- **第 1 天检查**：已通过（见上）。本地仍没有下载完整训练数据；它只在 Milestone 4 正式生产标签时需要。
- **帧特征**：按时间顺序把示范帧送入官方 `MemoryBuffer.add_buffer`，与在线评测使用同一视觉编码器、池化和位置编码，并按 episode 缓存。
- **观测与目标动作**：复用 `build_robomme_dataset.get_action_chunk`，即 `joint_action[F : F+20]`，末端用最后一个动作补齐，与训练样本构造一致；再经 `policy._input_transform` 归一化（沿用 ACM `_normalize_teacher` 的做法）。目标动作必须是专家示范动作，禁止使用模型自身动作。

**决策边界**

- 模拟在线调度：`F_0 = exec_start_idx`，`F_k = F_0 + 16k`。
- 每个 episode 在满足 `F ≥ 64` 的决策中，按进度三分位各取 1 个边界（早、中、晚）。
- 总计约 120 个边界（4 任务 × 10 episode × 3）。

**记忆、候选与干预**（使用 §0A.2 的分区）

- **基线**：`M_d = A ∪ H_d ∪ R_d`，即 D0。
- **候选 c**：只取比近期窗口更老的帧，即 `1 ≤ c < R_d[0]` 且 `c ∉ U_d`。每个边界取 6 个候选：
  - KEMO 式关节减速显著性的因果峰值 2 个（prominence 最高的两个；joint_state 7 维，窗口 16，左 8、右 4；v0 不做视觉去重）；
  - planner 子任务边界帧（`is_subgoal_boundary`）1 个，作为"专家事件"候选；没有则用第 3 个显著性峰代替；
  - 均匀随机帧 3 个。
  每个候选都记录其显著性分数，供相关分析使用。
- **干预**：
  - k=1：每个候选 × `H_d` 的全部 27 槽，穷举。
  - k=2、k=4：每个边界各 12 组随机组合（k 个不同候选替换 k 个不同历史槽）。另加 2 组贪心组合：用前一半 seed 估计的单槽收益选出 top-k 互不冲突的 (c, j)，在后一半 seed 上评估。
  - 跨阶段替换（例如执行帧候选替换演示槽）照常评估，但标记 `cross_phase`。
- **参考记忆**（每个评估点都算）：
  - `D0_u = even_sampling_indices(F_u, 32)`，即真实在线记忆；
  - `base_u`，定义见下文；
  - `hist_off_u = A ∪ R_u`，即去掉全部历史槽。

**未来评估：冻结历史槽，同步刷新近期窗口**（替代 v1.0 §7.2 的"固定 M_d、不再更新"）

- 未来偏移 `o = 0..7`（以决策为单位），`F_u = F_d + 16o`。
- 评估时的记忆为 `A ∪ H_d^{var} ∪ R_u`，其中 `R_u = even_sampling_indices(F_u, 32)[-4:]`；基线与所有变体使用同一个 `R_u`。
- 不会发生帧冲突：`c < R_d[0] ≤ R_u[0]`，且 `max(H_d) < R_d[0]`。
- 为什么要改：若在未来时刻继续整体使用 `M_d`，近期窗口会停在 `F_d`，等于人为删除近期上下文，这与 ACM `fill()` 的混杂同类。本设计只冻结被干预的历史部分。
- **有效性**：`F_u ≤ T-1` 时有效，否则 mask；同时记录目标动作中补齐动作所占比例。

**损失与共同随机数**

- **前缀缓存**：实现 `cached_flow_loss`。对每个 `(d, o)`，PaliGemma 前缀的 KV cache 只算一次；再对一批记忆变体只跑 suffix，即 action expert 加记忆 cross-attention。已核对 `history_pi0.py`：modulation 模式下前缀计算不含记忆，记忆只在 suffix 中注入。
- **损失**：`x_t = τ·ε + (1−τ)·a`，`u_t = ε − a`，loss = `mean((v_t − u_t)²)`，只对真实动作维 `[:8]`（7 关节 + 夹爪）和 20 步计算。模型把动作补零到 32 维，补零维的 loss 另存，只用于与训练目标对照，不进入标签。
- **共同随机数**：每个 `(d, o)` 取 S=16 组 `(ε_s, τ_s)`，所有变体共享。`τ_s` 取 Beta(1.5, 1) 在 `(s+0.5)/16` 处的分层分位点，再映射为 `×0.999+0.001`（与训练一致）；`ε_s` 由 `hash(episode, d, o, s)` 生成。seed 按奇偶分为两半，用于可靠性估计。
- **规模**：约 120 边界 × 8 偏移 × 16 seed × 约 195 个变体 ≈ 300 万次 suffix 前向。单卡预计数小时以内，以首日实测为准。

**收益定义**

- 对每个 seed 先在偏移上做折扣聚合：`Δ_s = Σ_o w_o m_o [L_{o,s}(base) − L_{o,s}(var)] / Σ_o w_o m_o`，其中 `w_o = γ^o`，主 γ = 0.7。
- 逐偏移、逐 seed 的原始 loss 全部存盘，γ ∈ {0.5, 0.85, 1.0} 可以事后重算。
- `ĝ = mean_s Δ_s`，`SE = sd_s(Δ_s)/√S`。由于 τ 是分层抽取的，这个 SE 偏保守。
- **归一化**：`ĝ_rel = ĝ / S_hist`，其中 `S_hist = L(hist_off) − L(base)` 是整段历史槽在该边界上的折扣价值。`S_hist` 不显著大于 0 的边界记为"记忆不敏感"，单独统计。

**配置**：`configs/memory_management/validation/v_b_teacher_probe.yaml`

```yaml
v_b:
  demo_source: val_planner           # 备选 train_h5
  tasks: [BinFill, VideoUnmaskSwap, PatternLock, PickHighlight]
  episodes_per_task: 10
  boundaries_per_episode: 3          # 进度三分位
  min_cutoff_frame: 64
  decision_stride_frames: 16
  partition: {anchor_slots: 1, recent_d0_slots: 4}
  candidates:
    kemo_peaks: 2
    planner_keyframe: 1
    random: 3
    kemo: {joint_dims: 7, window: 16, peak_left: 8, peak_right: 4}
  interventions:
    k1: exhaustive
    k2: {random_sets: 12, greedy_sets: 2}
    k4: {random_sets: 12, greedy_sets: 2}
  future:
    offsets: [0, 1, 2, 3, 4, 5, 6, 7]
    memory: freeze_history_refresh_recent
    discount_primary: 0.7
    discount_sensitivity: [0.5, 0.85, 1.0]
  loss:
    target: expert_demo
    action_dims: 8
    store_padded_dims: true
    mc_samples: 16
    tau: beta_1.5_1_stratified_quantiles
    split_halves: even_odd
    prefix_kv_cache: true
  references: [D0_u, base_u, hist_off_u]
  gates:
    identity_gain_abs_max: 0.0
    cached_vs_full_rel_err_max: 1.0e-3
  reliability_thresholds:            # P2；运行前写入 protocol.json 冻结
    min_tasks: 2
    spearman_brown_median: 0.5
    snr: 1.0
    top1_agreement: {k1: 0.111, k2: 0.214, k4: 0.214}   # 3 倍随机水平
    memory_sensitive_fraction: 0.30
    additivity_slope: [0.5, 1.5]     # 仅 k=2、4
  positive_gain_thresholds:          # P3；交叉拟合
    min_tasks: 2
    xfit_rel_mean_ci95_lower: 0.0
    frac_boundaries_xfit_gt_2se: 0.20
    xfit_o0_mean_ci95_lower: 0.0
    bootstrap_cluster: episode
    bh_q: 0.1
  rerun_on_fail: {boundaries: 20, mc_samples: 64}
```

**正确性门槛**（必须全部通过，才看信号指标）

- **G0a**：恒等替换（c 与被替换槽为同一帧）的收益，在同一 batch 内逐位为 0。
- **G0b**：`cached_flow_loss` 与带显式 noise/time 的完整前向 `compute_loss_explicit`（复制 `compute_loss` 主体，把 noise 和 time 改为输入）比较，在 50 个随机样本上的最大相对误差 ≤ 1e-3（同 dtype）。
- **G0c**：同进程重复运行逐位一致；跨进程差异只报告。
- **G0d**：因果断言。`H`、`c` 均 ≤ `F_d`；`R_u` ≤ `F_u`；目标动作只用于计算 loss。
- **G0e**：同一 batch 内所有变体的 `(ε, τ)` 哈希一致。

**信号指标**：以 k=1、γ=0.7 为主；每个任务分别报告，并报告合并值。

| 编号 | 指标 | 定义 |
|---|---|---|
| S1 | 槽位排序可靠性 | 在每个 (d, c) 内，用两半 seed 分别估计 27 个槽的 ĝ，求 Spearman r，再做 Spearman–Brown 校正 `2r/(1+r)`；报告中位数 |
| S2 | 信噪比 | `(Var(ĝ) − mean(SE²)) / mean(SE²)`，以及 BH q=0.1 下显著标签的比例 |
| S3 | Top-1 稳定性 | 两半 seed 的 argmax 槽一致率（随机水平 1/27）；交叉拟合遗憾 `max_j ĝ_B − ĝ_B(argmax_j ĝ_A)`，按 `S_hist` 归一化 |
| S4 | 幅度 | `|ĝ_rel|` 的中位数与 90 分位数；记忆敏感边界的占比 |
| S5 | 剂量效应与可加性 | k=1/2/4 各自的 S1、S2；用 ĝ(组合) 对 Σĝ(单槽) 回归（两者用不同半 seed 估计）的斜率与 R²；贪心组合的样本外收益 |
| S6 | 显著性相关 | 候选显著性与交叉拟合 ĝ_max(c) 的 Spearman 相关（用 A 半选槽、B 半估计收益）；显著性峰、专家事件、随机三类候选的 ĝ_max 配对比较（Wilcoxon） |
| S7 | 简单启发式可解释度 | 特征：最大间隔变化、`|f_c − f_j|`、槽龄、候选龄、c 与 m_j 的视觉余弦、c 与 H 其余槽的最大余弦、显著性、是否专家事件、是否跨阶段。按 episode 交叉验证做岭回归和 GBM 预测 ĝ，得到 R²_CV，再与可靠性上限 S1 对比 |
| S8 | 时域剖面 | 逐偏移的平均 |Δ| 与可靠性；γ 敏感性；陈旧代价 `L(base_u) − L(D0_u)` 随偏移的变化 |
| S9 | 正收益可实现性（P3） | 见下文"交叉拟合正收益"；按 k、候选类型（显著性峰 / 专家事件 / 随机）、被替换槽阶段、是否跨阶段分层报告 |

**交叉拟合正收益（S9）**

- **为什么要交叉拟合**：每个边界的 k=1 有 6×27 = 162 个变体。即使所有真实收益都 ≤ 0，噪声估计的最大值也几乎必然为正（赢家诅咒）。因此不能用"最大 ĝ > 0"判断正收益是否存在。
- **做法**：在每个边界、每个 k 上：
  1. 用 A 半 seed 选出 `v*_A = argmax_v ĝ_A(v)`，用 B 半 seed 评估 `ĝ_B(v*_A)`；
  2. 再反过来用 B 半选、A 半评估；
  3. 两者取平均，得到 `ĝ_xfit(d)`，并除以 `S_hist` 得到 `ĝ_xfit_rel(d)`；
  4. 同时报告只看偏移 o=0 的交叉拟合收益 `ĝ_xfit^{o=0}(d)`。o=0 时基线就是当前时刻的 D0，所以这一项直接比较"替换后"与"原版 FrameSamp"。
- **可实现性**：所有候选都满足因果约束（≤ F_d），因此 `v*` 是一个拥有完美价值估计的在线管理器能够做出的选择。`ĝ_xfit` 就是 B15 teacher-greedy 上界的单步版本；真实 predictor 只能拿到其中一部分。
- **同时报告**：全部标签中显著为正的比例，按 BH q=0.1 单侧检验、每个标签用 S 个 Δ_s 做 t 检验；显著为负的比例；`ĝ_xfit_rel` 的中位数与分布。幅度参照：1/27 ≈ 0.037 为单个历史槽平均分到的历史价值。

**验收**：阈值在运行前写入 `protocol.json` 冻结。V-B 分别判定可靠性（P2）与正收益（P3），再按 §0A.6 合并。

- **可靠性（P2）**，对每个 k ∈ {1, 2, 4} 分别判定。至少 2 个主任务同时满足以下四条，该 k 判为"可靠"：
  - S1 中位数 ≥ 0.5；
  - S2 信噪比 ≥ 1；
  - S3 一致率 ≥ 3/27（k=1；k=2、4 改为两半 seed 选出的最优组合相同的比例 ≥ 3/14）；
  - 记忆敏感边界占比 ≥ 30%。
  
  对 k=2、4，还要求 S5 的可加性斜率在 0.5–1.5 之间，否则集合级打分无法由单槽信息近似，需单独设计。
- **正收益可实现性（P3）**，在可靠的 k 上判定。至少 2 个主任务同时满足以下三条，该 k 判为"存在正收益替换"：
  - 记忆敏感边界上，`ĝ_xfit_rel` 的均值 > 0，按 episode 聚类 bootstrap 的 95% CI 下界 > 0；
  - 记忆敏感边界中，至少 20% 满足 `ĝ_xfit > 2·SE_held-out`；
  - `ĝ_xfit^{o=0}` 的均值的 95% CI 下界 > 0，即替换确实优于当前时刻的原版 FrameSamp。
  
  若可靠但 P3 不满足，判为"可靠但几乎全为负（或近零）收益"，并报告显著为负的标签占比。
- **不可靠**：k=1、2、4 都不可靠时，先在 20 个边界上用 S=64 复测一次（交叉拟合同样适用），仍不可靠才判为"充分复测仍不可靠"。
- **创新空间判断**：这不是门槛，但决定论文怎么写，必须写入报告。
  - 若 `R²_CV(启发式) / S1 ≥ 0.8`，学习型价值预测器相对启发式规则的提升空间很小。
  - 若显著性与 ĝ_max 的 |ρ| ≥ 0.6，事件检测本身已能捕获大部分价值。

**输出**：`results/V_B_<run_id>/{protocol.json, labels/*.parquet, analysis.json, figures/, REPORT.md}`。其中 `labels/*.parquet` 保存逐 label × 偏移 × seed 的原始 loss。

### 0A.5 实现清单

新增文件都放在本项目内，不修改 vendor 中的模型代码。

```text
src/mme_vla_suite/memory_management/validation/
  partition.py              # A/H/R 分区、阶段记账
  phase_balanced_fill.py    # 基于 ACM balanced_fill 的分阶段版本
  matched_controls.py       # RNDB 持久随机替换、JITB 抖动
  online_variants.py        # V-A 条件路由，挂到 get_frame_sampling_indices
  demo_source.py            # val planner 示范生成；训练 h5 读取
  cached_flow_loss.py       # 前缀缓存 + suffix 批量 loss；compute_loss_explicit
  teacher_probe.py          # V-B 主流程，原始 loss 写入 parquet
  kemo_saliency.py          # 离线关节减速显著性与因果峰（v0）
scripts/
  run_v_a_closed_loop.py    analyze_v_a.py
  run_v_b_teacher_probe.py  analyze_v_b.py
tests/memory_management/validation/
  test_partition.py
  test_phase_balanced_fill.py           # 阶段槽数守恒、A/R 保留、与 balanced_fill 在单阶段时一致
  test_matched_controls.py              # RNDB 删除集合 = D4B；持久性；分箱与阶段匹配；JITB 唯一、有序、同阶段
  test_cached_flow_loss_equivalence.py  # G0b
  test_teacher_identity_and_crn.py      # G0a、G0c、G0e
  test_future_recent_refresh_no_leak.py # G0d
```

可直接复用的 ACM 组件：`PolicyLogger` 的接入与哈希审计、`time_stratum`、`balanced_fill` 的动态规划、`representative()` 与 `support_clip()`、`_normalize_teacher`、M4 的 worker 与服务调度。复用时复制到新目录并记录来源文件的 SHA，不在 ACM 目录内修改。

### 0A.6 联合决策表

| V-A 结果 | V-B 结果 | 下一步 |
|---|---|---|
| 平衡非均匀记忆无明显退化 | 稳定且存在正收益替换 | 直接开发价值预测器（Milestone 1–5），不做策略适配 |
| 平衡非均匀记忆有退化 | 稳定且存在正收益替换 | 先分析分布适配问题，再决定是否开发价值预测器 |
| 平衡非均匀记忆无明显退化 | 单槽噪声大、集合级可靠 | 改为集合级价值学习，修订 §7 与 §9 后进入 Milestone 1 |
| 任意 | 标签可靠，但几乎全为负收益 | 研究何时保留原记忆、何时更新候选 |
| 任意 | 多槽标签经充分复测仍不可靠 | 暂停当前 Flow Matching 价值学习路线 |

**各结果的操作定义**（运行前冻结）：

- **V-A "无明显退化"**：C3（JITB − D0a）与 C4（D4B − D0a）都判为"非劣"（§0A.3，90% CI 下界 > −12pp）。这只排除大于 12pp 的退化，报告写"非劣"，不写"等价"。只有 CI 整体落在 ±12pp 内时，才能写"等价"。
- **V-A "有退化"**：C3 或 C4 判为"退化"（95% CI 上界 < 0，Holm 校正后）。
- **V-A "未能判定"**：预注册追加 seed 后仍未达到非劣，也未达到退化。按保守规则处理：路由上视同"有退化"，先做分析步骤；报告中只能写"未能排除退化"，不能写"有退化"。
- **V-B 的四种结果**：按 §0A.4 的可靠性（P2）与正收益（P3）判定。取同时满足 P2 和 P3 的最小 k：
  - k=1 满足：判为"稳定且存在正收益替换"；
  - 只有 k=2 或 k=4 满足：判为"单槽噪声大、集合级可靠"；
  - 某个 k 满足 P2、但没有任何 k 满足 P3：判为"标签可靠，但几乎全为负收益"；
  - 所有 k 在复测后都不满足 P2：判为"多槽标签经充分复测仍不可靠"。

**判定顺序**：先看 V-B。V-B 为最后两行之一时，不论 V-A 结果如何，都按该行执行。表中没有的组合按以下规则处理：

- **V-A 有退化，且 V-B 为集合级可靠**：先做"分析分布适配问题"，再转入集合级价值学习。

**"先分析分布适配问题"的内容**：按以下顺序进行，不直接训练策略。

1. 用 C3 与 C4 定位退化来源：
   - C3 退化：说明非均匀分布本身有害；
   - C4 退化但 C3 非劣：退化来自删除了哪些历史槽，这一结果反而支持价值学习。此时用 V-B 标签检验 teacher 是否把 D4B 的删除判为负收益。
2. 分解实验（只针对 C3 退化）：分别检验三种情况——只换位置编码（内容同 D0）、只换内容（位置编码同 D0），以及按局部帧密度做归一化。
3. Oracle 与内容匹配对照：检查退化场次中被删除或替换的帧是否包含任务证据。
4. 检查冻结 teacher 的标签是否偏向"均匀"：看 S7 中覆盖变化特征的权重。

只有以上步骤都无法定位到可修复的原因，才进入 Milestone P（策略适配试点）。

**"研究何时保留原记忆、何时更新候选"的含义**：标签可靠但几乎全为负，说明在冻结策略看来，原版 FrameSamp 记忆已接近局部最优，替换主要是在避免损失。此时研究重心转向两点：

- 拒绝决策的价值，即接受阈值与不确定性；
- 哪类状态下更新才有正收益，例如长轨迹的晚期边界、演示段证据。

需要先在 V-B 数据上按边界类型、候选类型、轨迹进度分层，找出正收益集中的子集；若这个子集也不存在，论文贡献只能定位为"记忆敏感性分析"。

C1、C2 不决定是否继续，但会影响设计和论文表述：

- C1 显著为正：近期保护是必需约束，所有基线统一启用。
- C2 不显著：即使用 oracle 质量的事件内容，也没有体现出高于随机内容的闭环价值。此时"事件感知"只作为候选来源，不作为论文贡献。

### 0A.7 时间预估

- V-A：实现与 CPU 测试 1–2 天，闭环约 1 天（4 个服务并行），分析 1 天。
- V-B：生成或准备数据 1 天，实现并通过正确性门槛 2 天，运行不到 1 天，分析 1 天。
- 两项并行，合计约 5–7 个工作日。

---

## 1. 原始框架核对和必须保持的兼容约束

### 1.1 官方实现已核实部分

以公开仓库为实现参考（用户实际仓库中的文件/类名若不同，以真实代码为准）：

- `src/mme_vla_suite/policies/policy.py`：`MME_VLA_Policy.add_buffer()` 接收 `images`、`state`；`infer()` 调用 `_prepare_history()`，随后交给 `HistAugObservation.from_dict` 和 `model.sample_actions`。
- `src/mme_vla_suite/shared/mem_buffer.py`：`MemoryBuffer`、`prepare_frame_sampling`、`get_frame_sampling_indices`、`_prepare_frame_sampling` 负责特征缓存及打包。
- `src/mme_vla_suite/shared/data_utils.py`：`even_sampling_indices(step_idx, max_size)` 从 `0..step_idx` 的历史中均匀取 `max_size` 帧；并非固定间隔、永久追加的时间缓存。
- `src/mme_vla_suite/models/integration/history_pi0.py`：`embed_memory()` 接收已经打包的感知记忆；`compute_loss()` 实现 Flow Matching 损失。
- `src/mme_vla_suite/models/integration/history_gemma.py`：`MemoryAttention` 做 action-to-memory cross-attention，随后通过可调制 RMSNorm 将记忆信息注入 Action Expert。
- `src/mme_vla_suite/models/config/robomme/perceptual-framesamp-modul.yaml` 是原始帧采样/调制参考配置。
- `src/mme_vla_suite/training/dataset.py` 中离线 Dataset 同样会根据历史配置生成四个 `static_*` 输入，后续训练路径也要同步修改，不能只改在线 `policy.py`。

**官方 FrameSamp+Modulator 样例的已核实配置**：

| 项目 | 值 | 地位 |
|---|---:|---|
| `budget` | 512 tokens | 官方基线，固定 |
| `num_views` | 1 | 官方基线，固定 |
| `token_per_image` | 16 | 官方基线，固定 |
| 最多帧槽 `K` | `512/(16×1)=32` | 派生结果 |
| `pool_type` | `mean` | 官方代码配置 |
| 原始 SigLIP 特征 | 每视角每帧池化成 `[16,2048]` | 官方实现 |
| 位置特征 | 每 token 768 维 | 官方实现 |
| 机器人状态 | 每帧 8 维 | 当前公开代码的 Panda 样例 |
| `memory_token_dim` | 1024 | 官方配置 |
| `use_pos_emb` / `use_state_emb` | `true` / `false` | 官方配置 |
| `integration_type` | `modulation` | 官方配置 |
| `streaming_obs_horizon` | 16 | 官方配置；**不是**周期触发间隔的定义 |
| RoboMME 数据构建的动作块长度 | 20 | 官方预处理样例；以实际 checkpoint 配置核实 |

框架需保持的张量契约（默认单个样本、未加 batch 维）：

| 张量 | Shape | 语义 |
|---|---|---|
| `static_image_emb` | `[512,2048]` | 32 帧槽 × 16 个 SigLIP 池化 token |
| `static_pos_emb` | `[512,768]` | 原始时间戳对应的位置嵌入 |
| `static_state_emb` | `[512,8]` | 归一化后的 robot state，按 16 token 重复 |
| `static_mask` | `[512]` bool | 有效 token 为 `True`，填充为 `False` |

**禁止**把每帧先平均成一个 2048 维向量后直接取代 16 个空间 token 传入 MME-VLA。价值预测器可以对 16 token 求平均形成轻量摘要，但输入 VLA 的记忆仍必须保持 16 token/帧和原位置编码。

**建议策略**：尽量不修改 `history_pi0.py`/`history_gemma.py` 的模型层。新增 `ManagedMemoryPacker`，返回与原始 `_prepare_frame_sampling()` **完全一致的四张量**，在 `_prepare_history()` 做 feature flag 路由。

### 1.2 固化复现基线

在编写新代码前，由编码 AI 导出下列信息到 `artifacts/baseline_manifest.json`：

- git commit / 工作区 diff、Python/JAX/Flax/CUDA 版本、基础 checkpoint 地址或哈希；
- 模型配置及真实动作 horizon、action dim、state dim、相机视角和输入 dtype；
- 旧版输入的 `static_*` 形状、有效 mask 数目、时间索引及位置嵌入；
- 固定 seed 的动作输出、`compute_loss` 值、推理耗时、已复现的测试任务与成功率；
- 采样帧率、机器人状态记录频率、环境 action chunk 的真实执行步数。

将原有推理逻辑保留为 `baseline_framesamp`。**回归测试必须证明打开/关闭新模块开关时，baseline 输出不发生数值变化（浮点允许设置明确容差）。**

### 1.3 文献与实现链接

- RoboMME 项目：[https://robomme.github.io/](https://robomme.github.io/)
- 官方 MME-VLA 代码：[https://github.com/RoboMME/robomme_policy_learning](https://github.com/RoboMME/robomme_policy_learning)
- MME-VLA 配置：[perceptual-framesamp-modul.yaml](https://github.com/RoboMME/robomme_policy_learning/blob/main/src/mme_vla_suite/models/config/robomme/perceptual-framesamp-modul.yaml)
- KEMO 论文：[https://arxiv.org/abs/2606.23589](https://arxiv.org/abs/2606.23589)
- KEMO 项目与检测器示意：[https://hatty-z.github.io/KEMO/](https://hatty-z.github.io/KEMO/)

注意：KEMO 有自己的视觉融合结构和事件附近样本加权训练。**此处仅借鉴事件检测/关键帧候选思想**，不应误称为完整 KEMO 官方代码的复现。

---

## 2. 两种时间单位与严格的因果边界

**必须先定义时间，否则整个系统会发生隐含的信息泄漏。**

- `f`：实际采集观测的**帧索引**，用于运动显著性、峰值检测、冷却时间、周期候选时间间隔以及记忆位置编码。它不是 `policy.infer()` 调用次数。
- `d`：**策略决策序号**。第 `d` 次决策读入截止帧 `F_d` 处已经到达的观测、状态、语言与记忆；输出动作块 `A_d`，环境执行产生 `F_d+1 ... F_{d+1}` 帧，然后才允许构建用于第 `d+1` 次推理的新记忆。
- 训练数据若按 timestep 存储 observation 和 action chunk，要明确单个 `timestep` 是环境执行步还是决策点；通过 Dataset 的时间戳转换表来约束，**不能混用**。

严格在线时序为：

```text
在 d 决策开始： M_d, o[F_d], s[F_d], l 已可用
                  ↓
           policy.sample_actions() → A_d
                  ↓
          执行 A_d，采集新帧 F_d+1 ... F_{d+1}
                  ↓
     更新短期缓冲/确认事件峰/生成候选（只看 ≤F_{d+1}）
                  ↓
        估值、替换、打包 → M_{d+1}
                  ↓
              下一次 infer()
```

**事件延迟**：事件发生帧 `f*` 可在 `f*+k` 被因果峰值检测器确认。被记忆的必须是 `f*` 的帧及其原始时间位置，且只会在确认时刻之后生效。任何事件都不得“穿越”影响先前的动作。

**初始化时刻**：在第一次动作前，只准使用已实际提供的初始观测/前置教学视频（如果任务提供）。若使用了 `exec_start_idx` 指示的初始演示片段，需将其与机器人执行段区分；预置演示帧虽然时间早于执行，但在决策前是合法可见的。

**训练监督中的未来**：对决策边界 `d` 构造候选 `c` 时，反事实损失在后续决策 `u>d` 的示范观测上评估；这些未来观测、动作和成功信息仅用于**离线 teacher 生成标签**，不作为 `f_θ` 的输入。

---

## 3. 工程目录与模块职责（建议）

以现有 `src/mme_vla_suite/` 为根，采用增量新增方式：

```text
src/mme_vla_suite/
  memory_management/
    __init__.py
    config.py                 # 强类型配置、单位校验、不同实验模式
    types.py                  # FrameRecord / Candidate / MemorySlot / DecisionLog
    timebase.py               # 原始帧时间与决策步的映射
    rolling_buffer.py         # 有界短期帧缓冲；事件峰滞后所需历史
    periodic_sampler.py       # 周期候选（与原 FrameSamp 区分）
    kemo_event_detector.py    # 关节减速显著性、因果峰值、视觉筛选
    candidate_merger.py       # 来源合并、去重、候选上限
    bounded_bank.py           # 32 槽持久记忆，不负责预测
    packer.py                 # MemorySlot[] → 4 个官方 static_* 张量
    features.py               # SigLIP 特征摘要；可选 DINOv2 去重
    coverage.py               # 时间覆盖损失
    redundancy.py             # 视觉冗余与时间/状态保护
    value_model.py            # 轻量条件替换增益预测器（折扣主头 + 可选逐偏移头）
    value_manager.py          # 插入/替换/拒绝，日志与安全回退
    online_controller.py      # 与已有 policy.py 的薄包装接口
    replay.py                 # 离线因果重放，复用在线同一 manager
    counterfactual_teacher.py # 冻结 VLA 的替换收益评估
    label_store.py            # 反事实标签持久化、schema 校验
    value_dataset.py          # 价值监督数据加载
  # 原有 policies/policy.py, shared/mem_buffer.py 等保留
scripts/
  cache_memory_features.py
  detect_memory_events.py
  validate_memory_replay.py
  generate_counterfactual_labels.py
  train_memory_value.py
  evaluate_memory_manager.py
  benchmark_memory_latency.py
configs/memory_management/
  event_value_v1.yaml
  ablations/*.yaml
  label_teacher_v1.yaml
  value_predictor_v1.yaml
tests/memory_management/
  test_timebase.py
  test_peak_detector.py
  test_candidates.py
  test_packer_equivalence.py
  test_memory_invariants.py
  test_teacher_common_randomness.py
  test_teacher_no_leakage.py
  test_training_replay.py
  test_policy_regression.py
```

**接口必须解耦**：`candidate_generator` 只返回 `Candidate[]`，不应直接调用 `bank.replace()`；`value_predictor` 只返回收益数组，不能改写 VLA 的权重；`bounded_bank` 只执行经过管理器批准的原子更新。将 `policy` 基线分支锁定为只读、旧推理路径可直接回退。

---

## 4. 数据结构与数组精度

### 4.1 原子帧和候选

```python
@dataclass(frozen=True)
class FrameRecord:
    episode_id: str
    frame_id: int                     # 原始单调递增帧索引
    decision_id_available: int        # 本帧从哪个决策边界开始可被使用
    capture_time_sec: float
    image_feat: np.ndarray           # [V,16,2048], cached SigLIP pooled
    pos_feat: np.ndarray             # [V,16,768], 原始帧位置
    raw_robot_state: np.ndarray      # [D_s], 机器人原生单位
    image_for_dedup: np.ndarray | None   # 缓冲内可保留，入库后通常释放
    vision_global_feat: np.ndarray   # [D_g], 单位归一化，仅给检测/轻量估值

@dataclass(frozen=True)
class Candidate:
    frame: FrameRecord
    sources: frozenset[str]          # {'periodic','event'}，可以同时成立
    event_types: tuple[str, ...]
    event_saliency: float | None
    confirmed_at_frame: int
```

`Candidate` 产生后必须有 `frame_id <= confirmed_at_frame <= latest_observed_frame`。使用 `sources` 作审计与统计，v1 不将其当成价值标签或奖励项，防止 predictor 通过来源字段取巧。

### 4.2 固定预算槽位

```python
@dataclass
class MemorySlot:
    frame_id: int
    image_feat: np.ndarray            # [V,16,2048]
    pos_feat: np.ndarray              # [V,16,768]
    state_feat_raw: np.ndarray        # [D_s]
    global_feat: np.ndarray          # [D_g]
    event_types: tuple[str, ...]
    role: Literal["anchor", "recent", "history"]   # §6.1 分区
    phase: Literal["demo", "exec"]                 # 按 exec_start_idx 划分
    is_protected: bool = False        # role != "history" 时恒为 True

    @property
    def is_history(self) -> bool: return self.role == "history"

class BoundedMemoryBank:
    capacity: int = 32
    slots: list[MemorySlot]           # 逻辑槽位，不必用序号表征时间
    def refresh_recent(self, F: int, rolling: RollingObservationBuffer) -> None: ...
    def phase_slot_counts(self) -> dict[str, int]: ...
    def snapshot(self) -> tuple[MemorySlot, ...]: ...
    def commit_insert(self, candidate: Candidate) -> None: ...
    def commit_replace(self, slot_id: int, candidate: Candidate) -> None: ...
    def sorted_valid_slots(self) -> list[MemorySlot]: ...
    def pack(self) -> tuple[np.ndarray, ...]: ...
```

替换只改动一个有效槽位，**必须重新按原始 `frame_id` 递增排序**，再打包输出（输出顺序改变时，对应位置特征跟随被选帧，而非跟随槽位编号）。每次只保留最新状态快照，更新失败不可留下半更新的 bank。

### 4.3 mask、dtype、内存与最小有效性规则

- 每一有效帧占 `num_views × token_per_image = 16` 个相邻 token；如果还剩 `r<32` 帧，则剩余 `(32-r)×16` token 使用零填充和 `False` mask。
- 避免 all-False memory mask：初始化至少 1 个合法有效帧（通常第一个已观察帧）。模型部分 attention 实现对所有 key 无效时可能产生不合理输出，故空库状态只在管理器内部表示，不直接送给 VLA。
- `image_feat` 缓存建议 `bfloat16/float16`，外部打包成官方模型所需 `float32` 或实际指定 dtype；位置和状态按官方数据预处理语义，不在缓存中反复归一化。
- 单个有效帧的 `image_feat`（单视角）约 `16×2048×2=64 KiB`；32 帧约 2 MiB，仅是图像 token 缓存量，不包含位置特征、原始图像、模型权重及短期缓冲。
- `raw_robot_state` 只有在 pack 时才调用官方 `_normalize_state()`，避免双重归一化。官方样例 `use_state_emb=false`，但 shape 仍必须正确。
- **去重/估值用** `vision_global_feat` 与 **送入策略的** 16 个空间 token 不是同一张量；不要将二者混淆。

---

## 5. 候选生成器 v1：周期 + KEMO 式事件

### 5.1 周期候选：固定间隔而非每次全局重采样

建议初值 `periodic_stride_frames=16`（只是从当前项目可用配置出发的工程起点，**不是 FrameSamp 原定义**）。用单调帧索引 `f` 触发：

```python
if f == 0 or f - last_periodic_candidate_frame >= stride:
    propose_periodic(frame[f])
```

这条流产生候选，不强制候选必然保留。若一次 `add_buffer()` 收到多帧，要逐帧处理，不能只在 batch 末尾检测导致跨过事件。避免遇到丢帧时漂移：把计数基于真实 `frame_id`，不基于 `infer()` 次数；必要时记录周期边界的最近有效帧。

### 5.2 KEMO 式运动显著性（v1 的主事件算法）

对真实关节位置向量 `q_f` 计算：

\[
\Delta_f=\frac{1}{w}\sum_{i=0}^{w-1}\|q_{f-i}-q_{f-i-1}\|_2,
\quad E_f=\frac{1}{1+\Delta_f}.
\]

运动变慢时 `E_f` 上升。这里是**减速峰**，不是简单视觉变化加权和。为了适应控制频率和关节量纲，预处理时先确认 8 维状态的语义：通常 7 个关节 + 1 个夹爪，但不能直接假定；`q` 只包含真实可比较的运动关节，**不要把不同单位的夹爪开度直接混进关节范数**。数据日志里如果状态实际是末端位姿而不是关节角，需要写一个显式转换/替代特征，并在论文中说明不是原 KEMO 的同一信号。

初始参数建议：

| 参数 | v1 初值 | 候选范围/说明 |
|---|---:|---|
| `motion_window_frames` | 16 | 8/16/32；依帧率和动作持续时间校准 |
| `peak_left_frames` | 8 | 4/8/16，候选必须高于过去窗口 |
| `peak_right_frames` | 4 | 4/8/16，确认延迟；不得使用确认前未知的未来 |
| `peak_prominence_quantile` | 0.75 | 0.65/0.75/0.85，滑动统计量，不采用仅绝对分数 |
| `min_event_gap_frames` | 8 | 8/16/32；以候选**发生帧**计 |
| `vision_dedup_cosine_distance` | 0.05 | KEMO 文中 DINOv2 阈值参考；换 SigLIP 后必须重新校准 |
| `max_event_candidates_per_decision` | 4 | 防止短时间队列爆炸；不等于最终内存槽配额 |
| `candidate_buffer_frames` | 128 | 足以覆盖滑窗、峰值滞后、chunk 缓冲；依具体场景扩大 |
| `periodic_stride_frames` | 16 | 8/16/32，候选到达率实验控制 |

**特别区分原文与 v1**：KEMO 的任务相关配置含 `motion_window` 10/30/40、峰值窗口 20/60、最小间隔 8/60，且 DINOv2 相似度过滤阈值参考值 0.05；上表不是“复刻 KEMO 官方所有参数”，是面向 RoboMME 当前数据频率、实时计算预算的可调初值。第一阶段必须打印真实采样频率，并将窗口从帧数换算成秒（`window_sec=window_frames/fps`）。若每次决策只采样 1 帧，以上参数必须重估，不能假装执行块内有完整高频序列。

### 5.3 因果峰值确认的具体逻辑

维护 `saliency_queue`，时间 `f` 到来时只允许确认 `k=f-peak_right_frames`：

```python
# 刚收到 frame f 的信息，只确认过去的 k
k = f - cfg.peak_right_frames
if k < min_valid_index:
    return []
window = scores[k-cfg.peak_left_frames : f+1]
is_peak = scores[k] == max(window) and deterministic_tie_break(k, window)
strong = prominence(scores[k], past_reference) >= threshold_from_past_statistics
far_enough = k - last_accepted_event_frame >= cfg.min_event_gap_frames
if is_peak and strong and far_enough:
    queue_visual_validation(frame[k], confirmed_at=f)
```

- 要采用确定的平峰 tie-break 规则，例如同一平坦峰保留**最早一个**局部最大值，不允许多个平峰产生重复事件。
- `threshold_from_past_statistics` 仅依据 `<=k` 的历史统计；不准在在线系统使用整条 episode 的分位数。
- 确认后并不是立即存入持久记忆，仍需视觉过滤与价值评估。
- `last_accepted_event_frame` 代表通过视觉过滤后的事件帧。若执行阶段暂时没有足够的后续帧，就保持 pending，不提前触发。
- 如果轨迹结束，pending 未获得充足证据则丢弃，并计入 `unconfirmed_at_termination`，不要在测试时“补看”未来。

### 5.4 视觉过滤与增量特征计算

初版最匹配 KEMO 的做法是：事件提议由 `q` 显著性产生；视觉模块使用**冻结 DINOv2 全局特征**比较候选 `k` 与上一张通过视觉过滤的事件候选，`1-cos(g_k,g_{last})>0.05` 才继续提议。DINOv2 是独立检测模型，会增加算力/依赖。

提供 `visual_dedup_encoder={dinov2,siglip}` 可切换项。资源不足时，先使用已经算过的 SigLIP 特征做全局平均再 L2 归一化，但必须命名为 `siglip_proxy`，且在验证集重新校准视觉距离阈值，不可直接宣称原 KEMO 行为完全相同。对于持续运动而视觉几乎不变的场景，应保留事件发生时刻到日志，即使最终被过滤，也要追踪误杀率。

### 5.5 合并去重规则

候选合并顺序：

1. 按 `(episode_id, frame_id)` 严格合并相同帧，来源 `sources` 取并集；
2. 对非同帧候选，若 `|f_i-f_j|<=2` 且全局特征余弦相似度 `>=0.98`，v1 仅留下较早确认的单帧；合并来源与检测事件标签（这些阈值仅为建议初值）；
3. 如果候选来自不同阶段/夹爪开合发生翻转/已被显式标记事件类型不同，则禁止“只因视觉近似”强行去重；
4. 每个决策边界最多精评 `4` 个候选；若更多，按先到先服务 + 事件/周期公平配额排队（不要直接根据事件分数判定价值）；
5. 最后送入 manager 的候选时刻必须 `<=F_{d+1}`，且每个 candidate 有全套 16 个视觉 token 与原时戳位置特征。

**硬问题**：如果先限制 4 个候选又把高事件分数者留下，会让事件检测器代替价值管理器做最终重要性排序。v1 推荐按**时间先后处理**且在日志保存溢出情况，实验中报告候选丢弃率与吞吐能力；若队列持续溢出，调整采样步长或扩容短期队列，而不是私自改写目标定义。

### 5.6 增强事件信号（v2，可关）

在拿到可靠的夹爪指令/反馈、视觉对象状态或力觉数据后，才扩展 `E_f = Σ_i w_i norm(signal_i)`；不同来源要做鲁棒标准化、缺失值 mask、阈值标定，不能把无力觉系统的视觉突变直接叫“测到接触力”。必须保留 `kinematic_only` 作为对照，证明增强信号确有贡献。最终方案默认 **`event_detector.mode=kemo_kinematic_peak`**。

---

## 6. 记忆库管理 v1：初始化、保护、打包与公平性

### 6.1 槽位更新语义

- **分区（v1.1）**：32 槽 = 锚点 1 槽 + 近期窗口 4 槽 + 历史槽 27 槽，与 §0A.2 一致。
  - 锚点：第一帧（或预演示阶段的第一帧），受保护。
  - 近期窗口：受保护。每次决策时从 rolling buffer 刷新为 `R_F = even_sampling_indices(F, 32)[-4:]`，即 FrameSamp 在当前时刻会选中的最后 4 个槽，与 §0A 完全同一定义。它保护的是 FrameSamp 均匀采样意义下最近的 4 个槽位，不是最近 4 张连续原始帧。
  - 历史槽：由管理器替换。
  - `rolling_buffer` 需覆盖 `[R_F[0], F]`，长度约为 `⌈3F/31⌉+2`。M3 中最长的 episode 为 1339 帧，需要 132 帧，因此取 160 帧。超出这一长度时，近期窗口取 buffer 中最接近的帧并记录 `recent_window_approx=true`。
- **候选准入**：只有比近期窗口更老的帧（`f < R_F[0]`）才能进入历史槽。事件帧仍在近期窗口内时只登记；离开近期窗口时，再作为候选评估。
- **填充速率与 FrameSamp 对齐**：
  - `F < 32` 时每帧直接入库，与 FrameSamp 在 `step < 32` 时取全部帧一致。
  - `F ≥ 31` 后记忆库始终满载，任何时刻的有效帧数都等于 `min(F+1, 32)`，与 FrameSamp 相同。
  - 因此满载后只有 `replace / reject` 两种决策，取消 v1.0 的"插入 vs 空槽"标签和 `fill_until_full` 开关。v1.0 的步长 16 周期候选会让记忆库在多数 episode 中长期不满，有效帧数少于 FrameSamp，任何比较都不公平。
- **阶段记账**：含演示视频的任务，每次决策记录演示槽数与执行槽数。默认 `phase_locked_replacement=true`，即演示帧候选只替换演示槽、执行帧候选只替换执行槽，防止插入事件时误删关键演示证据。跨阶段替换作为消融项，是否放开取决于 V-B 中 `cross_phase` 标签的收益分布。
- 满载后，对每个候选测试替换每个历史槽；按 score 最大的方案执行**原子替换**，否则拒绝。
- 拒绝不代表抹除事件日志：在线应记录发生/确认/去重/估值/拒绝原因。
- 不采用 FIFO 作为完整方法的替换规则；仅作为对照或 predictor 出错时的可配置保守回退。

### 6.2 存储与逻辑预算

`capacity=32`、`tokens_per_slot=16`、`total_policy_tokens=512` 是硬约束。管理器的额外摘要 token 不允许悄悄注入 Action Expert；predictor 内部可以做小维度摘要，但需单独核算 latency/RAM。`rolling_buffer` 保留最近 160 个（可调，需覆盖近期窗口，见 §6.1）FrameRecord，已淘汰历史必须从在线缓冲移除，仅允许持久 bank 保留选中槽位。记录 raw RGB/DINO 全局特征是否保留及大小；大规模离线训练中缓存到硬盘不等于线上永久可访问历史。

### 6.3 打包逻辑必须做到与官方严格对齐

```python
def pack_managed_bank(bank, max_slots=32):
    slots = sorted(bank.slots, key=lambda x: x.frame_id)
    assert 1 <= len(slots) <= max_slots
    image = np.zeros((512, 2048), np.float32)
    pos = np.zeros((512, 768), np.float32)
    state = np.zeros((512, 8), np.float32)
    mask = np.zeros((512,), dtype=np.bool_)
    for i, slot in enumerate(slots):
        a, b = i * 16, (i + 1) * 16
        image[a:b] = slot.image_feat.reshape(16, 2048)
        pos[a:b] = slot.pos_feat.reshape(16, 768)
        state[a:b] = slot.state_feat_raw[None, :]
        mask[a:b] = True
    # 注意：若官方对 state 有 normalize，保持与原 _prepare_history 位置一致
    return image, pos, state, mask
```

真实代码需根据 `num_views` 和 action/state 形状泛化，不应在模块内部随处硬编码 16/32/8；上段伪代码仅说明官方默认的输出契约。**必须有一个等价性测试**：给定同一组帧索引，分别通过官方 FrameSamp 的 `_prepare_frame_sampling` 和新 packer 打包，四张量应逐元素相符（允许统一声明 dtype 转换误差）。

---

## 7. 反事实收益的精确定义：从“好看”走向“可执行的标签”

### 7.1 在哪个时刻进行替换

用 `d` 表示下一动作决策之前的**记忆更新边界**，所有合法候选来自已发生观测，当前基线记忆为 `M_d`。候选 `c` 替换槽位 `j` 形成：

\[
M_d^{(j\leftarrow c)} = (M_d\setminus\{m_j\})\cup\{c\},\quad |M_d^{(j\leftarrow c)}|=|M_d|.
\]

此式针对已满的 bank。v1.1 中 F ≥ 31 后 bank 始终满载（§6.1），因此只存在这一种干预，不再生成 `insert_vs_empty` 标签。这里的 `j` 只取历史槽，锚点与近期窗口不参与。

### 7.2 未来评估时如何处理记忆：采用“固定干预，不追加更新”

定义一个**直接效果 teacher**（v1.1 修订）：

- 在同一组未来示范决策点 `u = d+o`（`o ≥ 0`）上，给 VLA 提供各自时刻的真实当前观测 `o_u`、状态 `s_u` 和同一语言任务 `l`。
- 记忆中的**锚点与历史槽冻结**为边界 `d` 的 `H_d`，或替换后的 `H_d^{(j←c)}`。
- **近期窗口同步刷新**为 `R_u`：基线与所有变体使用同一个 `R_u`，定义见 §6.1 与 §0A.4。
- 未来窗口内不运行记忆管理器。

v1.0 的设计是整体固定 `M_d`。这会让未来时刻的近期窗口停在 `F_d`，等于人为删除近期上下文，与 ACM `fill()` 的混杂同类，因此废弃。修订后的定义只考察一次历史槽替换的条件性影响，既不混入后续不同记忆轨迹的效应，也不混入近期上下文缺失的效应。

\[
L_o(H;d) =
\mathbb E_{\epsilon,\tau}\,\ell_{\mathrm{FM}}\big(\pi_{0.5}(o_u,s_u,l,\;A\cup H\cup R_u;\epsilon,\tau),\,a_u\big),\quad u=d+o.
\]

其中 `a_u` 是与 `o_u` 对齐的**示范动作块**。这不是让策略真的闭环 rollout 到未来，也不把未来动作预测误差等同于物理回报。代码函数命名应是 `score_future_demo_losses`，避免使用可能误导的 `rollout_counterfactual`。

### 7.3 折扣未来窗口（单位：决策点，v1.1）

v1.0 的短/中/长窗口（+1…+8、+9…+24、+25…+64 个决策）超出了多数任务的轨迹长度。按 ACM M3 的 80 场统计，VideoUnmaskSwap 与 PatternLock 的中位执行决策数只有约 5–7 个，BinFill 约 29 个。若要求三个窗口齐全，几乎只剩 BinFill 的早期边界。v1.1 改为：

- 偏移 `o = 0..O−1`，默认 O=8（即 128 个执行帧）；`u = d+o`，`F_u = F_d + 16o`。不能把动作 chunk 的 20 步误当作 20 个独立决策。
- 有效性 mask `m_o = 1[F_u ≤ T−1]`。无效偏移不填充虚构的未来动作，也不把目标记为 0。
- 每个偏移只评估一个点，即该决策点本身；MC 样本数见 §7.5。
- 逐偏移、逐 MC 样本的原始 loss 全部存盘，聚合方式可以事后重算。
- 边界 `d` 处只要 `o=0` 有效即可产生标签，短轨迹不会被整体丢弃。
- 若只有固定帧率的示范，先构建 `decision_index_to_frame_index`，确保偏移含义一致。

### 7.4 反事实收益标签

\[
G_j(c;d) =
\frac{1}{\sigma+\varepsilon}\cdot
\frac{\sum_{o}\gamma^{o}m_o\,\big[L_o(H_d;d)-L_o(H_d^{(j\leftarrow c)};d)\big]}{\sum_{o}\gamma^{o}m_o},
\quad \gamma=0.7\ \text{（初值，由 V-B 的 S8 校准后冻结）}.
\]

- `σ` 推荐使用 **train split 上**基线方案逐边界折扣损失的鲁棒尺度（例如 `MAD×1.4826`），全局固定一个常数；若尺度过小，用 floor（例如 `1e-3`）保护。
- `ε=1e-6` 为数值保护初值；损失差在通常范围内极小时，不能让尺度极端放大噪声。
- 折扣权重只在有效偏移上归一化。另存相对量 `G/S_hist`（见 §0A.4），用于跨边界比较和识别"记忆不敏感"的边界。
- `G>0` 表示在当前离线示范条件下，该替换降低了冻结策略的平均未来 Flow Matching loss；`G<0` 表示更差。
- **不能因为候选来自事件检测而给标签增加额外正奖励**；候选来源只做分组统计。

### 7.5 同步随机变量（common random numbers）

原始 MME-VLA `compute_loss()` 会 split RNG，并生成高斯 `noise` 和 Beta `time`（公开实现 `Beta(1.5,1)`，映射到约 `[0.001,1.0]`），目标为 `u_t=noise-actions`，预测 `v_t`，最终 `mean((v_t-u_t)^2, axis=-1)`。比较时必须显式控制随机源：

```python
for evaluation_u in fixed_future_points:
    for mc_seed in common_rng_seeds:
        noise, flow_time = draw_once(seed=(episode_id, d, evaluation_u, mc_seed))
        base_loss = frozen_flow_loss(observation_u, actions_u, M_d,
                                     noise=noise, flow_time=flow_time)
        for variant in memory_variants:
            alt_loss = frozen_flow_loss(observation_u, actions_u, variant,
                                        noise=noise, flow_time=flow_time)
```

MC 样本数由 V-B 确定：V-B 使用 S=16，τ 取 Beta(1.5,1) 的分层分位点；正式标签取能使 S1 可靠性 ≥ 0.5 的最小 S。同一 `u` 的所有候选/槽位都复用噪声、flow_time 和预处理随机输入。**注意 JAX 批量评估陷阱**：仅在整个 batch 上调用相同 RNG，并不保证各个替换版本用到了逐样本完全相同的随机噪声；优先加一个最小改动的 `compute_loss_with_explicit_noise_time` wrapper，或先用逐样本相同 key 实现确定性 teacher，再向 batch/vmap 优化。

评估标量为 `mean` over `[action_horizon, 真实动作维]`。RoboMME 的真实动作是前 8 维（7 关节 + 夹爪），模型补零到 32 维；补零维的 loss 另存，只用于与训练目标对照，不进入标签。实现上用前缀 KV cache 加 suffix-only loss（§0A.4 的 `cached_flow_loss`），并用 G0b 等价性测试守住与 `compute_loss` 的一致性。teacher 只运行前向 `jit`，冻结参数，禁止梯度回传到基础策略。

### 7.6 同一未来状态的策略当前观测要保持一致

对于同一对 `M_d` 和 `M_d^(j←c)`，不得重新生成不同的未来当前视觉帧或环境状态。若 teacher 用同一段专家示范的未来 `o_u,a_u`，结论限定为**行为克隆反事实预测效用**；若未来因真实闭环动作变化而分叉，需单独做闭环实验，不能用这个 teacher 断言替换是物理因果改进。

### 7.7 类别型失效和干扰项

- `M_d` 内槽位必须均为 `<=F_d` 的历史；不可含候选确认时刻尚未到达的数据。
- 不允许将 `M_d` 中尚不存在的未来帧作为替换对象；不允许删除后又将其未来状态补回。
- 不允许在结果好的某类事件上给 teacher 额外缩放增益。
- 不允许通过**整条轨迹完整终局 success** 给 `fθ` 传特征；这些只能用于离线分析。
- 多窗口的 10 个未来评估决策是**抽样目标点**，不是要求“每个目标点未来动作又递归执行”。

---

## 8. 反事实标签生成器：离线执行流程、规模与算力限制

### 8.1 必须先实现离线重放

从真实专家轨迹正序重放 `FrameRecord`，用**与在线推理完全相同**的事件检测/周期候选逻辑，在每个边界重建持久 bank；teacher 在指定时间点从重放所得 `(M_d,C_d)` 采样标签。不要从完整轨迹任意抽取一个 `M_d`、再假设线上会遇到同样状态。

训练 value predictor 前可采用两个 replay policy 来源：

- `replay_source=hybrid_fifo`：事件/周期候选 + FIFO，保证有足够覆盖的可达状态；
- `replay_source=mixed`：从原 FrameSamp 索引、混合 FIFO、冗余启发式、随机替换几种合法管理轨迹抽样，避免 predictor 对一种 manager 的记忆状态过拟合。

不能直接使用未来轨迹知识决定 replay 中的替换选择；只有 teacher 生成监督时可以向未来读标签。

### 8.2 原始全 K 槽标签极贵：分阶段采样

若每次 2 个候选、32 个槽、10 个未来点，则约需 `10×(1+2×32)=650` 次冻结策略前向（没有 batching/缓存时）。不能在未经 benchmark 的情况下直接全量跑此复杂度。

建议先固定：

| 参数 | 初值 | 说明 |
|---|---:|---|
| `training_eval_boundaries` | 先 100 个 smoke，后逐步到 1k–5k | 按 episode/task 分层，先压测 |
| `candidates_per_boundary` | 2 | 事件和周期都尽量覆盖 |
| `slots_per_candidate` | 27（全部历史槽） | 有前缀缓存后穷举可承受；若 V-B 实测成本过高，再降到 8 槽并按下文规则抽样 |
| `future_offsets` | 0…7 | 折扣聚合，带有效性 mask（§7.3） |
| `num_mc_samples` | 由 V-B 确定（V-B 用 16） | 共享 `(ε, τ)`，τ 分层 |
| `label_dtype` | float32 | 存储监督值；缓存视觉可 bf16 |
| `policy_inference_batch_variants` | 先 1，后 4/8/16 | 以实测显存和速度定 |

8 个槽的挑选应由**与未来标签无关**的规则组成：旧帧候选、最近时间邻居、视觉最相似槽、造成最大/最小覆盖损失的槽、随机槽等（去重直到 8 个）；至少包含 2 个随机槽，以保证训练样本不全是启发式极值。每条标签需要记录 `selection_probability/selection_rule`，统计下游偏差。训练后可让 predictor **在线扫描所有 31 个可替换槽**，单次预测器前向处理 `[K,D]`，再筛选最佳；不要在未验证的情况下用 teacher 子集遗漏真实最好替换的覆盖结论。

10 个未来点、2 个候选、8 个替换项时，单边界约 `10 × (1+2×8)=170` 次前向；这是粗略模型前向数，不是实际 GPU 运行时间。先测 `100` 个时间点的墙钟、显存、磁盘体积，再调整规模。性能优化的优先级为：**前缀 KV cache 复用** → 共享已加载视觉特征 → 固定 shape + JIT → 对干预维度分块 batched/vmap → 多 GPU 数据并行。

前缀缓存已核对 `history_pi0.py`：modulation 模式下，PaliGemma 前缀在不含记忆的情况下计算 KV cache，记忆只在 suffix（action expert）的 `MemoryAttention` 中注入。因此每个 `(d, u)` 的前缀只算一次，每个记忆变体只需一次 suffix 前向，上面的前向次数实际上是 suffix 次数。这一点必须由 §0A.4 的 G0b 等价性测试守住；若将来改用 `expert` 或 `context` 集成方式，该结论不成立。

### 8.3 Teacher 标签记录格式

建议统一 `Parquet`（标量/索引/元数据）+ `NPZ`/Zarr（必要的数组特征），不要把每条样本的 512×2048 浮点 token 完整复制到 Parquet。

```text
episode_id, decision_id, cutoff_frame,
candidate_frame_id, candidate_sources,
slot_frame_id, slot_logical_id, variant_type,
slot_phase, candidate_phase, cross_phase, protected_recent_frame_ids,
future_offsets, future_frame_ids, horizon_valid_mask,
loss_base_per_offset_per_mc, loss_alt_per_offset_per_mc,   # [O, S]，只用前 8 维
loss_alt_padded_dims_per_offset,                          # 补零维，仅作对照
gain_discounted, gain_rel_hist, gain_se, split_half_gain,
future_discount, sigma_version, rng_seed_ids,
model_ckpt_hash, feature_encoder_hash, detector_config_hash,
replay_policy, memory_snapshot_id, candidate_feature_id,
label_generation_version, status
```

- 用 `(episode_id, decision_id, memory_snapshot_id, candidate_frame_id, slot_frame_id, teacher_version)` 作稳定主键，支持中断后精确恢复、幂等追加。
- 不要把 `j` 的**排序槽序号**当作永久对象 ID；槽位随时间排序变化，主键建议原始被替换帧 `slot_frame_id`。
- 若某窗口缺少合法未来时刻，`status=insufficient_future` 并排除或 mask，切勿默默产生填充零值。
- 对候选与存量同一帧的干预，用测试断言 `gain≈0`，是教师实现正确性的关键校验。

### 8.4 初始教师 sanity-check

执行以下可解释试验：

1. `replace(frame, identical frame)` → 预测损失相等、收益近零。
2. 同一 `M,c,j,u,seed` 重复评估 → loss 完全可复现。
3. 更改 `j` 后 memory shape、mask 规则、同一未来 `o_u,a_u` 不变。
4. 把语言设为不同任务（**只做教师测试**），收益分布可发生变化，但不能因此断言语义正确。
5. 将真实有重要历史依赖的样本与近乎无记忆依赖的样本分组，预期相对收益幅度有差异；**结果须实测而非写成必然**。
6. 对所有候选/槽的 `G` 保存直方图、正负比例、偏移间相关性、不同 RNG 估计方差。若信号低于随机噪声，禁止进入正式 value training。v1.1 中这一项由 §0A.4 V-B 的 G0a–G0e 门与 S1–S8 指标正式化，并以其验收条件为准。

---

## 9. 价值预测器：选用一个具体、轻量、可批量扫描 K 槽的结构

### 9.1 不采用固定“帧重要性分数”

学习的是 `G_hat_h(candidate c, replace slot j | M_d, o_d, s_d, l)`。同一张候选图，在不同的语言指令、已完成阶段和已有 bank 下，可能替换收益相反。predictor **不需要在线调用 VLA 做 K 次反事实实验**，而是训练后一次小模型前向输出最多 32 个槽的分数。

### 9.2 建议架构：Shared Frame Projector + 2-layer Set Encoder + Pairwise Head

**建议超参数**：

| 参数 | 初始值 | 说明 |
|---|---:|---|
| `value_backend` | `jax_flax_nnx` | 与 MME-VLA 的 JAX 栈兼容，避免部署时双框架 GPU 抢占 |
| `frame_input_dim` | 2048 | 16 SigLIP token 平均成 frame summary |
| `model_dim` | 256 | 全部候选/历史/当前视觉统一维度 |
| `num_set_layers` | 2 | 轻量 context encoder |
| `num_attention_heads` | 4 | 条件上下文建模 |
| `ffn_dim` | 512 | 两层 MLP 中间维 |
| `dropout` | 0.10 | 训练有效，推理禁用 |
| `num_horizon_heads` | 1 + 可选 O | 主头：折扣未来收益；可选逐偏移辅助头（§7.3） |
| `state_input_dim` | 实测，不硬编码 | 当前 raw/归一化状态都可，但训练推理一致 |
| `language_feature` | 冻结的任务文本嵌入 | 从已有 PaliGemma token embedding 做 mask-aware mean / 池化，按 prompt 缓存 |
| `timestamp_features` | 4–8维 | 相对年龄、归一化年龄、距候选间隔、槽位相对顺序等 |
| `uncertainty_head` | v1 关闭 | 在主监督稳定后再尝试 ensemble/方差头 |

**输入特征的明确构造**：

- `z_c = Projector(MeanPool_16(SigLIP_tokens(c)))`，维度 `[256]`。
- `z_j = Projector(MeanPool_16(SigLIP_tokens(m_j)))`，各槽维度 `[K,256]`。
- `z_context = SetEncoder(z_1..z_K, masks, time_pos_features)`，统一编码记忆库上下文；对于每个待替换 `j`，`z_-j` 由**屏蔽 j** 后的 pooled context 得到（可以做 masked mean 和 masked max，或由 attention 构造），不能在 `z_-j` 里偷偷包含被替换项。
- `z_obs = Projector(MeanPool(current_obs_SigLIP_tokens))`，当前视觉信息可在边界 `d` 直接取得；无需再运行另一个大型模型。
- `z_lang = Projector(masked_mean(frozen_PaliGemma_text_embeddings(l)))`；若原项目中只方便拿 token IDs，可先实现一个只读 `encode_instruction()`；不能用示范轨迹的未来目标完成标签构造语言特征。
- `z_state = MLP(normalize(s_d))`；保留状态缺失 mask，禁止将默认零状态误认为真实数据。
- 其他结构化数值：`(f_c-F_d)/max(1,F_d)`、`(f_j-F_d)/max(1,F_d)`、`|f_c-f_j|/max(1,F_d)`、空槽指示。时间特征要裁剪/归一化，不让巨大原始绝对时间破坏泛化。

把 `[z_c,z_j,z_-j,z_obs,z_state,z_lang,time_features]` 经共享 MLP（宽度 512→256）输出 `[K,3]`，一列一个 `h`。多个 `j` 的 context 初版可直接按 `K` 维 mask 广播 batch 构造，无需实现复杂动态图。`model_dim=256` 不强制要两层 self-attention，但第一版采用上述确定结构，只有延迟压力过大时才比较“mean-pool-only”的轻量备选。

**语言条件的优先级**：任务文本可能决定历史是否重要，故不能省略 `l`。如果从 base backbone 抽取文字嵌入存在额外显存或编译问题，允许先以固定文本嵌入离线缓存启动，但应在文档中列出它是否支持未见语言指令泛化。

### 9.3 训练目标

先只优化回归，稳态后加入同一候选内的槽位排序：

\[
\mathcal L_{reg}=\frac{\sum_{n,j,h}m_{n,j,h}\,\beta_h\,
\operatorname{Huber}(\widehat G^{(h)}_{n,j},G^{(h)}_{n,j})}
{\sum_{n,j,h}m_{n,j,h}\,\beta_h+\varepsilon}.
\]

v1.1 中 `h` 指主头与可选的逐偏移辅助头：主头权重 `β=1.0`；若启用辅助头，辅助损失总权重 0.2，按 `γ^o` 分配到各偏移。Huber `δ_huber=1.0`（标签尺度归一化后）。排序只在同一个 `(episode_id, decision_id, candidate_frame_id)` 下取**不同 j**：

\[
\mathcal L_{rank}=\mathbb E_{G_i-G_j>\rho}
\operatorname{softplus}[-(\widehat G_i-\widehat G_j)],
\quad \rho=0.05\;\text{(建议)}.
\]

总损失 `L = L_reg + λ_rank L_rank`，建议前 5k step `λ_rank=0`，之后 `λ_rank=0.1`（扫描 0/0.1/0.3）。若 pairwise 差异 `<=rho`，不可强加排序以学习随机数噪声。标准化和 winsorize 只由 train 统计决定，val/test 不重新估计尺度。

### 9.4 训练超参数（首个可复现实验）

```yaml
value_predictor:
  backend: jax_flax_nnx
  seed: 17
  input_frame_dim: 2048
  hidden_dim: 256
  transformer_layers: 2
  num_heads: 4
  ffn_dim: 512
  dropout: 0.10
  output_heads: [discounted]   # 可选追加 per_offset_aux
  train_batch_size: 256         # 以 [candidate, bank, j] 实例计；内存不足降到 64/128
  total_optimizer_steps: 20000
  optimizer: adamw
  learning_rate: 0.0003
  weight_decay: 0.0001
  grad_clip_norm: 1.0
  warmup_steps: 1000
  lr_schedule: cosine
  huber_delta: 1.0
  rank_loss_start_step: 5000
  rank_loss_weight: 0.1
  early_stop_patience_evals: 8
  eval_every_steps: 500
  seed_repeats: [17, 23, 41]
```

所有数字为工程起点而非保证最优。若总标签少于约 `10k` 条，不要机械训练 20k 步直至过拟合；按 val 排序指标提前停止。**训练/验证/测试按 episode 划分**，最好再留一组未见任务或未见状态布置测试泛化；不能将同一 episode 的不同时刻随机分流到 train 和 test。

### 9.5 离线预测质量必须独立报告

- `MAE/RMSE/Huber`：各时域单独报告。
- `Spearman ρ`：按候选内跨槽排序统计，并报告样本数量。
- `pairwise ranking accuracy`：仅在教师增益差超过显著 margin 的方案上比较。
- `Top-1 regret = max_j G_j - G_{argmax pred}`：在具有完整 K 槽教师标签的**小型留出集合**上计算；不能使用只标了 8 槽的样本宣称全 K 最优。
- `gain>0` 的 precision、recall 和可靠性曲线；作为阈值选择依据。
- 在 `periodic_only`、`event_only`、`both` 候选分组上分别报告误差，检查 predictor 是否只是学会偏爱事件来源。

若预测回归很准但 Top-1 regret 仍很大，**不得直接进入闭环训练**；替换正确性比全局 MSE 更重要。

---

## 10. 覆盖与冗余的可计算定义，以及在线得分

### 10.1 历史时间覆盖损失（独立于未来轨迹长度）

覆盖只能依赖当前已发生历史 `[0,F_d]`，不能使用未来完整 episode 终止时间 `T`。推荐等间隔抽取 `R=64` 个当前历史网格点 `\tau_r`，构造：

\[
\operatorname{CoverageCost}(M;F_d) =
\frac{1}{R}\sum_{r=1}^{R}
\min_{m_i\in M}\frac{|\tau_r-f_i|}{\max(1,F_d)}.
\]

定义针对替换方案的变化：

\[
C_j(c)=\operatorname{CoverageCost}(M_d^{(j\leftarrow c)};F_d)-
\operatorname{CoverageCost}(M_d;F_d).
\]

它允许负值：若替换改善了覆盖，就得到减小惩罚的奖励，而不是固定给新候选负分。必要时加阶段覆盖指标，但前提是阶段标签能够**在线已知**，不准采用未来人工标注阶段直接输入管理器。`CoverageCost` 的最大值可以理论上在 `[0,1]` 内，实际幅度受 K 与均匀网格影响，要在验证集确认与 `G` 是否同量级。

### 10.2 冗余惩罚

采用**时间感知的视觉相似性**初值：

\[
D(c,M\setminus m_j)=\max_{i\ne j}\bigg[
\max(0,\cos(g_c,g_i))\cdot
\exp\big(-|f_c-f_i|/\tau_{dup}\big)\bigg].
\]

建议 `τ_dup = 4×periodic_stride_frames = 64` 个观测帧，分数约在 `[0,1]`。它避免仅凭远距离重现的同一画面就判断“没有新阶段价值”。如果拥有可靠的夹爪开闭/阶段状态，可加相容性门控（不同已知阶段则降低冗余），但**不能借未来标签创建阶段门控**。

**注意**：这是待验证的工程定义，不应伪称为 KEMO/MME-VLA 原论文公式。需做 `λ_dup=0` 消融，必要时与纯 cosine 对照，确认它不会过度偏向近期内容。

### 10.3 在线得分与阈值

\[
\widehat G_j(c) = \widehat G^{\mathrm{disc}}_j(c),
\quad S_j(c)=\widehat G_j(c)-\lambda_{cov}C_j(c)-\lambda_{dup}D(c,M\setminus m_j).
\]

推荐起始搜索点（仅在价值标签归一化到约单位尺度后成立）：

| 参数 | 默认起点 | 需对照的搜索值 |
|---|---:|---|
| `λ_cov` | 0.05 | 0、0.02、0.05、0.10 |
| `λ_dup` | 0.02 | 0、0.01、0.02、0.05 |
| `acceptance_delta` | 0.0 | 验证集校准，建议包含 -0.02/0/0.02/0.05 |
| `max_replace_slots` | 27（保护锚点与近期窗口） | 消融：只保护锚点时为 31 |
| `calibration_target` | 增益正类 precision 优先 | 再看替换率/闭环成功率 |

不应把 `δ=0` 视为天然最优：回归误差可能造成边缘增益替换频繁发生。可设置迟滞 `min_update_interval_frames=4` 作为低算力保护，但事件可能被推迟；需统计并单独消融。v1 **先保留所有到达候选并逐条估值**，避免“被节流阈值间接控制替换”导致无法分析。

### 10.4 近似价值不确定性（后续增强）

若验证发现值预测分布异常或 OOD 误接受多，可训练 3 个不同种子小模型计算 `mean/std`，并采用 `S_LCB = mean(S)-κ×std(S)` 决策；建议初值 `κ=1`。v1 先用单模型和硬阈值完成基线；不确定性必须记录其额外推理耗时。

---

## 11. 在线算法：完整原子事务语义与可实现伪代码

### 11.1 插入 / 替换 / 拒绝

**v1.1 说明**：按 §6.1，`F < 32` 时每帧直接入库，之后记忆库始终满载，因此下面伪代码中的 `has_free_slot` 分支只在逐帧入库阶段触发，并且直接插入。`eligible` 只包含历史槽，并受 `phase_locked_replacement` 约束；锚点与近期窗口不参与替换，近期窗口在每次决策时单独刷新。**满库时**：

```python
def update_memory_with_candidates(candidates, bank, current_context, predictor, cfg):
    decisions = []
    for c in sorted(candidates, key=lambda x: (x.confirmed_at_frame, x.frame.frame_id)):
        if bank.contains_frame(c.frame.frame_id):
            decisions.append(log_decision(c, "reject", reason="already_present"))
            continue

        if bank.has_free_slot():  # 只在 F < 32 的逐帧入库阶段出现
            bank.commit_insert(c)
            decisions.append(log_decision(c, "insert", reason="framesamp_aligned_fill"))
            continue

        eligible = [j for j, m in enumerate(bank.slots)
                    if m.is_history
                    and (not cfg.phase_locked_replacement or m.phase == c.phase)]
        if not eligible:
            decisions.append(log_decision(c, "reject", reason="all_slots_protected"))
            continue

        per_slot_gain = predictor.predict_all_replacements(c, bank, current_context)
        scores = []
        for j in eligible:
            cf_bank = bank.hypothetical_replace(j, c)  # PURE，不改变原 bank
            cov = coverage_cost(cf_bank) - coverage_cost(bank)
            dup = redundancy(c, cf_bank.without_candidate())
            scores.append((per_slot_gain[j] - cfg.lambda_cov*cov
                           - cfg.lambda_dup*dup, j))
        best_score, best_j = deterministic_argmax(scores)  # 平分用稳定时间索引规则
        if np.isfinite(best_score) and best_score > cfg.acceptance_delta:
            bank.commit_replace(best_j, c)            # 事务提交
            decisions.append(log_decision(c, "replace", slot=best_j,
                                          score=best_score))
        else:
            decisions.append(log_decision(c, "reject", score=best_score))

    bank.assert_invariants()
    return bank, decisions
```

**逐条更新后的每个候选必须读取最新 bank**。不允许一次性对同一个旧 bank 计算 4 个候选收益，然后把它们无冲突检测地同时写入，造成多个候选争夺同一槽位。若以后要 batch 选多个候选，需显式求解组合优化或按序重评分。

### 11.2 推理接口的最小侵入改造

现有 `MME_VLA_Policy` 保持 `infer()`、`add_buffer()`、`reset()` 外部协议不变。包装逻辑示意：

```python
class ManagedMMEVLAPolicy(MME_VLA_Policy):
    def reset(self):
        super().reset()                 # 只对照原始基线时用全部历史 buffer
        self.manager.reset()
        self.observation_ring.reset()
        self.decision_idx = 0

    def add_buffer(self, obs_batch):
        if self.memory_mode == "baseline_framesamp":
            return super().add_buffer(obs_batch)
        for frame in self.encode_and_iterate_actual_frames(obs_batch):
            self.observation_ring.push(frame)
            self.manager.observe_frame(frame)     # 仅提议/确认候选并更新 bank
        self.step_idx = latest_frame_id

    def _prepare_history(self, inputs):
        if self.memory_mode == "baseline_framesamp":
            return super()._prepare_history(inputs)
        image, pos, state_raw, mask = self.manager.bank.pack()
        inputs["static_image_emb"] = image
        inputs["static_pos_emb"] = pos
        inputs["static_state_emb"] = self._normalize_state(state_raw)
        inputs["static_mask"] = mask
        return inputs
```

这只是接口草图。`ManagedMMEVLAPolicy` 的 `add_buffer()` 实现必须明确**观测批次什么时候到来、哪个调用对应动作完成**。如果框架在 `infer()` 前先统一调用 `add_buffer()`，且每次输入含当前观测，则可以在 `infer()` 前完成最新允许的更新；若调用链不同，需把 update 挂在 `action_complete()` 事件上。具体实际调用顺序由编码 AI 先在真实 evaluator 中记录 trace 后决定，**不能为了套伪代码而改变数据因果关系**。

在 `managed_memory` 模式下，**不要再无条件调用原始 `MemoryBuffer.add_buffer()` 把整条历史存入 `_history_feats`**；该结构会持续增长。应使用一个新建有界 ring buffer 存近期帧，历史永久只存在已经选中的 bank 槽里。原始模式保留旧代码不动。

### 11.3 异常处理和回退

- 某帧特征提取失败：保留旧 bank，不写入空数组冒充候选；log `encode_failed`。
- 状态缺失：如果 kinematics 不可用，禁用运动峰检测、保留 periodic；明确 log `event_detector_unavailable`。
- value predictor 输出 NaN/Inf：拒绝该候选，保留旧 bank；可配置回退 FIFO 但实验必须标注。
- bank 丢失/非法 shape：立即失败且给出可定位异常，不要静默重新初始化导致历史丢失。
- `reset()`：清空 pending 峰、source 计时器、候选队列、bank、跟踪器、所有跨 episode 缓存；语言缓存仅可按 prompt 文本复用。
- 场景发生 episode boundary / reset 后，禁止将上一个 episode 的记忆带到下一条轨迹。

---

## 12. 离线训练分布匹配：先 replay 后 teacher，再渐进迭代

价值模型只在原 FrameSamp 记忆快照上训练，部署却进入动态持久 bank，容易出现严重分布偏移。建议采取三段式：

**阶段 A：无学习策略建立在线可达记忆状态。** `hybrid_fifo`、`hybrid_similarity`、`hybrid_random` 和原始 FrameSamp 各生成轨迹快照；所有快照严格按当前观察序列因果重放。

**阶段 B：基于混合可达状态产生 teacher 数据、训练 predictor。** 有效样本按任务、episode、演示/执行阶段、候选来源分层。v1.1 中只有 F ≥ 32 的满载边界产生标签，不存在填充期样本。

**阶段 C：将训练好的 predictor 放入 replay，生成它真正会遇到的 M；取少量新快照增量生成教师标签，重复微调 predictor 1–2 轮。** 这比一次性离线标签训练后直接放入不同分布的线上管理器更可靠。

注意每轮的 teacher 标签仍由**同一个冻结 VLA**生成以保证可比；只变 replay manager 和快照分布。要记录 `teacher_base_checkpoint_hash`，避免标签混用不同策略版本。

### 12.1 Memory-as-Modulator 的策略适配时机

策略适配不是必经阶段，按 §15 Milestone P 的触发条件执行。可以触发的情形有两种：

- **证据驱动的适配**：§0A.6 判定非均匀记忆分布本身是障碍，并且分解实验无法定位到可修复的原因；
- **增益驱动的适配**：冻结策略加学习管理器已形成稳定可测的优势，希望进一步放大。

两种情形都按下面的流程进行，论文中分别报告：

1. 用冻结 value manager 重放专家数据，产生因果合法的新记忆序列。
2. 保留基础视觉与 VLM 主干，优先微调 Memory-as-Modulator 的 cross-attention/调制参数与必要的轻量适配层；是否冻结 Action Expert 其他参数取决于已有权重路径与 GPU 资源。
3. 继续使用原生 `compute_loss`，不引入额外混淆损失；分 train/val 检查 baseline 任务是否退化。
4. 适配后 teacher 与策略不再完全一致；如果需要继续训练 predictor，使用新适配策略重新生成至少部分反事实标签或明确做“旧预测器迁移”实验。不要混合两种 policy 生成的标签而不注明。
5. 保留 `base_frozen` 和 `memory_adapter_ft` 两条模型结果分别上报，证明增益不是全靠额外 fine-tuning 步数。

---

## 13. 配置文件：首版可落地建议

请创建 `configs/memory_management/event_value_v1.yaml`，**所有修改集中配置**，不得把下面数值散落在各实现文件。

```yaml
experiment:
  name: event_counterfactual_memory_v1
  seed: 17
  memory_mode: managed_memory          # baseline_framesamp | managed_memory
  value_mode: learned                  # fifo | random | similarity | oracle_offline | learned
  enforce_causality: true
  allow_future_inputs_at_inference: false

base_policy:
  frozen: true
  integration: modulation
  vision_backbone: existing_siglip
  checkpoint: ${ENV:BASE_POLICY_CKPT}  # 编码 AI 实际配置适配路径
  memory_token_budget: 512
  num_views: 1
  tokens_per_frame_per_view: 16
  memory_slots: 32
  use_original_temporal_pos_embeddings: true
  action_chunk_horizon: 20           # 必须校验实际 checkpoint

stream:
  sampling_timebase: observed_frame_id
  input_fps: null                    # 启动读取/记录真实值，不猜测
  ring_buffer_frames: 160            # 需覆盖 [R_F[0], F]，见 §6.1
  max_pending_candidates: 16
  max_candidates_per_decision: 4
  frame_timestamp_monotonic: true

periodic:
  enabled: true
  stride_frames: 16
  emit_initial_frame: true

event:
  enabled: true
  mode: kemo_kinematic_peak
  q_joint_indices: null              # 必须根据实际 state schema 填写
  motion_window_frames: 16
  peak_left_frames: 8
  peak_right_frames: 4
  peak_prominence_quantile: 0.75
  min_gap_frames: 8
  visual_encoder: dinov2             # 不具备资源时显式切 siglip_proxy
  visual_cosine_distance_threshold: 0.05
  require_visual_validation: true

candidate_merge:
  same_frame_merge: true
  temporal_merge_tolerance_frames: 2
  cosine_similarity_merge_threshold: 0.98
  keep_source_tags: true
  protect_distinct_known_stages: true
  max_candidates_per_decision: 4

bank:
  capacity: 32
  protect_initial_anchor: true
  protect_recent_d0_slots: 4        # 近期窗口 = even_sampling_indices(F,32)[-4:]
  admit_only_older_than_recent: true
  always_full_after_frame: 31       # 有效帧数 = min(F+1, 32)，与 FrameSamp 一致
  phase_locked_replacement: true    # 演示/执行同阶段替换；消融时设 false
  log_phase_slot_counts: true
  initialize_from_first_available_frame: true
  allow_duplicate_frame_ids: false
  chronological_pack: true
  position_embedding_from_original_time: true
  require_at_least_one_valid_slot: true
  release_unselected_history_outside_ring: true

score:
  future_discount: 0.7              # 与 teacher 一致
  lambda_coverage: 0.05
  lambda_redundancy: 0.02
  coverage_num_grid_points: 64
  redundancy_time_decay_frames: 64
  acceptance_delta: 0.0
  conservative_uncertainty_enabled: false
  reject_nonfinite_scores: true
  min_update_interval_frames: 0

predictor:
  path: ${ENV:VALUE_MODEL_CKPT}
  hidden_dim: 256
  set_layers: 2
  heads: 4
  ffn_dim: 512
  output_dims: 1                    # 主头；逐偏移辅助头可选
  inference_batch_over_slots: true

logging:
  output_dir: runs/memory_management/${experiment.name}
  log_every_candidate: true
  save_selected_frame_ids: true
  save_actual_memory_masks: true
  save_counterfactual_predictions: true
  save_timing_breakdown_ms: true
  save_feature_encoder_versions: true
```

**默认运行提示**：`VALUE_MODEL_CKPT` 不存在时，不准假装 `learned` 可用；应 fail-fast 或由显式 `value_mode: fifo` 启动工程 smoke。`input_fps`、关节 indices 和实际 action horizon 是必须通过当前用户项目观测后才能最终定稿的硬件/数据依赖参数。

### 13.1 Teacher 配置（另一个文件）

```yaml
teacher:
  base_model_frozen: true
  target_actions: expert_demo              # 禁止用策略自身输出作伪 teacher
  demo_source: train_split_h5              # 标签生产用 train；V-B 用 val 规划器示范
  future_index_unit: policy_decision
  future_offsets: [0, 1, 2, 3, 4, 5, 6, 7]
  future_discount: 0.7                     # 由 V-B 的 S8 校准后冻结
  horizon_valid_mask: true
  future_memory: freeze_history_refresh_recent   # A ∪ H_d^var ∪ R_u
  loss_action_dims: 8                      # 7 关节 + 夹爪；补零维另存
  prefix_kv_cache: true                    # 需 G0b 等价性测试通过
  common_random_numbers: true
  mc_samples: 16                           # 正式标签取满足 S1 ≥ 0.5 的最小值
  tau_sampling: stratified_beta_quantiles
  candidates_per_boundary: 2
  replace_slots_per_candidate: all_history # 27；成本过高时退回 8 槽抽样
  fallback_slot_sampling: [oldest, newest_history, nearest_visual, max_coverage_cost,
                           min_coverage_cost, random, random, random]
  phase_locked_replacement: true
  include_insert_samples: false            # 满载后不存在插入决策（§6.1）
  sigma_source: train_only_baseline_loss_distribution
  sigma_floor: 0.001
  eps: 0.000001
  do_not_use_future_in_predictor_features: true
  resume_idempotently: true
```

`fallback_slot_sampling` 仅在不能穷举时使用；实际能抽到几个不同的槽，由去重结果和受保护槽数量决定。`newest_history` 指历史槽中最新的一槽，不是近期窗口，也不是“未来最近”。

---

## 14. 详细验收测试：先保证正确，再谈成功率

### 14.1 单元测试最低清单

| 测试 ID | 具体输入/检查 | 验收条件 |
|---|---|---|
| UT-01 | 32 槽与 16 token/帧 | `[512,2048]`,`[512,768]`,`[512,8]`,`[512]` 不变 |
| UT-02 | 1、2、31、32 槽打包 | 每有效槽恰好 16 个 True；右 padding 正确 |
| UT-03 | 新 packer 与旧 FrameSamp 给定同索引 | 数值/位置/mask 与官方一致（声明 dtype tolerance） |
| UT-04 | 替换第三槽 | 恰好一个 frame_id 改变，其余槽内容不变，按时间重排 |
| UT-05 | 替换受保护锚点 | 强制拒绝 |
| UT-06 | 同 frame_id 重复候选 | 只保存一帧；来源合并 |
| UT-07 | 时间顺序/episode reset | 严格递增，不跨 episode 继承记忆 |
| UT-08 | 事件仅在 `f+k` 确认 | 之前不产生候选；确认后记录原 `f` |
| UT-09 | 相同 RGB、不同状态/阶段 | 不被粗糙相似度强行去重（如有可靠事件标签） |
| UT-10 | 动态 FIFO / 随机 / learned | 所有管理器共享相同 packer 与 token 预算 |
| UT-11 | 同帧替换相同帧 teacher | `G≈0` |
| UT-12 | 相同 teacher RNG/动作/观测 | 再运行 loss 相同、配对差稳定 |
| UT-13 | 未来 obs/actions 反向注入 | 运行时断言拒绝、能抓住泄漏 |
| UT-14 | 未来偏移超出轨迹末尾 | 有效性 mask 正确、无假标签；只要 o=0 有效即产生标签 |
| UT-15 | 同时到来多候选 | 顺序更新、每个候选重新查询最新 bank |
| UT-16 | predictor NaN | 原 bank 完整保留、可恢复 |
| UT-17 | `baseline_framesamp` flag 回归 | 固定种子下旧输入与动作输出不变 |
| UT-18 | 时间非常长（>4096 原始帧） | 位置编码溢出处理、无索引异常 |
| UT-19 | 近期窗口刷新，F ∈ {31, 32, 100, 467, 1339} | 近期窗口逐元素等于 `even_sampling_indices(F,32)[-4:]`；160 帧的 rolling buffer 能取到全部 4 帧；`recent_window_approx=false` |
| UT-20 | 阶段槽数，演示任务 | `phase_locked_replacement=true` 时任何替换都不改变演示/执行槽数；V-A 的 D4B/RNDB/JITB 与 D0 每个决策的阶段槽数相同 |
| UT-21 | 满载规则 | 对所有 F，有效帧数 = `min(F+1, 32)`，与 FrameSamp 相同；F ≥ 31 后不出现空槽 |
| UT-22 | RNDB 匹配 | 每个决策中 RNDB 删除集合 = D4B 删除集合；替换帧与 pin 同阶段、同时间分层；避开 GT 证据 ±4 帧；跨决策持久 |

### 14.2 在线因果审计

每次动作记录：

```json
{
  "decision_id": 37,
  "observed_cutoff_frame": 740,
  "latest_memory_frame_id_before_action": 724,
  "action_generated_from_memory_snapshot": "bank-ep12-d37",
  "observations_collected_after_action": [741, 760],
  "event_frame_id": 752,
  "event_confirmed_frame_id": 756,
  "memory_updated_for_next_decision": "bank-ep12-d38"
}
```

这里的数字只是**日志格式示例**，不代表真实实验。自动断言：所有参与第 `d` 次动作预测的记忆项 `frame_id <= F_d`；事件 `confirmed_frame <= F_d`；生成 `A_d` 后产生的新帧只允许在 `M_{d+1}` 或更晚版本出现。若任一失败，该 episode 的实验指标判为无效。

### 14.3 性能压力测试

- 100、1000、4000 个观测帧，分别测试 ring buffer 和 bank 的常驻内存随时间是否趋于稳定；需打印已选 32 帧特征/短期缓冲/视觉去重模型三种独立存储大小。
- 观测 burst：一次 `add_buffer` 交付 20 或 40 帧，不丢合法峰值，也不突破 pending 队列上限。
- 单次 `predictor.predict_all_replacements` 输出 shape `[32,1]`（启用逐偏移辅助头时为 `[32,1+O]`），包括保护槽和无效槽 mask；全 32 槽 batch 比逐槽调用更快或至少无明显异常。
- 统计 `base_vla_ms`、`event_detect_ms`、`dedup_encode_ms`、`predict_value_ms`、`manager_ms`、`overall_cycle_ms`，报告中位数/p95；不给出未经设备测试的实时延迟保证。

---

## 15. 分阶段实施顺序（编码 AI 严格执行）

### Milestone 0：审查用户仓库与冻结基线

**编码任务**：阅读实际 `policy.py`、`mem_buffer.py`、`history_pi0.py`、`dataset.py`、训练/评估脚本，定位 `add_buffer → infer → _prepare_history` 的实际调用顺序；读取 checkpoint 配置及数据 schema，形成 `baseline_manifest.json`，保存一次固定输入到 `baseline_fixture.npz`。

**验收**：在 `memory_mode=baseline_framesamp` 下，所有旧功能和固定种子评估不变，拿到真实 `q_joint_indices`、frame fps、action horizon；若无法确认，标记 blocker，不猜。

**v1.1 精简**：Milestone V 只依赖 Milestone 0 中的以下几项：

- checkpoint79999 的同进程逐位一致性检查；
- `add_buffer → infer → _prepare_history` 调用顺序的核对；
- val split 规划器示范能否生成（§0A.4 首日 blocker 检查）。

其余条目可以与 Milestone V 并行完成。

### Milestone V：两个前置验证实验（v1.1 新增，详见 §0A）

**编码任务**：

- 按 §0A.5 的文件清单实现 V-A（闭环 balanced 选帧对照）与 V-B（teacher 信噪比离线试验）；
- 两者互不依赖，可在不同 GPU 上并行；
- 复用 ACM 组件时一律复制到新目录并记录来源 SHA，不在 ACM 目录内修改。

**验收**：

- V-A 的有效性门（失败率 ≤ 2%、|C0| ≤ 6pp、选帧审计全部通过）和 V-B 的 G0a–G0e 全部通过；
- 产出 `v_a_report.md`、`v_b_report.md` 和 §0A.6 的联合决策结论。

在作出决策之前，不开工 Milestone 4 及之后的标签批量生产、predictor 训练和策略适配。

**决策后的路由**：严格按 §0A.6 的决策表和判定顺序执行。只有 V-A 显示非均匀记忆分布本身会显著伤害冻结策略（C3 退化），并且"先分析分布适配问题"的步骤都无法定位到可修复的原因时，才把 Milestone P 提前。

### Milestone P（条件触发）：非均匀记忆分布的策略适配

**触发条件**：同时满足以下两条：

- §0A.6 判定“分布适配是实际障碍”，或 Milestone 6 中 learned manager 的离线排序达标但闭环失败；
- 内容匹配、时间覆盖控制和 Oracle 对照都无法解释该失败。

**编码任务**：

- 在 train split 上，以 JITB 式抖动与 phase-balanced 事件插入构造非均匀记忆轨迹；
- 只微调 modulator 或轻量 adapter，与原始 FrameSamp 轨迹按等训练步数混合；
- 同时训练一个只用 FrameSamp 轨迹、等训练步数的对照 checkpoint。

**验收**：

- 适配后的 checkpoint 在 D0（FrameSamp）上不退化，非劣界 −5pp；
- 在 JITB 上，与 D0 的差距明显缩小；
- 用适配后的 checkpoint 重跑 V-B，确认 teacher 信号仍然满足 Go 条件。

触发 Milestone P 后，论文主结果必须同时报告冻结策略与适配策略两套数字。

### Milestone 1：不含学习的有界记忆框架

**编码任务**：实现 `FrameRecord`、`RollingObservationBuffer`、`MemorySlot`、`BoundedMemoryBank`、`ManagedMemoryPacker`、`ManagerMode=fifo/random`。覆盖原版适配仅用 feature flag 切换，新增单测 UT-01~07/15/17/18/19/20/21。分区、近期窗口刷新和阶段记账直接复用 Milestone V 中经过验证的 `partition.py` 与 `phase_balanced_fill.py`。

**验收**：FIFO 与随机能完成完整仿真 episode；输入模型的四张量始终兼容；长轨迹内存不线性增长；初始/末尾边界正确；冻结 base VLA checkpoint 的动作接口不变。

**实施状态（2026-10-23）**：组件、实例级 feature flag 和验收流水线已实现；测试覆盖上述 UT 及官方 packer 对照、原帧位置编码到10000、6201帧有界压力和长演示阶段配额。160帧 ring 超出精确近期跨度时显式记录近似，不读历史磁盘回填。工具环境 NVIDIA 驱动不可用，真实 checkpoint 动作逐位回归与 FIFO/随机各3场 val episode 尚未执行。运行 `ecm_vla/run_milestone1_20261023.sh`；只有 `ecm_vla/results/M1_acceptance_20261023/acceptance.json` 的 `passed=true` 才完成本 milestone。文件/接口/测试/风险清单见 `ecm_vla/reports/milestone1_20261023.md`。

### Milestone 2：周期 + KEMO 式事件检测

**编码任务**：实现 kinematics saliency、causal peak、视觉过滤、source merge、事件队列、诊断绘图。先对已存真实轨迹离线逐帧重放，再在仿真在线运行；至少导出事件显著性随时间曲线和被选帧缩略图。

**验收**：在线重放与离线因果重放事件 ID 一致；不会提前确认事件；周期候选长期连续；记录关键事件人工抽查的 precision/recall、误触发、漏检和平均滞后。若事件分数几乎恒定，优先排查 state 单位/采集频率，不能仅降低阈值掩盖。

### Milestone 3：Teacher 的 1 条可验证标签

**编码任务**：直接以 V-B 的 `cached_flow_loss` 和 `teacher_probe` 为基础，改为 train split 专家示范，并按 §13.1 配置；对 1 个合法边界、1 个候选、1 个替换槽，计算偏移 0..7 上的 `L_o(H_d)` 与 `L_o(H_d^{swap})`（近期窗口同步刷新）；补充测试 UT-11~14。

**验收**：同帧替换增益约 0；重现性与无泄漏通过；输出完整标量及 metadata；核对形状、eval sampling 时序与 mask 正确。

### Milestone 4：批量生成标签与可信度诊断

**编码任务**：由 100 个合法边界压测后扩到 1k–5k（最终规模按实测成本决定）；默认穷举 27 个历史槽，成本过高时退回 8 槽抽样；可断点恢复标签存储；分析 teacher gain 分布、正负比例、逐偏移相关性、split-half 可靠性、事件与周期子集区别；在 train 标签上复算 V-B 的 S1–S8，确认与 val 结论一致。

**验收**：标签质量具备可学习信号；`valid_horizons` 与 train/val split 无泄漏；统计采样耗时和吞吐；提供未来损失比较的 3–5 个人工可解释案例。

### Milestone 5：训练价值预测器并离线选择阈值

**编码任务**：先 Huber，后排序；训练和保存最佳 val checkpoint，导出预测真值散点、MAE（主头及可选的逐偏移头）、Spearman、Top-1 regret、阈值精度曲线；将 predictor 放回离线 replay 检验替换后状态分布。选择 `δ, λ_cov, λ_dup` 必须依据 val。

**验收**：排序与 gain-sign 指标至少优于常数预测、简单视觉相似度启发式和 V-B 中的 KEMO 显著性启发式；没有则停在该阶段并诊断标签，而不是继续到闭环声称创新。

### Milestone 6：冻结基础策略的闭环比较

**编码任务**：开展第 16 节消融；记录任务成功率、子任务完成率、事件覆盖、替换率、失效原因、延迟、峰值 GPU/CPU RAM。所有方法相同任务、动作块执行频率、checkpoint、训练数据划分和最终 512 token 预算。

**验收**：在至少一组记忆依赖任务上，有可重复且统计上可信的收益，且不存在重大时间泄漏与性能崩溃。

若失败，按以下顺序诊断：

1. 内容匹配：所保留的记忆是否包含真正决策所需的证据（Oracle 对照）；
2. 时间覆盖：与等覆盖的 JITB 式对照比较；
3. predictor 误差：与 B15 teacher-greedy 上界比较；
4. 只有以上三项都排除后，才考虑触发 Milestone P。

### Milestone 7（条件执行）：最小策略适配及重新审计

v1.1 说明：Milestone 7 与 Milestone P 合并执行，只在 Milestone P 的触发条件成立时进行，不再是必经阶段。

**编码任务**：使用 learned manager 重新构造训练记忆轨迹，微调 modulator/轻量 adapter，记录训练步数/计算量，做同等训练预算对照，并复测 freeze teacher label 的适用性。

**验收**：收益归因清晰，保留 `frozen_base + learned_manager` 主结果和 `fine_tuned_base + learned_manager` 次结果，不以适配阶段遮蔽算法的真实贡献。

---

## 16. 实验矩阵：必须控制候选来源与淘汰策略

| ID | 候选机制 | 记忆更新策略 | 用途 |
|---|---|---|---|
| B0 | 原版 FrameSamp（每次全历史均匀重采样） | 原样 | 必需主基线，保持已复现成绩 |
| B1 | 周期流 | FIFO | 持久记忆与全历史帧采样差异 |
| B2 | 周期流 | 相似度策略 | 不使用事件与学习的传统管理 |
| B3 | 周期流 | 反事实价值 | 单独验证价值引导 |
| B4 | 周期+事件 | FIFO | 单独验证事件候选效果 |
| B5 | 周期+事件 | 随机替换 | 排除单纯候选增加的收益 |
| B6 | 周期+事件 | 相似度替换 | 排除基于视觉变化筛选已足够的可能 |
| B7 | 周期+事件 | 只用 o=0 的价值（γ=0） | 近视价值对照 |
| B8 | 周期+事件 | 不折扣的价值（γ=1） | 远期价值对照 |
| B9 | 周期+事件 | 折扣价值，无覆盖和冗余 | 验证真实价值增益 |
| B10 | 周期+事件 | 折扣价值+覆盖，冗余为 0 | 覆盖消融 |
| B11 | 周期+事件 | 折扣价值+冗余，覆盖为 0 | 冗余消融 |
| **B12** | **周期+事件** | **折扣价值+覆盖+冗余** | **完整方法** |
| B13 | 周期流 | 有界流式均匀（满载时步长加倍、隔帧淘汰） | 有界内存下最接近 FrameSamp 的启发式；完整方法必须胜过它，才能说价值学习有用 |
| B14 | 周期+事件 | 按 action-to-memory 注意力质量淘汰（H2O/SnapKV 式） | 排除"注意力分数已足够"的可能 |
| B15 | 周期+事件 | teacher-greedy oracle：每次决策直接用 teacher 真值选槽 | 只做离线/开环上界，用于分解 predictor 误差，不进入闭环主表 |

补充说明：

- **候选总量必须受控**。事件检测可选 `KEMO式纯关节峰+视觉去重`、`视觉阈值事件`、`随机等数量事件候选`，但候选总量要相同；否则事件方法增加更多候选后，提升不一定来自准确捕获关键状态。
- **所有方法共享 §6.1 的分区和保护规则**：锚点 1 槽、近期窗口 4 槽同步刷新、`phase_locked_replacement`、满载规则。每个决策的有效帧数都与 B0 相同，即 `min(F+1, 32)`。
- B1–B15 中，只有"选哪些历史槽"这一项不同。若某个方法需要放开保护规则，单独列为消融项，不进入主表。

### 16.1 主要指标与定义

- **任务成功率**：按 benchmark 官方成功判据计算，`success/trials`；子任务完成率按官方脚本。
- **事件检出**：对少量人工标注关键状态转变计算按容差窗口匹配的 precision/recall/F1；真实关键事件标注不能由本算法自身打分替代。
- **候选覆盖率 vs bank 覆盖率**：分别计算关键事件出现在候选列表比例与最终记忆中比例。
- **误判/重复动作率**：明确动作误判或重复尝试的检测定义，不能以人为粗略观察代替可复现统计。
- **淘汰代价**：对小型诊断集重新运行 teacher 量化被淘汰记忆造成的 loss 增量。
- **预测器误差**：主头与逐偏移的 MAE、Spearman、Top-1 regret；以及相对 B15 teacher-greedy 上界的差距。
- **记忆构成**：每个决策的演示槽数/执行槽数、相对 B0 被删除的历史槽数量与位置、近期窗口完整率（应恒为 100%）。
- **效率**：512 memory tokens、候选数量、bank 占用率、每决策替换数、p50/p95 延迟、CPU/GPU 额外内存与总模型调用数。

### 16.2 数据划分与统计协议

至少按 episode_id 划分 train/val/test，优先跨任务/场景另留一个 OOD 集。

v1.1 的划分用途：

- RoboMME 的 val split 用于 Milestone V 以及所有超参数和阈值选择；
- test split 只用于最终报告；
- ACM 已在 test split 的 ID 0–19 上反复诊断，因此最终报告要么使用 test 的其余 ID，要么全量报告并注明这批 ID 曾被查看。不同 baseline 使用相同测试种子、目标配置、随机初始化和环境版本；若可行，按配对 seed 报告成功率差以及 bootstrap 95% CI。不要在测试集上选择 `δ`、事件阈值、`λ` 或模型 checkpoint。汇报平均值同时展示分任务明细；只看总体提升会掩盖计数、遮挡、模仿任务之间的巨大差异。

若结果仅显示离线 `G` 的 MAE 下降，但无闭环成功率提升，论文只能宣称“提高了离线预测效用建模”，不能写成“验证了长期执行性能改善”。

### 16.3 记忆预算消融（v1.1 新增）

K ∈ {4, 8, 16, 32} 帧（对应 64/128/256/512 token）：

- 每个 K 都有同 K 的 B0 参照，即 `even_sampling_indices(F, K)`；该 checkpoint 是按 32 槽训练的，因此小 K 下 B0 本身也会退化，必须与同 K 参照比较。
- 近期窗口槽数为 `max(1, K/8)`，锚点固定 1 槽，其余为历史槽。
- 对比的方法：B0、B13、B5（随机）、B12（完整方法），必要时加 B9。
- 预期是 K 越小，选择越重要。若完整方法相对同 K B0 的优势随 K 减小而增大，这是"价值引导选择"最直接的证据。
- K=4 时历史槽只有 2 个，结果只作趋势参考。
- 预算消融使用 V-A 的任务协议与种子协议，统计方法相同；只在主实验确定后进行。若用于最终报告，评估 ID 按 §16.2 的划分用途取自 test split。

---

## 17. 当前最重要的风险与防范

1. **采样语义错位**：原 FrameSamp 是全历史重采样，新增周期流是固定间隔候选。论文和代码中必须区分这两个名称，B0 必须是真原版。
2. **事件数据频率不足**：如果每个策略决策只有 1 帧，运动峰值检测到的不是原始高频接触相关状态。必须检查系统是否能保存动作块执行中的中间帧；不能暗中用未来补值。
3. **历史缓冲无界增长**：原 `MemoryBuffer._history_feats` 全历史存储不能照搬到严格 bounded online bank。
4. **未满库的“等预算”逻辑错误**：空槽插入 vs 不插入虽然都打包 512 长度，但有效 token 数不同。v1.1 改为 F ≥ 31 后始终满载（§6.1），从源头消除这个问题；此后所有方法的有效帧数都与 B0 相同。
5. **未来窗口偷偷重复更新记忆**：teacher 必须冻结历史槽，只比较当前替换的直接预测效用，否则标签不可归因。但近期窗口必须同步刷新，见风险 9。
6. **随机噪声造成假价值**：同一未来 `o_u,a_u` 不代表同一 Flow Matching 随机条件；应显式复用 `noise,time` 与预处理随机源。
7. **被遮挡状态不在单帧表现**：外观相近但任务阶段不同的帧可能恰是最关键记忆，不可仅依据 cosine 删除，必须引入时间/阶段防护与对照。
8. **离线代理和闭环回报不一致**：正确的 imitation loss 估计不等于正确闭环动作选择，必须做任务级控制实验和失败恢复分析。
9. **近期上下文被删除（v1.1 新增）**：ACM 的 `fill()` 在插入证据帧时，87–100% 的被删帧是最近的均匀帧，导致 D2–D4 混杂了"插入证据"与"删除近期上下文"两种效应。v1.1 的防范措施：
   - 在线管理器、teacher 和全部基线都保护并同步刷新 `even_sampling_indices(F,32)[-4:]`；
   - V-A 用 C1 量化这一效应；
   - UT-19 和选帧审计负责守住这条约束。
10. **自引用的伪 teacher（v1.1 新增）**：ACM 的冻结反事实实验以 D0 策略自身的动作为目标，测到的是"偏离 D0 的程度"，不是记忆的价值。v1.1 的 teacher 一律以专家示范动作为目标（`target_actions: expert_demo`）。
11. **测试集污染（v1.1 新增）**：ACM 已在 test split 的 ID 0–19 上反复诊断和选型。Milestone V 及之后的一切选择都在 val split 上做，最终报告按 §16.2 处理。
12. **噪声下的过度解读（v1.1 新增）**：每任务 20 个 episode 的单次闭环，A/A 差异约为 2–3 个 episode。任何单个闭环对比都不能单独决定方法路线（例如"是否存在选择器锁定"）。每个闭环结论都必须同时给出：
    - 同批次的 D0 重复（C0）；
    - 多种子分层配对 bootstrap；
    - 预先声明的非劣与等价界限，并按 §0A.3 的表述规则报告。"不显著低于"不等于"等价"。

---

## 18. 推荐的下一条“交给编码 AI 的主指令”

> 请以本文件 `Event_Aware_Counterfactual_Memory_Implementation_Plan.md` 为**唯一的 v1.1 工程主规范**，在已有 MME-VLA `FrameSamp + Memory-as-Modulator` 复现基础上增量实现。
>
> **执行顺序**：首先只做 Milestone 0 的精简部分（§15），然后做 **Milestone V**，即 §0A 的 V-A 与 V-B，两者可以并行；最后按 §0A.6 给出决策结论。在决策之前，不开工标签批量生产、predictor 训练和策略微调；不预设选择器锁定存在。
>
> **Milestone 0 的检查项**：
> - checkpoint79999 的同进程逐位一致性；
> - `add_buffer/infer` 的调用顺序；
> - 动作块执行期间是否保存全部环境观测；
> - val split 规划器示范能否生成（这是首日 blocker 检查）。
>
> 保留原 `baseline_framesamp` 分支，并输出 `baseline_manifest.json`。
>
> **Milestone V 的要求**：按 §0A.5 的文件清单实现，所有诊断只用 val split。V-A 先通过 CPU 选帧审计和 UT-20、UT-22，再上 GPU。V-B 先通过 G0a–G0e 正确性门，再批量运行。
>
> 决策结论为 Go 之后，才进入 Milestone 1：实现有界 `MemorySlot/Bank/Packer`、FIFO/随机控制模式、四张量 shape 和数值等价性测试。在任何一项关键输入（真实关节索引、实际 FPS、checkpoint action horizon）无法确认时标出明确 blocker，禁止猜测。每一个 milestone 产出：①修改文件清单；②关键接口与 shape；③测试命令和结果；④运行日志；⑤剩余风险；⑥独立 Git commit。当前阶段完成并通过验收后再进入下一 milestone。禁止预先重构已经复现的 Action Expert / Memory-as-Modulator 结构，禁止让在线功能读取未来动作/观测标签，禁止在未经测量时报告性能提升。

此主指令可在 Milestone V 决策和 Milestone 1 验收后，按同一格式依次替换为 Milestone 2~6；Milestone P/7 只在触发条件成立时下达。不要一次要求编码 AI 修改十几个模块、训练全部模型和跑完所有消融，避免错误无法追踪。

---

## 19. 交付物清单与最终完成定义

**代码**：有界历史缓冲、周期采样、因果事件检测、候选合并、记忆 bank/packer、可切换 FIFO/随机/相似度、冻结反事实 teacher、折扣 value predictor、在线 score manager、baseline 回退、测试。

**配置**：固定的主 YAML、teacher YAML、训练 YAML、每个消融独立配置；checkpoint hash、数据拆分 manifest、训练随机种子及运行环境。

**数据**：离线缓存特征索引、候选元数据、反事实标签 metadata、训练/验证划分、重放内存快照、事件人工检查子集。

**诊断图**：事件峰值-时间曲线及被选帧图、真实/预测 gain 散点、主头与逐偏移 MAE、Milestone V 的 S1–S8 诊断图、Top-1 regret、时间覆盖与记忆条带可视化、成功率分任务图、延迟占比图。

**验证报告**：

1. 冻结旧基线可回归；
2. 新记忆输入与原型完全兼容且总策略预算严格 512 token；
3. teacher 具有可复现的有效反事实学习信号；
4. predictor 能超越常数/相似度基线进行替换收益排序；
5. 完整方法在同预算、同冻结策略、同评估协议下闭环可复现地优于有代表性的基线；
6. 所有性能结论有可追溯配置、日志和统计结果；
7. 策略适配的贡献与记忆管理贡献可单独归因。

**完成定义**：不是“文件都写完了”，而是满足 1~7 的验收并可从干净环境复现实验。若第 5 条未成立，也应保留完整失败分析，不得将离线预测收益包装为闭环机器人成功率提升。

---

## 附录 A. 编码 AI 开始前必须自动发现的项目差异

下面是需要自行检测并写进 `baseline_manifest.json` 的清单：

```text
[ ] 当前 repo commit / working tree diff / Python & JAX versions
[ ] 实际 checkpoint 的 policy config 和 action_horizon
[ ] 观测图像 shape、固定视角名称、RGB dtype / 归一化范围
[ ] 当前状态数组语义：真实关节角/夹爪/末端 pose 的索引和单位
[ ] 观测采集 FPS 与 policy.infer 决策调用频率
[ ] add_buffer 与 infer 是否共享同一最新 observation，谁先执行
[ ] Action chunk 执行是否返回完整中间观测而非只有终帧
[ ] train Dataset 中 step_idx/epis_idx/exec_start_idx 的真实语义
[ ] 当前 MemoryBuffer 是否永久缓存每个历史帧
[ ] 位置编码是否对长于 4096 帧的轨迹正常工作
[ ] 自己复现版本的 FrameSamp、Memory-as-Modulator 与官方差异
[ ] 是否可提取 PaliGemma 冻结文本嵌入及复用当前 SigLIP 特征
[ ] 是否具备 DINOv2 资源；否则计划 siglip_proxy 标记
[ ] GPU 显存预算、JIT 编译时间、teacher 每 forward 实际耗时
```

## 附录 B. 版本与术语备注

- `FrameSamp`：原 MME-VLA 基于截至当前时刻的完整历史均匀重采样；`periodic sampler`：本项目持续输出候选的固定周期发生器。二者不是同一个算法。
- `KEMO-style`：运动学减速显著性、因果峰确认、视觉去重的设计思想；本项目 v1 的简化窗口参数及可替换视觉编码器属于新实现，须明确披露。
- `counterfactual gain`：冻结策略在同一**未来专家轨迹**上的动作预测损失改善，不直接等同闭环成功率、因果任务回报、Q 值或优势函数。
- `persistent memory`：真正有界保留的选中历史；`rolling candidate buffer`：短期有界的事件检测/候选队列；`offline feature cache`：离线监督计算所需的外部缓存，不允许被在线管理器随意查询完整未来轨迹。
- 本规范为第一版经过接口核对的**可检验设计**，其中所有阈值、权重、时间窗口及网络宽度都必须经过实测验证，不能视为已取得实验支持的结论。
