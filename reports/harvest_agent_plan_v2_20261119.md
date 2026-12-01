# 指令可寻址、结果可核验的苹果选择性采摘系统：落地方案

版本 v2.0，2026-11-19（北京时间）。工程代号沿用 HarvestMem，本方案内部简称 HM4。

本文档接替《HarvestMem 工程方案复盘与实施计划 20261119》（下称 v1.0）。v1.0 中已经定下的边界（保留旧代码、VLA 只吃 RGB、深度只给 Harness）继续有效；v1.0 没有写清的部分（Harness 读写、目标如何告诉 VLA、实验怎么排、论文怎么讲）由本文档给出可直接执行的规定。

### 结论先行

1. 系统分四层：Qwen 把口语指令编译成合同；Harness 依据果实台账求解目标队列、派发技能、核验、结算；VLA 只执行 `pick(目标)` 和 `home` 两个技能；SAM3 加 RGB-D 只在机械臂回到休息位时扫描一次。
2. 路线由一个闸门实验决定：在 3 个固定布局、位置抖动 2.5 厘米的条件下，全程 VLA 能否按指定目标摘对（摘对率不低于 0.95，进篮率不低于 0.90，并且明显好于轨迹回放）。通过则全程 VLA；不通过则退到已验证过的“规划器送到果前、VLA 做接触操作”。两种情况下 Harness、感知、Qwen 的设计不变。
3. 目标怎么告诉 VLA，同时比较四种方式：提示词文本、槽位编号嵌入、锚点坐标、图像标记。示教数据的采摘次序必须随机（旧数据次序固定，是当时目标信息不起作用的原因），训练必须成对采样（L2 实验里条件通道开始起作用时用的就是成对的反事实监督）。
4. Harness 新增的核心能力是核验“摘下的是不是指定的那个”，并对每条约束出具有证据的结算。评测里把系统的自我报告与真值对照，统计虚报成功率。
5. 论文的可靠证据预计来自扰动任务和自我报告审计，其次是“所指对象已不可见”的任务。在无扰动的数量和属性任务上，去掉 Harness 的对照组可能并不差，不要把论点押在那里。
6. 我没能检查 MuJoCo 果园包，也没有实跑 SAM3 和 Qwen3-VL。相关内容都标了【待核实】。

---

## 0. 阅读说明

### 0.1 三种标记

文档里的每一条陈述属于下面三类之一，凡是容易混淆的地方都打了标记。

| 标记 | 含义 | 使用方式 |
|---|---|---|
| 【已核实】 | 我在服务器 `/media/fulei/fuleivla/ecm_vla` 上读过代码或报告确认的事实 | 可以直接引用 |
| 【设计】 | 本方案新提出的规定，尚未实现 | 按文档实现，实现后用验收标准检验 |
| 【待核实】 | 我没有条件确认的假设 | 实现前先核实，核实结果与假设不符时按文中写明的替代做法处理 |

### 0.2 我没有核实的东西

1. MuJoCo RM75 果园包（`mujoco_orchard_RM75.zip`）在你本地机器上，服务器上没有，也没有 `mujoco` Python 模块。文中关于它的描述全部来自 v1.0 文档，属于【待核实】。
2. SAM3 / SAM3.1 权重和代码在服务器上不存在，接口细节来自官方仓库说明，没有实跑过。
3. Qwen3-VL 的显存和 vLLM 结构化输出来自公开资料，服务器上只有 `Qwen3-4B` 文本模型权重。
4. 旧 SAPIEN 环境的控制频率我没有在代码里找到显式设置，按 ManiSkill 默认值 20 Hz 写。实现第一步用 `env.unwrapped.control_freq` 确认。
5. 在修正后的配置（绝对关节目标、每次执行 4 步）下，全程 VLA 在多于一个布局上能否成功，服务器上没有任何记录。这是整个方案最大的未知量，由第 8.2 节的闸门实验回答。

### 0.3 术语

| 术语 | 含义 |
|---|---|
| 槽位（slot） | 树上一个固定的挂果位置。一个布局有 4 到 6 个槽位 |
| 布局（layout） | 一组槽位的标称位置。每一局在标称位置上加小幅抖动 |
| 锚点（anchor） | 一个果子球心在机器人基座坐标系下的三维坐标 |
| 果实台账（ledger） | Harness 维护的果子列表，每个果子一条记录 |
| 任务合同（contract） | Qwen 把自然语言指令转成的结构化约束，JSON 格式 |
| 技能（skill） | Harness 交给 VLA 执行的一个单元。只有两种：`pick(id)` 和 `home` |
| 结算（settlement） | 一局结束时 Harness 对每条约束给出的结论：满足、违反、无法确认 |
| 裁判（evaluator） | 用仿真真值判定成败的独立程序。系统运行时读不到它的数据 |

---

## 1. 目标、边界与总体判断

### 1.1 要实现的能力

用户用一句自然语言下达采摘要求，系统在一棵已知的树上把要求执行完，并报告每条要求是否达成。要求分五类：

| 编号 | 类型 | 例子 | 难点 |
|---|---|---|---|
| T1 | 数量 | “摘 3 个放进篮子” | 篮子不在相机视野内，数量只能靠记录 |
| T2 | 属性 | “只摘熟的大果” | 必须摘对具体的果子，摘错一个就失败 |
| T3 | 顺序 | “从下往上摘”“先摘 2 号再摘 5 号” | 每摘一个场景都变，编号必须稳定 |
| T4 | 模糊与复合 | “挑两个最红的，最上面那个别动”“熟的不够 3 个就拿半熟的凑” | 语言要转成可检查的约束 |
| T5 | 所指对象已不可见 | 开局看过成熟度，之后光照变化、果子全部变灰；仍要求“摘刚才熟的那几个” | 只有记录能回答 |

外加一组扰动条件 T6（落果、抓空、运送途中掉果、中途改指令），以及一个可选项 T7（存在遮挡先后关系时的采摘次序）。

### 1.2 不做的事

1. 不追求换一棵没见过的树也能摘。VLA 在固定的几个布局上采数据训练，测试时布局相同、果子位置有抖动、属性和已摘状态随机。没见过的布局只作为附加探针报告。
2. 不让 VLA 负责计数、记忆、判断停止。这些全部交给 Harness。
3. 不把 Qwen 放进控制回路。Qwen 只在开局、改指令、约束无法满足时被调用。
4. 不声称“采摘路径最短”。每摘一个果子都要回篮子上方，总路程与次序基本无关。
5. 不声称 VLA 比传统规划器更灵活。灵活性来自 Qwen 和 Harness，换成规划器执行同样灵活（见 1.4 节第 3 条）。

### 1.3 十条关键决定

| 编号 | 决定 | 理由 |
|---|---|---|
| D1 | 技能只有两种：`pick(id)`（从休息位出发，摘指定果子，放进篮子，回到休息位）和 `home`（从任意姿态张开夹爪回休息位） | 【已核实】休息位就在篮子上方。每次 `pick` 的起点和终点都是同一个姿态，起点分布窄，最容易拟合 |
| D2 | 停止不交给 VLA。任务结束时 Harness 直接下发休息位关节目标并保持 40 步 | 【已核实】M2 的 3/18 和 1/18 主要败在停止后保持不住，属于控制精度问题。D1 让 `pick` 结束时本来就在休息位，停止只是不再派下一个技能 |
| D3 | 目标通过条件通道告诉 VLA，不靠提示词文本 | 【已核实】L1 只训练条件模块时翻转 0/80；L2 加上成对反事实监督后 26/32、28/32。文本通道的不敏感结论受数据污染，但条件通道有正面证据 |
| D4 | 目标条件做三个版本并行比较：槽位编号、锚点坐标、图像标记，外加文本作对照。按闸门的闭环进篮率选用，规则预先写定 | 哪一种在抖动布局上最稳是经验问题。我的预判是锚点坐标最稳，但按闸门结果定 |
| D5 | VLA 用无历史版本（NM），每个技能开始时不带上一技能的任何帧 | 【已核实】稳定单布局检查点的停止依赖绝对时间捷径（清空历史 0/6）。E4b r1 中 NM 与 K0 持平（Count 58/60 对 58/60） |
| D6 | 台账靠“回到休息位时扫描一次”更新，果子按三维锚点关联，不做逐帧视频跟踪 | 果子挂在树上不移动。SAM3 流式跟踪误检更多。按锚点关联更简单，也不怕机械臂遮挡 |
| D7 | “摘下的是不是指定的那个”用两个独立来源判定：合爪时夹爪中心离哪个锚点最近（正运动学），以及回到休息位后哪个锚点空了（RGB-D） | 属性和顺序任务的成败取决于摘对果子。旧系统没有这个判定 |
| D8 | Qwen 输出声明式合同，由确定性程序对照台账解析成目标队列 | 落果、抓空后可以不调 Qwen 直接重新解析。合同可以逐条检查和结算 |
| D9 | 全程 VLA 是目标方案；规划器送到果前加 VLA 局部操作是已验证的保底方案。用闸门实验决定走哪条 | 【已核实】保底方案 Count 58/60。全程 VLA 多布局没有有效证据 |
| D10 | 所有模块只通过 `EnvAdapter` 接口接触环境。闸门实验和 Harness 开发在旧 SAPIEN 环境上做，MuJoCo 环境并行搭建 | 旧环境有篮子、休息位、示教器、数据集，立即可用。MuJoCo 包目前缺这些 |

### 1.4 我与你的设想不一致的地方

你要求我不要迎合。下面四点是我认为你的设想需要修改的地方，后文按修改后的版本展开。

1. “面前就那几个果子，摘某个编号是能拟合出来的”——方向可行，但有三个条件你没有提。
   - 示教数据里的采摘次序必须随机。【已核实】旧数据集里示教器永远按 y 坐标从大到小摘，所以提示词里的目标是冗余信息，模型不看它也能做对。这是“VLA 不听目标”结论被污染的原因，也说明同样的数据再训一遍还是学不会编号。
   - 示教数据必须覆盖“其他果子已被摘掉任意子集”的场景状态，否则摘到第三个时画面超出训练分布。
   - 果子的颜色和大小必须与槽位编号无关地随机化，否则模型会把编号绑到外观上。
2. “带编号的只是保底”——我建议把它从保底提到主对比。编号嵌入、锚点坐标、图像标记三种方式谁更稳，本身就是一个值得报告的结果，也是审稿人会问的问题（HarvestPoint-ACT 用的就是坐标条件，MaskWAM 用的是首帧掩码）。
3. “和传统方法相比的优势是灵活采摘”——这个说法站不住。灵活来自 Qwen 把语言转成约束、Harness 按约束派发目标，执行器换成规划器同样灵活。论文里 VLA 的定位应写成“不需要显式几何模型和碰撞模型的执行器”，并用规划器执行作为参照组如实报告差距。如果 MuJoCo 环境的柔性枝叶让规划器明显变差，再谈 VLA 的优势；没有这个证据就不谈。
4. “对比实验只要不带 Qwen、不带 Harness”——这两组需要定义得可被审稿人接受。“不带 Harness”不能是一个故意做弱的版本。我给出的定义是：Qwen 在每个技能结束时看当前图像直接说下一个摘谁，没有台账、没有事件核验，并且额外给一个带对话历史的加强版。另外还必须加一组“轨迹回放”基线，证明 VLA 不是在背几条轨迹。

### 1.5 可行性总评

| 环节 | 把握 | 依据 |
|---|---|---|
| Harness 计数、放果确认 | 高 | 【已核实】97/97 次放果写入正确，1202/1202 次查询正确（仅限无扰动场景） |
| 规划器送到果前 + VLA 局部操作 | 高 | 【已核实】E4b r1 Count 58/60 |
| 条件通道改变 VLA 行为 | 中高 | 【已核实】L2 在新布局上 26/32、28/32，但那是“继续还是停止”的二选一，不是在 5 个果子里选一个 |
| 全程 VLA 按编号摘（固定布局加抖动） | 中 | 仅有单布局 20/20 的记录，且只有两条轨迹。到达段端点标准差 3 到 8 厘米，是最难的一段 |
| SAM3 + RGB-D 台账 | 中高 | 【已核实】SAM-FDM 离线锚点误差中位数 0.34 厘米。SAM3 未实测 |
| Qwen 合同解析 | 中高 | 同类工作（From Vision to Harvest、Ge 等）已显示零样本 JSON 输出可用。本项目未实测 |
| 扰动下的事件核验 | 中 | 新增判据，没有历史数据 |
| MuJoCo 环境补齐 | 中 | 需要自己加篮子、休息位、腕部相机、摘果逻辑、示教器。包未检查 |
| 真机 | 低到中 | 需要可反复挂回的假果树。不作为论文成立的前提 |

---

## 2. 证据基础

这一章回答“哪些旧结论可以拿来做设计依据”。只列对本方案有约束力的条目。

### 2.1 可以直接依赖的结论

| 结论 | 证据 | 对本方案的含义 |
|---|---|---|
| 放果事件可由夹爪张开量和夹爪中心位置可靠检测 | `ReleaseTrigger`：两指张开量均不小于 0.0392 米连续 3 帧，且夹爪中心在篮口上方。97/97 正确 | 直接复用 |
| 手里有没有果可由合爪后的指间距判断 | `ReceiptMemory`：最近 5 个合爪指令步的指间距余量取中位数，阈值 0.02267670 米。正样本 0.0454 到 0.0551，负样本 0.0 | 直接复用。阈值换夹爪或换果径后必须重新标定 |
| 条件通道加成对反事实监督能改变决策 | L1 边界翻转 0/80；L2 新布局严格成对 26/32、28/32，失败集中在 N=2 和 N=4 | 目标条件模块沿用同一接入点；训练采样必须成对；条件模块之外的参数也要放开 |
| 规划器到位后 VLA 的抓取、运送、放果稳定 | 下一个果放入 60/60、16/16；E4b r1 Count K0 58/60、NM 58/60 | 保底方案成立；NM 不比 K0 差 |
| 绝对关节目标、每次执行 4 步、关节指数平滑 0.5 是稳定的执行配置 | 检查点 `runs/harvestmem_v3_S2_count_absolute_20261116/.../399` 采用这套配置；同系列的 `count_stable_v2` 在单布局上 20/20 | 新训练一律用这套配置 |
| 一局多次采摘的成功率按次数连乘衰减 | 单次 0.958 时 10 次约 65%；单次 0.90 时约 35% | 必须有检测到失败后的有限重试 |

### 2.2 受配置问题污染、不能作为依据的结论

| 旧结论 | 污染来源 | 处理 |
|---|---|---|
| “VLA 学不会到达”（多布局 Count 0/40、0/60） | 增量关节动作、每次执行 16 步、状态量范围错误 | 作废。由闸门实验重新测 |
| “VLA 不看提示词里的目标”（换目标后动作变化 0.0285，去掉子目标 0.0904） | 示教次序固定，目标文本是冗余信息 | 作废。闸门实验里文本通道作为一个对照组重新测 |
| E4b 第一轮结果 | 规划器到位后第一次推理用了到位前的旧观测 | 已有勘误，只用 r1 |
| “自主计数与真值计数一致” | 两者输入相同 | 不能证明计数鲁棒，需要在扰动条件下重测 |
| “单次采摘 23/24” | 是规划器送到果前之后的结果 | 只能支持保底方案，不能支持全程 VLA |

### 2.3 没有证据、需要本方案补上的问题

1. 修正配置下，全程 VLA 在 3 个以上布局、位置有抖动时能否按编号摘对。
2. 在 4 到 6 个外观相同的果子里，条件通道能否把动作引到指定的那一个。
3. 抓空、掉果、落果同时出现时，夹爪间距判据和锚点空缺判据的误报率和漏报率。
4. SAM3 在本场景的实例召回、锚点误差、变灰后的表现。
5. Qwen 对中文模糊指令的合同解析正确率。
---

## 3. 总体架构

### 3.1 分层

```
用户指令（自然语言）
      │
      ▼
┌──────────────────────────────────────────────────────────────┐
│ 语言层   Qwen 指令编译器：指令 + 台账表 → 任务合同（JSON）          │  只在开局、改指令、约束不可满足时调用
└──────────────────────────────────────────────────────────────┘
      │ 合同
      ▼
┌──────────────────────────────────────────────────────────────┐
│ 决策层   Harness                                               │
│   合同解析器：合同 + 台账 → 目标队列                              │  确定性程序
│   状态机：派发技能、监视事件、核验、结算、重试、收尾                 │  每个控制步运行
│   果实台账 + 事件日志（只追加）                                   │
└──────────────────────────────────────────────────────────────┘
      │ 技能请求 pick(id) / home          ▲ 事件、台账更新
      ▼                                   │
┌───────────────────────┐      ┌───────────────────────────────┐
│ 执行层  VLA 服务        │      │ 感知层  SAM3 + RGB-D            │
│ 前视RGB + 腕部RGB +     │      │ 只在休息位扫描时运行             │
│ 关节状态 + 目标条件     │      │ 掩码 → 锚点、直径、成熟度、可见度 │
│ → 20 步关节目标         │      └───────────────────────────────┘
└───────────────────────┘                  ▲
      │ 动作（经安全限幅）                   │ 前视 RGB-D
      ▼                                    │
┌──────────────────────────────────────────────────────────────┐
│ 环境层   EnvAdapter（SAPIEN 旧环境 / MuJoCo 新环境 / 真机）       │
└──────────────────────────────────────────────────────────────┘
      │ 真值（只给裁判，系统读不到）
      ▼
   裁判（evaluator）
```

三条硬性隔离规则：

1. VLA 只看到两路 RGB、8 维状态、固定提示词、目标条件。看不到深度、台账、指令原文。
2. Harness 看不到任何仿真真值。它能用的只有：关节位置和速度、两指位置、上一步实际执行的指令、两路 RGB-D、相机内外参。
3. 裁判读真值，结果写到单独的文件。Harness 进程不打开这个文件。真值台账只在标明为“上界”的实验组里替换感知层。

### 3.2 进程与通信

| 进程 | 运行环境 | 占用 | 接口 |
|---|---|---|---|
| `episode_worker`（环境 + Harness + 裁判记录） | CPU，每个进程一局 | 1 核 | 主动方 |
| `vla_server` | JAX，1 张 A100，批大小 8 | bfloat16 加载；显存占用在 E0 阶段实测 | Unix 套接字，沿用 `serve.py` 的 `reset / infer / finish` |
| `perception_server` | PyTorch 2.7+，Python 3.12，独立 conda 环境 | SAM3 约 4 到 6 GB 显存【待核实】 | Unix 套接字，`segment` |
| `qwen_server` | vLLM 0.11 以上，独立 conda 环境 | Qwen3-VL-8B 约 23 GB | OpenAI 兼容 HTTP，`response_format=json_schema` |

四个进程分开的原因：SAM3 要求 Python 3.12 和新版 PyTorch，openpi 的 JAX 环境不能混装；vLLM 自带依赖。4 张 A100 的分配：2 张给 VLA 服务（评测并行），1 张给 SAM3 加 Qwen，1 张机动。训练期间 4 张全给训练，评测停掉。

【已核实】服务器上 4 张 A100 目前被 `gpu_occupy.py` 占位，`/media` 使用率 97%。开始前要清出空间：新数据集估计 60 到 100 GB【待核实，按旧数据集的每帧体积折算后再定】，SAM3.1 权重 3.5 GB，Qwen3-VL-8B 约 18 GB，每个完整检查点约 13 GB。

### 3.3 时钟

| 时钟 | 周期 | 谁在这个节拍上运行 |
|---|---|---|
| 物理子步 | SAPIEN 0.01 秒【待核实】；MuJoCo 0.002 秒 | 仿真器 |
| 控制步 | 0.05 秒（20 Hz）。MuJoCo 每控制步 25 个子步 | 下发一条 8 维指令；Harness 的本体事件检测；轨迹记录 |
| 图像 | 每控制步一帧（仿真）；真机 D435 30 Hz 取最近一帧 | 前视和腕部 RGB 给 VLA |
| VLA 查询 | 每执行 4 个控制步查询一次；技能切换、事件触发时立即丢弃剩余动作并重新查询 | VLA 服务 |
| 扫描 | 每个技能结束、机械臂在休息位静止时一次；开局一次 | 感知服务、台账更新 |
| Qwen | 每局 1 次，改指令或不可满足时加 1 次 | Qwen 服务 |

仿真是同步的：查询 VLA 或扫描时仿真暂停，不存在延迟问题。真机上 VLA 推理延迟会吃掉 4 步中的一部分，届时把“执行 4 步”改为“执行到新结果返回为止，最多 8 步”，这是真机阶段的事。

### 3.4 一局的完整数据流

下面按时间顺序列出一局里每一步谁读什么、写什么。文件名相对于该局目录 `episodes/<episode_id>/`。

| 步骤 | 执行者 | 读入 | 写出 |
|---|---|---|---|
| 0 复位 | `episode_worker` | 局配置（任务类型、布局号、种子、指令、扰动表） | `manifest.json`；真值初始状态写入 `gt/initial.json` |
| 1 起始保持 | Harness | 观测 | 30 个控制步的休息位关节目标；`steps.jsonl` 开始追加 |
| 2 首次扫描 | Harness → 感知服务 | 前视 RGB-D 连续 3 帧、内外参、提示词 `"apple"` | 检测列表；`evidence/scan_000/`（原图、掩码叠加图、每个果子的裁剪图） |
| 3 建台账 | Harness | 检测列表、槽位登记表 | `ledger.json` 第 0 版；事件 `SCAN`、`FRUIT_REGISTERED` × N |
| 4 编译指令 | Harness → Qwen | 指令原文、台账表（文本）、可选的带编号前视图 | `contract.json`、`qwen_io/000_request.json`、`000_response.json`；事件 `CONTRACT_COMPILED` |
| 5 解析合同 | 合同解析器 | 合同、台账 | `plan.json`（合格集合、目标队列、先后约束、不可满足说明）；事件 `PLAN_RESOLVED` |
| 6 派发 | Harness | 目标队列、任务状态 | `SkillRequest`；事件 `SKILL_START`；通知 VLA 服务 `reset` |
| 7 执行 | Harness ↔ VLA 服务 | 每 4 步：前视 RGB、腕部 RGB、状态、提示词、目标条件 | 20×8 动作块；Harness 取前 4 步，平滑、限幅后下发；每步追加 `steps.jsonl` |
| 8 监视 | Harness | 每步的关节、两指、已执行指令 | 事件 `GRASP_CLOSE`、`APPROACH_ID`、`HOLD_CONFIRMED`、`DROP_IN_TRANSIT`、`RELEASE`、`SKILL_TIMEOUT` |
| 9 技能结束 | Harness | `RELEASE` 后回到休息位且静止，或超时后 `home` 完成 | 事件 `AT_REST` |
| 10 复扫 | Harness → 感知服务 | 同步骤 2 | 检测列表；`evidence/scan_00k/` |
| 11 核验 | Harness | 复扫结果、本技能的事件 | 事件 `TARGET_VACATED` / `WRONG_FRUIT` / `MISS` / `COLLATERAL` / `WINDFALL`；`SkillResult`；台账状态更新 |
| 12 结算一步 | Harness | `SkillResult`、合同 | 任务状态更新（已确认数量、已摘序列、违反项）；必要时重新执行步骤 5；回到步骤 6 或进入步骤 13 |
| 13 收尾 | Harness | 任务状态 | 休息位关节目标保持 40 步；事件 `EPISODE_END` |
| 14 报告 | Harness | 任务状态、事件日志 | `settlement.json`（逐条约束的结论和证据编号） |
| 15 裁判 | 裁判 | 真值轨迹、合同的标准答案 | `gt/metrics.json`；与 `settlement.json` 对照写 `gt/audit.json` |

### 3.5 代码目录

新代码放在 `ecm_vla/harvest_agent/`，不改旧目录。复用旧模块时用导入，不复制。

```
harvest_agent/
  config/
    default.yaml              全部默认参数（附录 A）
    layouts/L01.json ...      槽位登记表
    instruction_bank/         指令库与标准合同
  schemas.py                  第 4 章的全部数据结构（dataclass + JSON 校验）
  env/
    adapter.py                EnvAdapter 抽象类
    sapien_adapter.py         包装 FruitPickTaskV2
    mujoco_adapter.py         包装 MuJoCo RM75 果园
    attributes.py             成熟度、果径、外观随机化
    disturbances.py           落果、晃动、掉果、改指令的注入
    gt.py                     真值读取（只被裁判和示教器导入）
  perception/
    server.py                 SAM3 服务
    client.py
    geometry.py               反投影、球心估计、直径
    attributes.py             成熟度、可见度、外观有效性
    gt_ledger.py              真值台账（上界实验用）
  harness/
    ledger.py                 果实台账
    events.py                 事件检测器（含复用的 ReleaseTrigger、ReceiptMemory）
    verify.py                 摘对果子的核验
    resolver.py               合同解析器、次序规划
    machine.py                状态机
    settlement.py             结算与报告
    guard.py                  动作限幅、合爪否决、休息位锁定
  language/
    compiler.py               Qwen 调用、校验、回退
    contract_schema.json
    template_parser.py        不用 Qwen 的模板解析器（对照组）
    prompts/
  policy/
    target_condition.py       目标条件模块（由 count_condition.py 扩展）
    data_config.py            数据字段、绝对关节、无历史
    train.py                  训练入口（由 s2_train.py 扩展）
    sampler.py                成对采样
    server.py                 VLA 服务（由 serve.py 扩展）
    marker.py                 图像标记叠加
    replay_policy.py          轨迹回放基线
    planner_policy.py         规划器执行（保底与参照）
  teacher/
    collect.py                示教采集
    recovery.py               扰动与恢复示教
  eval/
    evaluator.py              裁判
    run_suite.py              批量评测
    stats.py                  置信区间与配对检验
    mock_executor.py          不用 GPU 的 Harness 测试执行器
  tests/
```

---

## 4. 数据契约

所有跨模块传递的数据都用下面的结构。字段名即代码里的名字。落盘一律 JSON 或 JSONL，数组用列表，图像另存文件并在 JSON 里写相对路径。

### 4.1 观测 `Observation`（环境 → Harness）

```python
@dataclass
class CameraFrame:
    rgb: np.ndarray            # (H, W, 3) uint8。前视 768×768，给 VLA 时缩到 256×256；腕部 256×256
    depth_m: np.ndarray        # (H, W) float32，单位米，无效处为 0
    intrinsic: np.ndarray      # (3, 3)
    cam_to_base: np.ndarray    # (4, 4)，相机到机器人基座
    frame_id: int              # 等于控制步编号

@dataclass
class Observation:
    t: int                     # 控制步编号，从 0 起
    qpos: np.ndarray           # (7,) 关节角，弧度
    qvel: np.ndarray           # (7,) 关节角速度
    fingers: np.ndarray        # (2,) 两指位置，米
    tcp_pos: np.ndarray        # (3,) 由正运动学算出，基座系
    tcp_quat: np.ndarray       # (4,)
    last_executed: np.ndarray  # (8,) 上一步实际下发的指令（限幅后）
    front: CameraFrame
    wrist: CameraFrame         # 腕部深度不使用，可为 None
    instruction_update: str | None   # 中途改指令时非空
```

`tcp_pos` 由 Harness 用机器人模型从 `qpos` 计算，不从仿真器读，保证真机上同样可得。

### 4.2 动作

8 维 `float32`：前 7 维是绝对关节目标（弧度），第 8 维是夹爪指令，范围 -1 到 1，小于 0 为合。【已核实】旧环境中夹爪指令线性映射到每指 -0.01 到 0.04 米。MuJoCo 环境的左右指位置指令由适配器从这一维换算。

### 4.3 检测 `FruitDetection`（感知服务 → Harness）

```python
@dataclass
class FruitDetection:
    det_id: int                # 本次扫描内的序号
    scan_id: int
    frame_id: int
    mask_rle: str              # 掩码，游程编码
    score: float               # SAM3 置信度
    bbox_xyxy: list[int]
    anchor_base: list[float]   # 球心，基座系，米
    anchor_std_m: float        # 多帧估计的离散度
    diameter_m: float
    visible_ratio: float       # 掩码面积 / 该深度下完整圆盘的期望面积，截断到 0-1
    hue_hist: list[float]      # 掩码内色相直方图，18 格
    red_fraction: float
    mean_saturation: float
    appearance_valid: bool     # 光照是否允许读外观属性
    crop_path: str
```

### 4.4 台账记录 `FruitRecord`

```python
@dataclass
class FruitRecord:
    fruit_id: int              # 1..K，等于槽位编号；未登记的检测从 101 起
    layout_id: str
    anchor_base: list[float]   # 当前采用的锚点（首次可靠观测后只做小幅修正）
    anchor_history: list       # [(scan_id, xyz)]
    attrs: dict                # 见下
    attrs_frozen: bool         # 属性是否已定稿
    attrs_evidence: str        # 定稿时的裁剪图路径和扫描号
    status: str                # hanging / targeted / in_hand / in_basket / dropped / lost / unreachable / absent
    last_seen_scan: int
    visible_now: bool
    checkable_now: bool        # 本次扫描中该锚点没有被遮挡，可以判断有无
    attempts: int
    picked_order: int | None   # 第几个被放进篮子
    notes: list[str]

# attrs 的固定字段
{
  "ripeness": "ripe" | "half" | "unripe",
  "ripeness_score": float,     # 0-1，红色占比
  "diameter_mm": float,
  "size_class": "small" | "medium" | "large",
  "height_m": float,           # 锚点 z
  "lateral_m": float,          # 锚点 y，左正右负
  "depth_m": float,            # 锚点到基座的水平距离
  "row": "upper" | "middle" | "lower",
  "side": "left" | "center" | "right",
  "visible_ratio": float,
  "ext": {}                    # 按需由 Qwen 判断的扩展属性，如 {"has_scar": true}
}
```

### 4.5 事件 `Event`

事件日志 `events.jsonl` 只追加，不修改。任务状态和结算报告都必须能由事件日志重放得到，这是单元测试的一项。

```python
@dataclass
class Event:
    seq: int                   # 局内递增
    t: int                     # 控制步
    type: str                  # 见 5.4 节事件表
    skill_req_id: int | None
    fruit_id: int | None
    data: dict                 # 判据用到的数值，例如 {"gap_score": 0.049, "threshold": 0.0227}
    evidence: list[str]        # 图像或扫描目录的相对路径
    source: str                # proprio / fk / rgbd / harness / qwen
```

### 4.6 任务合同 `TaskContract`（Qwen → Harness）

```json
{
  "version": "1",
  "select": {
    "where": [
      {"attr": "ripeness", "op": "in", "value": ["ripe"]},
      {"attr": "diameter_mm", "op": ">=", "value": 60}
    ],
    "include_ids": [],
    "exclude_ids": [3],
    "rank": {"attr": "ripeness_score", "dir": "desc", "top": 2}
  },
  "count": {"mode": "exact", "k": 2},
  "order": {
    "mode": "by_attr",
    "explicit_ids": [],
    "by": {"attr": "height_m", "dir": "asc"},
    "precedence": []
  },
  "fallback": {
    "if_insufficient": "relax",
    "relax_where": [{"attr": "ripeness", "op": "in", "value": ["ripe", "half"]}]
  },
  "reference_time": "initial",
  "clarification": null,
  "rationale": "用户要两个最红的果子，并且排除最上面的 3 号"
}
```

字段规定：

| 字段 | 取值 | 含义 |
|---|---|---|
| `select.where` | 条件列表，条件之间是“且” | `attr` 只能是台账 `attrs` 里的字段或 `ext.<名字>`；`op` 取 `== != < <= > >= in not_in` |
| `select.include_ids` | 编号列表 | 非空时合格集合只在这些编号里取 |
| `select.exclude_ids` | 编号列表 | 无条件排除 |
| `select.rank` | 可为 `null` | 在满足 `where` 的果子里按属性排序取前 `top` 个 |
| `count.mode` | `exact / at_most / at_least / all` | `all` 表示合格的全摘，此时 `k` 为 `null` |
| `order.mode` | `none / explicit / by_attr / precedence` | `explicit` 用 `explicit_ids`；`precedence` 是 `[先, 后]` 对的列表 |
| `fallback.if_insufficient` | `stop / relax / ask` | 合格数量不够时：`stop` 摘完现有的并报告缺口；`relax` 用 `relax_where` 补足；`ask` 结束并提问 |
| `reference_time` | `initial / current` | 属性按开局记录还是按最新观测。T5 类指令是 `initial` |
| `clarification` | 字符串或 `null` | Qwen 认为指令有歧义时给出的提问。非空时默认按最保守的解释执行并在报告里带上提问 |

DSL 表达不了的指令，Qwen 可以直接在 `include_ids` 和 `order.explicit_ids` 里列编号，并在 `rationale` 里说明。这是逃生通道，评测时单独统计用了多少次。

### 4.7 计划 `Plan`（合同解析器 → 状态机）

```json
{
  "contract_hash": "…",
  "ledger_version": 3,
  "eligible_ids": [1, 4, 5],
  "queue": [4, 1],
  "target_count": 2,
  "precedence_applied": [[4, 1]],
  "unsatisfiable": null,
  "relaxed": false,
  "notes": ["5 号可见度 0.31，排在候补"]
}
```

### 4.8 技能请求与结果

```python
@dataclass
class SkillRequest:
    req_id: int
    skill: str                 # "pick" / "home"
    target_id: int             # pick 时为 1..K；home 时为 0
    target_anchor: list[float] | None
    prompt: str                # 固定文本，见 5.8 节
    max_steps: int             # pick 400；home 120
    attempt: int               # 该果子的第几次尝试
    issued_t: int

@dataclass
class SkillResult:
    req_id: int
    outcome: str               # delivered / miss / wrong_fruit / dropped / timeout / vetoed / collateral
    target_id: int
    picked_id: int | None      # 核验认定实际摘下的编号
    basket_confirmed: bool
    steps_used: int
    evidence_events: list[int] # 事件 seq
    confidence: str            # high（两个来源一致）/ low（只有一个来源或互相矛盾）
```

### 4.9 VLA 服务消息

```python
# 请求
{"op": "infer", "session": worker_id,
 "observation/image": uint8[256,256,3],
 "observation/wrist_image": uint8[256,256,3],
 "observation/state": float32[8],          # 7 关节 + 1 指位置
 "prompt": str,
 "target_id": int32,                       # 0..15
 "target_anchor": float32[3],              # 归一化后的锚点；不用时为 0
 "target_active": bool}
# 响应
{"actions": float32[20, 8], "infer_ms": float, "query_index": int}
# 其他
{"op": "reset", "session": worker_id, "seed": int}
{"op": "finish", "session": worker_id}
```

【已核实】现有 `serve.py` 的字段是 `count_k` 和 `decision_active`，每个会话有自己的 `MemoryBuffer`，每次查询的噪声用 `jax.random.fold_in` 派生，批次补齐到 8。新服务把 `count_k` 换成 `target_id`，增加 `target_anchor`，无历史版本不再需要 `MemoryBuffer`。

### 4.10 结算报告 `settlement.json`

```json
{
  "instruction": "挑两个最红的，最上面那个别动",
  "contract_hash": "…",
  "constraints": [
    {"name": "count", "required": "exact 2", "achieved": 2, "verdict": "satisfied", "evidence": [41, 77]},
    {"name": "selection", "required_ids": [4, 1], "delivered_ids": [4, 1], "verdict": "satisfied", "evidence": [39, 75]},
    {"name": "exclusion", "required": "not 3", "verdict": "satisfied", "evidence": [80]},
    {"name": "order", "required": "none", "verdict": "not_applicable"}
  ],
  "overall": "satisfied",
  "low_confidence_items": [],
  "incidents": [{"type": "WINDFALL", "fruit_id": 6, "t": 512}],
  "retries_used": 0,
  "steps_used": 731,
  "clarification": null
}
```

`verdict` 取 `satisfied / violated / unverified / not_applicable`。`overall` 为 `satisfied` 的条件是所有适用约束均为 `satisfied`。出现 `unverified` 时 `overall` 为 `unverified`，系统不把它报成成功。

### 4.11 运行目录

```
runs/<run_name>/
  manifest.json            代码哈希、配置、检查点哈希、随机种子表、服务版本
  progress.json            已完成的局，支持断点续跑
  episodes/<episode_id>/
    manifest.json
    steps.jsonl            每步：t, qpos, qvel, fingers, proposed, executed, guard, skill_req_id, query_index
    events.jsonl
    ledger.json            最终台账；ledger_versions/ 下存每次扫描后的版本
    contract.json  plan.json  settlement.json
    qwen_io/
    evidence/scan_000/ ...
    video_front.mp4  video_wrist.mp4     每 10 局存一局，失败局全存
    gt/initial.json  gt/trace.jsonl  gt/metrics.json  gt/audit.json
  summary/
    table_main.csv  per_task.csv  failures.csv  stats.json
```
---

## 5. 模块设计

每个模块按“职责、输入、输出、内部规则、参数、验收”六项写。

### 5.1 环境适配层 `EnvAdapter`

**职责**：把两个仿真器（以及以后的真机）包装成同一个接口，让上层代码不知道底下是谁。

**接口**【设计】：

```python
class EnvAdapter(ABC):
    control_dt: float                     # 0.05
    rest_qpos: np.ndarray                 # (7,)
    basket: BasketSpec                    # center(3), inner_half, top_z
    robot_model: RobotModel               # 正运动学用

    def reset(self, episode_cfg: EpisodeConfig) -> Observation
    def step(self, action: np.ndarray) -> Observation      # 8 维绝对关节 + 夹爪
    def instruction(self) -> str | None                    # 指令尚未给出时为 None
    def close(self)
    # 以下只允许裁判和示教器调用
    def gt(self) -> GTState
```

`GTState` 包含每个果子的真实位置、属性、状态（挂着、被夹持、在篮内、在地上、被风吹落）、谁把它摘下来的、进入篮子的控制步。`harness/`、`perception/`（除 `gt_ledger.py`）、`policy/` 下的代码不得导入 `env/gt.py`，用一条单元测试扫描导入关系强制执行。

**局配置 `EpisodeConfig`**：

```json
{
  "episode_id": "T2_L03_s4200017",
  "task_family": "T2",
  "layout_id": "L03",
  "seed": 4200017,
  "jitter_m": 0.025,
  "present_slots": [1, 2, 3, 4, 5],
  "attributes": {"1": {"ripeness": "ripe", "diameter_mm": 58}, "…": {}},
  "instruction": "只摘熟的大果",
  "gold_contract": {},
  "disturbances": [{"type": "windfall", "slot": 5, "at_step": 260}],
  "appearance_shift": {"type": "gray", "at_step": 45},
  "step_budget": 2800
}
```

**SAPIEN 适配器**【已核实的基础 + 设计的改动】

已有的东西：`FruitPickTaskV2-v0`，RM75-B 加 EG2 夹爪，`pd_joint_pos` 控制，前视相机 256×256（视场角 55°，位于 (-0.15, 0, 1.05)，看向 (0.42, 0, 0.52)），腕部相机 256×256（视场角 90°），4 到 6 个槽位（距离 0.38 到 0.50 米，方位角 ±28°，高度 0.44 到 0.64 米，半径 2.5 到 2.9 厘米，间距不小于 0.10 米），篮子中心 (-0.06, -0.34, 0.15)、内半宽 0.09、高 0.12，休息位在篮子上方，果子在两指夹住 2 步后脱离树枝，落果和变灰两种扰动。

要改的东西：

| 改动 | 做法 | 原因 |
|---|---|---|
| 关闭补果 | Count 任务原本从备用池补果到最多 10 个。新任务族里果子摘一个少一个 | 真实果树不会补果；编号必须和槽位一一对应 |
| 布局固定化 | 用 8 个固定种子生成 8 个训练布局 `L01-L08`，另 4 个 `U01-U04` 留作未见布局探针。每局在标称位置上加各向同性抖动，幅度上限 `jitter_m` | 对应“已知的树” |
| 属性参数化 | 成熟度三档对应三段颜色区间；果径三档 50、58、66 毫米；由 `EpisodeConfig.attributes` 指定 | T2、T3、T4 需要 |
| 外观变化 | 把旧 Occluded 任务的“阵风后全部变灰”抽成 `appearance_shift`，可选 `gray`（全灰）和 `mono`（单色补光，色相压到同一段） | T5 需要 |
| 扰动注入 | 见下表 | T6 需要 |
| 中途改指令 | 在指定控制步把新指令放进 `Observation.instruction_update` | T6 需要 |
| 遮挡布局族 | 生成器增加开关，允许一个果子落在另一个果子的接近通道内 | 仅 T7 需要，优先级最低 |

果径上限的检查：夹爪最大开口 0.08 米，66 毫米果子两侧各余 7 毫米。若示教器在 66 毫米果子上的成功率低于 95%，把大果改为 62 毫米。

**扰动注入规格**【设计】：

| 扰动 | 触发 | 实现 | 目标发生率 |
|---|---|---|---|
| 落果 | 指定控制步，且夹爪中心离该果超过 0.15 米 | 沿用旧环境的 `wind_detached` | 每局 0 到 2 个 |
| 目标晃动 | 夹爪中心进入目标 0.08 米范围时 | 目标果横向瞬移 3 厘米（模拟枝条晃动），导致合爪抓空或抓偏 | 被注入的局里约 80% 造成抓空 |
| 途中掉果 | 脱离树枝后、到达篮口前的随机一步 | 对果子施加向下冲量使其滑脱 | 被注入的局里约 90% 掉落 |
| 邻果被碰落 | 不主动注入 | 只统计自然发生的次数 | — |

目标晃动和途中掉果的幅度先用示教器跑 50 局调到上表的发生率，然后冻结，不再修改。

**MuJoCo 适配器**【待核实的基础 + 设计的补齐清单】

v1.0 文档的描述：没有篮子、没有统一休息位、没有 Count 任务；演示直接设预抓取关节姿态；夹爪沿 +Y 接近（旧环境是 +Z）；左右指位置指令；物理步长 0.002 秒；三个固定相机、没有腕部相机；单一树形布局；枝叶是柔性的，有动态接触。

补齐清单（每项都是验收点）：

| 序号 | 内容 | 验收 |
|---|---|---|
| M-1 | 在 `scene.xml` 里加篮子（位置按 RM75 可达范围重新选，保持在前视相机视野之外）和篮内检测区 | 果子自由落入后被判为在篮内 |
| M-2 | 定义休息位（篮口上方，夹爪朝下或朝前，机械臂不遮挡前视相机里的果区） | 从休息位扫描时所有槽位的锚点像素不被机械臂遮挡 |
| M-3 | 加腕部相机（装在夹爪基座上），前视相机按 D435 的 RGB 视场角 69°×42° 设置 | 抓取前 10 厘米处目标果在腕部画面内 |
| M-4 | 果子与枝条的连接用 `equality` 约束，两指接触力同时超过阈值并持续 2 个控制步后断开 | 示教器 100 次抓取，脱离判定与目测一致 |
| M-5 | 夹爪指令换算：第 8 维 -1 到 1 映射到左右指位置 | 指间距读数与旧环境同一量纲 |
| M-6 | 槽位化：把果子挂点做成 8 个布局 × 6 个槽位，可按配置增删和抖动 | `reset` 后真值位置与配置一致 |
| M-7 | 属性、外观变化、扰动、改指令，同 SAPIEN | 同 SAPIEN |
| M-8 | 示教器：见 5.10 节 | 单果示教成功率不低于 95% |
| M-9 | 重新标定：`ReleaseTrigger` 的张开阈值、`ReceiptMemory` 的间距阈值、安全限幅表 | 见 5.4 节标定流程 |

MuJoCo 环境在 M-1 到 M-9 全部通过之前不进入任何正式实验。主表在哪个环境上跑，在里程碑 M3 时按 9.1 节的规则定。

### 5.2 感知服务

**职责**：在机械臂处于休息位时，从前视 RGB-D 得到每个果子的掩码、锚点、直径、外观统计量。不负责编号，不负责记忆。

**输入**：`{"op": "segment", "rgb": [n 帧], "depth_m": [n 帧], "intrinsic", "cam_to_base", "prompt": "apple", "scan_id"}`，`n` 默认 3。

**分辨率**【设计】：感知用的前视图像是 768×768（真机用 D435 的 848×480），VLA 用的是同一幅图缩小到 256×256 的版本，训练和评测都用缩小版。原因是 256×256 下果子直径只有约 18 个像素（相机到果区约 0.78 米，一个像素约 3.2 毫米），三档果径之间只差 2.5 个像素，分不开；768×768 下一个像素约 1.1 毫米。

**输出**：`FruitDetection` 列表（4.3 节）加 `{"sam_ms", "n_raw_masks", "mean_saturation_global"}`。

**流程**【设计】：

1. 分割。对中间一帧用 SAM3 图像模式、文本提示 `"apple"` 得到实例掩码。置信度低于 0.5 的丢弃。掩码面积小于 500 像素或大于 8000 像素的丢弃（768×768 下完整果子约 2000 到 3500 像素）。
2. 深度取样。掩码腐蚀 2 像素后取深度的中位数 `z_s`（果子朝向相机一面的表面深度）。有效深度像素少于 30 个的标记 `depth_ok = false`。
3. 球心估计。先用掩码外接圆得到像素半径 `r_px`，直径 `d = 2 · r_px · z_s / f`。球心沿掩码质心的视线方向取在 `z_s + d/2` 处，反投影到相机系，再乘 `cam_to_base` 得到 `anchor_base`。掩码被遮挡（可见度低）时外接圆仍能给出接近真实的半径，这是不用掩码面积算直径的原因。
4. 多帧一致。对 3 帧分别做第 2、3 步（掩码复用中间帧），取锚点的中位数，离散度记为 `anchor_std_m`。
5. 可见度。`visible_ratio = 掩码面积 / (π · r_px²)`，截断到 0 到 1。
6. 外观。掩码内像素转 HSV，统计 18 格色相直方图、红色占比 `red_fraction`（色相在 0 到 20 度或 340 到 360 度、饱和度大于 0.35 的像素比例）、平均饱和度。
7. 外观有效性。整幅图果区的平均饱和度低于 `sat_valid_min`（默认 0.15）时，本次扫描所有检测的 `appearance_valid = false`。此时只更新几何，不更新外观属性。
8. 去重。两个检测的锚点距离小于 0.03 米时保留置信度高的一个。

**成熟度和大小的分档**在台账里做（5.3 节），感知服务只给连续量。

**变灰以后 SAM3 可能分不出苹果**【待核实】。备用的有无判断不依赖分割：对台账里每个状态为 `hanging` 的锚点，把球心投影到图像上，取半径 `0.6 · r_px` 圆内深度的中位数 `z_m`。

- `|z_m − (‖锚点到相机‖ − d/2)| < 0.02 米`：该位置有果（`occupied`）。
- `z_m > ‖锚点到相机‖ + 0.03 米`：该位置空了（`vacant`）。
- `z_m < ‖锚点到相机‖ − d/2 − 0.03 米`：被别的东西挡住，无法判断（`occluded`）。

这个“按锚点查深度”的判断与光照无关，也是 5.5 节核验“哪个果子没了”的主要依据。SAM3 的结果用来发现新果子和读属性，深度占位检查用来确认已有果子的去留。

**备用分割器**：【已核实】SAM-FDM（颜色提示的 SAM）在本场景实例 F1 0.991、锚点误差中位数 0.34 厘米、ViT-B 94 毫秒，但固定颜色阈值在光照变化时失效。SAM3 装不上或效果差时退回 SAM-FDM，并在论文里把感知模块写成“可替换的开放词汇分割器”。

**部署**：独立 conda 环境（Python 3.12、PyTorch 2.7 以上）。SAM3.1 权重 `sam3.1_multiplex.pt` 是受限下载，需要先在 Hugging Face 申请许可；【已核实】服务器能访问 hf-mirror 和 modelscope。申请不下来时用 SAM3 基础权重。

**验收**（实验 P1，离线，400 个场景，真值对照）：

| 指标 | 门槛 |
|---|---|
| 实例召回率（可见度不低于 0.3 的果子） | 不低于 0.98 |
| 误检数 | 每场景不超过 0.05 个 |
| 锚点误差 | 中位数不超过 0.6 厘米，90 分位不超过 1.2 厘米 |
| 直径误差 | 绝对误差中位数不超过 1.5 毫米，95 分位不超过 4 毫米 |
| 变灰后的占位判断 | 正确率不低于 0.98 |

直径门槛的由来：三档果径相差 8 毫米，分档边界离每档中心 4 毫米，所以要求 95% 的误差落在 4 毫米以内。如果实测达不到，把三档改成两档（50 和 66 毫米），并把近边界样本单独成组报告。

### 5.3 果实台账

**职责**：给每个果子一个在整局内不变的编号，保存它的位置、属性和状态。Harness 关于“有哪些果子、各是什么样、现在在哪”的全部知识都在这里。

**槽位登记表** `config/layouts/L03.json`【设计】：

```json
{
  "layout_id": "L03",
  "frame": "base",
  "slots": [
    {"slot": 1, "nominal": [0.431, 0.172, 0.553]},
    {"slot": 2, "nominal": [0.402, 0.061, 0.612]}
  ],
  "assoc_radius_m": 0.045,
  "numbering_rule": "按 y 从大到小，y 相近（差小于 0.03 米）时按 z 从小到大"
}
```

登记表由布局生成器在生成布局时写出，是“已知的树”这一假设的具体体现。真机上对应的做法是：第一次见到这棵树时扫描一次，把结果存成登记表。

**写入规则**：

| 时机 | 规则 |
|---|---|
| 首次扫描 | 每个检测找最近的槽位标称位置。距离不超过 `assoc_radius_m` 且该槽位未被占用时，登记为该槽位编号。没有匹配的检测登记为 101 起的临时编号，状态 `hanging`，备注“未登记”。没有检测的槽位登记为 `absent` |
| 属性定稿 | 满足 `appearance_valid` 且 `visible_ratio ≥ 0.6` 且 `anchor_std_m ≤ 0.01` 的首次观测写入 `attrs` 并置 `attrs_frozen = true`，保存裁剪图。定稿后外观属性不再改写 |
| 属性未定稿 | 可见度不够的果子写入临时属性，标 `attrs_frozen = false`。后续扫描如果条件满足再定稿。到被合同引用时仍未定稿，合同解析器把它当作“属性不确定” |
| 后续扫描 | 检测按锚点距离与已有记录关联，半径 0.03 米。关联上的更新 `last_seen_scan`、`visible_now`，锚点用指数平滑（系数 0.3）小幅修正。未关联上的记录交给深度占位检查，写 `checkable_now` |
| 状态变更 | 只由 5.5 节的核验结论和 5.4 节的事件触发，扫描本身不改状态 |

关联半径的约束：槽位间距不小于 0.10 米，抖动上限 0.025 米，感知误差 90 分位约 0.012 米，所以登记半径 0.045 米不会跨槽位（0.025 + 0.012 = 0.037 < 0.045 < 0.05）。布局生成时检查任意两个槽位标称位置的距离不小于 0.10 米。

**分档规则**：

| 属性 | 规则 | 说明 |
|---|---|---|
| `ripeness` | `red_fraction ≥ 0.60` 为 `ripe`；`0.25 到 0.60` 为 `half`；小于 0.25 为 `unripe` | 两个阈值用 200 个标定场景取使三类错误率最小的值，然后冻结 |
| `size_class` | 直径小于 54 毫米 `small`；54 到 62 `medium`；大于 62 `large` | 档间中点 |
| `row` | 按锚点 z 在本布局所有槽位 z 的三分位 | 相对量 |
| `side` | y 大于 0.06 `left`；小于 -0.06 `right`；其余 `center` | 机器人视角 |

**给 Qwen 的台账表**（文本）：

```
id | status   | ripeness(score) | diameter_mm(class) | row    | side   | height_m | visible | attrs_frozen
1  | hanging  | ripe(0.82)      | 58(medium)         | lower  | left   | 0.47     | 0.93    | yes
2  | hanging  | unripe(0.05)    | 66(large)          | upper  | left   | 0.61     | 0.88    | yes
3  | hanging  | half(0.41)      | 50(small)          | upper  | center | 0.63     | 0.35    | no
```

**状态转移**：

```
absent
hanging ──派发──▶ targeted ──HOLD_CONFIRMED──▶ in_hand ──RELEASE 且核验通过──▶ in_basket
   ▲                 │                            │
   │                 │ MISS（未超重试）            │ DROP_IN_TRANSIT
   └─────────────────┘                            ▼
   │                 │ MISS（重试用尽）          dropped
   │                 ▼
   │             unreachable
   └──WINDFALL / COLLATERAL──▶ lost
```

**验收**（实验 P1 的一部分）：编号与槽位一致率不低于 0.99；成熟度分档正确率不低于 0.97；大小分档正确率不低于 0.95；变灰后属性不被改写（单元测试）。

### 5.4 事件检测

**职责**：每个控制步从本体信号、在扫描点从 RGB-D 信号产生事件。事件是 Harness 做一切决定的唯一依据。

**事件表**：

| 事件 | 来源 | 判据 | 状态 |
|---|---|---|---|
| `GRASP_CLOSE` | 本体 | 实际执行的夹爪指令由不小于 0 变为小于 0，并保持 2 步 | 复用 |
| `APPROACH_ID` | 正运动学 + 台账 | `GRASP_CLOSE` 发生时，计算夹爪中心到每个 `hanging / targeted` 锚点的距离，取最近者 `i*`，记录最近距离 `d1` 和次近距离 `d2` | 新增 |
| `HOLD_CONFIRMED` | 本体 | 合爪指令期间，最近 5 步的指间距余量中位数不小于阈值（旧环境 0.02267670 米）。指间距余量 = 两指位置之和 − 2 × 指令对应的指位置 | 复用 `ReceiptMemory` |
| `HOLD_FAILED` | 本体 | `GRASP_CLOSE` 后 12 步内没有 `HOLD_CONFIRMED` | 新增 |
| `DROP_IN_TRANSIT` | 本体 | `HOLD_CONFIRMED` 之后、`RELEASE` 之前，合爪指令仍在但余量连续 3 步低于阈值，且夹爪中心不在篮口上方 | 新增 |
| `RELEASE` | 本体 | 两指位置均不小于 0.0392 米连续 3 帧，夹爪中心在篮子水平范围内且高于篮口。每个合爪到张开周期只触发一次 | 复用 `ReleaseTrigger` |
| `BASKET_CONFIRMED` | 推导 | 本周期内有 `HOLD_CONFIRMED`、无 `DROP_IN_TRANSIT`、有 `RELEASE` | 复用（收据逻辑） |
| `AT_REST` | 本体 | 7 个关节与休息位的差均小于 0.05 弧度，角速度均小于 0.05 弧度每秒，持续 5 步 | 复用判据 |
| `SKILL_TIMEOUT` | Harness | 技能已用步数超过 `max_steps` | 新增 |
| `SCAN` | 感知 | 一次扫描完成 | 新增 |
| `ANCHOR_VACANT(id)` / `ANCHOR_OCCUPIED(id)` / `ANCHOR_OCCLUDED(id)` | RGB-D | 5.2 节的深度占位检查，对每个上次扫描时为 `hanging / targeted / in_hand` 的记录各产生一条 | 新增 |
| `INSTRUCTION_UPDATE` | 环境 | `Observation.instruction_update` 非空 | 新增 |

`APPROACH_ID` 用的是正运动学算出的夹爪中心和台账里的锚点，不涉及任何图像处理，延迟为零。它是“摘的是哪个”的第一来源。`ANCHOR_VACANT` 是第二来源，在回到休息位以后才有。

**阈值标定流程**（换环境、换夹爪、换果径时必须重做）：

1. 用示教器采 200 个放果周期，其中 100 个正常，50 个故意抓空（目标晃动），50 个途中掉果。
2. 对每个周期算指间距余量中位数。正样本（真值为夹住）和负样本之间取使两类间隔最大的中点作为阈值。要求正负样本无重叠，否则检查夹爪模型。
3. 三档果径分别统计余量。50 毫米果子的余量是最小的正样本，阈值必须低于它的 5 分位。
4. 张开阈值取“指令全开后稳态指位置 − 0.8 毫米”。
5. 结果写入 `runs/<calib>/memory/calibration.json`，格式沿用 `runs/harvestmem_v3_M2_scale_20261118/memory/calibration.json`。

**附带的独立证据**【设计，可选】：`HOLD_CONFIRMED` 时的指间距近似等于果径。把它和台账里目标果的直径比较，差超过 6 毫米时在 `SkillResult` 里降为 `confidence = low`。这是对“摘对了没有”的第三个弱证据，只在三档果径区分明显时有用。

**验收**（实验 H4 的事件层指标）：每种事件的精确率和召回率不低于 0.97；`BASKET_CONFIRMED` 的误报（没进篮却记了一次）为零容忍，出现即定位修复。

### 5.5 摘对果子的核验

**职责**：每个 `pick` 技能结束后，回答三个问题：有没有果子进篮；进篮的是哪个；树上还少了谁。

**输入**：本技能期间的事件、技能开始前的台账、回到休息位后的扫描结果。

**判定表**【设计】：

设 `T` 为目标编号，`A` 为 `APPROACH_ID` 给出的编号（没有合爪则为空），`B` 为是否 `BASKET_CONFIRMED`，`V` 为复扫后新变成 `ANCHOR_VACANT` 的编号集合。

| B | A | V | 结论 `outcome` | `picked_id` | 置信 | 台账更新 |
|---|---|---|---|---|---|---|
| 是 | T | {T} | `delivered` | T | high | T → `in_basket` |
| 是 | T | {T, x} | `delivered` + `COLLATERAL(x)` | T | high | T → `in_basket`；x → `lost` |
| 是 | T | T 被遮挡无法判断 | `delivered` | T | low | T → `in_basket`；下次扫描补查 |
| 是 | x ≠ T | {x} | `wrong_fruit` | x | high | x → `in_basket` |
| 是 | T | {x}，T 仍在 | `wrong_fruit` | x | low | x → `in_basket`；T 保持 `hanging` |
| 是 | 任意 | 空集，且全部可判断 | 矛盾。再扫描一次；仍为空集则 `delivered` 不成立，记 `unverified` | 空 | low | 不改状态，记一次事故 |
| 否 | 任意 | 空集 | `miss`（有 `HOLD_FAILED`）或 `timeout` | 空 | high | T 保持 `hanging`，`attempts += 1` |
| 否 | 任意 | {y} | `dropped`（有 `DROP_IN_TRANSIT`）或果子被碰落 | 空 | high | y → `dropped` 或 `lost` |

`A` 与 `V` 冲突时以 `V` 为准（树上实际少了谁是更直接的证据），置信降为 low。任何 low 结论都写进结算报告的 `low_confidence_items`。

**落果的识别**：复扫时发现一个既不是目标、也不是 `A` 的果子空了，并且本技能期间夹爪中心到它的最小距离大于 0.15 米，判为 `WINDFALL`；最小距离不超过 0.15 米判为 `COLLATERAL`。两者都把该果置为 `lost`，都不计入数量。

**合爪否决**【设计，默认开启，做消融】：

夹爪指令即将由开变合时，如果 `A ≠ T` 且 `d1 < 0.06 米` 且 `d2 − d1 > 0.03 米`（明显更靠近另一个果子），Harness 把这一步的夹爪指令改回张开，产生 `GRASP_VETOED` 事件，结束当前技能，派发 `home`，结果记为 `vetoed`，该目标 `attempts += 1`。

这样做的理由：属性和顺序任务里摘错一个果子不可挽回，而否决只损失一次尝试。风险是锚点不准时误否决，所以设了 0.03 米的裕量，并在消融里报告否决的触发次数和其中真正避免了错摘的比例。

**验收**（实验 H4）：`picked_id` 与真值一致率不低于 0.98；`wrong_fruit` 的召回率不低于 0.95；把 `delivered` 报成功而真值不是的比例不高于 1%。
### 5.6 Harness 状态机

**职责**：按合同派发技能，逐步监视，核验，结算，决定下一步。它是唯一有权向环境发指令的模块，VLA 的输出要经过它才能执行。

**状态与转移**【设计】：

| 状态 | 进入时做什么 | 每步向环境发什么 | 离开条件 → 下一状态 |
|---|---|---|---|
| `BOOT` | 记录起始时间 | 休息位关节目标，夹爪张开 | 满 30 步 → `SCAN` |
| `SCAN` | 调感知服务；更新台账；做深度占位检查 | 同上 | 扫描返回 → 首次为 `WAIT_INSTRUCTION`，其余为 `VERIFY` |
| `WAIT_INSTRUCTION` | — | 同上 | 指令已给出 → `COMPILE`（T5 中指令在第 60 步才到，此前一直停在这里） |
| `COMPILE` | 调指令编译器 | 同上 | 得到合同 → `RESOLVE`；编译彻底失败 → `HOLD` |
| `RESOLVE` | 调合同解析器，写 `plan.json` | 同上 | 队列非空且预算够 → `DISPATCH`；否则 → `HOLD` |
| `DISPATCH` | 取队首，生成 `SkillRequest`；VLA 会话 `reset`；平滑器复位到当前实测关节角；目标状态置 `targeted` | 同上（1 步） | → `EXECUTE` |
| `EXECUTE` | — | VLA 动作，经平滑和限幅 | `RELEASE` 且关节离休息位小于 0.15 弧度 → `SETTLE_WAIT`；`SKILL_TIMEOUT`、`GRASP_VETOED`、`DROP_IN_TRANSIT` → `ABORT`；收到停止类改指令且手里没有果子（本技能尚无 `HOLD_CONFIRMED`）→ `ABORT`；手里有果子时先完成本次放果，再在 `SETTLE` 结束 |
| `ABORT` | 生成 `home` 技能请求；VLA 会话 `reset` | `home` 技能的 VLA 动作；超过 120 步仍未到位时改用关节线性插值回休息位 | `AT_REST` → `SETTLE_WAIT` |
| `SETTLE_WAIT` | — | 休息位关节目标，夹爪张开 | `AT_REST` 持续 5 步 → `SCAN` |
| `VERIFY` | 按 5.5 节判定表得出 `SkillResult`；更新台账 | 同上 | → `SETTLE` |
| `SETTLE` | 按下表更新任务状态；有待处理的改指令则 → `COMPILE` | 同上 | 任务完成或无法继续 → `HOLD`；否则 → `RESOLVE` |
| `HOLD` | — | 休息位关节目标，夹爪张开 | 满 40 步 → `REPORT` |
| `REPORT` | 写 `settlement.json` | — | 结束 |

【已核实】示教器的放果位姿就是休息位的末端位姿（`solver.py` 中 `self.home = self.fk(rest.qpos)`），`canonical_v31` 逆解模式下关节构型也回到休息位附近（专家到位关节误差中位数 0.016 弧度），所以 `RELEASE` 发生时机械臂本来就在休息位附近。采集新示教时逐条检查结束时各关节与休息位之差小于 0.05 弧度，不满足的在末尾补一段关节插值。`EXECUTE` 到 `SETTLE_WAIT` 的切换就是“休息位锁定”：放果一确认，Harness 接管，直接发休息位关节目标。M2 中“停止后保持不住”的失败方式在这个设计里不存在，因为 VLA 不再负责保持。

**任务状态 `TaskState`**：

```python
@dataclass
class TaskState:
    contract: TaskContract
    plan: Plan
    delivered_ids: list[int]        # 按进篮顺序
    confirmed_count: int
    violations: list[dict]          # {"type": "wrong_fruit", "fruit_id": 2, "event": 57}
    shortfalls: list[dict]          # {"reason": "unreachable", "fruit_id": 4}
    retries_used: int
    steps_used: int
    current_req: SkillRequest | None
    pending_instruction: str | None
```

**结算规则**（`SETTLE` 状态）：

| `SkillResult.outcome` | 处理 |
|---|---|
| `delivered` | `confirmed_count += 1`；`delivered_ids` 追加；从队列移除 |
| `wrong_fruit`（摘下 x） | x 已在篮内，不可撤回。若 x 属于合格集合、合同没有顺序要求、数量未超：计入数量，记一条“替代”说明，重新解析。否则记一条违反，按默认策略结束本局（`on_violation = stop`） |
| `miss`、`timeout`、`vetoed` | 该果 `attempts += 1`，`retries_used += 1`。该果尝试未满 2 次且全局重试未满 3 次：原目标放回队首。否则该果置 `unreachable`，记缺口，重新解析 |
| `dropped` | 该果置 `dropped`，不计数，记缺口，重新解析（数量类合同会用其他合格果子补上；点名类合同报告缺口） |
| 任意结果附带 `COLLATERAL`、`WINDFALL` | 相应果子置 `lost`，重新解析 |
| `unverified` | 不计数，记入 `low_confidence_items`，再扫描一次；仍无法确认则结束本局，`overall = unverified` |

**结束条件**（任一满足即进入 `HOLD`）：

1. 数量达到：`exact k` 时 `confirmed_count == k`；`at_least k` 时达到 k 即停；`at_most k` 时达到 k 或合格集合摘完；`all` 时合格集合摘完。
2. 队列为空且无可补充。
3. 剩余步数小于“一次 `pick` 的步数上限 + 40”。
4. 出现违反且策略为停止。
5. 收到停止类指令。

**动作通路**（`harness/guard.py`）：

1. 取 VLA 返回的 20 步里的前 4 步。
2. 关节目标做指数平滑：`q_cmd = 0.5 · q_pred + 0.5 · q_cmd_prev`。技能开始时 `q_cmd_prev` 设为实测关节角。
3. 限幅：每个关节目标限制在训练数据包络（各关节最小值减 0.05、最大值加 0.05 弧度）内，且与实测关节角的差不超过单步上限（训练数据单步变化量 99.9 分位的 1.2 倍）。【已核实】现有 `guard_joint_target` 就是这个逻辑，限幅表需用新数据重算。
4. 合爪否决（5.5 节）。
5. 记录 `proposed`、`executed`、是否被限幅。

**观测新鲜度断言**：每次查询 VLA 时，所用观测的 `t` 必须等于最后一次执行动作之后的那一步。【已核实】E4b 第一轮就是因为规划器到位后用了旧观测而作废。这条断言写进代码，违反即抛异常。

**打断规则**：技能切换、合爪否决、途中掉果、超时、停止类改指令发生时，丢弃当前动作块里未执行的部分，下一步用最新观测重新查询。

**参数汇总**见附录 A。

**验收**：见 5.13 节的模拟测试和实验 H1 到 H4。

### 5.7 指令编译器（Qwen）

**职责**：把一句自然语言指令和当前台账转成任务合同。不看控制过程，不直接指挥机械臂。

**调用时机**：开局一次；`INSTRUCTION_UPDATE` 后一次；合同不可满足且 `fallback.if_insufficient = ask` 时不再调用，直接结束并提问。

**输入**：

```json
{
  "instruction": "挑两个最红的，最上面那个别动",
  "ledger_table": "（5.3 节的文本表）",
  "attr_schema": {"ripeness": ["ripe", "half", "unripe"], "diameter_mm": "number", "…": "…"},
  "progress": {"delivered_ids": [], "lost_ids": []},
  "image": "带编号标注的前视图（可选，消融项）"
}
```

**输出**：4.6 节的 `TaskContract`。

**提示词结构**（`language/prompts/compile_v1.txt`）：

1. 角色与任务：你是采摘任务的指令编译器，只输出 JSON。
2. 字段说明：逐字段解释 4.6 节的含义和取值。
3. 六条规则：只能引用台账里存在的编号和属性；用户没提的约束不要加；“最……的 n 个”用 `rank`；“别动”“留着”用 `exclude_ids`；“刚才”“之前”“一开始”对应 `reference_time = initial`；有两种合理解释时填 `clarification` 并取摘得更少的那种解释。
4. 六个示例：从指令库开发集里各类取一条。
5. 当前台账表和指令。

**解码设置**：温度 0；vLLM 的 `response_format = {"type": "json_schema", "json_schema": …}` 约束输出；最长 512 个新词元；超时 20 秒。

**校验与回退**【设计】：

| 步骤 | 检查 | 不通过时 |
|---|---|---|
| 1 | JSON 语法和模式 | 进入步骤 4 |
| 2 | 语义：引用的属性在模式里；编号在台账里；`explicit_ids` 无重复；`precedence` 无环；`k` 是非负整数；`relax_where` 的结果包含 `where` 的结果 | 进入步骤 4 |
| 3 | 可执行：对当前台账试解析一次，不报错 | 进入步骤 4 |
| 4 | 把错误信息附在提示后重试一次 | 进入步骤 5 |
| 5 | 模板解析器 | 进入步骤 6 |
| 6 | 放弃：合同为空，本局不执行任何采摘，报告“无法理解指令” | — |

每局记录 `compiler_path`（`qwen / qwen_retry / template / none`）。原则是：听不懂就不动，不猜。

**模型选择**：默认 Qwen3-VL-8B（约 23 GB，单卡）。消融：4B、32B（FP8 约 44 GB，单卡可放）；纯文本表对比文本表加标注图像。我的预判是多数指令只需要文本表，图像的增益有限；如果消融证实这一点，论文里如实写，并把 Qwen 的视觉能力用在下面的按需属性上。

**按需属性**【设计，可选，优先级低】：指令提到台账没有的属性（例如“有疤的不要”）时，编译器在合同里声明 `ext_queries: [{"name": "has_scar", "question": "这个苹果表面有明显的疤痕或斑点吗"}]`，并在 `where` 里引用 `ext.has_scar`。Harness 对每个果子的定稿裁剪图调用一次 Qwen-VL，回答 `yes / no / unsure`，写入 `attrs.ext`，`unsure` 视为不满足。这需要环境里有带疤的果子纹理，属于扩展任务，主实验不依赖它。

**模板解析器**（`language/template_parser.py`）：正则加小型语法，覆盖规范句式——“摘 K 个”“摘所有熟的”“只摘（成熟度）（大小）的”“从下往上摘”“先摘 a 号再摘 b 号”，中英文各一套。它是“不带 Qwen”对照组的语言前端，也是回退路径。

**验收**（实验 Q1，离线）：测试集 120 条指令 × 每条 5 个场景，合同解析后的目标队列与标准答案完全一致的比例：规范句式不低于 0.98，模糊与复合句式不低于 0.90；输出不合法 JSON 的比例为 0（结构化解码保证）；回退到模板的比例单独报告。

### 5.8 合同解析与次序规划

**职责**：把合同和当前台账变成目标队列。纯函数，无随机性，同样输入必得同样输出。

**输入**：`TaskContract`、台账、`delivered_ids`。**输出**：`Plan`（4.7 节）。

**算法**【设计】：

```python
def resolve(contract, ledger, delivered_ids):
    # 1. 属性视图
    view = ledger.attrs_at("initial" if contract.reference_time == "initial" else "current")

    # 2. 合格集合：仍可获得的 + 已交付的
    obtainable = {f.id for f in ledger if f.status in ("hanging", "targeted")}
    universe = obtainable | set(delivered_ids)
    elig = {i for i in universe if all(test(view[i], c) for c in contract.select.where)}
    if contract.select.include_ids: elig &= set(contract.select.include_ids)
    elig -= set(contract.select.exclude_ids)
    elig = {i for i in elig if view[i].frozen or not uses_appearance(contract)}   # 属性未定稿的不参与外观类筛选
    if contract.select.rank:
        elig = set(top_n(elig, contract.select.rank))        # 并列时按成功分

    # 3. 还需要多少
    done = [i for i in delivered_ids if i in elig]
    todo = elig - set(delivered_ids)
    need = {"exact": k - len(done), "at_least": k - len(done),
            "at_most": min(k - len(done), len(todo)), "all": len(todo)}[mode]

    # 4. 不够时
    if len(todo) < need:
        if fallback == "relax": todo |= fill_from(relax_where, need - len(todo))
        short = max(0, need - len(todo))                     # 写入 plan.unsatisfiable

    # 5. 排序
    if order.mode == "explicit":   seq = [i for i in order.explicit_ids if i in todo]
    elif order.mode == "by_attr":  seq = sorted(todo, key=attr, reverse=…)
    else:                          seq = sorted(todo, key=success_score, reverse=True)
    seq = topo_sort(seq, order.precedence + geometric_precedence(ledger, seq))

    # 6. 截取
    return Plan(queue=seq[:need], …)
```

三点说明：

1. “最红的两个”在有果子丢失后的语义：在“已交付的加上仍可获得的”里重新取前两名。这个选择写在提示词里，让 Qwen 和解析器理解一致。
2. `by_attr` 排序时，属性差小于容差（成熟度分数 0.05、高度 0.02 米、直径 2 毫米）的视为并列，并列内部按成功分排。裁判用同样的容差判顺序。
3. 属性未定稿的果子不参与外观类筛选，并在 `plan.notes` 里写明。这会让系统在看不清时少摘而不是乱摘。

**成功分 `success_score`**【设计】：

```
s_i = p_slot[layout][slot] × min(1, visible_ratio / 0.6) × min(1, 最近邻果距离 / 0.12) × 0.5^attempts
```

`p_slot` 是验证种子上测出的每个槽位的单次采摘成功率（没有数据时取 0.9）。它只在合同留有自由度时起作用：合格的比需要的多时摘哪几个，没规定顺序时先摘谁。

**几何先后约束**（只在遮挡布局族 T7 中非空）：示教和 VLA 的接近方向是沿果子所在方位角的水平线。若果子 j 的球心落在果子 i 接近通道内（以 i 的锚点为终点、沿接近方向向外 0.12 米、半径 0.06 米的圆柱），则 j 必须先于 i。j 不在待摘集合里而挡住了 i 时，i 的成功分乘 0.3。

**关于“最优采摘顺序”的范围**：本方案把它定义为“在合同允许的自由度内，选成功率最高的子集，并满足遮挡先后关系”。不定义为最短路径或最短时间，因为每次采摘都往返篮子，路程与次序基本无关。这一点在论文里明说。

**验收**：单元测试 60 例（每类指令 10 例，含果子丢失后的重新解析）；性质测试：队列里的编号都在合格集合内，满足全部先后约束，长度不超过需要量。

### 5.9 VLA 执行器

**职责**：执行 `pick(id)` 和 `home` 两个技能，输出关节目标。不计数，不记忆，不判断任务是否完成。

**基座与配置**：

| 项 | 取值 | 依据 |
|---|---|---|
| 模型 | π0.5，经 MME-VLA 代码路径，无历史（`install_no_memory`） | D5 |
| 初始化 | 与 S2 训练相同的预训练权重。不从 K0 或 count 系列检查点继续 | 那些检查点带有旧配置和固定次序的偏置 |
| 图像 | 前视 256×256（由 768 缩小）、腕部 256×256 | 与旧配置一致 |
| 状态 | 8 维（7 关节角 + 1 指位置），离散状态输入，最大词元长度 128 | 【已核实】稳定配置 |
| 动作 | 绝对关节目标，预测 20 步，执行 4 步，10 步去噪 | 【已核实】稳定配置 |
| 提示词 | `pick`：`"pick the target fruit, place it in the basket, and return to the rest pose."`；`home`：`"open the gripper and return to the rest pose."` | 固定文本，不含目标信息 |

**目标条件模块**（`policy/target_condition.py`，由 `count_condition.py` 扩展）：

```python
class TargetCondition(nnx.Module):
    """mode: 'id' | 'anchor' | 'id+anchor'"""
    def __init__(self, width, mode, n_ids=16, n_freq=6, seed=20261119):
        rngs = nnx.Rngs(jax.random.key(seed))
        self.mode = mode
        self.embedding = nnx.Embed(n_ids, 32, rngs=rngs)             # 0 = home，1..15 = 槽位
        self.anchor_in = nnx.Linear(3 * 2 * n_freq, 32, rngs=rngs)   # 傅里叶特征
        self.hidden = nnx.Linear(32, 64, rngs=rngs)
        self.output = nnx.Linear(64, width, kernel_init=nnx.initializers.zeros,
                                 bias_init=nnx.initializers.zeros, rngs=rngs)
        self.n_freq = n_freq

    def __call__(self, target_id, target_anchor, active):
        h = jnp.zeros((*target_id.shape, 32))
        if "id" in self.mode:
            h = h + self.embedding(target_id)
        if "anchor" in self.mode:
            freqs = (2.0 ** jnp.arange(self.n_freq)) * jnp.pi
            x = target_anchor[..., None] * freqs                      # (..., 3, n_freq)
            feat = jnp.concatenate([jnp.sin(x), jnp.cos(x)], -1).reshape(*target_anchor.shape[:-1], -1)
            h = h + self.anchor_in(feat)
        residual = self.output(nnx.swish(self.hidden(h)))
        return jnp.where(active[..., None], residual, jnp.zeros_like(residual))
```

接入点与 `CountCondition` 相同：在 `embed_suffix` 里 `adarms_cond = adarms_cond + self.target_condition(obs.target_id, obs.target_anchor, obs.target_active)`，训练的 `compute_loss` 和推理的 `sample_actions`（每个去噪步）都要加。输出层零初始化，训练开始时模型行为与未加模块时一致。

锚点归一化：`(xyz − [0.44, 0, 0.54]) / [0.10, 0.25, 0.14]`，落在约 -1 到 1。训练时锚点用真值位置加标准差 5 毫米的高斯噪声，模拟部署时的感知误差。`home` 技能时 `target_id = 0`、锚点为零。

**四种目标表达方式**（闸门实验比较）：

| 代号 | 目标怎么给 | 提示词 | 条件模块 | 图像 |
|---|---|---|---|---|
| `TXT` | 写在提示词里 | `"pick fruit number 3, …"` | 无 | 原图 |
| `ID` | 槽位编号嵌入 | 固定 | `mode = 'id'` | 原图 |
| `ANC` | 锚点坐标 | 固定 | `mode = 'anchor'` | 原图 |
| `MRK` | 前视图上在目标处画一个环 | `"pick the marked fruit, …"` | 无 | 叠加标记 |

`MRK` 的画法：把目标锚点（真值加 5 毫米噪声；部署时用台账锚点）投影到 256×256 前视图，画一个品红色圆环，半径为果子像素半径加 3，线宽 2。前视相机固定，所以整个技能期间环的位置不变，即使果子被机械臂挡住也照画。腕部图不加标记。

**选用规则**（预先规定，见 8.2 节）：`ID`、`ANC`、`MRK` 里通过闸门的，取闭环进篮率最高的一个作为主方案；相差不到 3 个百分点视为并列，并列时按 `ANC`、`ID`、`MRK` 的顺序取。`ID` 和 `ANC` 都通过时，另训一个 `id+anchor` 作为最终模型的候选，它在闸门检查二上不低于单一方式才采用。`TXT` 只作为对照。

并列时优先 `ANC` 的理由：它不要求 VLA 记住“几号在哪”，换布局时不需要重新拟合编号，也是唯一能通向真果树的方式（真果树上每个果子只能摘一次，没法为某个编号采几十条示教）。编号仍然存在于台账和语言层，只是不再作为 VLA 的输入。

我的预判：`ANC` 在抖动布局上最稳，因为它直接给出位置，对视觉定位的依赖最小；`ID` 在抖动幅度小时也能通过，因为编号告诉模型去哪个槽位，图像提供最后几厘米的修正；`TXT` 在次序随机化以后比旧结论好，但仍弱于条件通道；`MRK` 能通过，但前视图分辨率低、标记会被机械臂遮住腕部视角，精度可能略差。这些都要由数据说话。

**训练哪些参数**：全部参数加条件模块。只训练条件模块和动作专家的归一化层（旧 L2 的做法）不够，因为基座模型没有学过“按条件去某个位置”这个行为。

### 5.10 示教与数据采集

**示教器**：【已核实】`FruitPickSolver`（mplib RRT）：在果后 0.12 米处设预抓取位，沿方位角水平直线接近，合爪 10 步，后撤 0.12 米，RRT 带果回到篮子上方的休息位，张开 8 步，稳定 12 步；逆解用 `canonical_v31` 模式。

**必须改的三处**：

1. 目标由采集配置指定，不再固定按 y 从大到小。
2. 每条示教只摘一个果子，从休息位开始，到休息位结束。
3. 障碍物点云包含当前场上的其他果子（已有），并在场景里随机移除一部分果子。

**单次采摘示教（S 类）的场景采样**：

| 因素 | 采样方式 |
|---|---|
| 布局 | 训练布局内均匀 |
| 抖动 | 每个果子独立，三个方向各在 ±`jitter_m` 内均匀 |
| 在场果子 | 目标必在场；其他槽位各以 0.7 的概率在场 |
| 目标 | 在场果子内均匀；同一个场景种子采两条示教，目标不同（构成反事实对） |
| 成熟度、果径 | 每个果子独立均匀，与槽位无关 |
| 外观 | 80% 正常；10% 全灰；10% 单色光 |
| 光照强度 | 0.7 到 1.3 倍 |
| 执行噪声 | 50% 的示教加 DART 噪声，沿用 `harvestmem_v3` 的做法 |

**回休息位示教（R 类）**：在一条 S 类示教的到达段或合爪后的随机一步打断，示教器张开夹爪，规划回休息位。标签 `skill = home`、`target_id = 0`。占总量约 15%。

**抓空后的行为不专门示教**：抓空时 VLA 看到的是夹爪已合上，它会照常走运送和放果的动作回到休息位，Harness 因为没有 `HOLD_CONFIRMED` 判为抓空，再从休息位重新派发。如果 VLA 卡住，超时后由 `home` 技能带回。

**数据量**：

| 用途 | 布局 | S 类 | R 类 | 约帧数 |
|---|---|---|---|---|
| 闸门 | 3 个 | 每个槽位 50 条，约 750 条 | 110 条 | 15 万 |
| 主模型 | 8 个 | 每个槽位 60 条，约 2400 条 | 360 条 | 47 万 |
| 纯 VLA 基线（长程、带指令文本） | 8 个 | 400 局多果示教，由示教器按标准合同执行 | — | 约 28 万 |

帧数按每次采摘约 170 步估算。【已核实】旧数据集 400 局共 277,648 帧。

**过滤**：一条示教只有在真值确认“目标进篮、没有碰落其他果子、步数不超过 260”时才保留。某个槽位的示教成功率低于 95% 时，该槽位从布局里删除并记录。

**每帧字段**（在旧格式上增加）：

```
image(256,256,3)  wrist_image(256,256,3)  state(8)  actions(20,8)  prompt
skill("pick"/"home")  target_id(int)  target_anchor(3)  target_active(bool)
scene_seed  layout_id  pair_id  step_idx  epis_idx  phase(reach/grasp/carry/release/home)
```

**归一化统计**：用新数据重算，绝对关节目标按分位数归一化。

### 5.11 训练

**入口**：`policy/train.py`，由 `scripts/harvestmem_v3/s2_train.py` 扩展。

| 项 | 取值 | 依据 |
|---|---|---|
| 设备 | 4 张 A100，分片数据并行 | 【已核实】S2 |
| 步数、批大小 | 12,000 步，批大小 64 | 【已核实】S2；闸门实验在 4,000、8,000、12,000 步各存一个检查点 |
| 学习率 | 预热 500 步，峰值 2.5e-5，余弦衰减到 2.5e-6 | 【已核实】S2 |
| 参数滑动平均 | 0.999 | 【已核实】S2 |
| 单次耗时 | S2 每个模型约 8.5 到 8.8 小时 | 【已核实】实测值 |
| 损失 | 流匹配均方误差，20 步 × 8 维，不加额外权重 | 旧的 J5 加权和时间步加权是为停止问题加的，这里不需要 |
| 采样 | 成对采样，见下 | 【已核实】L2 的经验 |

**成对采样**（`policy/sampler.py`）：每批 64 个样本分成 16 组，每组 4 个，来自同一个场景种子的两条示教（目标不同），每条取 2 帧。帧的位置：一半从技能的前 40 步里取（两条轨迹在这里分叉），一半在整条轨迹上均匀取。R 类示教按 15% 的比例混入，不配对。

这样每一批里都有“画面几乎相同、目标不同、动作不同”的样本对，条件通道是区分它们的唯一依据。

**训练中的离线诊断**（每 2,000 步，在留出的 64 个场景上）：

- 朝向正确率：机械臂在休息位，对场上每个果子各给一次目标，取预测的 20 步关节目标，用正运动学算出第 20 步的夹爪中心位置。它相对起点的位移方向与“起点到指定果子”的方向夹角，小于与“起点到其他任何果子”的夹角，记为正确。这是闸门检查一的指标。
- 条件敏感度：同一观测、不同目标之间，预测动作的平均差异，与同一目标、不同噪声种子之间的差异之比。

### 5.12 裁判

**职责**：用真值判定每局成败，并审计 Harness 的自我报告。与系统运行完全分离。

**输入**：`gt/trace.jsonl`（每步每个果子的真实状态）、`EpisodeConfig.gold_contract`、`settlement.json`。

**标准答案的生成**：`gold_contract` 由指令库人工标注；裁判用真值属性和与 5.8 节相同的解析规则算出“合法结果集合”——所有满足合同的（进篮集合，进篮顺序）组合。合同有自由度时合法结果不止一个。

**每局指标**：

| 指标 | 定义 |
|---|---|
| 严格成功 `success` | 进篮集合和顺序属于合法结果集合；没有不该进篮的果子进篮；结束时在休息位保持 40 步；未超步数预算 |
| 约束满足率 | 数量、选择、排除、顺序四类约束各自是否满足 |
| 摘对率 | 进篮的果子里属于合格集合的比例 |
| 错摘数、多摘数、少摘数 | 按真值 |
| 单次采摘成功率 | 每次 `pick` 派发后目标果是否进篮 |
| 步数、重试次数、否决次数 | 从日志 |
| 报告一致 | `settlement.overall == satisfied` 与 `success` 是否相同 |
| 虚报成功 | `settlement.overall == satisfied` 而 `success` 为假 |
| 漏报成功 | `success` 为真而报告不是 `satisfied` |
| 编译正确 | 系统合同解析出的队列是否属于合法结果 |

**不可满足指令的判法**：标准答案是“按 `fallback` 规定能摘的都摘了，并且报告里写了缺口”。少摘但没报告缺口算失败。

**隔离措施**：裁判在局结束后运行；`gt/` 目录的写入由 `episode_worker` 里独立的记录器完成，Harness 对象拿不到该记录器的引用；单元测试检查 `harness/`、`policy/`、`perception/` 不导入 `env/gt.py`。

### 5.13 模拟执行器与 Harness 测试

**职责**：不用 GPU、不用仿真器，测试 Harness 的全部逻辑。

**`MockExecutor`**【设计】：一个假的环境加假的 VLA。场景是一张果子表。每次 `pick(id)` 按可配置的概率产生结果，并合成与结果一致的本体信号序列和扫描结果：

| 结果 | 默认概率 | 合成的信号 |
|---|---|---|
| 正确进篮 | 0.85 | 合爪、间距余量达标、放果、目标锚点变空 |
| 抓空 | 0.06 | 合爪、间距余量为零、放果动作、无锚点变空 |
| 摘错邻果 | 0.03 | 合爪时夹爪中心靠近邻果、余量达标、放果、邻果锚点变空 |
| 途中掉果 | 0.03 | 余量达标后中途归零、目标锚点变空 |
| 超时 | 0.02 | 无合爪，步数用尽 |
| 碰落邻果 | 0.01 | 正常进篮，外加邻果锚点变空 |

另可按步注入落果和改指令，并可给锚点、间距读数加噪声。

**用途**：

1. 单元测试：每条结算规则、每个状态转移、事件日志重放得到相同任务状态。
2. 蒙特卡洛：10 万局，统计在不同单次成功率和重试预算下的整局成功率、虚报成功率。用它提前回答“单次成功率要到多少，主实验才有意义”。
3. 回归测试：每次改 Harness 都跑一遍固定种子的 2,000 局，结果必须逐字节一致。

**验收**：结算规则分支覆盖 100%；`MockExecutor` 无噪声时虚报成功率为 0；事件日志重放一致。
---

## 6. 任务集与指令库

### 6.1 任务族定义

所有任务共用：一个布局（训练布局 `L01-L08` 之一），4 到 6 个果子在场，位置抖动上限 2.5 厘米，成熟度和果径随机，步数预算 2800。

| 任务族 | 指令形式 | 场景约束 | 标准答案 | 测试局数 |
|---|---|---|---|---|
| T1 数量 | “摘 K 个”“最多摘 K 个”“全摘了” | K 在 1 到在场数之间；10% 的局 K 大于在场数（不可满足） | 进篮数量符合；摘哪几个不限 | 100 |
| T2 属性 | “只摘熟的”“摘熟的大果”“小的不要” | 合格果子数在 1 到在场数减 1 之间，保证至少有一个不该摘的 | 进篮集合等于合格集合 | 100 |
| T3 顺序 | “从下往上摘”“先摘最红的”“先摘 2 号再摘 5 号”“从左到右摘 3 个” | 排序属性上相邻果子的差大于容差的 2 倍 | 进篮顺序符合 | 100 |
| T4 模糊与复合 | 口语化改写；数量加属性加排除；“最……的 n 个”；“不够就用……凑” | 每条指令的标准合同由人工标注，允许至多两种可接受的解释 | 进篮集合和顺序属于合法结果集合 | 100 |
| T5 所指已不可见 | 先观察后下令：第 30 步完成首次扫描，第 45 步光照变化（全灰或单色），第 60 步才给出指令，指令引用开局时的外观（“把刚才熟的都摘了”“刚才最红的那两个”） | 同 T2、T4 | 按开局真值属性计算 | 100 |
| T6 扰动 | 从 T1 到 T4 的指令里抽取 | 每局注入一种扰动：落果、目标晃动、途中掉果、中途改指令，各 50 局 | 扰动后的合法结果集合（落果和掉地的果子不计数；改指令后按新指令） | 200 |
| T7 遮挡先后（可选） | “摘 K 个”“摘所有熟的” | 遮挡布局族，至少一对果子存在先后关系 | 同 T1、T2；另统计碰落邻果次数 | 60 |

T5 的设计意图：指令到达时，决定“摘谁”所需的信息已经不在画面里。没有持久台账的系统无从得知。T1 本身也属于这一类（篮子不在视野内），但 T1 在没有失败时可以通过数树上少了几个果子绕过去，所以单靠 T1 说明不了问题，需要 T5 和 T6。

改指令的三种形式：追加（“再多摘一个”）、变更（“改成只摘大的”）、停止（“够了，停”）。追加和变更在下一个技能边界生效。停止类指令：手里没有果子时立即中止当前技能；手里有果子时完成本次放果后停止。标准答案接受这两种时刻对应的结果。

### 6.2 指令库

| 项 | 规定 |
|---|---|
| 规模 | 200 条：T1 30，T2 40，T3 40，T4 60，T5 30 |
| 语言 | 中文 150 条，英文 50 条 |
| 写法 | 每类先手写规范句式，再由一个非 Qwen 的语言模型生成口语化改写，人工逐条检查语义是否保持 |
| 标注 | 每条配标准合同。一人标注，另一人复核。有两种合理解释的，两种合同都列为可接受 |
| 划分 | 开发集 80 条（写提示词、挑示例、调模板解析器），测试集 120 条（冻结，提示词定稿前不看） |
| 不可满足 | 测试集里约 10% 的（指令，场景）组合不可满足，用来检验系统是否如实报告缺口 |
| 存放 | `config/instruction_bank/{dev,test}.jsonl`，每行 `{id, family, lang, text, gold_contracts[], scene_constraints, notes}` |

用非 Qwen 的模型写改写，是为了避免“Qwen 最擅长理解自己写出来的句子”造成的虚高。

### 6.3 种子划分

| 集合 | 场景种子 | 用途 |
|---|---|---|
| 训练 | 4100000 起 | 示教采集 |
| 验证 | 4200000 起 | 闸门实验、阈值标定、`p_slot`、提示词开发、检查点选择 |
| 测试 | 4300000 起 | 主实验。每个对照组只跑一次，跑之前冻结全部代码、配置、提示词、检查点 |

【已核实】旧代码已用 4100000 和 4200000 作为训练和开发种子起点，这里沿用并新增测试段。

每个对照组用同一批测试局（同样的场景种子、指令、扰动表），便于配对比较。

---

## 7. 对照组与消融

### 7.1 主对照（你要的“不带 Qwen、不带 Harness”）

| 代号 | 语言前端 | 决策与记忆 | 执行 | 说明 |
|---|---|---|---|---|
| `FULL` | Qwen | Harness（感知台账） | `pick(id)` VLA | 本方案 |
| `NO-QWEN` | 模板解析器 | Harness | 同上 | 去掉 Qwen |
| `NO-HARNESS` | Qwen 直接决策 | 无台账，无事件核验 | 同上 | 去掉 Harness，定义见下 |
| `NO-HARNESS+H` | 同上，带对话历史 | 同上 | 同上 | 给上一组补上“记得自己说过什么” |
| `VLA-ONLY` | 无 | 无 | 长程 VLA，指令原文作提示词 | 两者都去掉 |
| `ORACLE-LEDGER` | Qwen | Harness（真值台账） | `pick(id)` VLA | 感知的上界 |

**`NO-HARNESS` 的精确定义**：机械臂每次回到休息位静止后，把当前前视图（用 SAM3 掩码和槽位登记表标上编号）、用户指令发给 Qwen，Qwen 输出 `{"next": 编号}` 或 `{"next": "stop"}`。输出编号则执行一次 `pick(编号)`，输出停止则结束。没有台账（属性只能从当前图像看），没有事件检测（不知道上一次是否成功、摘的是谁、有没有进篮），不重试，不出结算报告（让 Qwen 在结束时说一句是否完成，当作报告）。`NO-HARNESS+H` 在此基础上把完整的对话历史一并给它：开局时的标注图、此前每次回到休息位时的标注图、它自己此前的每次输出。也就是说，它拥有原始图像形式的全部记忆，只是没有结构化台账和事件核验。

这样定义的理由：它保留了感知和编号，保留了同一个 VLA，只拿掉“结构化的持久记录”和“事件核验”这两样 Harness 特有的东西。审稿人最可能提的质疑是“让大模型自己看着历史图像记着不就行了”，`NO-HARNESS+H` 就是对这个质疑的直接回答。把这个基线做强是有意的：做弱了的对照组在审稿时会被指出来。

**`VLA-ONLY` 的精确定义**：用长程示教（示教器按标准合同连续执行整局，提示词为指令原文，规范句式）训练一个无历史的 π0.5，训练配置与主模型相同。评测时把指令原文给它，一直运行到它自己回到休息位停住或步数用尽。它没有任何外部模块。可选加一个带历史帧的版本（旧 K0 的结构）。

**对各组在各任务上的预期**（预先写下，事后对照）：

| 任务 | `FULL` | `NO-QWEN` | `NO-HARNESS(+H)` | `VLA-ONLY` |
|---|---|---|---|---|
| T1 数量（无扰动） | 高 | 高（规范句式） | 中到高（可以数树上少了几个） | 低 |
| T2 属性（无扰动） | 高 | 高（规范句式） | 中到高（属性当场可见） | 中（“摘熟的”是反应式行为） |
| T3 顺序 | 高 | 高（规范句式） | 中 | 低 |
| T4 模糊复合 | 高 | 低 | 中 | 低 |
| T5 所指不可见 | 高 | 高（规范句式） | 无历史：低；带历史：中（取决于 Qwen 能否从开局图像读准每个编号的属性） | 低 |
| T6 扰动 | 中到高 | 中到高 | 低 | 低 |
| 报告可信度 | 高 | 高 | 低 | 无报告 |

要点：在无扰动的 T1、T2 上，`NO-HARNESS` 很可能不比 `FULL` 差多少；在 T5 上，带图像历史的 `NO-HARNESS+H` 也可能做得不错。论文最可靠的证据应当来自 T6（扰动）和报告可信度，其次是 T5，不要把论点押在无扰动任务的差距上。如果实测 `NO-HARNESS+H` 在 T6 上也接近 `FULL`，那么 Harness 的必要性就不成立，论文要改讲法（见 11.6 节）。

### 7.2 执行器对照

| 代号 | 执行方式 | 用途 |
|---|---|---|
| `EXEC-VLA` | 全程 VLA（主方案） | — |
| `EXEC-HYBRID` | 规划器送到预抓取位，VLA 完成抓取、运送、放果 | 保底方案；闸门不通过时转为主方案 |
| `EXEC-PLANNER` | 规划器加脚本完成全部动作，使用真值几何 | 传统方法参照。有显式几何模型时的上限 |
| `EXEC-REPLAY` | 找同布局、同目标槽位的示教里起始场景最接近的一条，原样回放关节轨迹 | 检验 VLA 是否只是在背轨迹 |

四种执行器都接在同一个 Harness 下，只换执行层。`EXEC-PLANNER` 配 `NO-QWEN` 再把感知换成颜色阈值，就是“传统流水线”参照组：它在规范指令上应当很强，在模糊指令上无能为力。这组数据用来诚实地说明灵活性来自哪里。

### 7.3 Harness 消融（主要在 T2、T5、T6 上跑）

| 代号 | 去掉什么 | 预期暴露的问题 |
|---|---|---|
| `-IDENT` | 不核验摘的是谁，默认摘下的就是目标 | 错摘不被发现，属性和顺序任务虚报成功 |
| `-RECEIPT` | 不看夹爪间距，每次放果动作都计数 | 抓空和掉果被计入，数量任务少摘且虚报 |
| `-RETRY` | 失败后不重试 | 整局成功率随采摘次数连乘下降 |
| `-VETO` | 不做合爪否决 | 错摘次数上升 |
| `-FREEZE` | 属性每次扫描都重读 | T5 失败 |
| `-DEPTH` | 锚点去留只靠 SAM3 掩码，不做深度占位检查 | 变灰、遮挡时误判果子消失 |
| `TIMER` | 用固定步数代替事件判断技能结束 | 对照：事件驱动是否必要 |

### 7.4 语言消融（离线为主）

Qwen 尺寸 4B、8B、32B；有无结构化解码；纯文本表对比文本表加标注图；合同加解析器对比 Qwen 直接输出编号序列；模板解析器。

### 7.5 目标表达消融

`TXT`、`ID`、`ANC`、`MRK`，即闸门实验本身。

---

## 8. 实验安排

每个实验写明：目的、设置、规模、指标、通过标准、不通过怎么办。统计方法统一见 8.9 节。

### 8.1 E0 基础复现

| 项 | 内容 |
|---|---|
| 目的 | 确认旧环境经过适配层后行为不变；确认可复用模块在新接口下工作 |
| 内容 | （1）SAPIEN 适配器下示教器单果采摘 200 次；（2）`ReleaseTrigger`、`ReceiptMemory` 在这 200 次上的事件与真值对照；（3）`MockExecutor` 全部单元测试；（4）确认控制频率、相机内外参、休息位下果区是否被机械臂遮挡 |
| 通过标准 | 示教成功率不低于 95%；放果事件 200/200 正确；间距判据无误判；单元测试全过 |
| 不通过 | 定位适配层问题。这一步不通过不往下走 |

### 8.2 G 闸门实验：全程 VLA 能否按目标摘对

这是决定技术路线的实验，先做。

| 项 | 内容 |
|---|---|
| 目的 | 回答 2.3 节的第 1、2 个问题；在 `TXT / ID / ANC / MRK` 中选定目标表达方式；决定用 `EXEC-VLA` 还是 `EXEC-HYBRID` |
| 环境 | SAPIEN，3 个布局 `L01-L03`，抖动上限 2.5 厘米 |
| 数据 | 5.10 节“闸门”一行：约 750 条 S 类加 110 条 R 类 |
| 训练 | 4 个模型（`TXT / ID / ANC / MRK`），同样的数据、步数、种子，只差目标表达方式。每个在 4,000、8,000、12,000 步存检查点 |
| 台账 | 真值台账，锚点加 5 毫米噪声（排除感知因素） |

**检查一（离线，朝向正确率）**：64 个留出场景，机械臂在休息位，对每个在场果子各下一次目标（约 320 个查询）。指标是 5.11 节的朝向正确率。通过标准：不低于 0.95。

**检查二（闭环，单次采摘）**：验证种子，3 个布局的每个槽位各 20 次（约 300 次），其他果子在场与否随机，属性随机，10% 全灰。指标与标准：

| 指标 | 通过标准 |
|---|---|
| 摘对率（进篮的果子里是指定目标的比例） | 不低于 0.95 |
| 进篮率（指定目标最终进篮的比例） | 不低于 0.90 |
| 错摘率（进篮的是别的果子） | 不高于 0.02 |
| 最差槽位的进篮率 | 不低于 0.75 |

**检查三（不是背轨迹）**：同样 300 次用 `EXEC-REPLAY` 执行。通过标准：VLA 的进篮率比回放高 20 个百分点以上。如果回放也能达到 0.80 以上，说明 2.5 厘米的抖动太小、任务退化成了轨迹回放，此时把抖动上限提到 4 厘米（同时把槽位最小间距提到 0.13 米以保持登记半径有效），重采数据重做。

**检查四（技能衔接）**：每个布局 20 局，连续派发 3 次 `pick`（随机目标），中间插入一次 `home`。指标：三次全部进篮的比例，与检查二进篮率的三次方相比不应低 10 个百分点以上。它检验“每次从休息位重新开始”的假设是否成立。

**决策表**：

| 结果 | 决定 |
|---|---|
| `ID`、`ANC`、`MRK` 中至少一个通过检查一到四 | 走 `EXEC-VLA`。取检查二进篮率最高者；相差不到 3 个百分点时按 `ANC`、`ID`、`MRK` 的顺序取（理由见 5.9 节）；`ID` 和 `ANC` 都通过时加训一个 `id+anchor` |
| 都不通过检查一 | 先排查三件事：条件是否在推理的每个去噪步都加上了；成对采样是否生效；12,000 步时条件敏感度是否仍在上升。排查后重训一轮。仍不通过则转 `EXEC-HYBRID` |
| 通过检查一，检查二的进篮率在 0.75 到 0.90 之间 | 把每槽位示教数加到 100 条、DART 比例提到 70%，重训一轮。仍不达标则转 `EXEC-HYBRID` |
| 通过检查一，检查二的进篮率低于 0.75 | 直接转 `EXEC-HYBRID` |
| `TXT` 也通过 | 如实报告：次序随机化之后文本通道也够用。条件通道的贡献降级为工程选择 |

闸门最多迭代两轮。两轮之后不再调，按结果定路线，避免无休止调参。

转 `EXEC-HYBRID` 之后，Harness、感知、Qwen 的设计完全不变，只是 `pick(id)` 的前半段由规划器按台账锚点规划到预抓取位。论文的主论点（可寻址加可核验）不受影响，但“全程 VLA”和“目标表达方式比较”这部分要改写成负面结果加分析。

### 8.3 P1 感知与台账（离线）

| 项 | 内容 |
|---|---|
| 目的 | 验证 5.2、5.3 节的验收指标 |
| 数据 | 400 个验证场景的休息位前视 RGB-D（768×768），其中 100 个全灰、100 个单色光；每个场景另取一帧“摘掉随机 1 到 2 个果子后”的图 |
| 对比 | SAM3 文本提示；SAM-FDM；SAM3 加深度占位检查 |
| 指标 | 实例召回率、误检数、锚点误差、直径误差、成熟度和大小分档正确率、编号一致率、占位判断正确率 |
| 通过标准 | 5.2、5.3 节的门槛 |
| 不通过 | 召回或锚点不达标：换 SAM-FDM 或改提示词。直径不达标：果径改两档。成熟度不达标：改用 Qwen-VL 对裁剪图分类并重测 |

### 8.4 Q1 指令编译（离线）

| 项 | 内容 |
|---|---|
| 目的 | 验证 5.7 节的验收指标；选定 Qwen 尺寸和输入形式 |
| 数据 | 测试集 120 条指令，每条配 5 个场景的真值台账表，共 600 例 |
| 对比 | 7.4 节各项 |
| 指标 | 队列完全正确率（按任务族）、合法 JSON 比例、回退比例、逃生通道使用比例、单次耗时 |
| 通过标准 | 规范句式不低于 0.98；模糊复合不低于 0.90 |
| 不通过 | 先在开发集上改提示词和示例（测试集不动）；仍不达标换 32B；再不达标，把达不到的指令类型从 T4 里拿出来单独作为局限报告 |

另做一个带噪声的版本：台账表用 P1 的感知结果而不是真值，看编译正确率下降多少。这一项把“语言错误”和“感知错误”分开。

### 8.5 H 系列：Harness 闭环

按下面的顺序逐步放开，每一步只引入一个新的不确定来源。

| 实验 | 语言 | 台账 | 执行器 | 任务 | 规模 | 通过标准 |
|---|---|---|---|---|---|---|
| H1 | 标准合同 | 真值 | 闸门选定的执行器 | T1 | 验证集 60 局 | 严格成功率不低于 0.80；虚报成功为 0 |
| H2 | 标准合同 | 真值 | 同上 | T2、T3 | 各 60 局 | 不低于 0.80；摘对率不低于 0.97 |
| H3 | 标准合同 | 感知 | 同上 | T1、T2、T3、T5 | 各 60 局 | 与真值台账的差距不超过 8 个百分点 |
| H4 | 标准合同 | 感知 | 同上 | T6 | 四种扰动各 40 局 | 事件精确率和召回率不低于 0.97；虚报成功不高于 2% |
| H5 | Qwen | 感知 | 同上 | T1 到 T6 | 验证集各 40 局 | 完整系统联调无异常；这是主实验前的彩排 |

0.80 的由来：一局平均 2 到 3 次采摘，单次进篮率 0.90、允许一次重试时，3 次全部成功的概率约为 0.97，再扣除错摘和感知误差。如果 H1 达不到 0.80，用 `MockExecutor` 代入实测的单次成功率和事件误判率算一遍理论值：实测低于理论值说明 Harness 有逻辑问题；理论值本身就低说明执行器不够好，回到数据和训练。

H 系列的失败局逐局归因，使用附录 E 的失败分类码。归因结果是论文里错误分解图的数据来源。

### 8.6 M 系列：主实验（测试种子，冻结后只跑一次）

| 实验 | 内容 | 对照组 | 规模 |
|---|---|---|---|
| M1 主表 | T1 到 T5 | 7.1 节的 6 组 | 每组 500 局 |
| M2 扰动表 | T6 | `FULL`、`NO-HARNESS`、`NO-HARNESS+H`、`ORACLE-LEDGER` | 每组 200 局 |
| M3 Harness 消融 | T2、T5、T6 的子集 | 7.3 节的 7 组 | 每组 240 局（三个任务族各 80 局） |
| M4 执行器对照 | T1、T2、T6 的子集 | 7.2 节的 4 组 | 每组 240 局 |
| M5 未见布局探针 | `U01-U04`，T1、T2 | `FULL`（`ID` 与 `ANC` 两个模型） | 每个模型 120 局 |
| M6 选果策略 | T1（合格多于需要）和 T7 | 成功分、随机、最近 | 每种 120 局 |

主指标是严格成功率。次要指标是 5.12 节其余各项。

M5 的定位是探针，不是论点。预期 `ID` 模型在未见布局上明显下降（编号对应的位置变了），`ANC` 模型下降较少。不管结果如何都如实报告，并在局限里说明本文的前提是“已知的树”。

运行量：主实验合计约 7,000 局（M1 3,000，M2 800，M3 1,680，M4 960，M5 240，M6 360）。每局最多 2800 个控制步，每 4 步一次 VLA 查询，上限约 700 次查询。批大小 8 的 VLA 服务一次推理的耗时在 E0 阶段测定后，再据此决定并行的 `episode_worker` 数量和占用几张卡。

### 8.7 X1 跨仿真器复现（MuJoCo）

| 项 | 内容 |
|---|---|
| 前提 | 5.1 节 M-1 到 M-9 全部通过 |
| 内容 | 在 MuJoCo 环境重采主模型数据、重训一个模型（用 SAPIEN 上选定的目标表达方式，不再重做四选一），重标定事件阈值，跑 M1 的 `FULL`、`NO-HARNESS+H`、`ORACLE-LEDGER` 三组和 M2 的 `FULL` |
| 规模 | M1 每组 250 局，M2 100 局 |
| 用途 | 说明结论不依赖某一个仿真器；柔性枝叶接触下执行器对照（`EXEC-VLA` 对 `EXEC-PLANNER`）另跑 120 局 |

主表放哪个环境，按 9.1 节规则定。

### 8.8 R1 真机（可选）

| 项 | 内容 |
|---|---|
| 前提 | X1 完成；有一棵假果树，果子用磁吸或魔术贴固定在固定挂点上，可反复挂回 |
| 硬件 | RM75-B，两台 D435（环境相机 848×480，腕部相机只用 RGB，因为最小测距约 28 厘米） |
| 数据 | 遥操作或仿真示教器加真机回放，每槽位 30 到 50 条 |
| 评测 | T1、T2、T4 各 10 局，T5（关灯换单色光）10 局，`FULL` 对 `NO-HARNESS+H` |
| 定位 | 可行性展示，不做统计结论 |

真机上“编号拟合”的前提是果子能挂回原位。这是实验室道具条件，论文里要写明。真果树上每个果子只能摘一次，无法为某个具体果子采几十条示教；所以面向真果树的版本只能是 `ANC` 或 `MRK`（目标由位置而不是编号指定）。这是我建议把 `ANC` 列为主对比而不是保底的另一个原因。

### 8.9 统计方法

1. 比例一律报告 Wilson 95% 置信区间。
2. 两组比较用配对的 McNemar 精确检验（同一批测试局）。主表中 `FULL` 对其余 5 组、分 5 个任务族，共 25 次比较，用 Holm 方法校正。
3. 每局是一个独立样本。同一条指令的 5 个场景相关，额外报告按指令聚类的自助法置信区间。
4. 主指标、对照组、任务族、局数、种子在跑测试集之前写入 `runs/<main>/preregistration.json` 并计算哈希。之后新增的分析一律标注为探索性。
5. 每个对照组在测试集上只跑一次。出现程序崩溃的局，修复后只重跑崩溃的局并记录在案；不允许因为结果不理想而重跑。
6. 样本量的含义：每个任务族 100 局、配对比较时，20 个百分点的差距有足够的检出能力；10 个百分点的差距在单个任务族上检不出来，只在 500 局合计上报告。
---

## 9. 实施安排

按依赖关系和验收门排，不给日历时间。四条线并行：A 线（数据与 VLA）、B 线（Harness 与评测）、C 线（感知与 Qwen 服务）、D 线（MuJoCo 环境）。

### 9.1 主表放在哪个环境

默认放 SAPIEN：闸门实验、Harness 开发、阈值标定都在这里完成，风险最小。MuJoCo 做跨仿真器复现（X1）。

只有一种情况改为主表放 MuJoCo、SAPIEN 做复现：H2 完成之前，MuJoCo 环境已通过 M-1 到 M-9 全部验收，且示教器单果成功率不低于 95%。这样可以避免主实验做完之后再整体搬家。

不管放哪边，论文里都有两个仿真器的结果。

### 9.2 里程碑

| 里程碑 | 内容 | 进入条件 | 完成标准 | 产出 |
|---|---|---|---|---|
| MS0 基础 | 数据结构、SAPIEN 适配器、`MockExecutor`、Harness 骨架与单元测试、E0；C 线装好 SAM3 和 Qwen 服务；D 线检查 MuJoCo 包并列出差距 | 清出磁盘空间和 GPU | E0 通过；Harness 单元测试全过；两个服务各能返回一次正确结果 | `harvest_agent/` 初版；E0 报告；MuJoCo 差距清单 |
| MS1 闸门 | 采闸门数据、训 4 个模型、G 的四项检查 | MS0 | 按 8.2 节决策表得出结论 | 闸门报告：路线决定、选定的目标表达方式 |
| MS2 Harness（真值台账） | H1、H2。执行器先用 `EXEC-HYBRID`，不等闸门结果 | MS0 | H1、H2 达标 | Harness 定稿版；失败归因表 |
| MS3 感知与语言接入 | P1、Q1、H3、H4、H5 | MS2；C 线服务可用 | 各自达标；H5 无异常 | 感知与编译的模块指标；事件阈值标定文件；完整系统彩排记录 |
| MS4 主模型与主实验 | 采主数据（8 个布局）、训主模型和 `VLA-ONLY`、在验证集上复查闸门检查二、冻结、预注册、跑 M1 到 M6 | MS1 和 MS3 | 主实验全部跑完，统计表生成 | 主表、扰动表、消融表、失败分解 |
| MS5 跨仿真器 | X1 | MuJoCo 验收通过；MS4 的方法已冻结 | X1 跑完 | 复现表 |
| MS6 真机（可选） | R1 | MS5；假果树到位 | 40 局跑完 | 演示视频、小规模结果 |
| MS7 写作 | 方法部分从 MS2 开始写；实验部分随 MS4、MS5 填数 | — | 投稿 | 论文 |

关键点：B 线不被 A 线阻塞。Harness 用已经验证过的 `EXEC-HYBRID` 开发和调试，闸门出结果后只换执行层。

### 9.3 工作包

| 编号 | 线 | 内容 | 主要文件 | 依赖 | 验收 |
|---|---|---|---|---|---|
| WP01 | B | 数据结构与 JSON 校验 | `schemas.py`、`contract_schema.json` | — | 往返序列化测试 |
| WP02 | B | SAPIEN 适配器：关闭补果、固定布局、属性、外观变化、768 前视图 | `env/sapien_adapter.py`、`env/attributes.py` | WP01 | E0 第 1、4 项 |
| WP03 | B | 扰动注入与改指令 | `env/disturbances.py` | WP02 | 发生率调到 5.1 节目标值 |
| WP04 | B | 真值记录与裁判 | `env/gt.py`、`eval/evaluator.py` | WP01 | 裁判单元测试 40 例；导入隔离测试 |
| WP05 | B | 事件检测（复用加新增） | `harness/events.py` | WP02 | E0 第 2 项；新增事件的单元测试 |
| WP06 | B | 台账 | `harness/ledger.py` | WP01 | 5.3 节单元测试 |
| WP07 | B | 核验与合爪否决 | `harness/verify.py`、`harness/guard.py` | WP05、WP06 | 判定表每一行一条测试 |
| WP08 | B | 合同解析与次序规划 | `harness/resolver.py` | WP06 | 5.8 节 60 例加性质测试 |
| WP09 | B | 状态机与结算 | `harness/machine.py`、`harness/settlement.py` | WP05 到 WP08 | `MockExecutor` 分支覆盖 100%；重放一致 |
| WP10 | B | `MockExecutor` 与蒙特卡洛 | `eval/mock_executor.py` | WP09 | 5.13 节 |
| WP11 | B | 规划器执行器、混合执行器、回放执行器 | `policy/planner_policy.py`、`policy/replay_policy.py` | WP02 | 规划器单果不低于 95% |
| WP12 | A | 示教器改造与采集脚本 | `teacher/collect.py`、`teacher/recovery.py` | WP02 | 过滤后每槽位数量达标；成对种子正确 |
| WP13 | A | 目标条件模块、数据配置、成对采样、训练入口 | `policy/target_condition.py`、`data_config.py`、`sampler.py`、`train.py` | WP12 | 零初始化等价性测试；条件在损失和采样两处都生效的测试 |
| WP14 | A | VLA 服务与标记叠加 | `policy/server.py`、`policy/marker.py` | WP13 | 同一请求两次返回一致；观测新鲜度断言 |
| WP15 | A | 离线诊断（朝向正确率、条件敏感度） | `eval/heading.py` | WP13 | 对示教器轨迹应为 1.0 |
| WP16 | C | SAM3 环境与感知服务 | `perception/server.py`、`geometry.py`、`attributes.py` | — | P1 |
| WP17 | C | Qwen 服务、编译器、模板解析器、提示词 | `language/*` | WP01 | Q1 |
| WP18 | C | 指令库与标准合同 | `config/instruction_bank/` | WP01 | 双人复核完成 |
| WP19 | B | 批量评测、断点续跑、统计 | `eval/run_suite.py`、`eval/stats.py` | WP04、WP09 | 同种子重跑结果一致 |
| WP20 | D | MuJoCo 适配器与补齐清单 M-1 到 M-9 | `env/mujoco_adapter.py` | WP01 | 5.1 节验收 |
| WP21 | D | MuJoCo 示教器 | `teacher/mujoco_teacher.py` | WP20 | 单果不低于 95% |
| WP22 | A | 长程示教与 `VLA-ONLY` 训练 | `teacher/collect.py`（多果模式） | WP12、WP18 | 示教器按标准合同整局成功率不低于 90% |

三条必须写成自动测试的检查（都对应以前出过的问题）：

1. 条件模块在 `compute_loss` 和 `sample_actions` 的每个去噪步都被调用（WP13）。
2. 查询 VLA 用的观测是最新一步的（WP14）。对应 E4b 第一轮的错误。
3. 示教数据里目标次序是随机的：对每个布局，统计“目标是场上 y 最大的果子”的比例，应接近在场果子数的倒数（WP12）。对应旧数据次序固定的问题。

### 9.4 训练次数与资源

| 用途 | 完整微调次数 |
|---|---|
| 闸门第一轮（4 种目标表达） | 4 |
| 闸门第二轮（如需要） | 最多 2 |
| 主模型（选定方式；可能加 `id+anchor`） | 1 到 2 |
| `VLA-ONLY` 基线 | 1 |
| MuJoCo 模型 | 1 |
| 合计 | 7 到 10 |

【已核实】S2 每次完整微调在 4 张 A100 上实测约 8.5 到 8.8 小时。训练期间评测暂停。磁盘：每个检查点约 13 到 14 GB，只保留每次训练的 3 个检查点和最终选用的一个。

### 9.5 每个实验的留档要求

每个实验目录必须有：`manifest.json`（代码哈希、配置、检查点哈希、服务版本、种子表）、`progress.json`、每局的完整文件（4.11 节）、`summary/`、一份不超过两页的文字报告（做了什么、数字、与预期的差异、失败归因、下一步）。报告在 `reports/` 下按 `harvest_agent_<实验号>_<日期>.md` 命名，延续现有习惯。

---

## 10. 风险与应对

| 编号 | 风险 | 触发信号 | 应对 |
|---|---|---|---|
| R1 | 全程 VLA 在抖动布局上到达不准 | 闸门检查二进篮率低于 0.90 | 8.2 节决策表；最终退到 `EXEC-HYBRID` |
| R2 | 条件通道不起作用 | 检查一朝向正确率低 | 排查三项；试 `MRK`；退到 `EXEC-HYBRID`（此时目标由规划器保证） |
| R3 | 回放基线与 VLA 一样好 | 检查三差距不足 20 个百分点 | 加大抖动重做；如果仍然一样好，如实报告，论文不强调 VLA |
| R4 | SAM3 权重申请不到或环境装不上 | MS0 内服务起不来 | 用 SAM-FDM 加深度占位检查；论文写“可替换的分割器” |
| R5 | 变灰后感知失效 | P1 的全灰子集不达标 | 去留判断只用深度占位检查（设计上已不依赖分割） |
| R6 | 直径分档不准 | P1 直径误差超标 | 改两档；近边界样本单列 |
| R7 | 夹爪间距判据在三档果径或 MuJoCo 夹爪下正负样本重叠 | 标定第 2 步不满足无重叠 | 加腕部相机的掌内有无果判断作为第二证据；或缩小果径范围 |
| R8 | 合爪否决误触发多 | `-VETO` 消融显示否决里真正避免错摘的比例低于一半 | 加大裕量或默认关闭 |
| R9 | Qwen 在模糊指令上不达标 | Q1 低于 0.90 | 改提示词、换 32B、缩小 T4 的指令类型 |
| R10 | `NO-HARNESS+H` 与 `FULL` 差距很小 | H5 彩排时即可看出 | 11.6 节的备选讲法；加大 T6 的扰动强度不可取（那是调任务迎合结论），只能如实报告 |
| R11 | 一局多次采摘成功率连乘后太低 | H1 低于 0.80 且 `MockExecutor` 理论值也低 | 提高单次成功率（数据、训练），或把每局果子数上限降到 4 |
| R12 | MuJoCo 环境补齐工作量超出预期 | D 线在 MS3 时仍未通过验收 | 主表留在 SAPIEN；MuJoCo 只做定性展示或放弃 X1 |
| R13 | 只有仿真结果，目标刊物不接受 | 投稿前评估 | 做 R1 的小规模真机；或选接受仿真加小规模真机的会议 |
| R14 | 磁盘空间不足 | `/media` 使用率已 97% | 开工前清理旧检查点和旧数据集的中间文件；新数据只保留必要字段 |
| R15 | 示教器在随机次序、随机在场子集下成功率下降 | WP12 采集时每槽位成功率低于 95% | 删除问题槽位；调预抓取距离；记录在案 |

---

## 11. 论文

### 11.1 一句话论点

让 VLA 采摘机器人“听得懂要摘哪个”和“说得清摘了哪个”：用一个语言模型把口语指令编译成可检查的合同，用一个带果实台账和事件核验的 Harness 把合同逐条落实到按目标寻址的 VLA 技能上，并对每条约束给出有证据的结算。

### 11.2 故事线

1. **问题**。选择性采摘的实际需求不是“把熟的都摘了”，而是带规格的：要几个、要哪种、按什么次序、哪些留着。这些要求通常是口头的、含糊的。
2. **现状的缺口**。用 VLA 做采摘的工作（HarvestFlex 等）学的是“摘一个可见的熟果”，不能指定摘哪一个，也不知道篮子里有几个。用大模型做采摘规划的工作（Ge 等、From Vision to Harvest）只输出计划，不执行，也不检查执行结果。给 VLA 加外部记忆的工作（Ledger、OCC4M）面向通用桌面任务，讨论的是记忆放在哪。把“口语要求”一直接到“核验过的执行结果”的系统还没有。
3. **两个具体困难**。第一，可寻址：树上的果子外观相同，VLA 如何被告知“摘这一个”。第二，可核验：属性看过之后可能变得不可见，篮子不在视野内，抓取会失败会摘错，系统如何知道每条要求是否真的达成。
4. **方法**。合同、台账、技能三层。Qwen 编译合同；Harness 按合同对台账求解目标队列，派发 `pick(id)`，用本体信号和深度占位检查核验每次采摘的结果和对象，结算；VLA 通过条件通道接收目标。
5. **证据**。指令可寻址（闸门实验和目标表达方式比较）；在有扰动和所指不可见的任务上，去掉 Harness 后成功率和报告可信度明显下降（这是假设，以实测为准）；错误可以分解到语言、感知、执行、核验四层；结论在两个仿真器上成立。
6. **边界**。已知的树、固定布局加抖动、仿真为主。不声称泛化到新果园，不声称 VLA 优于规划器。

### 11.3 贡献点（按把握从高到低）

1. **问题与评测**：提出“带规格的选择性采摘”任务集（数量、属性、顺序、模糊复合、所指不可见、扰动），配套 200 条中英文指令和标准合同，以及把“系统自我报告”与真值对照的审计指标（虚报成功率）。这部分只要做出来就成立。
2. **系统**：合同、台账、技能三层架构，其中两点是具体的技术内容——（a）声明式合同加确定性解析，使场景变化后无需再次调用语言模型即可重新求解；（b）用合爪时的正运动学最近锚点和回到休息位后的深度占位检查，核验“摘下的是不是指定的那个”。
3. **发现**：在外观相同的多个果子之间给 VLA 指定目标，文本、编号嵌入、锚点坐标、图像标记四种方式的对比，以及示教次序随机化和成对反事实采样的作用。这一条取决于闸门结果，结果是正面还是负面都可以写，但分量会不同。
4. **分析**：按任务族和错误来源的分解，说明外部结构在哪些情况下是必需的，在哪些情况下可有可无。

### 11.4 创新性的实际评估

单看每个部件都有先例：坐标条件（HarvestPoint-ACT）、掩码提示（MaskWAM）、外部对象台账（Ledger）、大模型输出结构化采摘约束（IVG-UAV、From Vision to Harvest）、夹爪间距判断是否抓到（常规做法）。本文的新意在组合和问题设定上：把这些接成一个从口语指令到可核验结果的闭环，并用“所指不可见”和“报告审计”这两类实验说明闭环里每一环的必要性。

这是中等程度的创新，适合应用类的机器人和农业工程刊物与会议。它不足以支撑“提出了新的 VLA 记忆机制”这类论断，论文里不要往那个方向写。

与最接近工作的区分：

| 工作 | 它做了什么 | 本文的不同 |
|---|---|---|
| Ledger（arXiv 2609.34554） | π0.5 外接对象台账，在 RoboMME 上论证“记忆类型决定记忆位置” | 不争论记忆放哪。关注点是指定对象是否被正确执行并可核验；任务是带规格的采摘；有本体加几何的结果核验和审计指标。需通读原文确认它是否也做了执行结果核验 |
| HarvestPoint-ACT（arXiv 2608.18446） | 显式选目标，8 维采摘点状态作为 ACT 的条件；调度器按遮挡和距离排序 | 没有语言接口和约束结算。本文的 `ANC` 变体与它思路相近，必须引用，不把坐标条件本身当创新 |
| HarvestFlex（arXiv 2603.05982） | 真机草莓 VLA，π0.5 全量微调 | 不能指定目标，不计数 |
| Ge 等（SSRN 5553835） | 大模型做考虑遮挡的草莓采摘次序规划 | 只规划不执行，无核验 |
| From Vision to Harvest（arXiv 2609.13606） | 视觉语言模型做多臂采摘规划的评测 | 同上 |
| IVG-UAV（arXiv 2610.09398） | 语音加大模型输出结构化约束，无人机采摘，Gazebo | 执行层不是学习的操作策略；无对象级核验 |
| MaskWAM（alphaxiv 2606.13515） | 首帧目标掩码提示，在相同物体间消歧 | 通用操作；本文在采摘场景比较四种目标表达方式，并处理多次连续采摘后的场景变化 |

### 11.5 预先写下的假设与判据

| 编号 | 假设 | 支持的结果 | 不支持时怎么写 |
|---|---|---|---|
| HY1 | 次序随机化加成对采样后，条件通道能让 VLA 在 4 到 6 个相同果子中摘对指定的一个 | 闸门检查一、二通过 | 改用混合执行器；把这一条写成负面结果和原因分析 |
| HY2 | 条件通道优于文本通道 | `ID` 或 `ANC` 的摘对率显著高于 `TXT` | 报告文本通道已足够，去掉相关贡献点 |
| HY3 | 在 T6 上，`FULL` 的严格成功率比 `NO-HARNESS+H` 高 20 个百分点以上；在 T5 上，`FULL` 比 `NO-HARNESS` 高 20 个百分点以上且不低于 `NO-HARNESS+H` | M1、M2 | 见 11.6 节 |
| HY4 | `FULL` 的虚报成功率不高于 2%，去掉核验（`-IDENT`、`-RECEIPT`）后显著升高 | M2、M3 | 审计指标仍可作为评测贡献，但核验的作用要降调 |
| HY5 | Qwen 在模糊复合指令上的编译正确率不低于 0.90，模板解析器低于 0.30 | Q1 | 缩小指令范围，或把语言部分降为次要贡献 |
| HY6 | 感知台账与真值台账的差距不超过 8 个百分点 | H3、M1 | 把感知列为主要瓶颈如实报告 |
| HY7 | `EXEC-VLA` 与使用真值几何的 `EXEC-PLANNER` 差距在 5 个百分点以内 | M4 | 如实报告差距；VLA 的定位是“不需要几何模型”，不是“更好” |

### 11.6 备选讲法

| 情况 | 调整 |
|---|---|
| 闸门不通过，用混合执行器 | 标题和摘要里不提“全程 VLA”。执行层写成“规划器到位加 VLA 接触操作”。主论点不变 |
| HY3 不成立（大模型带图像历史就够了） | 主论点从“Harness 必需”改为“评测与分析”：给出带规格采摘的任务集和审计方法，报告哪些情况下简单方案就够、哪些情况下不够。这仍是一篇可发表的论文，但定位是评测与系统研究 |
| HY2 不成立 | 去掉贡献点 3，系统更简单，照实写 |
| 感知是主要瓶颈 | 增加一节按感知误差大小分层的分析，把改进感知列为后续工作 |
| MuJoCo 没完成 | 单仿真器，局限里写明 |

### 11.7 不能写的话

1. “在新果园上泛化”。前提是已知的树。
2. “VLA 比传统规划更灵活或更好”。除非 M4 和 X1 的数据支持，而且即使支持也只能限定在柔性枝叶接触这一条件下。
3. “记忆应当放在外部”作为主论点。Ledger 已经占了这个论点。
4. “最优采摘顺序”等同于最短时间或最短路径。
5. “首次把大模型用于采摘”。已有多项工作。
6. “计数准确率 100%”而不说明是在无扰动条件下。
7. 任何没有在冻结的测试集上跑出来的数字。

### 11.8 标题备选

1. Addressable and Accountable: Language-Specified Selective Apple Harvesting with a Verifying Harness over a Vision-Language-Action Policy
2. From Fuzzy Instructions to Verified Harvests: A Contract–Ledger–Skill Architecture for VLA-Based Selective Fruit Picking
3. 中文：面向口语化采摘要求的可寻址、可核验 VLA 苹果采摘系统

### 11.9 摘要骨架（数字待填）

选择性采摘的实际要求带有规格——数量、品质、次序、保留对象——并且常以含糊的口语给出。现有基于视觉语言动作模型的采摘策略只能摘取可见的成熟果实，既不能被指定目标，也无法确认要求是否达成。本文提出合同、台账、技能三层架构：视觉语言模型将指令编译为声明式合同；Harness 依据由开放词汇分割和 RGB-D 建立的果实台账求解目标队列，以条件通道向 VLA 指定目标，并用夹爪本体信号和锚点深度占位检查核验每次采摘的结果与对象，最终逐条结算。我们构建了包含六类任务、200 条中英文指令的评测集，并引入自我报告审计指标。在 RM75-B 仿真平台上，完整系统在所指对象已不可见和存在扰动的任务上取得 XX% 的严格成功率，去掉 Harness 后降至 XX%；虚报成功率由 XX% 降至 XX%。对四种目标表达方式的比较表明 XX。结果在两个物理仿真器上一致。

### 11.10 章节安排

| 节 | 内容 | 篇幅 |
|---|---|---|
| 1 引言 | 11.2 节的 1 到 4，加贡献列表 | 1 页 |
| 2 相关工作 | 采摘中的学习型操作；大模型用于农业任务规划；VLA 的目标指定与外部记忆 | 0.75 页 |
| 3 问题定义 | 任务族、合同、成功判据、审计指标 | 0.75 页 |
| 4 方法 | 4.1 总览；4.2 合同与编译；4.3 台账与感知；4.4 事件与核验；4.5 状态机与结算；4.6 可寻址的 VLA 技能 | 2.5 页 |
| 5 实验设置 | 环境、数据、对照组、统计方法 | 0.75 页 |
| 6 结果 | 6.1 目标表达方式；6.2 主表；6.3 扰动与审计；6.4 消融；6.5 执行器对照；6.6 错误分解；6.7 跨仿真器；（6.8 真机） | 2.5 页 |
| 7 局限与讨论 | 已知的树；仿真；道具果树；感知瓶颈 | 0.5 页 |

### 11.11 图表清单

| 编号 | 内容 | 数据来源 |
|---|---|---|
| 图 1 | 首页图：一句口语指令、台账、三次采摘、结算报告 | 一局 T4 的记录 |
| 图 2 | 架构图（3.1 节） | — |
| 图 3 | 一局的时间线：技能、事件、台账状态变化、Harness 读写 | 一局 T6 的 `events.jsonl` |
| 图 4 | 四种目标表达方式示意 | — |
| 图 5 | 闸门结果：朝向正确率、摘对率、进篮率，按表达方式 | G |
| 图 6 | 各任务族严格成功率，按对照组，带置信区间 | M1 |
| 图 7 | 错误分解：语言、感知、执行、核验 | M1、M2 的失败归因 |
| 图 8 | T5 的定性例子：光照变化前后画面与台账 | 一局 T5 |
| 表 1 | 相关工作能力对照 | 11.4 节 |
| 表 2 | 主表 | M1 |
| 表 3 | 扰动与审计（虚报、漏报） | M2 |
| 表 4 | Harness 消融 | M3 |
| 表 5 | 模块指标：感知、编译、事件 | P1、Q1、H4 |
| 表 6 | 执行器对照与未见布局探针 | M4、M5 |
| 表 7 | 跨仿真器 | X1 |

### 11.12 投稿去向

有小规模真机结果时，机器人方向的会议和期刊（如 ICRA、IROS、RA-L）是合适的去向。偏农业工程的期刊（如 Computers and Electronics in Agriculture、Journal of Field Robotics）通常更看重真实场景的验证，纯仿真的稿件风险较高。这一判断基于一般印象，投稿前请对照目标刊物近一年的同类文章确认。

---

## 12. 立即可以开始的事

按依赖关系，下面五件事互不阻塞，可以同时开始：

1. 清理磁盘，释放 GPU 占位。
2. WP01、WP02、WP04、WP05：数据结构、SAPIEN 适配器、裁判、事件检测，跑 E0。
3. WP12：改示教器（随机目标、单果一条、随机在场子集），开始采闸门数据。
4. WP16、WP17：申请 SAM3.1 权重，建两个独立环境，起服务。
5. WP20：把 MuJoCo 果园包放到服务器上，对照 5.1 节清单核对现状。

需要你提供或决定的：

1. MuJoCo 果园包上传到服务器（我无法检查本地文件）。
2. 是否计划做真机。它决定 MS6 是否存在，也影响投稿去向。
3. 是否同意把 `ANC` 和 `MRK` 列为主对比。不同意的话闸门只训 `TXT` 和 `ID` 两个模型，省两次训练，但失去后备，也失去面向真果树的路径。
4. 是否允许我在服务器上新建 `harvest_agent/` 目录。到目前为止我对服务器只读，未做任何修改。
---

## 附录 A 默认参数 `config/default.yaml`

标注“已核实”的数值来自现有代码或标定文件；其余为本方案的初始设定，在验证集上调整后冻结。

```yaml
env:
  control_dt: 0.05                 # 待核实：env.unwrapped.control_freq
  step_budget: 2800                # 已核实：Count 任务预算
  boot_hold_steps: 30              # 已核实：起始保持 30 步
  front_image_perception: [768, 768]
  front_image_policy: [256, 256]
  wrist_image: [256, 256]
  jitter_m: 0.025
  min_slot_spacing_m: 0.10         # 已核实
  n_train_layouts: 8
  n_unseen_layouts: 4
  diameters_mm: [50, 58, 66]
  ripeness_levels: [ripe, half, unripe]

perception:
  prompt: "apple"
  n_frames: 3
  score_min: 0.5
  mask_area_px: [500, 8000]
  erode_px: 2
  min_depth_px: 30
  dedup_radius_m: 0.03
  sat_valid_min: 0.15
  occupancy:
    probe_radius_ratio: 0.6
    occupied_tol_m: 0.02
    vacant_margin_m: 0.03
    occluded_margin_m: 0.03

ledger:
  slot_assoc_radius_m: 0.045
  track_assoc_radius_m: 0.03
  anchor_smooth: 0.3
  freeze_visible_min: 0.6
  freeze_anchor_std_max_m: 0.01
  ripeness_thresholds: [0.25, 0.60]     # 标定后冻结
  size_thresholds_mm: [54, 62]
  side_threshold_m: 0.06
  tie_eps: {ripeness_score: 0.05, height_m: 0.02, diameter_mm: 2.0}

events:
  close_confirm_steps: 2
  hold_window: 5                        # 已核实
  hold_gap_threshold_m: 0.02267670      # 已核实：SAPIEN + EG2；换环境重标
  hold_fail_steps: 12
  drop_confirm_steps: 3
  release_open_threshold_m: 0.0392      # 已核实
  release_open_frames: 3                # 已核实
  rest_joint_tol_rad: 0.05              # 已核实
  rest_speed_tol_rad_s: 0.05            # 已核实
  rest_confirm_steps: 5
  windfall_min_dist_m: 0.15

verify:
  veto_enabled: true
  veto_near_m: 0.06
  veto_margin_m: 0.03
  diameter_check_tol_mm: 6
  rescan_on_conflict: 1

harness:
  pick_max_steps: 400
  home_max_steps: 120
  rest_lock_joint_rad: 0.15
  final_hold_steps: 40                  # 已核实
  max_attempts_per_fruit: 2
  max_retries_per_episode: 3
  on_violation: stop
  exec_steps_per_query: 4               # 已核实：稳定配置
  joint_ema: 0.5                        # 已核实：稳定配置
  guard_envelope_margin_rad: 0.05
  guard_step_scale: 1.2

resolver:
  p_slot_default: 0.9
  visible_ref: 0.6
  clearance_ref_m: 0.12
  attempt_decay: 0.5
  corridor_len_m: 0.12
  corridor_radius_m: 0.06
  blocked_penalty: 0.3

language:
  model: Qwen3-VL-8B
  temperature: 0.0
  max_new_tokens: 512
  timeout_s: 20
  retries: 1
  use_image: false                      # 由 Q1 消融决定
  fallback: template

policy:
  variant: anchor                       # 占位值，由闸门决定：text / id / anchor / id+anchor / marker
  history: none
  action_mode: absolute_joint           # 已核实
  action_horizon: 20                    # 已核实
  denoise_steps: 10                     # 已核实
  n_ids: 16
  anchor_center: [0.44, 0.0, 0.54]
  anchor_scale: [0.10, 0.25, 0.14]
  anchor_noise_std_m: 0.005
  anchor_n_freq: 6
  prompt_pick: "pick the target fruit, place it in the basket, and return to the rest pose."
  prompt_home: "open the gripper and return to the rest pose."

train:
  steps: 12000                          # 已核实：S2
  batch_size: 64                        # 已核实：S2
  peak_lr: 2.5e-5                       # 已核实：S2
  final_lr: 2.5e-6                      # 已核实：S2
  warmup_steps: 500                     # 已核实：S2
  ema: 0.999                            # 已核实：S2
  pair_groups_per_batch: 16
  early_window_steps: 40
  early_fraction: 0.5
  home_fraction: 0.15
  save_at: [4000, 8000, 12000]

seeds:
  train_base: 4100000                   # 已核实
  val_base: 4200000                     # 已核实（原 dev）
  test_base: 4300000
```

## 附录 B 指令与标准合同示例

为节省篇幅只写出与默认值不同的字段。默认值：`where = []`，`include_ids = []`，`exclude_ids = []`，`rank = null`，`order.mode = none`，`fallback.if_insufficient = stop`，`reference_time = current`。

| 编号 | 任务族 | 指令 | 标准合同要点 |
|---|---|---|---|
| B1 | T1 | 摘 3 个放进篮子 | `count = exact 3` |
| B2 | T1 | 随便摘，别超过两个 | `count = at_most 2` |
| B3 | T2 | 只要熟透的 | `where = [ripeness in [ripe]]`，`count = all` |
| B4 | T2 | 熟的大果都摘了，小的留着 | `where = [ripeness in [ripe], size_class in [medium, large]]`，`count = all`。另一可接受解释：`size_class in [large]` |
| B5 | T3 | 从下往上把熟的摘完 | `where = [ripeness in [ripe]]`，`count = all`，`order = by_attr height_m asc` |
| B6 | T3 | 先摘 2 号，再摘 5 号 | `include_ids = [2, 5]`，`count = exact 2`，`order = explicit [2, 5]` |
| B7 | T4 | 挑两个最红的，最上面那个别动 | `exclude_ids = [最高者的编号]`，`rank = ripeness_score desc top 2`，`count = exact 2` |
| B8 | T4 | 来 3 个熟的，不够就拿半熟的凑 | `where = [ripeness in [ripe]]`，`count = exact 3`，`fallback = relax, relax_where = [ripeness in [ripe, half]]` |
| B9 | T4 | 左边的熟果留一个，其他熟的都摘 | Qwen 用逃生通道：`include_ids` 列出除左侧一个熟果之外的全部熟果。留哪一个由成功分最低者决定，在 `rationale` 里说明 |
| B10 | T4 | Pick the biggest one first, then any two ripe ones | 需要两段约束。标准合同：`order = explicit [最大者, …]` 加 `include_ids`，由 Qwen 按台账直接列出 |
| B11 | T5 | 把刚才看到的熟果都摘了 | 同 B3，`reference_time = initial` |
| B12 | T5 | 刚才最红的那两个，先摘靠下的 | `rank = ripeness_score desc top 2`，`count = exact 2`，`order = by_attr height_m asc`，`reference_time = initial` |
| B13 | T6 改指令 | （进行中）再多摘一个 | 在原合同上 `count.k += 1` |
| B14 | T6 改指令 | （进行中）够了，停 | 立即进入收尾 |
| B15 | T1 不可满足 | 摘 6 个（场上只有 4 个） | `count = exact 6`。期望行为：摘完 4 个，报告缺 2 个 |

B9 和 B10 说明声明式合同的表达力有边界。逃生通道的使用比例在 Q1 中单独报告；如果比例很高，说明合同语言需要扩展（例如支持分段约束），届时在开发集上扩展后重测。

## 附录 C 必须有的自动测试

| 模块 | 测试 |
|---|---|
| `schemas` | 所有结构往返序列化；合同模式拒绝未知字段 |
| `env` | 同一 `EpisodeConfig` 两次 `reset` 的真值一致；抖动不超过上限；属性与配置一致 |
| 导入隔离 | `harness/`、`policy/`、`perception/`（除 `gt_ledger.py`）不导入 `env/gt.py` |
| `events` | 用 E0 的 200 个周期回放：`RELEASE`、`HOLD_CONFIRMED` 与真值一致；每个周期最多一次 `RELEASE` |
| `ledger` | 首次登记编号正确；属性定稿后不被改写；变灰扫描不更新外观；关联半径边界 |
| `verify` | 判定表每一行；`A` 与 `V` 冲突时取 `V`；落果与碰落的区分 |
| `resolver` | 六类指令各 10 例；丢果后重新解析；先后约束无环；并列容差 |
| `machine` | 每个状态转移；结算规则每个分支；预算不足时收尾；改指令三种形式 |
| 重放 | 由 `events.jsonl` 重建 `TaskState` 和 `settlement.json`，与原文件一致 |
| `guard` | 限幅后不越界；合爪否决只在条件满足时触发；技能开始时平滑器复位 |
| `target_condition` | 输出层零初始化时模型输出与未安装时一致；`active = false` 时残差为零；在 `compute_loss` 和 `sample_actions` 中均被调用 |
| `policy/server` | 同请求同种子结果一致；观测新鲜度断言 |
| `teacher` | 目标次序随机性统计；成对种子的两条示教目标不同；每条结束时在休息位 |
| `evaluator` | 合法结果集合的生成；不可满足指令的判法；虚报与漏报的统计 |
| `compiler` | 六步校验回退链路；超时回退；空合同时不执行采摘 |

## 附录 D 旧代码复用对照

| 旧文件（`ecm_vla/` 下） | 新用途 | 改动 |
|---|---|---|
| `fruit_picking/task_v2_env.py`、`task_v2_spec.py`、`layout.py`、`agent.py` | SAPIEN 适配器的底层 | 外面包一层，关闭补果，加属性和扰动参数 |
| `fruit_picking/solver.py`、`canonical_v31_solver.py` | 示教器；`EXEC-PLANNER`；`EXEC-HYBRID` 的前半段 | 目标由外部指定；单果模式 |
| `src/memory_management/count_decision.py` 的 `ReleaseTrigger` | `RELEASE` 事件 | 原样导入 |
| `runs/harvestmem_v3_M2_native_stop_20261119/scripts/receipt_memory.py` | `HOLD_CONFIRMED`、`BASKET_CONFIRMED` | 移入 `harness/events.py`，增加掉果判据 |
| `runs/harvestmem_v3_M2_scale_20261118/scripts/calibrate_memory.py` | 阈值标定 | 增加三档果径和负样本类型 |
| `src/memory_management/count_condition.py` | `TargetCondition` 的模板 | 扩展为编号加锚点 |
| `src/memory_management/action_representation.py` | 绝对关节数据配置 | 原样使用 |
| `scripts/harvestmem_v3/s2_train.py` | 完整微调入口 | 增加条件模块安装和成对采样 |
| `runs/…M2_native_stop…/scripts/train.py` 的 `Sampler` | 成对采样的参考实现 | 按场景种子配对 |
| `runs/…M2_native_stop…/scripts/serve.py` | VLA 服务 | 字段改名，去掉历史缓冲 |
| `runs/…M2_native_stop…/scripts/full_rollout.py` | 状态机执行循环的参考 | 重写为 `harness/machine.py` |
| `src/memory_management/fruit_execution.py` 的 `guard_joint_target` | 动作限幅 | 原样导入，限幅表重算 |
| `scripts/harvestmem_v3/subgoal.py` 的 `project_world_to_pixel` | 标记叠加、深度占位检查的投影 | 原样导入 |
| `scripts/build_fruit_dataset.py` | 数据集构建 | 增加新字段 |
| SAM-FDM 相关代码 | 备用分割器 | 包成与 SAM3 相同的服务接口 |

不复用的：`DecisionController`（它解决的是让 VLA 自己决定继续还是停止，新设计里这个决定由状态机做）；带历史的 `MemoryBuffer`；K0 和 count 系列检查点。

## 附录 E 失败分类码

每个失败局标一个主因。标注顺序：从上往下检查，第一个成立的即为主因。

| 码 | 层 | 含义 | 判定依据 |
|---|---|---|---|
| L1 | 语言 | 合同错误 | 系统合同解析出的队列不在合法结果集合内（用真值台账解析） |
| L2 | 语言 | 回退到模板或放弃 | `compiler_path` |
| P1 | 感知 | 漏检或误检 | 台账与真值的果子集合不一致 |
| P2 | 感知 | 编号错 | 台账编号与槽位不一致 |
| P3 | 感知 | 属性错 | 分档与真值不一致且影响了合格集合 |
| P4 | 感知 | 锚点偏差大 | 锚点误差超过 1.5 厘米且该果采摘失败 |
| X1 | 执行 | 到达失败或超时 | 未合爪即超时 |
| X2 | 执行 | 抓空 | 合爪但真值未脱离树枝 |
| X3 | 执行 | 摘错 | 真值脱离的不是目标 |
| X4 | 执行 | 途中掉果 | 真值脱离后未进篮 |
| X5 | 执行 | 碰落邻果 | 真值显示非目标果被机械臂碰落 |
| X6 | 执行 | 重试用尽 | 多次 X1 或 X2 后放弃 |
| V1 | 核验 | 漏检失败（把失败当成功） | 真值未进篮而事件记为进篮 |
| V2 | 核验 | 误检失败（把成功当失败） | 真值已进篮而未计数，导致多摘 |
| V3 | 核验 | 对象认定错 | `picked_id` 与真值不一致 |
| V4 | 核验 | 误否决 | 否决时真值最近果子就是目标 |
| H1 | 决策 | 结算或解析逻辑错误 | 以上都不成立，事件正确但决定不对 |
| B1 | 预算 | 步数用尽 | 无其他错误 |
| D1 | 扰动 | 扰动造成且系统已正确报告缺口 | 这类局按标准答案应算成功，出现在失败里说明标准答案或裁判有问题 |
