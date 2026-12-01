# MemHarvest 工程执行指南（v3.2 冻结版）

> **文档状态**：冻结研发蓝本（与论文终稿《从语言到精准收获：三维记忆引导的闭环 VLA 苹果采摘》完全对齐）  
> **适用对象**：算法工程师、仿真/实机工程师及 AI 辅助编程 Agent  
> **核心基线约定**：本文档全面替代旧版 SAPIEN 方案及像素擦除（BYOVLA）设想。**严禁**在新模块中重新引入 SAPIEN 环境、5 Hz 双路 SAM3 视频跟踪、或前视图像像素擦除逻辑。

---

## 0. 架构冻结总览与工程红线

### 0.1 六项架构冻结决定
1. **统一仿真与实机栈**：全部仿真统一在 **MuJoCo RM75-B 柔性果园冠层**（$500\text{ Hz}$ 物理子步 / $20\text{ Hz}$ 控制）开展，内置三档枝叶密度 `foliage_density` $\in \{\text{none}, \text{medium}, \text{dense}\}$；实机采用 **RM75-B + EG2 夹爪（TPU Fin-Ray 软指）+ Vzense DS87 前视 iToF/RGB + 腕部 RGB + 缓冲光电溜槽**。
2. **100% 原始 RGB 策略输入（无像素篡改）**：彻底移除前视非目标果像素擦除与背景重着色。视觉层保留原始 $256 \times 256$ 双路 RGB，目标消歧与邻果绕障完全由 **`Rel-ANC-K`（目标 + 最近 4 颗邻果相对坐标与类型嵌入 Token）** + **纯同图成对反事实采样（PAIR）** + **$\Sigma$-Aware 4 关键点 `Best-of-N`** 协同完成。
3. **主动双向三维实例记忆与四方写权限隔离**：驻留于 `episode_worker` CPU RAM，拆分为**持久标准层**（$p_i, d_i$ 等）与**技能内动态层**（$p_i^{\text{dyn}}, \Sigma_i, \text{age}_i$）。四个写入方（离散感知层、5 Hz 跟踪器、Qwen3-VL-4B 慢系统、20 Hz 物理验证器）实行代码级硬性字段写权限隔离。
4. **轻量 4B 慢系统（System-2）**：统一使用 **Qwen3-VL-4B**（BF16 约 $9.6\text{ GB}$ 显存，JSON Schema 强约束解码），仅在开局编译/冠层评估、按需瑕疵品控、以及验证僵局仲裁时离散唤醒（约 $1.2\text{--}1.6$ 次/局），**硬性禁止写入 `in_basket` 状态**。
5. **5 Hz 无显存球面跟踪**：利用记忆中冻结的果径 $d_i$，在原生深度坐标系下执行 Voronoi 表面划分 + 3 点 RANSAC（带相机视线背面约束剔除镜像假解）+ Huber IRLS 球心拟合（CPU $1\text{--}3\text{ ms}$，零显存）；腕部仅在 $< 15\text{ cm}$ 或合爪瞬间按需触发单类 `YOLOv8n-seg`（$< 100\text{ MB}$，约 $3\text{ ms}$）做 2D 居中校验与严格门控深度更新。
6. **真实断果物理与执行器无关闭环**：MuJoCo 采用 6-DoF `weld` 约束按轴向拉力 / 弯矩 / 扭矩分解断开并区分 `clean` 与 `pullout`；采用指间距/电流 + 溜槽对射光电（`CHUTE_PASS`）+ 休息位深度占位**三源验证**；建立统一碰撞分类与信息对等柔顺重规划基线 `P3`，按预注册三分支决策树确定最终执行器叙事。

### 0.2 四条不可逾越的工程红线
* **真值物理隔离**：`harness/`、`perception/`（`gt_memory.py` 除外）、`tracker/`、`language/`、`policy/` 下任何文件严禁导入 `env/gt.py`，由 CI/单元测试 AST 静态扫描强制拦截。
* **种子三段隔离**：训练种子 `4100000+`，验证/标定/开发种子 `4200000+`，冻结测试种子 `4300000+`。测试集跑前生成哈希锁定的 `preregistration.json`，每个对照组仅运行一次。
* **观测新鲜度断言**：每次推理查询的观测步号 `obs.t` 必须严格等于上一次执行动作后的最新步号，违反立即抛异常中断。
* **单次数据 v2 合并生成**：方案 ①②④ 均影响示教数据与条件输入，必须等物理 v2 与示教器 v2 全部通过验收后一次性采集数据 v2，严禁分批返工重训。

### 0.3 代码目录结构（新建于 `ecm_vla/memharvest/`，只读复用旧模块）
```text
ecm_vla/memharvest/
├── config/
│   ├── default.yaml                  # 全局冻结默认参数（见附录 A）
│   ├── stem_physics.yaml             # 文献果柄分离力/弯矩/扭矩域随机化参数表
│   ├── collision_taxonomy.yaml       # 统一冠层碰撞分类配置（粗枝 >= 8 mm）
│   └── instruction_bank/
│       ├── dev.jsonl                 # 80 条开发集指令与标准规约
│       └── test.jsonl                # 120 条冻结测试集指令与标准规约
├── schemas.py                        # 全部 dataclass、JSON Schema 与校验器
├── env/
│   ├── adapter.py                    # EnvAdapter 抽象基类（含硬件接口约定）
│   ├── mujoco_assets/                # 补齐后的 RM75 果园 XML、3段软指、缓冲溜槽
│   ├── mujoco_adapter.py             # MuJoCo 适配器（含 6-DoF weld 断果与冲击速度监控）
│   ├── real_rm75_adapter.py          # 实体 RM75-B + Vzense DS87 + 光电溜槽适配器
│   ├── canopy_generator.py           # 连续工作空间球内采样 + 防穿模 + 3档冠层密度
│   ├── disturbances.py               # 落果、xfrc_applied 物理晃动、掉果、改指令
│   └── gt.py                         # 真值读取（仅 evaluator 与 teacher 允许导入）
├── perception/
│   ├── server.py                     # 独立 PyTorch 2.7 服务：SAM3 + 按需 YOLOv8n-seg
│   ├── client.py                     # Unix Socket 客户端
│   ├── geometry.py                   # 外接圆直径估计、球心反投影、深度占位检查（含死区）
│   ├── attributes.py                 # HSV 成熟度、可见度、外观有效性判定
│   └── gt_memory.py                  # 真值记忆（仅 ORACLE-MEMORY 上界组使用）
├── tracker/
│   ├── spherical_tracker.py          # 5 Hz 3D ROI + Voronoi + 3点RANSAC + Huber IRLS
│   ├── robot_mask.py                 # 基于正运动学几何体的快速机械臂深度掩码渲染
│   ├── kalman_filter.py              # 逐实例 3D KF（马氏门控 + 协方差输出 + stale）
│   └── wrist_gate.py                 # 按需腕部 2D 校验与严格边缘/完整度门控深度更新
├── harness/
│   ├── memory.py                     # 主动双向三维实例记忆 + 字段级写权限守卫
│   ├── events.py                     # 20 Hz 事件机（含 DETACH_FAILED / DROP_IN_TRANSIT 拆分）
│   ├── verify.py                     # 三源交叉核验（指距电流 + 光电 + 深度）与合爪否决 v2
│   ├── resolver.py                   # 冠层感知确定性规约求解器与拓扑排序
│   ├── steering.py                   # Σ-Aware 4 关键点向量化 FK Best-of-N 与安全兜底
│   ├── guard.py                      # 指数平滑、包络限幅、第 7 轴回正局部平退器
│   ├── machine.py                    # 主状态机（含 LOCAL_REGRASP 与僵局仲裁调用）
│   └── settlement.py                 # 履约报告生成与 events.jsonl 确定性重放器
├── language/
│   ├── qwen_client.py                # Qwen3-VL-4B vLLM OpenAI HTTP 客户端
│   ├── spec_schema.json              # 声明式任务规约与冠层先验联合 JSON Schema
│   ├── compiler.py                   # 六步校验、瑕疵多图批控、僵局视觉仲裁
│   ├── template_parser.py            # 无 Qwen 规则模板解析器（对照组与回退）
│   └── prompts/                      # compile_and_canopy.txt / defect_qc.txt / arbiter.txt
├── policy/
│   ├── rel_anc_k.py                  # Flax NNX Rel-ANC-K 模块（无序号位编、双路径零初始化）
│   ├── data_config.py                # LeRobot v2 数据配置与在线动态锚点/延迟/丢弃增强
│   ├── sampler.py                    # 纯同图成对反事实采样器（Batch=64, 16组）
│   ├── train.py                      # 基于 openpi s2_train 扩展的训练与 DAgger 续训入口
│   ├── server.py                     # JAX Batch=8 并行推理服务（支持 N=8/16 重采样）
│   ├── planners/
│   │   ├── p1_hard_gt.py             # P1: 真值硬障碍开环 RRT
│   │   ├── p2_soft_gt.py             # P2: 真值统一软碰撞 + 阻抗 + 2 Hz 重规划
│   │   ├── p3_soft_perceived.py      # P3: 深度体素化感知软碰撞 + 阻抗 + 2 Hz 重规划
│   │   └── hybrid_executor.py        # EXEC-HYBRID: P3 到预抓取位 + VLA 局部接触断果
│   └── replay_policy.py              # 最近邻轨迹回放基线
├── teacher/
│   ├── contact_primitives.py         # 接触感知原语（拨叶扫动、换角重规划）
│   ├── detach_primitives.py          # 水平接近下的倾斜抬拉与第 7 轴滚转弯折断果原语
│   ├── collect_v2.py                 # S / S-mid / R / S-line / S-noDART 数据采集与过滤
│   ├── dagger_collect.py             # 运行 VLA 并由 P2 生成偏离纠偏片段
│   └── calibrate_receipts.py         # 软指三档果径指距/电流 + 溜槽光电阈值标定
├── eval/
│   ├── evaluator.py                  # 独立裁判（SR、SR-Q、FSR、FNR 与四层主因分类）
│   ├── mock_executor.py              # 无 GPU 模拟执行器（单测与 10 万局蒙特卡洛）
│   ├── run_suite.py                  # 预注册批量评测、断点续跑与归档
│   └── stats.py                      # Wilson 95% CI、配对 McNemar + Holm 校正
└── tests/                            # 强制自动化单元测试与 AST 隔离检查
```

---

## 1. 环境搭建、四进程部署与资源调度

### 1.1 独立 Conda 环境与四进程通信拓扑
因 JAX（openpi）、PyTorch 2.7+（SAM3 / YOLOv8）与 vLLM 存在依赖冲突，强制拆分为四个独立进程，通过本机 Unix Domain Socket 或 Loopback HTTP 通信：

| 进程名 | Conda 环境 | 硬件分配 | 显存预算 (BF16) | 通信接口与超时 |
| :--- | :--- | :--- | :---: | :--- |
| `episode_worker` | `env_sim` (Py 3.11 + MuJoCo 3.2+) | CPU 1–2 核/进程 | $0\text{ GB}$ | 主动调用方 |
| `vla_server` | `env_openpi` (Py 3.11 + JAX) | A100 #0（评测可开 #0/#1） | $\approx 14.8\text{ GB}$ | Unix Socket `/tmp/mh_vla.sock`，批大小 8 |
| `perception_server` | `env_perc` (Py 3.12 + Torch 2.7) | A100 #2（共享） | $\approx 5.3\text{ GB}$ (SAM3 5.2 + YOLO 0.1) | Unix Socket `/tmp/mh_perc.sock` |
| `qwen_server` | `env_vllm` (Py 3.11 + vLLM $\ge 0.11$) | A100 #2（与感知同卡） | $\approx 9.6\text{ GB}$ (Qwen3-VL-4B) | HTTP `127.0.0.1:8100/v1`，超时 $20\text{ s}$ |

**单卡边缘/4090 部署验证**：总显存 BF16 为 $29.7\text{ GB}$；使用 AWQ/INT4 量化（Qwen3-VL-4B $\approx 3.2\text{ GB}$，$\pi_{0.5}$ $\approx 8.9\text{ GB}$，SAM3 + YOLOv8n $\approx 5.3\text{ GB}$）后总显存约 $17.4\text{ GB}$，可完整放入单张 24 GB RTX 4090 或 Jetson AGX Orin（64 GB）。

### 1.2 开工前服务器清理与磁盘配额（MS0 前置动作）
1. 释放 4 张 A100 上的 `gpu_occupy.py` 占位进程。
2. 清理 `/media` 冗余旧检查点与未压缩视频，确保可用空间 $\ge 450\text{ GB}$：
   * 数据 v2（约 70 万帧，LeRobot 视频编码，**不存逐帧真值掩码**）：约 $35\text{--}50\text{ GB}$。
   * 权重缓存：$\pi_{0.5}$ 基座 + SAM3.1（$3.5\text{ GB}$）+ Qwen3-VL-4B（$8\text{ GB}$）+ YOLOv8n-seg（$< 20\text{ MB}$）。
   * 检查点配额：每个微调检查点约 $13\text{ GB}$，每次训练仅保留 3 个里程碑节点及最终选用版本。
   * **评测落盘瘦身策略**：非失败局仅保存 `events.jsonl`、`memory.json`、`settlement.json`、`gt/metrics.json` 及关键 ROI 裁剪图，**仅对失败局和每 20 局抽样保存双路 MP4 视频**，可将万局评测落盘压低 80% 以上。

---

## 2. MuJoCo 柔性果园仿真环境 v2 构建指南

在启动任何策略训练之前，必须完成以下 **M-1 至 M-11** 全部基建并通过验收测试。

### 2.1 补齐清单与逐项验收标准

| 编号 | 工程改动内容 | 验收标准（自动化脚本核验） |
| :--- | :--- | :--- |
| **M-1** | **休息位下方缓冲溜槽与对射光电区**：在 `scene.xml` 于 RM75 可达且处于前视相机视野之外的区域建立带软质阻尼帘（低恢复系数 `solref`）的斜坡缓冲溜槽，底端接内衬泡棉收集箱；定义溜槽内光电触发平面 `chute_beam_site` 与箱内判定区。 | 100 次自由松爪落入溜槽，光电触发率 100%，落箱最大冲击速度 $v_{\text{imp}}$ 低于文献磕碰阈值（超限率 $< 1\%$）。 |
| **M-2** | **统一休息位 `rest_qpos`**：位于缓冲溜槽入口正上方，末端姿态朝向果区或微倾，确保机械臂任意连杆不遮挡前视相机对全部果区的视野。 | 从休息位渲染前视图，工作空间包络内所有随机果位的机械臂遮挡像素比为 0。 |
| **M-3** | **双相机与 DS87 仿真对齐**：腕部相机装于第 7 轴夹爪基座（$256 \times 256$ RGB，视场角 $90^\circ$）；前视相机按 Vzense DS87 参数设置（原生深度 $640 \times 480$，休息位扫描 RGB $1600 \times 1200$ 或 $768 \times 768$，给策略时下采样至 $256 \times 256$），仿真深度按 DS87 特性加入 $\sigma \approx 2\text{--}4\text{ mm}$ 噪声与边缘飞点模拟开关。 | 抓取前 $10\text{ cm}$ 处目标果稳定位于腕部画面中心 $60\%$ 区域内；前视工作空间覆盖率 100%。 |
| **M-4** | **6-DoF `weld` 果柄力/弯矩断开物理**：替换原“两指接触 2 步断开”，改为 6 自由度 `weld` 约束，每 $500\text{ Hz}$ 子步读取 `efc_force` 分解轴向拉力/弯矩/扭矩并域随机化阈值（详见 2.2 节）。 | 示教器直拉触发显著 `pullout` 比例，倾斜抬拉/第 7 轴滚转触发 `clean` 比例 $\ge 95\%$。 |
| **M-5** | **3 段铰链柔顺软指（Fin-Ray 近似）**：在 EG2 左右平行指基座上各建 3 段带扭簧刚度与阻尼的铰链刚体链（`Multi-Link Compliant Finger`），保留夹爪真实最大夹持力与指面摩擦系数，第 8 维动作 $[-1, 1]$ 线性映射至左右指驱动目标。 | $500\text{ Hz}$ 仿真稳定无数值发散；夹持 $50/58/66\text{ mm}$ 三档果径均产生包络贴合，夹力不足时自然打滑。 |
| **M-6** | **连续三维工作空间采样与防穿模**：树冠可达包络约 $60 \times 40 \times 50\text{ cm}$；支持固定评估布局与连续随机挂果；位置抖动严格采用**欧氏球内均匀采样**（半径 $r \le \text{jitter\_m}$），强制满足任意两果球心距 $d_{ij} \ge r_i + r_j + 0.02\text{ m}$。 | 1,000 次 `reset` 零穿模警告，偏移范数严格 $\le \text{jitter\_m}$。 |
| **M-7** | **三档冠层密度与统一碰撞分类**：通过 `foliage_density` $\in \{\text{none}, \text{medium}, \text{dense}\}$ 控制柔性细枝与叶片数量及刚度；按 `collision_taxonomy.yaml` 标记每个 geom 的语义类别（枝径 $\ge 8\text{ mm}$ 为 `hard_branch`，其余柔性枝叶为 `soft_foliage`）。 | 三档冠层渲染与动力学正常，细枝/叶片受拨动后可弹性弯曲并带动邻果位移（`dense` 档实测位移 P90 约 $2\text{--}4\text{ cm}$）。 |
| **M-8** | **属性、疤痕瑕疵与外观骤变**：三档成熟度颜色区间；三档果径 $50/58/66\text{ mm}$；20% 果实表面叠加程序化深褐/黑色疤痕斑点纹理；T5 支持 `gray`（全局低饱和）与 `mono`（单色补光）切换。 | 视觉检查及属性真值读取与 `EpisodeConfig` 100% 一致。 |
| **M-9** | **物理扰动注入（`disturbances.py`）**：① 自然落果（解除 `weld`）；② **物理枝条晃动**（对目标所挂枝条 body 施加 `data.xfrc_applied` 冲量或 $1.5\text{--}3\text{ Hz}$ 正弦风载，严禁坐标瞬移）；③ 途中掉果（对脱枝果施加向下冲量）；④ 中途改指令。 | 用示教器跑 50 局标定参数，使物理晃动致首次抓空率约 70%–80%，途中掉果脱落率约 90%，随后冻结参数。 |
| **M-10** | **示教器 v2（含接触原语与断果原语）**：详见第 5.1 节。 | `medium` 档单果 `clean` 过滤通过率 $\ge 85\%$，`dense` 档 $\ge 65\%$。 |
| **M-11** | **三源收据与限幅标定**：重标软指三档果径的“稳态指间距余量 + 夹爪电流”联合阈值、溜槽光电信号与包络安全限幅。 | 200 次标定周期（含空抓/滑脱）正负样本无重叠，误报率为 0。 |

### 2.2 6-DoF `weld` 果柄断开模型核心实现（`env/mujoco_adapter.py`）
在 XML 中为每个潜在挂果槽位预定义 `equality/weld` 约束（`active="false"`，reset 时按在场果激活）。每个 $500\text{ Hz}$ 物理子步执行如下力/力矩分解：

```python
import numpy as np
import mujoco

def step_stem_physics(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    hanging_ids: list[int],
    eq_ids: dict[int, int],
    stem_axes_world: dict[int, np.ndarray],
    thresholds: dict[int, dict[str, float]],
    rng: np.random.Generator,
) -> list[tuple[int, str]]:
    """
    在每个 500 Hz 物理子步中检查果柄 6-DoF weld 约束受力并触发断开。
    返回本子步断开的 [(fruit_id, detach_mode)]，detach_mode in {"clean", "pullout"}。
    """
    detached = []
    # 构建 eq_id -> efc 起始行索引映射（仅关注 active weld 约束，每条占 6 行）
    eq_to_row = {}
    for row in range(data.nefc):
        if data.efc_type[row] == mujoco.mjtConstraint.mjCNSTR_EQUALITY:
            eid = data.efc_id[row]
            if eid not in eq_to_row:
                eq_to_row[eid] = row

    for fid in list(hanging_ids):
        eid = eq_ids[fid]
        if not data.eq_active[eid] or eid not in eq_to_row:
            continue
        r0 = eq_to_row[eid]
        # MuJoCo weld 约束的 6 维约束力：前 3 维为力 (N)，后 3 维为力矩 (N·m)
        wrench = data.efc_force[r0 : r0 + 6]
        f_vec = wrench[:3]
        m_vec = wrench[3:6]

        axis = stem_axes_world[fid]  # 单位向量，沿果柄指向树枝
        f_ax = float(np.dot(f_vec, axis))
        m_tw = float(abs(np.dot(m_vec, axis)))
        m_bend = float(np.linalg.norm(m_vec - np.dot(m_vec, axis) * axis))

        th = thresholds[fid]  # 围绕文献苹果离层分离力域随机化采样的个体阈值
        if m_bend > th["M_bend"] or m_tw > th["M_tw"]:
            data.eq_active[eid] = 0
            detached.append((fid, "clean"))
        elif abs(f_ax) > th["F_pull"]:
            data.eq_active[eid] = 0
            mode = "pullout" if rng.random() < th["p_pullout"] else "clean"
            detached.append((fid, mode))
    return detached
```

> **文献阈值校准要求**：开工第一步在 `config/stem_physics.yaml` 中录入已发表的苹果果柄离层分离力（如 *Fuji / Gala / Red Delicious* 在不同成熟度下的直拉分离力 $F_{\text{pull}}$、弯曲折断力矩 $M_{\text{bend}}$ 及扭转分离力矩 $M_{\text{tw}}$）实测均值与标准差，以此为中心做 $\pm 25\%$ 域随机化；并在论文附录原样列出参数表与对应引文。

---

## 3. 核心数据契约（`schemas.py` 完整规范）

所有跨模块通信均采用严格类型校验的 `dataclass`，落盘一律为 JSON/JSONL，图像另存文件并在 JSON 内写相对路径。

```python
from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np

@dataclass
class CameraFrame:
    rgb: np.ndarray            # 前视扫描 1600x1200 或 768x768 uint8；策略输入统一缩至 256x256
    depth_m: Optional[np.ndarray]  # 原生深度 (480, 640) float32，单位米，无效像素为 0；腕部为 None
    intrinsic_rgb: np.ndarray  # (3, 3)
    intrinsic_depth: Optional[np.ndarray]  # (3, 3)，DS87 原生 ToF 内参
    depth_to_rgb: Optional[np.ndarray]     # (4, 4)，DS87 ToF -> RGB 外参
    cam_to_base: np.ndarray    # (4, 4)，深度相机到机器人基座（腕部为 RGB 到基座）
    timestamp_s: float         # 硬件对齐时间戳
    frame_id: int              # 控制步编号 t

@dataclass
class Observation:
    t: int
    qpos: np.ndarray           # (7,) rad
    qvel: np.ndarray           # (7,) rad/s
    fingers: np.ndarray        # (2,) m，左右指位置
    gripper_current: float     # A，夹爪电机电流（软指联合收据用）
    chute_optical: bool        # True 表示溜槽对射光电被遮断（果子通过）
    tcp_pos: np.ndarray        # (3,) 由 RobotModel FK 从 qpos 算出，严禁读仿真真值
    tcp_quat: np.ndarray       # (4,)
    last_executed: np.ndarray  # (8,) 上步限幅后实际下发的动作
    front: CameraFrame
    wrist: CameraFrame
    instruction_update: Optional[str] = None

@dataclass
class DynamicAnchorState:
    """技能内动态层：仅允许 5 Hz 轻量跟踪器写入，技能结束后丢弃"""
    p_dyn: np.ndarray          # (3,) 当前估计三维球心（基座系，米）
    cov: np.ndarray            # (3, 3) 三维卡尔曼位置协方差矩阵 Sigma_i
    age_s: float               # 距离上次有效观测更新的秒数（> 0.4s 为 stale）
    stale: bool
    last_update_t: int

@dataclass
class FruitMemoryNode:
    # 1. 持久标准几何层（仅离散休息位感知层写入）
    fruit_id: int              # 开局按空间坐标序动态分配 1..K（不绑定固定树槽位）
    p_std: np.ndarray          # (3,) 持久标准球心锚点（基座系，米）
    anchor_std_m: float        # 多帧离散度
    diameter_mm: float         # 外接圆反投影估出的冻结果径 d_i
    visible_ratio: float       # [0, 1]

    # 2. 技能内动态层（仅 5 Hz 跟踪器写入）
    dyn: Optional[DynamicAnchorState] = None

    # 3. 冻结农艺外观与瑕疵层（感知层写基础色度，Qwen-VL 写 defects；锁定后禁改）
    ripeness: Literal["ripe", "half", "unripe"] = "half"
    ripeness_score: float = 0.0
    size_class: Literal["small", "medium", "large"] = "medium"
    row: Literal["upper", "middle", "lower"] = "middle"
    side: Literal["left", "center", "right"] = "center"
    defects: dict[str, Literal["yes", "no", "unsure"]] = field(default_factory=dict)
    attrs_frozen: bool = False
    crop_evidence_path: str = ""

    # 4. 慢系统冠层与诊断先验层（仅 Qwen3-VL-4B 写入）
    canopy_risk: Literal["clear", "leafy", "branch_blocked"] = "clear"
    visual_precedence: list[int] = field(default_factory=list)
    arbiter_notes: list[str] = field(default_factory=list)

    # 5. 物理生命周期层（唯一权威写入方：20 Hz Harness 验证器）
    status: Literal[
        "hanging", "targeted", "in_hand", "in_basket",
        "dropped", "lost", "unreachable"
    ] = "hanging"
    checkable_now: bool = True
    attempts: int = 0
    local_regrasp_used: int = 0
    picked_order: Optional[int] = None
```

### VLA 服务端 RPC 协议（`policy/server.py`）
```json
// 请求（Batch 槽位支持并行 N=8 或安全兜底 N=16 重采样）
{
  "op": "infer_multi",
  "session": "worker_0",
  "n_samples": 8,
  "noise_scale": 1.0,
  "observation/image": "uint8[256,256,3]",
  "observation/wrist_image": "uint8[256,256,3]",
  "observation/state": "float32[8]",
  "prompt": "pick the target fruit, detach cleanly, place in the chute, and return to the rest pose.",
  "target_rel_anchor": "float32[3]",
  "target_radius_m": "float32",
  "neighbor_rel_anchors": "float32[4,3]",
  "neighbor_radii_m": "float32[4]",
  "neighbor_valid_mask": "bool[4]",
  "target_active": true,
  "obs_step_t": 124
}
// 响应
{
  "actions": "float32[N, 20, 8]",
  "infer_ms": 68.5,
  "query_index": 31
}
```

---

## 4. 核心模块工程实现规范与关键算法

### 4.1 主动双向三维实例记忆与字段级写权限守卫（`harness/memory.py`）
通过显式写入接口（而非直接暴露可变 dict）在代码层强制隔离四方写权限：
* `memory.apply_rest_scan(detections, scan_id, appearance_valid)`：仅允许修改持久标准层与未冻结外观；若 `node.attrs_frozen == True` 或 `not appearance_valid`，永久跳过外观更新。严禁修改 `status`。
* `memory.init_skill_dynamic_layer(target_id, k_neighbors=4)`：技能启动时以 `p_std` 初始化目标与最近 $k$ 颗挂果的 `DynamicAnchorState`，并构建连续内存 `np.ndarray` 供 5–20 Hz 零拷贝读取。
* `memory.update_dynamic_anchor(fruit_id, p_dyn, cov, age_s, t)`：仅供 5 Hz 跟踪器调用，抛出异常拦截对非 `dyn` 字段的写操作。
* `memory.apply_slow_system_annotations(canopy_risks, defects, arbiter_note)`：仅供 `language/compiler.py` 调用，**物理上不存在修改 `status = "in_basket"` 的代码通路**。
* `memory.commit_verified_event(event)`：唯一允许修改 `status`、`attempts`、`picked_order` 的入口，每次调用必同步追加 `events.jsonl`。

### 4.2 离散休息位感知与深度占位检查（`perception/geometry.py`）
1. **休息位扫描（SAM3 + 3 帧中值深度）**：提示词 `"apple"`，置信度 $\ge 0.5$，过滤面积异常掩码；腐蚀 2 像素取表面深度中位数 $z_s$，由掩码最小外接圆半径 $r_{\text{px}}$ 计算直径 $d = 2 r_{\text{px}} z_s / f$ 与球心 $p = \text{unproject}(u_c, v_c, z_s + d/2)$；3 帧取中位数并计算离散度 `anchor_std_m`；可见度 $v_i = \text{clip}(\text{Area} / (\pi r_{\text{px}}^2), 0, 1)$；锚点间距 $< 0.03\text{ m}$ 去重。
2. **光照无关深度占位检查（显式消除 3.9 cm 死区）**：对记忆中每个挂果锚点 $p_i$，投影至休息位深度图并取半径 $0.6 r_{\text{px}}$ 圆域深度中位数 $z_m$，令 $D_i = \|p_i - p_{\text{cam}}\|_2$：
   * $|z_m - (D_i - d_i / 2)| < 0.02\text{ m} \implies$ `occupied`（`checkable_now = True`）
   * $z_m > D_i + 0.03\text{ m} \implies$ `vacant`（`checkable_now = True`）
   * **其余所有区间**（包括前方叶片遮挡 $z_m < D_i - d_i/2 - 0.02\text{ m}$ 以及 $D_i - d_i/2 + 0.02\text{ m} \le z_m \le D_i + 0.03\text{ m}$ 的约 $3.9\text{ cm}$ 过渡盲区）$\implies$ 统一判为 `uncertain`（`checkable_now = False`），杜绝柔性背景枝叶误判，必要时触发慢系统视觉仲裁。

### 4.3 5 Hz 无显存 3D ROI 球面拟合跟踪器（`tracker/spherical_tracker.py`）
此模块为保持 5 Hz 总延迟 $< 85\text{ ms}$ 与零显存增量的关键核心，算法流程严格按以下五步实现：

```python
import numpy as np

def fit_sphere_center_ransac_huber(
    pts_base: np.ndarray,       # (N, 3) Voronoi 分配给当前果实的 3D 点（基座系）
    cam_pos_base: np.ndarray,   # (3,) 深度相机光心（基座系）
    radius_m: float,            # 记忆中冻结的果径 r_i = d_i / 2
    p_prior: np.ndarray,        # (3,) 上一拍卡尔曼预测位置
    soft_weights: np.ndarray,   # (N,) 软权重（非T5红果注入轻微色度加权，否则全为1.0）
    n_iters: int = 24,
    inlier_tol: float = 0.006,
) -> tuple[Optional[np.ndarray], int]:
    """
    已知半径球心拟合：3点 RANSAC（带相机视线背面约束剔除镜像假解）+ 4步 Huber IRLS 精修。
    单果约 200-400 点，单核 CPU 耗时 0.4-0.8 ms。
    """
    n_pts = len(pts_base)
    if n_pts < 30:
        return None, 0

    best_center = None
    best_score = -1.0
    rng = np.random.default_rng(0)

    # 1. 3-Point RANSAC 找初值（剔除成片贴果叶片与 iToF 边缘飞点）
    for _ in range(n_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        a, b, c = pts_base[idx]
        ab, ac = b - a, c - a
        n_vec = np.cross(ab, ac)
        n_norm_sq = float(np.dot(n_vec, n_vec))
        if n_norm_sq < 1e-10:
            continue
        # 三点外接圆圆心
        u = (np.cross(n_vec, ab) * np.dot(ac, ac) + np.cross(ac, n_vec) * np.dot(ab, ab)) / (2.0 * n_norm_sq)
        circ_center = a + u
        r_circ_sq = float(np.dot(u, u))
        if r_circ_sq >= radius_m ** 2:
            continue
        h = np.sqrt(radius_m ** 2 - r_circ_sq)
        n_unit = n_vec / np.sqrt(n_norm_sq)

        # 两个镜像球心解：强制选择沿相机视线位于表面之后（离相机更远）的物理解
        cand1 = circ_center + h * n_unit
        cand2 = circ_center - h * n_unit
        d1 = np.linalg.norm(cand1 - cam_pos_base)
        d2 = np.linalg.norm(cand2 - cam_pos_base)
        cand = cand1 if d1 > d2 else cand2

        # 物理合理性门控：不能离预测位置过远（防跳到邻果）
        if np.linalg.norm(cand - p_prior) > 0.06:
            continue

        resid = np.abs(np.linalg.norm(pts_base - cand, axis=1) - radius_m)
        inliers = resid < inlier_tol
        score = float(np.sum(soft_weights[inliers]))
        if score > best_score:
            best_score = score
            best_center = cand

    if best_center is None:
        return None, 0

    # 2. 对 RANSAC 内点执行 4 步 Huber IRLS 精修
    p = best_center.copy()
    delta = 0.004  # Huber 阈值 4 mm
    for _ in range(4):
        diff = pts_base - p                        # (N, 3)
        dist = np.linalg.norm(diff, axis=1) + 1e-8 # (N,)
        err = dist - radius_m                      # (N,)
        # 仅保留 3*inlier_tol 内的点参与精修
        mask = np.abs(err) < (3.0 * inlier_tol)
        if np.sum(mask) < 30:
            return None, int(np.sum(mask))
        abs_e = np.abs(err[mask])
        w_huber = np.where(abs_e <= delta, 1.0, delta / abs_e)
        w = w_huber * soft_weights[mask]
        # 高斯-牛顿步：J_k = -(pts_k - p) / dist_k
        J = -diff[mask] / dist[mask, None]
        H = (J.T * w) @ J + 1e-4 * np.eye(3)
        g = (J.T * w) @ err[mask]
        step = -np.linalg.solve(H, g)
        p += step
        if np.linalg.norm(step) < 1e-4:
            break

    final_inliers = int(np.sum(np.abs(np.linalg.norm(pts_base - p, axis=1) - radius_m) < inlier_tol))
    if final_inliers < 30:
        return None, final_inliers
    return p, final_inliers
```

**跟踪管线完整步骤（5 Hz 同步策略查询）**：
1. 渲染当前关节角 $q_t$ 对应的机械臂碰撞胶囊投影掩码（`robot_mask.py`，约 $0.3\text{ ms}$），剔除原生深度图中的臂体像素与深度跳变梯度 $> 0.03\text{ m}$ 的 iToF 边缘飞点。
2. 对目标果 $T$ 与 $k=4$ 个最近邻果，取半径 $r_j + 0.04\text{ m}$ 球形 ROI 反投影至基座系。
3. 执行 **Voronoi 表面距离划分**：对重叠区每个 3D 点 $x$，分配给 $j^*(x) = \arg\min_j (\|x - \hat{p}_j\|_2 - r_j)$。
4. 调用上述 `fit_sphere_center_ransac_huber`，仅当场景非 T5 且目标为红果时将 HSV 匹配度作为软权重（范围 $[0.5, 1.0]$），绝不做硬过滤。
5. 送入三维卡尔曼滤波（`kalman_filter.py`）：过程噪声 $Q = q_{\text{canopy}} \cdot \Delta t \cdot I_3$（`dense` 档更大），马氏距离 $> 11.34$（$\chi^2(3)$ 99% 分位）拒绝量测；若本帧无有效更新则仅预测并递增 `age_s`，超过 $0.4\text{ s}$ 置 `stale = True`。
6. **按需腕部校验（`wrist_gate.py`）**：仅当 $\|x_{\text{tcp}} - p_T^{\text{dyn}}\|_2 < 0.15\text{ m}$ 或合爪指令触发瞬间调用单类 `YOLOv8n-seg`（显存 $< 100\text{ MB}$）；默认仅做两指中心 ROI 2D 存在性及投影匹配校验；**仅当目标掩码距图像四边均 $> 8\text{ px}$ 且 `area / circumcircle_area > 0.75`** 时，才反算单目深度 $z_w = f_w d_i / (2 r_{\text{px}}^w)$ 并以光轴方向 $4\times$ 方差注入卡尔曼更新。

### 4.4 慢系统 Qwen3-VL-4B 编排与防越权红线（`language/compiler.py`）
* **部署命令参考**：
  ```bash
  vllm serve Qwen/Qwen3-VL-4B-Instruct \
    --host 127.0.0.1 --port 8100 --dtype bfloat16 \
    --gpu-memory-utilization 0.35 --max-model-len 8192
  ```
* **三个离散调用节点**：
  1. **开局联合编译（`compile_and_canopy.txt`）**：输入口语指令 + 记忆文本摘要 + 叠加实例 ID 标注的高清前视图。单次前向输出 `TaskSpec` + 每颗果实的 `canopy_risk`（`clear/leafy/branch_blocked`）与 `visual_precedence`。执行 6 级校验（JSON Schema $\to$ 字段语义与无环校验 $\to$ 试解析 $\to$ 带错重试 1 次 $\to$ 模板回退 $\to$ 安全拒动）。
  2. **按需瑕疵品控（`defect_qc.txt`）**：当 `spec.defect_queries` 非空时，将所有挂果的定稿高清裁剪图打包为一次多图请求，返回 `{fruit_id: {defect_name: "yes"|"no"|"unsure"}}`，写入记忆并冻结。
  3. **僵局视觉仲裁（`arbiter.txt`）**：仅在 `OCCLUDED_CHECK`、`CONFLICT`、`REPEATED_FAIL` 时唤醒，输入采摘前后的局部 ROI 对比图与精简事件摘要，输出 `{"action": "confirm_vacant" | "skip_branch_blocked" | "mark_unverified", "reason": str}`。**硬红线**：仲裁结果仅在已具备物理投篮收据（$B = \text{True}$）时可辅助确认叶片遮挡下的 `vacant`，严禁在无抓取/无收据时写入 `in_basket`。

### 4.5 快系统 `Rel-ANC-K` 网络模块（`policy/rel_anc_k.py`）
基于 `openpi` 的 Flax NNX 架构实现，严格保持**邻果排列等变性（无序号位置编码）**与**零初始化热启动连续性**：

```python
import jax
import jax.numpy as jnp
from flax import nnx

class RelAncKCondition(nnx.Module):
    """
    目标 + 最近 k=4 邻果的末端相对几何条件模块（双路径零初始化注入）。
    严格不向邻果施加固定序号位置编码，确保运动中距离排序互换不产生特征跳变。
    """
    def __init__(self, adarms_width: int, cross_attn_dim: int, k_neighbors: int = 4, n_freq: int = 6, seed: int = 20261122):
        rngs = nnx.Rngs(jax.random.key(seed))
        self.k_neighbors = k_neighbors
        self.n_freq = n_freq
        # 输入维度：3*2*n_freq (傅里叶) + 1 (距离标量) + 1 (果径半径) = 38
        in_dim = 3 * 2 * n_freq + 2
        self.type_embed = nnx.Embed(2, 32, rngs=rngs)       # 0 = Target, 1 = Obstacle
        self.geom_enc = nnx.Linear(in_dim, 64, rngs=rngs)
        self.fuse_mlp = nnx.Linear(64 + 32, 128, rngs=rngs)

        # 路径 1：目标特征零初始化残差 -> 叠加至 adarms_cond
        self.to_adarms = nnx.Linear(
            128, adarms_width,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        # 路径 2：目标 (2 tokens) + k 个邻果 (k tokens) -> 拼接至动作专家跨注意力上下文
        self.target_tokens_proj = nnx.Linear(
            128, 2 * cross_attn_dim,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        self.neighbor_token_proj = nnx.Linear(
            128, cross_attn_dim,
            kernel_init=nnx.initializers.zeros,
            bias_init=nnx.initializers.zeros,
            rngs=rngs,
        )
        # 轻量终点位移辅助回归头（仅训练时使用，从动作专家末层隐态预测 Δp_end）
        self.aux_endpoint_head = nnx.Linear(cross_attn_dim, 3, rngs=rngs)

    def _encode_xyz(self, rel_xyz: jax.Array, radius: jax.Array, type_id: jax.Array) -> jax.Array:
        scale = jnp.array([0.30, 0.30, 0.30])
        freqs = (2.0 ** jnp.arange(self.n_freq)) * jnp.pi
        x = (rel_xyz / scale)[..., None] * freqs
        fourier = jnp.concatenate([jnp.sin(x), jnp.cos(x)], axis=-1).reshape(*rel_xyz.shape[:-1], -1)
        dist = jnp.linalg.norm(rel_xyz, axis=-1, keepdims=True)
        feat = jnp.concatenate([fourier, dist, radius[..., None]], axis=-1)
        h_g = nnx.swish(self.geom_enc(feat))
        h_t = self.type_embed(type_id)
        return nnx.swish(self.fuse_mlp(jnp.concatenate([h_g, h_t], axis=-1)))

    def __call__(self, target_rel, target_r, neigh_rel, neigh_r, neigh_mask, active):
        B = target_rel.shape[0]
        h_target = self._encode_xyz(target_rel, target_r, jnp.zeros((B,), dtype=jnp.int32))
        h_neigh = self._encode_xyz(neigh_rel, neigh_r, jnp.ones((B, self.k_neighbors), dtype=jnp.int32))

        adarms_res = self.to_adarms(h_target)
        adarms_res = jnp.where(active[:, None], adarms_res, jnp.zeros_like(adarms_res))

        t_tokens = self.target_tokens_proj(h_target).reshape(B, 2, -1)
        n_tokens = self.neighbor_token_proj(h_neigh)
        # 屏蔽无效邻果与非激活态
        n_tokens = jnp.where(neigh_mask[:, :, None], n_tokens, jnp.zeros_like(n_tokens))
        cond_tokens = jnp.concatenate([t_tokens, n_tokens], axis=1)  # (B, 2+k, D)
        cond_mask = jnp.concatenate([jnp.ones((B, 2), dtype=bool), neigh_mask], axis=1) & active[:, None]
        return adarms_res, cond_tokens, cond_mask
```

### 4.6 $\Sigma$-Aware 4 关键点 `Best-of-N` 筛选与安全兜底（`harness/steering.py`）
* **4 关键点向量化 FK**：对 JAX 返回的 $N$ 条 20 步关节块 `actions: (N, 20, 8)`，在 CPU 上批量计算 4 个连杆关键点位置（`tcp`, `finger_left_tip`, `finger_right_tip`, `wrist_flange`），计 $N \times 20 \times 4 = 640$ 次 FK（NumPy 向量化 $< 0.9\text{ ms}$）。
* **协方差膨胀机会约束安全半径**：对每颗非目标挂果 $j \neq T$，实时从动态层读取 $\Sigma_j(t)$，计算最大特征值 $\lambda_{\max}(\Sigma_j)$：
  $$d_{\text{safe}, j}(t) = r_j + r_{\text{link}} + d_0 + \beta \sqrt{\lambda_{\max}\!\big(\Sigma_j(t)\big)}$$
  （默认 $r_{\text{link}} = 0.025\text{ m}$，$d_0 = 0.015\text{ m}$，$\beta = 2.0$）。
* **综合打分与全不安全兜底**：
  1. 计算每条候选的趋近增益、4 关键点安全净距惩罚与关节二阶平滑度，同时记录每条候选的全局最小净距裕量 `min_margin_k = min_{s,c,j} (dist - d_safe_j)`。
  2. **安全兜底逻辑**：若所有 $N=8$ 条候选均满足 `min_margin_k < -0.5 * d_safe_j`（即均严重侵入邻果安全包络）：
     * 立即触发一次 **`N=16`、高噪声缩放（`noise_scale=1.3`）重采样**（约 $105\text{ ms}$，仍在 $200\text{ ms}$ 窗口内）；
     * 若 16 条候选仍全不安全，严禁下发最不坏候选，改为触发确定性 **10 cm 局部平退** 后重新查询；连续触发 2 次平退则报 `SKILL_TIMEOUT` 转 `home`。

### 4.7 事件机、三源验证、合爪否决 v2 与回正快重抓（`harness/events.py`, `verify.py`, `machine.py`）

#### (a) 软指收据门控与 `DETACH_FAILED` / `DROP_IN_TRANSIT` 精确分流
* **合爪稳态收据（`HOLD_CONFIRMED`）**：合爪闭合进入稳态保持阶段（发力断果之前），连续 5 步满足“指间距余量中位数 $\ge \theta_{\text{gap}}$ 且 夹爪电流 $\ge \theta_{\text{curr}}$”即置位 `HOLD_CONFIRMED`。
* **断果期形变屏蔽**：在执行断果弯折高受力阶段（夹爪中心距 $p_T^{\text{dyn}} < 0.08\text{ m}$），拉长滑脱确认窗口（从 3 步扩至 6 步），防止 Fin-Ray 软指大变形引发误报。
* **按空间距离分流两类脱落事件**：
  * `dist(tcp, p_T^dyn) < 0.08 m` 期间发生指距/电流脱落（或合爪 12 步内未建立 `HOLD_CONFIRMED`）$\implies$ 产生 **`DETACH_FAILED` / `HOLD_FAILED`（果仍在枝）**；
  * `dist(tcp, p_T^dyn) > 0.12 m`（已进入撤离转运段）后连续 3 步指距/电流跌破阈值且未在溜槽上方 $\implies$ 产生 **`DROP_IN_TRANSIT`（途中掉果）**，触发 `ABORT -> home`。

#### (b) 第 7 轴回正局部快重抓（`LOCAL_REGRASP` 状态）
当 `EXECUTE` 收到 `HOLD_FAILED` 或 `DETACH_FAILED` 且 `node.local_regrasp_used < 1` 时，不执行空手返航，而是进入确定性 20 步 `LOCAL_REGRASP`：
1. 立即张开夹爪；
2. 沿当前接近反方向平滑平退 $10\text{ cm}$；
3. **同步将第 7 关节（腕部滚转轴）线性插值回正至中位零点 $q_7 = 0$**（确保经历 $60^\circ\text{--}120^\circ$ 弯折断果尝试后，腕部相机恢复正向视角，严格对齐 `S-mid` 示教分布）；
4. 20 步完成后递增 `local_regrasp_used += 1`，重置平滑器与 VLA 会话，原地重启 `pick(T)`。

#### (c) 合爪否决 v2 与三源交叉验证表
* **合爪否决 v2**：
  1. 动态几何最近果 $A \neq T$ 且 $d_1 < 0.06\text{ m}, d_2 - d_1 > 0.03\text{ m} \implies$ **否决**；
  2. $A = T$ 但按需腕部 `YOLOv8n-seg` 检出两指中心 ROI 为空、或与邻果 $p_j^{\text{dyn}}$ 投影匹配 $\implies$ **否决**；
  3. 锚点已 `stale` 且腕部不确定 $\implies$ 延迟合爪最多 2 个查询周期（$0.4\text{ s}$），超时后放行但标记 `low_confidence`。
* **三源交付确认**：记 $B_{\text{rel}}$ 为溜槽上方指距张开释放收据，$B_{\text{chute}}$ 为 $2.0\text{ s}$ 窗口内溜槽对射光电触发事件 `CHUTE_PASS`，定义投篮物理收据 $B = B_{\text{rel}} \land B_{\text{chute}}$（若二者矛盾则直接记为 `CONFLICT` 唤醒慢系统仲裁或报 `unverified`）。结合合爪归属 $A$ 与休息位深度空缺集 $V$ 交叉判定：
  * $B \land (A = T) \land (T \in V) \implies$ `delivered (high)`；
  * $B \land (A = T) \land (T\text{ 为 uncertain}) \implies$ 唤醒 Qwen3-VL-4B 僵局仲裁（读 Before/After ROI 对比图）；仲裁确认空缺记 `delivered (medium)`，否则 `unverified`；
  * $B \land (A = x \neq T) \land (x \in V) \implies$ `wrong_fruit(x)`；
  * 非目标空缺 $y$ 按全程 $\min_t \|x_{\text{tcp}}(t) - p_y^{\text{dyn}}(t)\|_2$ 区分 `WINDFALL`（$> 0.15\text{ m}$）与 `COLLATERAL`（$\le 0.15\text{ m}$）。

---

## 5. 示教器 v2、规划器基线（P1/P2/P3）与数据 v2 采集

### 5.1 统一冠层碰撞分类与三档规划器基线（`policy/planners/`）
`collision_taxonomy.yaml` 规定（示教器与所有规划器严格共用）：
* **硬障碍**：枝径 $\ge 8\text{ mm}$ 的主干与粗枝（膨胀 $1\text{ cm}$）；全部非目标果（半径 $+ d_{\text{safe}}$）。
* **可穿透软障碍**：细枝与柔性叶片（允许规划穿过，仅计入软路径代价）。

三档规划器基线均接入同一 Harness 与 Qwen3-VL-4B：
* **`P1`（`EXEC-PLANNER-Hard`）**：真值几何，叶片视作硬障碍膨胀，开环 RRT 执行。
* **`P2`（`EXEC-PLANNER-Soft`）**：真值几何，统一软碰撞分类 + 笛卡尔阻抗控制 + $2\text{ Hz}$ 闭环重规划（强上界）。
* **`P3`（`EXEC-PLANNER-Soft-Perceived`）**：**信息量与 MemHarvest 严格对等**——以实时深度点云体素化 + 局部半径估计/SAM3 `"branch"` 分割区分粗枝与柔叶替代真值几何，其余与 `P2` 一致。`EXEC-HYBRID` 基于 `P3` 构建（`P3` 送至目标前 $12\text{ cm}$ 预抓取位，最后接触与断果交由 VLA）。

### 5.2 示教器 v2 的两类新物理原语
1. **接触感知拨叶原语（`teacher/contact_primitives.py`）**：在 `P2` 阻抗执行层中监测末端外力/力矩，超过软接触阈值且推进受阻时，执行 ① 沿受阻叶片法向 $3\text{--}5\text{ cm}$ 横向扫动拨开；或 ② 绕目标轴旋转 $\pm 30^\circ$ 切换接近角重规划。确保 `dense` 档示教中**至少 30%** 包含显式接触处理轨迹。
2. **水平接近断果原语（`teacher/detach_primitives.py`）**：确认 `HOLD_CONFIRMED` 后，50%/50% 随机执行：
   * **倾斜抬拉**：沿垂直果柄方向倾斜 $30^\circ\text{--}60^\circ$ 后上抬产生离层弯矩 $m_{\text{bend}}$；
   * **第 7 轴滚转弯折**：绕水平第 7 轴滚转 $60^\circ\text{--}120^\circ$ 配合轻向后拉产生剪切弯矩 $m_{\text{bend}}$。
   * 监测 `weld` 约束断开后后撤 $12\text{ cm}$、回正第 7 轴、转运至缓冲溜槽上方松爪并保持休息位（终态各关节距 `rest_qpos` $< 0.05\text{ rad}$）。

### 5.3 数据 v2 采集规格（先做规模曲线校准）
**步骤 1（规模曲线校准）**：先在 `medium` 档分别采集 250 / 500 / 1,000 条示教做小规模测试，检验未见布局进篮率饱和点；若 $500 \to 1000$ 增益 $< 3\%$，确认 3,000 条总规模充裕；否则按趋势追加。

**步骤 2（全量仿真数据 v2 生成，LeRobot 格式，约 70 万帧，35–50 GB）**：

| 数据类别 | 数量 | 核心采集配置与过滤门槛 |
| :--- | :---: | :--- |
| **`S`（完整单果采摘）** | **3,000** | `none` 20% / `medium` 40% / `dense` 40%（`dense` 含 $\ge 30\%$ 接触原语）；倾斜/滚转断果各 50%；20% 密簇（$7\text{--}8\text{ cm}$）；15% 物理晃动；三档果径各 1/3；20% 疤痕贴图；10% 灰度/单色光照；50% DART 噪声；每场景成对摘 2–4 个不同目标（约 1,000 场景）。**过滤**：入溜槽 $\land$ `clean` $\land$ 无碰落 $\land$ 无粗枝硬撞 $\land$ 步数 $\le 320$。 |
| **`S-mid`（冠层内起步）** | **300** | 自目标前方 $10\text{ cm}$、**第 7 轴回正至 0** 的局部撤离位姿起步，专门覆盖 `LOCAL_REGRASP` 分布。 |
| **`R`（回休息位）** | **450** | 起点采样自卡叶、抓空、合爪否决后及半途停顿状态，张爪回 `rest_qpos`。 |
| **`S-line`（机制消融）** | **1,000** | 与 `S` 同场景种子，关闭接触拨叶/换角原语。 |
| **`S-noDART`（机制消融）** | **1,000** | 与 `S` 同场景种子，关闭 DART 噪声。 |
| **`DAgger` 纠偏片段** | **约 1,200** | 主模型训练后分 2–3 轮运行 VLA，在卡叶、偏离或失败状态由 `P2` 生成纠偏回轨轨迹。 |

**每帧落盘字段（已剔除像素掩码，极度轻量）**：
`front_rgb (256,256,3)`、`wrist_rgb (256,256,3)`、`state (8,)`、`actions (20,8)`、`all_fruits_pos_gt (M,3)`、`all_fruits_radii (M,)`、`target_id`、`scene_seed`、`pair_group_id`、`canopy_level`、`detach_mode`、`impact_speed`、`has_contact_primitive`、`is_dart`。

---

## 6. 训练配置、纯同图反事实采样与算力预算

### 6.1 纯同图成对反事实采样与在线扰动增强（`policy/sampler.py`, `data_config.py`）
* **批结构（`Batch = 64`）**：分为 **16 个反事实组**，每组 4 帧（来自同一 `scene_seed` 下目标不同的两条 `S` 轨迹各取 2 帧；其中 50% 采样自轨迹分叉的前 40 步，50% 全程均匀采样）；`S-mid` 与 `R` 按 8% 与 12% 比例混入（不配对）。因图像 100% 为原始 RGB，成对样本起手画面完全一致，杜绝任何视觉捷径。
* **训练期在线动力学对齐增强（防 Train-Test Gap）**：
  * 动态锚点取当前帧真值果位，叠加 $\sigma = 5\text{ mm}$ 高斯噪声；
  * 随机施加 $0\text{--}2$ 个查询周期（$0\text{--}0.4\text{ s}$）的**跟踪时间延迟**；
  * 以 $p = 0.05$ 将某颗果锚点冻结 $0.4\text{--}1.0\text{ s}$（模拟跟踪器 `stale`）；
  * 以 $p = 0.10$ 随机将某颗邻果的 `valid_mask` 置 0（模拟漏检）。

### 6.2 核心训练超参（4 $\times$ A100 分片数据并行）
* **基座**：$\pi_{0.5}$ 预训练权重（无历史，严禁从旧 K0/count 检查点续训），全量参数 + `Rel-ANC-K` 联合微调。
* **步数与学习率**：主模型 **15,000 步**（约 $44\text{ A100}\cdot\text{h}$），小规模消融（1,150 条分层子集）**6,000 步**（约 $17.6\text{ A100}\cdot\text{h}$）；预热 500 步，峰值 $2.5 \times 10^{-5}$，余弦衰减至 $2.5 \times 10^{-6}$，$\text{EMA} = 0.999$。
* **损失函数**：流匹配 MSE + $\lambda_{\text{aux}} = 0.2$ 终点位移辅助回归损失（式 6）。
* **每 2,000 步离线诊断**：在 64 个留出验证场景统计**朝向正确率**、**条件敏感度**以及**近邻桶（距最近邻果 $< 12\text{ cm}$）动作预测损失**。

### 6.3 算力预算与压缩档位
* **标准全量预算**：主模型 v2（44）+ 实机混训 5,000 步（15）+ DAgger 3 轮（27）+ 小规模消融 7 组（`-PAIR`、`-NEIGHBOR_TOKEN`、`S-line`、`S-noDART`、OOD `none+med`、`ID`、`ANC`、`MRK`、`Rel-ANC` 共约 9 组 $\times 17.6 \approx 158$，因砍掉 5 组擦除消融已立省 $\approx 70\text{ A100}\cdot\text{h}$）+ 调试余量 $\approx$ **300 $\text{A100}\cdot\text{h}$ 训练** + 150–220 GPU·h 评测推理。
* **极限压缩档（$\approx 180\text{ A100}\cdot\text{h}$）**：消融步数缩至 4,000 步（先验明排序与 6,000 步一致），表征对比仅保留 `ANC / Rel-ANC / Rel-ANC-K`。**严禁**用 LoRA 替代全量微调做消融。

---

## 7. 实体 RM75-B + Vzense DS87 硬件集成与实机 SOP

### 7.1 硬件清单与机械装配
1. **机械臂与软指**：RM75-B + EG2 电动二指夹爪，换装 3D 打印 **TPU 95A Fin-Ray 柔顺软指**（保持原有平行导轨安装孔距）。
2. **前视相机（Vzense DS87）**：固定于工作区前上方，覆盖全部作业树冠且避开休息位机械臂与溜槽。标定流程：
   * 标定 ToF（$640 \times 480$）与全局快门 RGB（$1600 \times 1200$）出厂/棋盘格双目外参 `depth_to_rgb`；
   * 执行手眼标定（Eye-to-Hand）获取 `cam_to_base`（重投影误差 $< 1.5\text{ mm}$）；
   * 开启 DS87 **相位域 HDR 模式**（$10\text{ fps}$，940 nm VCSEL 抗室内外杂光），启用硬件时间戳与 RM75-B 关节状态插值对齐；实测密叶下 iToF 多路径干扰（MPI）残差，适当调大卡尔曼光轴量测方差。
3. **休息位缓冲光电溜槽**：在 `rest_qpos` 正下方架设软质硅胶阻尼帘斜坡溜槽（入口内宽 $18\text{ cm}$，下接高密度泡棉鲜果箱），溜槽中段对射安装一对工业光电开关（NPN/PNP 接 USB-IO 或机器人 DI 端口，20 Hz 读取 `chute_optical`）。
4. **挂果道具与真果测试夹具**：制作 12 种布局的可复挂仿真苹果树（20% 贴附褐色疤痕贴片）；另准备可调预紧力的**弹簧卡扣挂具**（用数显推拉力计标定离层弯矩断开力至文献苹果实测范围），用于挂接 **25 颗真实鲜苹果**。

### 7.2 实机标定、混合微调与 24 h 磕碰检验 SOP
1. **实机三源收据标定（`calibrate_receipts.py`）**：用 TPU 软指在 $50/58/66\text{ mm}$ 三档果径上采 45 次成功抓取 + 15 次空抓，确定“稳态指间距余量 + 夹爪电流”联合判据边界（要求零重叠）。
2. **腕部 `YOLOv8n-seg` 快速微调**：从实机遥操作中抽取 200 帧真实腕部图（SAM3 打伪标签 + 人工 10 分钟复核），加灰度/单色光照增强微调 30 epoch。
3. **350 条实机遥操作采集与混训**：在 8 种训练布局上采集 300 条采摘示教（$\ge 30\%$ 含拨叶动作，倾斜/滚转断果各半，覆盖正常光与暗光/单色光）+ 50 条回休息位示教（合计约 12 小时纯采集，3–4 天完成）。在仿真主模型基础上以 **`sim : real = 70 : 30`** 混合微调 5,000 步。
4. **实机闭环测试**：在 4 种完全未见的布局上跑 40 局对比（T1/T2/T4/T5 各 10 局，MemHarvest 4B vs. `VLM-ReAct+H` 4B），控制执行步长设为**延迟自适应窗口（执行至新动作块返回，上限 8 步）**。
5. **25 颗真实苹果 24 h 磕碰检验**：用实体系统采收 25 颗新鲜完好苹果（记录果柄 `clean/pullout` 比例），对照组 15 颗撤去缓冲溜槽改为箱口自由落体；所有果实常温静置 24 小时后逐颗削皮/目检统计可见褐变磕碰伤率。

---

## 8. 全量实验矩阵、验收红线与预注册决策树

### 8.1 九段实验执行流（严格按序推进）

| 阶段 | 实验内容与规模 | 核心通过/验收红线 |
| :--- | :--- | :--- |
| **E0 基建复现** | MuJoCo M-1 至 M-11 全验；MockExecutor 10 万局蒙特卡洛；三源收据标定 200 周期；四服务联通。 | 示教良率达标；放果与光电 200/200 准确；导入隔离 AST 测试 100% 通过。 |
| **E1 闸门与表征 (Exp 1)** | `medium` 档 6-DoF 断果下对比 `REPLAY / TXT / ID / ANC / MRK / Rel-ANC / Rel-ANC-K / MemHarvest`，已见与未见（2.5/4.0/6.0 cm）各 300 次。 | 主方案已见摘对率 $\ge 0.95$、含重抓进篮率 $\ge 0.88$、错摘率 $\le 0.02$、显著高于 `REPLAY` $\ge 20\%$。 |
| **E2 感知/编译/跟踪离线 (P1/Q1/T1)** | P1（400 场景）；Q1（120 测试指令 $\times 5$ 场景）；跟踪器对比（静态 / HSV质心 / RANSAC+Huber 球面 / SAM3 视频）+ 冠层位移统计。 | 球面跟踪 `dense` 档合爪 P90 误差 $< 1.5\text{ cm}$；合爪否决 v2 F1 $\ge 0.95$；5 Hz 单步总延 $< 85\text{ ms}$；Q1 模糊编译 $\ge 0.90$。 |
| **E3 闭环联调彩排 (H1–H5)** | 验证种子 `4200000+` 逐层放开（真值 $\to$ 感知 $\to$ T6 扰动 $\to$ 4B Qwen 全链路彩排）。 | H4 事件精确/召回 $\ge 0.97$，FSR $\le 2\%$；通过后冻结代码与全部参数，写出 `preregistration.json`。 |
| **E4 主表与扰动 (Exp 2 & 3)** | 冻结测试种子 `4300000+`：T1–T5（500 局/组）与 T6（200 局/组），对比 9 组系统（含 `MemHarvest (P3)` 与 `MemHarvest (VLA)`）。 | 配对 McNemar + Holm 校正；报告 SR、SR-Q、FSR、FNR 及 VLM 调用频次。 |
| **E5 五维消融与尺度律 (Exp 4)** | 表 5 全部 16 组变体（T2/T5/T6/T7 配对子集）+ 表 6 VLM 4B/8B/32B 缩放对比 + 0–20 mm 锚点噪声注入。 | 完整量化每模块边际贡献与系统级尺度律帕累托前沿。 |
| **E6 信息对等执行器与机制归因 (Exp 5)** | 三档冠层（`none / medium / dense`）各 80 局对比 `P1 / P2 / P3 / EXEC-HYBRID / VLA`；`dense` 档做 DART/接触原语/DAgger/OOD 归因。 | **严格按下方 8.2 节预注册决策树定调**，严禁事后修改判据。 |
| **E7 仿真乐观偏差 (Exp 6)** | `medium` 档 300 次对照：接触即断 vs. 6-DoF 力矩、直拉 vs. 倾斜/滚转、自由落体 vs. 缓冲溜槽。 | 断果进篮下降 $\le 10\%$，果柄完整率 $\ge 90\%$，溜槽冲击超限率趋近 0。 |
| **E8 实机与效率剖析 (Exp 7 & 8)** | 实体 RM75-B 40 局闭环 + 25 颗真实苹果 24 h 磕碰检验 + 单节点延迟/显存全链路 Profile。 | 5 Hz 总延 $< 85\text{ ms}$，4-bit 量化总显存 $< 20\text{ GB}$。 |

### 8.2 执行器对比预注册三分支叙事决策树（避免赌局风险）
在冻结测试集 `dense` 档上，对 **MemHarvest (VLA)** 与信息对等柔顺重规划基线 **`P3`** 进行配对 McNemar 精确检验（Holm 校正 $\alpha = 0.05$）：
* **情形 A（VLA 显著优于 `P3`，$p < 0.05$）**：保留全文以全程 VLA 为主执行器的结论，并用机制归因数据明确指出增益源于“接触感知示教 + DAgger 偏离纠偏 + $\Sigma$-Aware 筛选”。
* **情形 B（VLA 与 `P3` 无显著差异）**：主系统执行层定型为 `EXEC-HYBRID`（`P3` 送至预抓取位 + VLA 局部接触断果），论文核心贡献全面凸显**“执行器无关的主动三维记忆与三源验证闭环”**。
* **情形 C（VLA 显著劣于 `P3`）**：VLA 严格收束为末端接触与断果原语模块，正文如实报告规划器在感知完整时的优势，删除“VLA 优于规划器”相关表述。

---

## 9. 工作包（WP01–WP24）、整合排期与强制测试清单

### 9.1 四线并行工作包总表
| WP | 线 | 内容与交付物 | 依赖 |
| :--- | :-: | :--- | :--- |
| WP01 | B | `schemas.py`、JSON Schema 与四方写权限守卫单元测试 | — |
| WP02 | D | MuJoCo XML 资产补齐（缓冲溜槽、光电区、3段软指、DS87/腕部相机、休息位） | — |
| WP03 | D | `mujoco_adapter.py`（6-DoF `weld` 断果、三档冠层、连续球内采样、防穿模、疤痕/T5） | WP01, WP02 |
| WP04 | D | `disturbances.py`（`xfrc_applied` 物理晃动标定、落果、掉果、改指令） | WP03 |
| WP05 | B | `env/gt.py`、`evaluator.py`（SR / SR-Q / FSR / FNR）与 AST 导入隔离测试 | WP01 |
| WP06 | C | 独立 `perception_server`（SAM3 休息位扫描 + 按需 `YOLOv8n-seg`）与 `geometry.py`（含死区） | WP01 |
| WP07 | C | `tracker/`（3D ROI Voronoi + 3点RANSAC背面剔除 + Huber + 3D KF + 腕部门控） | WP03, WP06 |
| WP08 | C | 独立 `qwen_server`（Qwen3-VL-4B）、指令库 200 条双人复核、`compiler.py` 与 `template_parser.py` | WP01 |
| WP09 | B | `harness/` 全家桶（`memory.py`, `events.py`, `verify.py`, `resolver.py`, `guard.py`, `machine.py`, `settlement.py`） | WP01, WP05–08 |
| WP10 | B | `steering.py`（$\Sigma$-Aware 4 关键点向量化 FK `Best-of-N` + $N=16$ / 平退兜底） | WP07, WP09 |
| WP11 | B | `mock_executor.py` 10 万局蒙特卡洛验算与状态机分支 100% 覆盖回归测试 | WP09 |
| WP12 | D | 统一碰撞分类与三档规划器基线 `P1 / P2 / P3`、`EXEC-HYBRID`、`EXEC-REPLAY` | WP03, WP06 |
| WP13 | A | 示教器 v2（接触拨叶原语 + 倾斜/滚转弯折断果原语）与规模校准曲线 | WP04, WP12 |
| WP14 | A | 数据 v2 全量采集（`S` 3000 + `S-mid` 300 + `R` 450 + `S-line` 1000 + `S-noDART` 1000） | WP13 |
| WP15 | A | `rel_anc_k.py`、`data_config.py`（在线动态延迟/噪声/过期）、`sampler.py`（纯同图 PAIR）与 `train.py` | WP14 |
| WP16 | A | `policy/server.py`（Batch=8/16 并行推理 + 新鲜度断言）与离线朝向/近邻损失诊断 | WP15 |
| WP17 | A | 闸门与表征实验（E1）+ 主模型 v2 训练 + DAgger 2–3 轮纠偏微调 | WP14–16 |
| WP18 | A | 9 组小规模消融模型训练 + `VLA-ONLY` / `VLA-MEM` 基线训练 | WP15 |
| WP19 | B | 批量预注册评测引擎 `run_suite.py` 与统计分析 `stats.py`（执行 E2–E7） | WP09–18 |
| WP20 | E | 实机硬件装配（TPU 软指、DS87 手眼与双目外参标定、缓冲溜槽光电接线、弹簧卡扣挂具） | — |
| WP21 | E | `real_rm75_adapter.py`、实机收据标定（60 次）与腕部 `YOLOv8n-seg` 200 帧微调 | WP07, WP20 |
| WP22 | E | 350 条实机遥操作采集 + 70:30 混合微调 5,000 步 | WP17, WP21 |
| WP23 | E | 实体 RM75-B 40 局闭环对比 + 25 颗真实苹果 24 h 磕碰检验 + 延迟显存剖析（E8） | WP19, WP22 |
| WP24 | All | 冻结真实数据回填论文终稿、按决策树定调、生成 8 张期刊配图与英文润色 | WP19, WP23 |

### 9.2 10 周整合里程碑排期
* **W1–W2（物理与基建）**：清盘、WP01–WP08、WP20 同步推进；通过 **E0** 验收。
* **W3（示教与规划器）**：完成 WP09–WP13，跑通 MockExecutor 回归与规模曲线校准；`P1/P2/P3` 就绪。
* **W4–W5（数据 v2 与首轮训练）**：32 核 CPU $< 2$ 天跑完数据 v2（WP14），同步启动 WP15–WP17（E1 闸门与主模型 v2 训练）及 WP21（实机标定）。
* **W6–W7（DAgger、消融与彩排）**：完成 2–3 轮 DAgger、WP18 小规模消融训练及验证集 E2–E3 彩排；冻结代码生成 `preregistration.json`。
* **W8–W9（全量仿真测试 + 实机遥操作混训）**：并行跑完冻结测试集 E4–E7（仿真万局评测）与 WP22（350 条实机遥操作及 5,000 步混训）。
* **W10（实机终测与论文回填）**：完成 E8 实体 40 局与 25 颗真苹果 24 h 检验，数据回填论文终稿并出图定稿。

### 9.3 强制自动化测试清单（CI 门禁，缺一不可）
1. **AST 导入隔离测试**：扫描 `harness/`、`perception/`（除 `gt_memory.py`）、`tracker/`、`language/`、`policy/`，确保零导入 `env/gt.py`。
2. **四方写权限隔离测试**：显式尝试由慢系统修改 `status = "in_basket"`、由感知层改 `status`、由跟踪器改 `p_std`，必须全部抛出 `PermissionError`。
3. **零初始化与排列等变测试**：验证 `RelAncKCondition` 初始输出与未安装前严格等价；随机打乱 4 颗邻果的输入顺序，模型输出必须逐元素一致（误差 $< 10^{-5}$）；且在 `compute_loss` 与 `sample_actions` 的每个去噪步均被调用。
4. **RANSAC 背面约束与 Voronoi 测试**：构造贴果前表面叶片点云与 7 cm 双果密簇，验证球心误差 $< 8\text{ mm}$ 且不出现镜像假解。
5. **事件机与状态重放测试**：验证 `DETACH_FAILED`（$< 8\text{ cm}$）触发 `LOCAL_REGRASP` 且第 7 轴严格回正至 $0$，`DROP_IN_TRANSIT`（$> 12\text{ cm}$）触发 `home`；验证由 `events.jsonl` 重建的 `TaskState` 与 `settlement.json` 与原文件逐字节一致。
6. **数据与新鲜度断言测试**：统计数据 v2 中目标果为最大 $y$ 坐标的比例（应逼近 $1/K$，证明无次序偏置）；验证向 `policy/server.py` 传入过期 `obs_step_t` 立即触发 `AssertionError`。

---

## 附录 A：冻结配置文件模板（`config/default.yaml`）

```yaml
env:
  engine: mujoco
  physics_dt: 0.002                     # 500 Hz 物理子步
  control_dt: 0.05                      # 20 Hz 控制步（25 子步/控制步）
  step_budget: 2800
  boot_hold_steps: 30
  final_hold_steps: 40
  foliage_density: medium               # none | medium | dense
  hard_branch_min_diameter_mm: 8.0      # 统一碰撞分类硬障碍阈值
  hard_branch_inflation_m: 0.01
  jitter_mode: sphere_uniform           # 严禁改回立方体三轴独立采样
  jitter_m: 0.025
  min_surface_clearance_m: 0.02
  diameters_mm: [50, 58, 66]
  defect_fraction: 0.20
  ripeness_levels: [ripe, half, unripe]
  chute_impact_speed_limit_m_s: 0.85    # 按鲜果磕碰伤文献值最终核定

cameras:
  front_depth_res: [480, 640]           # Vzense DS87 原生 iToF 分辨率
  front_rgb_scan_res: [1200, 1600]      # 实机 DS87 全局快门；仿真可用 [768, 768]
  front_rgb_policy_res: [256, 256]      # 100% 原始 RGB，严禁像素擦除
  wrist_rgb_res: [256, 256]

perception:
  prompt: "apple"
  n_frames: 3
  score_min: 0.5
  erode_px: 2
  min_depth_px: 30
  dedup_radius_m: 0.03
  sat_valid_min: 0.15
  occupancy:
    probe_radius_ratio: 0.6
    occupied_tol_m: 0.02
    vacant_margin_m: 0.03               # 介于 occupied 与 vacant 之间的盲区显式归入 uncertain

tracker:
  rate_hz: 5
  k_neighbors: 4
  roi_margin_m: 0.04
  depth_jump_filter_m: 0.03
  ransac_iters: 24
  ransac_inlier_tol_m: 0.006
  huber_delta_m: 0.004
  huber_steps: 4
  min_inliers: 30
  kf_process_noise_q: {none: 1.0e-5, medium: 5.0e-5, dense: 2.0e-4}
  kf_mahalanobis_chi2_99: 11.34
  stale_timeout_s: 0.40
  wrist_trigger_dist_m: 0.15
  wrist_depth_border_margin_px: 8
  wrist_depth_completeness_min: 0.75
  wrist_axial_var_scale: 4.0

memory:
  track_assoc_radius_m: 0.03
  anchor_smooth: 0.30
  freeze_visible_min: 0.60
  freeze_anchor_std_max_m: 0.01
  ripeness_thresholds: [0.25, 0.60]
  size_thresholds_mm: [54, 62]
  canopy_risk_weights: {clear: 1.0, leafy: 0.75, branch_blocked: 0.30}

events:
  close_confirm_steps: 2
  hold_window: 5
  hold_fail_steps: 12
  detach_zone_radius_m: 0.08            # < 8 cm 滑脱判为 DETACH_FAILED（果仍在枝）
  transit_drop_min_dist_m: 0.12         # > 12 cm 滑脱判为 DROP_IN_TRANSIT（途中掉果）
  detach_slip_confirm_steps: 6          # 断果发力期拉长确认帧防软指误报
  transit_drop_confirm_steps: 3
  chute_optical_window_s: 2.0
  rest_joint_tol_rad: 0.05
  rest_speed_tol_rad_s: 0.05
  rest_confirm_steps: 5
  windfall_min_dist_m: 0.15

verify:
  veto_enabled: true
  veto_near_m: 0.06
  veto_margin_m: 0.03
  veto_stale_max_delay_queries: 2
  rescan_on_conflict: 1

steering:
  best_of_n: 8
  fallback_resample_n: 16
  fallback_noise_scale: 1.3
  keypoints: [tcp, finger_left_tip, finger_right_tip, wrist_flange]
  link_radius_m: 0.025
  base_clearance_d0_m: 0.015
  sigma_beta: 2.0                       # 机会约束不确定性膨胀系数
  weights: {progress: 1.0, clearance: 8.0, jerk: 0.05}

harness:
  pick_max_steps: 460                   # 包含断果与溜槽投放阶段
  home_max_steps: 120
  local_regrasp_retreat_m: 0.10
  local_regrasp_steps: 20
  local_regrasp_recenter_j7: true       # 强制回正第 7 关节至 0
  max_local_regrasps_per_fruit: 1
  max_attempts_per_fruit: 2
  max_retries_per_episode: 3
  on_violation: stop
  exec_steps_per_query: 4
  real_max_adaptive_steps: 8
  joint_ema: 0.50
  guard_envelope_margin_rad: 0.05
  guard_step_scale: 1.2

language:
  model: Qwen/Qwen3-VL-4B-Instruct
  temperature: 0.0
  max_new_tokens: 512
  timeout_s: 20
  retries: 1
  use_front_image_on_compile: true
  enable_defect_qc: true
  enable_stalemate_arbiter: true
  fallback: template

policy:
  backbone: pi0.5
  history: none
  action_mode: absolute_joint
  action_horizon: 20
  denoise_steps: 10
  k_neighbors: 4
  n_freq: 6
  aux_endpoint_loss_weight: 0.20
  train_anchor_noise_std_m: 0.005
  train_delay_queries_range: [0, 2]
  train_stale_prob: 0.05
  train_stale_duration_s: [0.4, 1.0]
  train_neighbor_drop_prob: 0.10
  prompt_pick: "pick the target fruit, detach cleanly, place in the chute, and return to the rest pose."
  prompt_home: "open the gripper and return to the rest pose."

train:
  main_steps: 15000
  ablation_steps: 6000
  real_mix_steps: 5000
  real_mix_ratio: [0.7, 0.3]
  dagger_rounds: 3
  dagger_steps_per_round: 3000
  batch_size: 64
  pair_groups_per_batch: 16
  early_window_steps: 40
  early_fraction: 0.50
  smid_fraction: 0.08
  home_fraction: 0.12
  peak_lr: 2.5e-5
  final_lr: 2.5e-6
  warmup_steps: 500
  ema: 0.999

seeds:
  train_base: 4100000
  val_base: 4200000
  test_base: 4300000
```