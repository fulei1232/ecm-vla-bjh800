# ECM VLA / MemHarvest — bjh800

2026 年 12 月 1 日从 `bjh800` 整理的公开源码快照，包含 ECM VLA、HarvestMem / MemHarvest、Harvest Agent v3.3、fruit 工作副本、论文、报告和必要仿真资源。主项目取自 `/media/fulei/fuleivla/ecm_vla`，包含采集时尚未提交的修改与新增文件。

## 阅读入口

- [MemHarvest v3.3 方案](memharvest_v3_3.md) 与 [v3.2 方案](memharvest_v3_2.md)
- [Harvest Agent v3.3](harvest_agent/v33/)：感知、策略服务、仿真、交互与测试
- [ECM VLA 实施设计](docs/Event_Aware_Counterfactual_Memory_Implementation_Plan.md)
- [实验报告](reports/) 与 [论文、图表和实验分析](paper/)
- [文件来源与 SHA-256 清单](SOURCE_SNAPSHOT.json)

历史报告可能被后续报告或补遗更正，请结合各文件日期和具体实验条件阅读；本次上传不重新验证研究结论。

## 目录

| 路径 | 内容 |
| --- | --- |
| `src/` | 记忆管理、策略适配、控制与验证组件 |
| `scripts/` | 数据生成、训练、评测、分析及运行脚本 |
| `configs/` | 实验与 MemHarvest v3.3 配置 |
| `fruit_picking/` | 采摘环境、任务、机器人模型及网格资源 |
| `harvest_agent/v33/` | Harvest Agent v3.3 实现、交互界面与测试 |
| `tests/` | 原项目测试 |
| `reports/`、`paper/` | 实验报告、结构化汇总、证据包、论文源码、PDF 与图表 |
| `variants/ecm_vla_fruit_wt/` | `fruit-stage` 工作副本，独立保留其目录结构 |
| `experiment_sources/` | `runs/`、`results/` 中单独保存的训练、评测、交互修订源码、配置和汇总报告 |
| `external/robomme_policy_learning/` | ECM 策略运行时实际使用的策略库源码 |
| `external/training_policy_learning/` | 训练环境使用的另一份策略库，保留其本地修改 |
| `external/robomme_benchmark/` | 实际使用的 RoboMME 仿真库源码 |
| `external/mujoco_orchard/` | 果园仿真源码、场景、网格、材质及示例 |
| `external/sam3/` | SAM3 运行时对应的源码与附带资源，不含模型权重 |
| `external/acm_vla_artifacts/` | 原检查点身份元数据，不含权重 |

## 上传范围

保留源码、配置、文档、论文、报告及必要资源。按用户确认，训练数据、模型权重、完整运行日志、逐步轨迹、虚拟环境、安装缓存和 Git 历史留在服务器。本仓库是一次当前文件快照，不是服务器全盘备份。

原 `cache/` 中的果园仿真项目和 SAM3 源码属于运行依赖，已分别收录到 `external/mujoco_orchard/` 和 `external/sam3/`。论文中的结构化分析结果、报告证据包和项目附带的小型示例仍予以保留。

`experiment_sources/` 按原 `runs/`、`results/` 相对路径整理实验源码和报告，跳过检查点、训练输出、样本、帧、轨迹和缓存目录；它不包含完整运行记录。不同实验目录中的源码可能代表不同版本，请使用对应的实验配置和报告。

逐文件来源、字节数、执行权限、SHA-256、原仓库提交和具体排除目录见 `SOURCE_SNAPSHOT.json`。来源文件在上传前与服务器计算的 SHA-256 逐一比对；公开内容还经过常见凭据格式检查，包含压缩包成员和 PDF 提取文本。

## 使用说明

本次整理保留原源码及其运行路径。脚本中的 `/media/fulei/fuleivla/...` 等绝对路径、Python 环境路径、模型和数据位置对应原实验服务器；迁移运行前需要配置这些路径及依赖。

依赖版本可参考两份策略库和仿真库的 `pyproject.toml`、`uv.lock`，SAM3 的 `pyproject.toml`，以及果园项目的 `requirements.txt`。`external/` 提供原依赖源码，不会自动改写现有脚本的导入路径。`harvest_agent/v33/setup_sim.sh` 还使用原服务器的离线 wheel 缓存与场景压缩包；其场景内容已展开保存在 `external/mujoco_orchard/`。

本次上传仅验证文件完整性、凭据检查和 Git 推送结果，未重新训练模型或运行 GPU / 机器人实验。

## 许可证

第三方源码和资源保留各自的许可证及声明，使用时请分别遵循对应目录中的许可条款。此次公开上传没有为原创研究代码额外指定新的开源许可证。
