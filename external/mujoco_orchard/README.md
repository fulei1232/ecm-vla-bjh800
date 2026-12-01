# MuJoCo 苹果采摘工作站

本工程将最新版 Blender 苹果树接到睿尔曼 RM75-B 七轴机械臂和 OmniPicker 风格平行二指夹爪。场景使用米、千克、秒、弧度和牛顿。树干底端为世界原点，Z 向上，机械臂位于树的 −Y 正面，朝向有浅青果的一侧。开场演示默认选取正面的浅青果 Apple_002。

## 打开与操作

在本目录运行以下命令。已有 MuJoCo 3.12.0 环境可直接执行第二条。

```bash
python -m pip install -r requirements.txt
python demo.py --viewer
```

窗口默认使用自由视角。按住左键拖动可旋转，右键拖动可平移，滚轮可缩放。`C` 在自由视角、固定全景和固定夹爪特写之间循环，`Esc` 随时返回自由视角。

按空格开始或暂停，按 `R` 重播当前目标。数字键 `1`–`9` 和 `0` 切换十个验证过的目标，切换时重置场景。按 `Tab` 或 `Shift+Tab` 显示左侧或右侧面板。按 `M` 切到手动控制，可用右侧 Control 面板的七个关节滑条和左右夹指滑条。再次按 `M` 返回演示。

`scene.xml` 可以直接在 MuJoCo Simulate 中加载，叶片弹簧和刚体接触即生效。果柄脱离由示例中的 Python 步进逻辑执行。要在自己的控制器或 RL 环境中启用相同交互，加载 `scene.xml` 后创建 `OrchardInteraction(model, data)`，在苹果附着且夹爪未接触时先静置并调用 `calibrate()`，之后用 `interaction.step()` 推进每个仿真步。若控制器已调用 `mujoco.mj_step`，改为在该步之后调用一次 `interaction.update()`。读取 `interaction.events` 可获取脱离时间、载荷和两指法向力，`data.eq_active` 提供每颗果实的连接状态。

```python
import mujoco
from interaction import OrchardInteraction

model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)
data.ctrl[7:9] = 0.060
interaction = OrchardInteraction(model, data)
for _ in range(300):
    interaction.step()
interaction.calibrate()
# 控制器写入 data.ctrl，然后每步调用 interaction.step()。
```

`servo_joint_1` 至 `servo_joint_7` 为位置执行器，指令单位为弧度。左右夹指指令是相对 TCP 的半开口，范围 0.020–0.060 m，两指同值时开口为指令的两倍。TCP 的 +Y 为接近方向，X 为夹指开合轴。

## Blender 外观对照

`appearance_compare.png` 是 Blender 和 MuJoCo 从同一正面相机、相同画幅看到的树体。果皮、叶片正反和树皮使用 Blender Cycles 烘焙的独立纹理区域，带原场景的颜色、纹理和棚灯明暗。MuJoCo 保留了 Blender 的法线与纹理坐标，并使用暖灰背景和弱实时阴影。烘焙颜色随物体运动，视角变化造成的高光与移动遮挡由 MuJoCo 的实时照明近似。[Blender 烘焙说明](https://docs.blender.org/manual/en/5.0/render/cycles/baking.html)

## 摘取与回弹

- 20 颗苹果各自拥有自由关节、质量、接触体和枝端焊接约束。视觉资产保留两类果色和四颗略小的果实。果柄和花萼随果实移动。
- `tree.xml` 中每颗苹果的 `pull_N_Apple_###` 提供独立阈值，初始统一为 **5.5 N**。逻辑读取 MuJoCo 求解器的焊接约束反力，减去静态基线及沿开合轴的挤压分量。两垫同时接触且载荷持续超过阈值至少 26 ms 时停用对应焊接；随后靠夹垫摩擦搬运，松爪后靠重力下落。阈值可根据实测摘取载荷替换。[约束与接触力 API](https://mujoco.readthedocs.io/en/stable/programming/simulation.html)
- 前面和侧面的 602 片操作区叶以可见叶片网格的凸包生成接触，并设 1.5 mm 接触余量。叶柄使用两轴弹簧和阻尼。[MuJoCo 接触余量](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-geom-margin)夹爪或机械臂碰到时，叶片绕叶柄偏转，接触解除后回弹。另 533 片叶保留为静态几何。这是叶柄柔顺近似，叶身仍为一块网格。
- 枝条使用分段胶囊接触体；原 Blender 模型中部分细枝穿过静止果实的位置留出了碰撞空隙。果实接触体为按果体尺寸计算的椭球。夹爪是尺寸可改的 OmniPicker 风格代理，URDF 末端法兰与其安装偏移为本工程设定。

## 布置与验证

选中的底座世界坐标是 **(0.15, −0.51, 0.46) m**。桌面高 0.46 m，宽 0.73 m、深 0.37 m。39 个底座位置用同一组 20 颗果实做逆运动学和分段硬碰撞检查，包含关节角限位、张开接近、夹持位置和退出路径。在几何得分最高的两个桌高进行物理对比后，选用 0.46 m 桌高。采摘验证从各果实对应的预抓取姿态开始。

- 工作站中的 10 个目标均在实际 MuJoCo 步进中完成双指夹持、低载荷时继续附着、脱离、搬运、松爪和下落。各单果动作中未检出超过 0.5 mm 的非目标硬碰撞。
- 连续采摘测试中，机械臂在同一次仿真内摘下了 **6 颗**，中途未重置。五段转场均通过硬碰撞检查，结束时其余 14 颗仍附着。
- Apple_001 轻拉阶段约 0.77 N，仍保持附着。正式摘取时在约 6.00 N 脱离。同样动作将阈值临时改为 80 N 时，实测峰值约 46.49 N，果实一直附着。
- Apple_001 的动作中，夹爪直接推开的五片叶在退出后回到初始位置，叶尖峰值位移约 1.88–75.70 mm。其他验证目标的叶片接触与恢复也记入日志。
- 浅青果 Apple_002 的叶片穿插修复使用可见叶片三角面与夹爪盒体做逐步几何检查。旧版两片叶穿入右夹指约 3.2–4.0 mm，修复后在 2 ms 仿真步、0.2 mm 容差下未检出夹爪穿插。记录见 `leaf_clearance.json`，可运行 `python validate_leaf_clearance.py --out my_leaf_clearance.json` 复核。

```bash
python demo.py --all --report my_validation.json
python demo.py --sequence Apple_001 Apple_005 Apple_002 Apple_004 Apple_003 Apple_006
```

## 文件和复现

| 文件 | 用途 |
| --- | --- |
| `scene.xml` | 完整配置，包含工作台、官方 RM75-B 几何、二指夹爪、灯光和相机。 |
| `tree.xml`、`assets/tree/` | 单独的树体 MJCF include 与网格、纹理，另附果体参数、叶片名单和可调果柄阈值。 |
| `assets/robot/` | 上游 RM75-B URDF、八个 STL 与 Apache 许可证。七轴参数、惯性和碰撞网格按同一 URDF 转入。 |
| `placement.json` | 桌位对比、选中的预抓取／退出关节序列以及连续采摘的绕行点。 |
| `validation.json`、`demo_trace.json` | 动态验证结果与默认浅青果 Apple_002 的逐样本测量。 |
| `overview.png`、`pick_demo.mp4` | 更新光照后的 MuJoCo 实际渲染和浅青果摘取视频。 |

`build_scene.py` 从随包 URDF 重建工作站，默认放到已验证桌位。`plan.py` 重新比较桌位。若需要重导 Blender 树体，可在本目录运行 `blender -b /path/to/apple_tree_green_variation.blend -P export_tree_blender.py`。`export_tree_blender.py` 调用 `bake_appearance.py` 在 Blender 中生成贴图和网格。用 Blender 5.1.1 导出，用 MuJoCo 3.12.0 验证。视频录制另外使用 Pillow 与 FFmpeg。

机械臂采用仓库的 RM75-B 分支，固定在提交 `cff49bb40f5ed0728505c03bff0e521a0dc21acd`。模拟阈值、夹垫摩擦、弹簧刚度和工作台尺寸均未用真机及实物标定。[RealMan RM75 模型目录](https://github.com/RealManRobot/rm_models/tree/cff49bb40f5ed0728505c03bff0e521a0dc21acd/RM75)
