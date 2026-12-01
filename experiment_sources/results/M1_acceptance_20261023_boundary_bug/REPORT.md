# Milestone 1 验收

完成 0/6 场；验收通过：False；工程错误：0。

真实 checkpoint 基线回归：False；CPU 存储压力：True；CPU 测试及来源绑定：True；两种模式均有实际替换：False。

逐场选帧因果重放、预算、阶段、近期窗口及内存上限检查见 acceptance.json。

这是工程验收，不是成功率评估。160 帧 ring 不保证任意长轨迹的精确近期窗口，近似会逐决策记录；位置编码按原帧索引生成，可超过4096。
