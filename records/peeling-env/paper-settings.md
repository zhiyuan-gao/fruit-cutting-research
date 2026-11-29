# 切割与削皮论文的参数怎么和我们的实验对照

物理子步回答“材料每隔多久更新一次”，控制周期回答“机器人每隔多久接收新指令”，输出间隔决定“最后保存了哪些时刻”。例如我们的黄瓜在 2 ms 的刀位记录之间推进 500 个 4 µs 的材料子步。下面分别列出论文原文、作者配置和本项目实测，时间单位统一为 1 ms = 1,000 µs。

## 材料与求解器

| 工作与工况 | 物理子步 | 材料、空间分辨率和适用范围 |
| --- | ---: | --- |
| BladeMaster，TLMPM 连续切片 | 1,000 µs | 7,922 个材料点，均质软块，弹性模量 20 kPa、泊松比 0.4、密度 1,200 kg/m³、屈服应力 2 kPa。四刀连续切片在 RTX 5090 上每模拟 1 秒用 0.56 秒，计时只覆盖物理循环。移动刀算例也是 7,922 点、1 ms。抬片与重力切割用 8,960 点、2 ms，刀尖刻痕用 3,584 点、2 ms。[§IV-B、表 I](https://arxiv.org/html/2609.27342v2#S4.SS4) |
| BladeMaster，实机香蕉竖切对照 | 原文未单列该试验的绝对子步和点数 | 香蕉组织用 0.4 MPa，切割能量 700 J/m²，锋利度 0.9。作者比较单次力曲线、同分辨率下 20 种粒子采样的平均，以及网格间距缩至四分之一、粒子数增至 64 倍的结果。图中后段还含刀碰到底部支撑的反力。[§IV-C、图 9](https://arxiv.org/html/2609.27342v2#S4.SS3) |
| CulinaryCut，作者的 Taichi MLS-MPM 食材配置 | 黄瓜、苹果、甜瓜 5 µs；香蕉、橙子、桃、草莓 10 µs | 黄瓜材料点间距 2 mm，背景网格约 4.17 mm，均质模量 1 MPa，刀面摩擦系数 0.03。求解器初始化还检查波速上限。作者按食材和几何采样，1,954 点是本项目按其配置裁出 28 mm 试验区后的实测值。[作者 YAML](https://github.com/Chayoso/EEF-Cutting-Simulation/tree/c18304aa83744da0021472c0a63430005a4fc28c/configs) · [步长实现](https://github.com/Chayoso/EEF-Cutting-Simulation/blob/c18304aa83744da0021472c0a63430005a4fc28c/mpmcore/sim.py#L167-L184) · [本地同刀路对照](paired-50/README.md) |
| DiSECt，苹果和土豆竖切 | 10 µs | 作者在四面体有限元切割实验中统一使用这个子步，并与实机力曲线比较。有限元的节点和单元数量与 MPM 材料点数口径不同。[论文 §V](https://www.roboticsproceedings.org/rss17/p067.pdf) |
| RoboNinja，带硬核的软材料切割 | 约 66.7 µs | 作者环境设置 quality = 2，按求解器公式 0.0002 / 2 / 1.5 秒计算。其模拟器的名义动作间隔另设为 2 ms。可借鉴刀具 SDF 接触、硬核约束及能耗记录。[环境配置](https://github.com/real-stanford/roboninja/blob/0d90994d1a23d5f595b53f83ba0abff3643bd848/roboninja/env/tc_env.py#L15-L31) · [求解器](https://github.com/real-stanford/roboninja/blob/0d90994d1a23d5f595b53f83ba0abff3643bd848/cut_simulation/engine/simulators/mpm_simulator.py#L19-L30) |
| GaussianFluent，作者的苹果和 Fruit Ninja 西瓜场景 | 苹果 20 µs，西瓜 100 µs | 苹果输出帧间隔 40 ms，西瓜 30 ms。两份配置给出材料断裂示例的数值设置，未提供黄瓜薄层削皮的刀力验证。[苹果 JSON](https://huggingface.co/hbpencil01/GaussianFluent/blob/bb5817eb88b1eff64e4271b445a22b9fc42c0925/config/apple_config.json) · [西瓜 JSON](https://huggingface.co/hbpencil01/GaussianFluent/blob/bb5817eb88b1eff64e4271b445a22b9fc42c0925/config/watermelon_config_fruitninja.json) |
| CRESSim-MPM，开源切割示例 | 2,000 µs | C++ 示例选择 GPU MLS-MPM，网格间距为 0.2 个场景单位。10,000 是分配容量，20 是求解迭代设置。论文另展示用 PB-MPM 的手术刀任务，该图没有给出这里的 MLS-MPM 示例步长。[作者示例](https://github.com/yafei-ou/CRESSim-MPM/blob/09aa5009b8580351f516b6df7660e87821fc5eb6/examples/example_cutting/main.cpp#L50-L59) · [论文 §VI](https://www.ece.ualberta.ca/~tbs/pmwiki/pdf/Ou-IROS-2025a.pdf) |

## 实机削皮的控制与采样

《How to Peel with a Knife》用 Kinova Gen3、专用持刀末端、两台腕部 RealSense D405 和 ATI Mini45 六轴力传感器。策略以 10 Hz 下发相对末端位姿指令，示范轨迹也以 10 Hz 记录；底层关节阻抗与测力各为 500 Hz。每个策略步读取最新的力样本。厚度优劣每秒标两次，连续性等整体质量按整条轨迹评分。该研究采集的是真实削皮示范，因此没有 MPM 材料子步。[论文 §3.1–3.3、附录 B–C](https://arxiv.org/html/2603.03280v2#S3.SS1)

本项目的 Franka 使用一台固定相机和一台腕部 RGB-D，策略接口以 10 Hz 下发进给、压入与俯仰增量。当前阻抗控制默认 1 kHz，刀与材料以 500 Hz 交换位姿和反力。仿真可分别记录七关节指令力矩、反馈力矩与腕部六维力真值。规定刀路的 MPM 实验可以单独执行；只有实际机器人回合才有对应的关节力矩。[控制与传感设置](franka/README.md) · [双视角相机样帧](franka/whole-ik-peel/rgbd-frame.npz) · [机器人时序样例](franka/three-axis-contact/telemetry.npz)

## 如何判断减少材料点后是否还能用于采集

本项目 60 mm 黄瓜样本使用 2 mm 粒距、2.108 mm 网格、4 µs 子步，共 4,282 点。归档回合在 RTX 4070 上用 115.81 s 走完，得到 46 mm 独立带肉皮；计时含启动和写盘。1 mm、32,846 点的同刀路汇总传递组用 217.25 s，得到 49 mm 皮。两者在策略频率下的刀口附近表面顶点偏差中位数为 0.36 mm，100 ms 平均三维力向量的差值均方根为 10.77 N。几何接近并不能证明力已经足以代替真机测量。[样本与字段](franka/resolution-material-probe/full-60mm-2mm-4us/README.md) · [完整比较](franka/speed-study.md)

整瓜 299.46 mm 路线在 2 mm 采样下有 23,104 点。已计时的前 0.55 s 对应 RTX 4070 上约 21–22 分钟的整程材料时间外推。整瓜终点、长皮结果和本项目在 RTX 5090 上的耗时均待测。[逐区间计时与估算条件](franka/speed-study.md#整瓜-2-mm-采样与换卡估算)
