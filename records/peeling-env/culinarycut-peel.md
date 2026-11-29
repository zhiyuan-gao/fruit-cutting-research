# 黄瓜浅削的整数子步和 CulinaryCut 对照

取黄瓜第 2 个归档回合的起点，保持固定残差动作。刀速 0.35 m/s，行程 28 mm，名义深度 1.5 mm。横向偏移 0.150 mm，刀向上偏移 0.318 mm，刀角在名义 7° 上增加 1.103°。记录进刀、撤刀和短暂停留，共约 121.14 ms。三组使用同一把刀、同一黄瓜外形、同一路径函数。[起点与动作](episodes-v1/cucumber/2/result.json)

## 同一刀路在本地模型中的飞行

跟踪最终最大脱落块的质量加权中心。每个记录时刻检查所有皮条粒子到刀面、其余水果粒子的间隙，按从最后一个持续清空间隙的采样区间直到回放末尾统计。“离开后上升”从该段首帧计，竖直速度取前两个清空间隙的记录时刻的位置差分。

| 本地实际步长 | 主皮条粒子数 | 最后断键 ms | 脱离刀与水果后首个帧间向上速度 m/s | 离开后上升 mm | 相对起点最高 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.7807 µs | 319 | 40.08 | 0.94 | 44.52 | 48.44 |
| 1 µs | 358 | 67.93 | 2.37 | 111.13 | 116.37 |

两条主皮条均完全由果皮粒子组成。两次运行均跑完 28 段并撤刀，粒心入刀次数均为零。取整后本次仍有明显飞离。两个步长的断键时刻和脱落粒子集合不同，各一回合无法给出步长与起飞速度的单调关系。[轨迹测量实现](../../scripts/peeling/strip_flight.py)

## 作者求解器中的浅削

复用 CulinaryCut 公开的 P2G 和 G2P 内核、刀面接触、黄瓜材料与数值设置。使用现有六自由度刀具边界读入本项目的削皮刀路，固定局部黄瓜试块的底层，关闭砧板和原先的往复锯切调度。作者的动刀阶段标记在前进过程中随刀刃的竖直速度决定。工作属于本项目的适配试验。作者公开的黄瓜配置是整果锯切。[公开黄瓜配置](https://github.com/Chayoso/EEF-Cutting-Simulation/blob/c18304aa83744da0021472c0a63430005a4fc28c/configs/cucumber.yaml) · [刀路适配与数值实验](../../scripts/peeling/culinarycut_peel.py)

作者配置采用 5 µs 子步、4.167 mm 网格、2 mm 材料点间距，整个试块采用 1 MPa 的均质材料。按解剖位置标出 600 个外层粒子，只用于测量。最终保存的一回合中，24,229 个子步里有 18,198 步记录到刀与材料网格的接触。外层任何粒子相对自己起点的最大上升为 **0.54 mm**，从此前最低位置算起的最大反弹为 **1.08 mm**。在 487 个采样时刻，以 2.5 mm 为相邻点距离上限，最初相邻的材料点始终能连成一块。这个几何检查不能识别两张仍彼此贴靠的裂面。作者配置关闭了刚度下降，末态最大损伤变量为零。此结果支持“未观察到独立皮条飞出”。

## 已经完全脱离后还会飞多远

在同一作者求解器里，将 27 个材料点排成一层，远离刀具和支撑面，给整层相同的初始向上速度 2.51 m/s。这个值来自旧黄瓜视频中主皮条的最高帧间竖直速度，作为统一的对照输入。50 µs 后质心速度降到 **0.043 m/s**，1 ms 内只升高 **0.025 mm**。同样初速度的物体只受重力时，1 ms 内应升高 **2.505 mm**。[旧视频轨迹测量](launch-audit/README.md)

均匀平移时，源码在网格和粒子上逐步乘以剩余速度比例。黄瓜设置下三项合计约为 0.85 × 0.80 × 0.98 = 0.6664，额外受力和接触会改变实际速度。该衰减同样作用于已离刀的材料。作者还把刀内粒子沿表面法线移出，并按相对接近速度计算碰撞响应。因此，把我们的时间步改成整数、在我们的模型中移植全局衰减、采用作者整套求解器，三者对飞行的影响不同。[网格与粒子速度更新](https://github.com/Chayoso/EEF-Cutting-Simulation/blob/c18304aa83744da0021472c0a63430005a4fc28c/mpmcore/sim.py#L763-L945)

## 复算

```bash
base=outputs/peeling/cucumber-integer-step
./python.sh scripts/peeling/culinarycut_peel.py --speed 0.35 --out "$base/culinarycut"
./python.sh scripts/peeling/run_env.py --speed 0.35 --fruit cucumber --seed 7 --randomize-start --blade-friction 0.03 0.03 --record-motion "$base/1us/motion.npz" --out "$base/1us"
./python.sh scripts/peeling/run_env.py --speed 0.35 --fruit cucumber --seed 7 --randomize-start --blade-friction 0.03 0.03 --dt 5e-6 --record-motion "$base/cfl/motion.npz" --out "$base/cfl"
./python.sh scripts/peeling/strip_flight.py "$base/1us/motion.npz"
```

最后一条命令使用回放内保存的粒子连接。已有的早期回放可另加 `--topology outputs/peeling/thick/shallow.npz`，本实验已逐项核对其 168,195 条连接和初始粒子坐标。我们自己的 `--dt 5e-6` 测试经 CFL 限制后实际采用 1.7807 µs。新默认在同一网格上采用 1 µs。两组均按物理步长缩放接触系数以维持同一静态接触刚度。
