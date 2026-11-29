# 黄瓜皮与刀上表面的摩擦和回弹

黄瓜当前材料配置采用静摩擦 0.34、滑动摩擦 0.11。静摩擦的依据是碎黄瓜皮在金属板上开始滑动的倾角，滑动摩擦的依据是鲜切黄瓜在抛光食品级不锈钢上滑动。接触的组织面、含水状况、压力和速度都会影响实物测量。这两个数是本项目的初值。[静摩擦实验，表 3](https://doi.org/10.56407/bs.agrarian/4.2023.18) · [滑动摩擦实验，§2.2、§4.2](https://uacademic.info/download/file/0419U000906/dis.pdf) · [材料配置](../../configs/peeling-tests-v2.json)

## 接触模型

DiSECt 将刀面法向刚度、接触阻尼和切向摩擦分别参数化。Schwager 与 Pöschel 分析了线性弹簧与速度阻尼并联的碰撞模型，要求接触压力降到零时释放。我们把这一局部接触模型接到现有 TLMPM 的刀面推力上。DiSECt 的 FEM 接触阻尼系数和本项目的无量纲阻尼比是不同的参数。[DiSECt 表 A2](https://roboticsproceedings.org/rss17/p067.pdf) · [DiSECt 的刀面接触实现](https://github.com/NVlabs/DiSECt/blob/main/dflex/sim.py#L1109-L1135) · [Schwager 与 Pöschel，§3](https://arxiv.org/pdf/cond-mat/0701278)

设材料点质量为 `m`，子步为 `dt`，原刀面推力对应的弹簧刚度为 `k = m × normal_scale / dt²`。本项目增加阻尼比 `r`，阻尼系数为 `c = 2r√(km)`。仅当材料点的接触球碰到刀面时，在原预测法向冲量上加入 `−c × dt × v_n`，其中 `v_n` 是沿刀面外法线的相对速度。将总法向冲量的下限设为零，阻尼冲量的速度系数 `c × dt / m` 上限设为 1。摩擦与定向切割功继续按原顺序计算。分离后的自由运动由求解器积分。

默认 `r = 0`。`r = 1` 取自孤立线性振子的临界阻尼比，用来检验作用大小。黄瓜整片的实际回弹仍受材料变形和接触分布影响。诊断量 `blade_dashpot_predictor_work_J` 记录切割功门控前，增加阻尼引起的法向冲量变化乘以相对速度。用它确认局部阻尼有起作用，整刀耗能还需要独立做功收支。[接触内核](../../src/mpm_cutting/reference_cut.py) · [环境记录](../../src/peeling_env/physics.py)

## 单独验证刀上表面

同一块由 64 个材料点组成的自由黄瓜皮片，从水平刀上表面上方 1 mm 处由静止释放。三次成对复算中，关阻尼的质心回弹 0.427–0.490 mm，开阻尼回弹 0.025–0.026 mm。首次接触前的拟合加速度两组均为 9.811 m/s²。回弹取接触后至 40 ms 记录结束，任一次局部低点到随后高点的最大升高。这是仿真对照，真实黄瓜皮的回弹高度还需在同一刀面上测量。

斜面试验沿面和法向分开验收。35° 斜面上滑动 40 ms，无阻尼和有阻尼分别下滑 3.72 和 3.75 mm，理想库仑模型给出 3.79 mm。逐步倾斜至 10° 后再保持 40 ms，理想静摩擦应能支撑，实际分别下滑 0.64 和 0.66 mm，超出 0.1 mm 验收误差。直接在 10° 斜面上启动也会下滑约 0.5 mm。此失配在加入法向阻尼之前已经存在。测试保留静止断言，便于后续验证首次滑动角。[斜面及落片实验程序](../../scripts/peeling/check_blade_friction.py)

## 完整黄瓜浅削

同一种子 7，各跑一遍固定动作。已逐项核对初始粒子坐标、组织标签、材料常数、连边、摩擦系数、刀网格、各帧刀姿及时间完全相同。材料子步 1 µs，刀速 0.35 m/s。两组均完成 28 个动作，仿真至 121.143 ms。按质量追踪各自最大的脱离块，所有点均属于果皮。68.771 ms 起，归档采样中皮条与刀面和其余材料的间隙持续满足脱离判据。上升量从此时算到回放结束，向上速度取首个清空区间的平均值。[测量方法](../../scripts/peeling/strip_flight.py)

| 结果 | 关附加阻尼 | 开附加阻尼，r = 1 |
| --- | ---: | ---: |
| 主皮条粒子数 | 340 | 331 |
| 主皮条跨度 | 16.74 mm | 16.74 mm |
| 最后断键时刻 | 67.943 ms | 68.008 ms |
| 离刀初段向上速度 | 1.805 m/s | 2.002 m/s |
| 离刀后继续上升 | 81.48 mm | 91.76 mm |
| 离刀后拟合的向下加速度 | 9.795 m/s² | 9.793 m/s² |
| 子步峰值刀具反力 | 126.42 N | 126.94 N |
| 刀具对材料的带符号总功 | 0.1566 J | 0.1764 J |
| 最小局部体积比 | 0.605 | 0.608 |
| 粒心在刀内的累计粒子子步 | 0 | 0 |

可查看同一时刻的两张近景，或用同一高度刻度比较质心。[近景视频](cucumber-contact-damping/comparison.mp4) · [质心高度曲线](cucumber-contact-damping/height.png) · [无附加阻尼测量](cucumber-contact-damping/baseline/flight.json) · [有附加阻尼测量](cucumber-contact-damping/critical/flight.json)

从 65.96 到 67.37 ms，两组皮条质心已分别以约 0.37 和 0.48 m/s 向上运动。跨过最后断键的下一个帧间，两组分别升至 0.95 和 1.04 m/s。分离前后几个记录帧内发生了主要加速。其后的自由飞行与重力相符。每组仅一次整刀，切下来的粒子集合有差异。两次都飞出了数厘米，足以说明该局部阻尼在这个工况下未解决飞出，尚不能据此断言阻尼普遍加重飞出。

开阻尼时，所有刀面接触累加的预测器阻尼功读数为 2.36 J，明显高于刀具带符号总功。它使用施加冲量前的粒子速度，经过切割功门控与粒子到网格的传递后，实际动能变化还受内部应力和接触修正等影响。这个读数不能作为实际耗散能量。判定实物参数前，需核对断键前后的接触冲量、变形储能与实际动能变化。

## 复算

```bash
base=outputs/peeling/cucumber-contact-damping
./python.sh scripts/peeling/check_blade_friction.py rebound
./python.sh scripts/peeling/check_blade_friction.py inclines
for ratio in 0 1; do
  folder="$base/ratio-$ratio"
  ./python.sh scripts/peeling/run_env.py --speed 0.35 --fruit cucumber --seed 7 --randomize-start --blade-friction 0.34 0.11 --blade-damping-ratio "$ratio" --record-motion "$folder/motion.npz" --out "$folder"
  ./python.sh scripts/peeling/strip_flight.py "$folder/motion.npz"
done
```
