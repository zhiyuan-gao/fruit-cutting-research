# 黄瓜 50 mm/s 同刀路 MPM 对照

从同一个黄瓜 USD 的中央表面出发，两套求解器使用同一把刀的几何和注册点。夹持试块底层，刀沿长轴行进 28 mm，名义深度 1.5 mm，刀脊抬起 7°，随后以 50 mm/s 上撤 13 mm，再停留 4 ms。走刀期间每 100 ms 的刀姿修正均为零。走刀 0.560 s，全过程约 0.824 s。两次运行独占同一张 RTX 4070，分别限时 600 s。墙钟包括启动、初始化、必要采样及结果写出，离线做图和视频另计。

| 设置 | CulinaryCut 作者黄瓜配置 | 当前三维 TLMPM 的 4 µs 候选配置 |
|---|---|---|
| 水果采样 | 2 mm 粒距，均质材料 1 MPa | 0.62 mm 粒距，果皮 12 MPa、果肉 1.5 MPa |
| MPM 网格与物理步长 | 4.167 mm，5 µs | 2.108 mm，4 µs |
| 刀面摩擦与材料运动 | 沿用作者摩擦 0.03、速度衰减、弹塑性和损伤开关 | 静摩擦 0.34、动摩擦 0.11，累计功切割阻力和永久断键 |
| 刀上反力 | 对作者的网格刀具接触冲量取反，包含刀刃和刀身 | 对求解器施加于材料的刀具接触冲量取反 |
| 皮条判定 | 检查最初相邻的材料点是否拉开成独立块 | 检查刀刃切断连接后是否形成独立块，另算同一几何指标 |

两边都从原水果几何重新采样，皮层颜色用于追踪原来的外层位置。背景网格、材料点分布及受约束的底层网格节点会因分辨率而异。CulinaryCut 保留作者原来的密集背景网格，将刀的自动锯切调度替换成规定刀姿，并关闭砧板。它的公开力通道记录网格碰撞，粒子直接移出刀面的位移修正不折算成力。几何判定用 1.25 倍各自粒距为上限保留初始近邻，两面仍贴在一起时，该方法不能判定内部是否已断。两边每 5 ms 对冲量作时间平均，每约 20 ms 保存材料点位置。[CulinaryCut 固定版本](https://github.com/Chayoso/EEF-Cutting-Simulation/tree/c18304aa83744da0021472c0a63430005a4fc28c) · [刀路及本地切口处理](../../../src/peeling_env/physics.py)

## 实测结果

[两边同步慢放](replay.mp4) · [刀上反力曲线](force.png) · [各方向的力与时间窗口](force.csv) · [运行参数与结果](summary.json)

两组各运行一次。核对了 166 个时刻的刀刃位置和旋转，最大位置差小于 0.000001 mm，方向差小于 0.000001°。下表的平均力取前进 0.560 s 内三维刀具反力的时间平均，再求向量模长，包含开始和结束时的空载区间。

| 实测项 | CulinaryCut | TLMPM，4 µs |
|---|---:|---:|
| 材料点数 | 1,954 | 58,260 |
| 28 mm 前进段计算耗时 | 32.50 s | 239.34 s |
| 端到端耗时，含撤刀、停留与保存 | 51.88 s | 356.26 s |
| 前进段平均力 | 0.077 N | 53.16 N |
| 前进段最大 5 ms 平均力模长 | 0.88 N | 90.22 N |
| 目标带中脱离的最大连续部分 | 未观察到独立皮条 | 4.96 × 4.96 mm，55 个果皮点 |

CulinaryCut 在 164,800 个子步中有 127,900 步记录到刀与材料的网格接触，初始外层粒子的最高上升约 0.34 mm。所有采样时刻，初始近邻都能连成一个整体。按照作者黄瓜配置，末态损伤最大值为零。

TLMPM 最终分成 58,204、55 和 1 个点的三块。在目标带内总共削去 2.58% 果皮。55 点的薄片中位厚度为 0.62 mm，没有带下果肉。另外的单点碎屑到观察结束时位移达到 5.34 m。全程体积比为正，最小 0.73，粒心进入刀面的记录为零，但碎屑的运动已明显失真。

同一条 50 mm/s 刀路下，已有的细网格 TLMPM 归档使用 1.054 mm 网格、1 µs 子步和 58,260 个材料点，主皮条长 17.36 mm（277 个果皮点），去除目标带 13.74% 的果皮，走刀平均力为 49.08 N。该归档没有端到端计时。4 µs 候选配置同时改了网格和时间步，仅凭这组对照无法把皮条缩短归因于其中之一。[细网格结果](../feed-50/cucumber/result.json) · [细网格回放](../feed-50/cucumber/episode.mp4)

两套配置的计算时间相差约 6.9 倍，材料分辨率、接触模型和测力口径也都不同。各组都没有本刀路的实机测力作为校准。10 分钟预算的长回合要求连续走 352 mm，这里的 28 mm 短段只能评价局部走刀效果和开销。

## CulinaryCut 的刀深对照

旧视频在中央走刀位置的刃点比初始黄瓜几何表面低 1.51 mm，却比该处最上排 2 mm 间距的材料点中心高 0.12 mm。同一时刻右图 TLMPM 的刀刃等高，该处初始有两排更密的粒子中心位于刀刃上方。材料点各代表一定体积，刀具与材料仍可发生接触。为检验这组浅削结果，复用了原来的 1.5 mm 运行，并在同一份 CulinaryCut 黄瓜试块上只改指令刀深，各跑一次 3.8 和 6.0 mm。三组均保留 5 µs 子步、50 mm/s 轴向进给、相同的刀具旋转和抬刀动作。[走到中点的纵剖图](depth/center.png) · [从进刀到撤刀的同步回放](depth/depth.mp4) · [逐组数据](depth/depth.json)

| 名义深度 | 中点刀刃上方的初始粒子层数 | 走刀结束时，目标带内最大脱离片沿走刀方向的长度 | 撤刀后同一指标 | 撤刀后全部脱离点 |
|---|---:|---:|---:|---|
| 1.5 mm | 0 | 无 | 无 | 0 |
| 3.8 mm | 2 | 10 mm | 4 mm | 61 个外层点 |
| 6.0 mm | 3 | 16 mm | 10 mm | 114 个外层点、28 个内部点 |

长度按各组脱离粒子在初始走刀方向上的跨度加一个粒距计算。加深时，前进段已出现离开瓜身的材料，撤刀过程又将它们拉成较小的粒子组。结束时，3.8 和 6.0 mm 两组中，脱离粒子中心到瓜身粒子中心的最小距离分别为 15.31 和 10.35 mm。三组末态损伤变量均为零；这里测到的是粒子在空间里拉开。外层和内部按初始解剖位置标记，本模型使用均质材料。三档离散试验没有测出连续削皮的最小深度。

## 6.0 mm 刀深的受力对照

三组均使用同一条 50 mm/s 的 28 mm 前进轨迹。前 100 ms 的刀刃位置差小于 0.00003 mm。平均值先按时间平均三维力向量，再取模长，含进刀前的空载时间。峰值取每 5 ms 平均力向量的最大模长。表中前 75 ms 对应向前走 3.75 mm，各组的时间端点完全一致。[完整曲线与前段放大图](depth/force-6mm.png) · [逐窗力分量](depth/force-6mm.csv) · [测力与数值诊断](depth/force-6mm.json)

| 时间段 | CulinaryCut，5 µs | TLMPM，4 µs | TLMPM，3 µs |
|---|---:|---:|---:|
| 前 75 ms 平均反力 | 0.63 N | 18.15 N | 18.17 N |
| 前 75 ms 平均反力的竖直分量 | 0.61 N | 18.11 N | 18.12 N |
| 前 75 ms 最大 5 ms 平均力 | 4.01 N | 101.94 N | 101.95 N |
| 完整前进段平均反力 | 1.32 N | 提前停止 | 提前停止 |
| 完整前进段最大 5 ms 平均力 | 9.94 N | 提前停止 | 提前停止 |

CulinaryCut 的前进段包含 112 个力窗口，各窗口模长的时间均值为 1.98 N，5 µs 单步最高值为 43.36 N。TLMPM 首次出现材料局部体积翻转的时间为 105.512 ms（4 µs）和 104.517 ms（3 µs），分别前进了 5.28 和 5.23 mm。3 µs 组首次记录到粒子进入刀内的时间为 79.542 ms。曲线仅绘制到首次体积翻转之前的最后一个完整窗口。

按初始化体积及密度求和，CulinaryCut 的黄瓜试块约 15.32 g，TLMPM 约 13.74 g。后者粒子数约为前者 30 倍，每点对应更小的材料体积。

### 分别改变材料点数和弹性模量

复用两组原配置的前 75 ms，各加跑一组相同刀姿的短程对照。CulinaryCut 将每个初始 2 mm 立方体均分为八个 1 mm 立方体，保留总体积、总质量、每组子粒子的质心、背景网格、夹持高度和步长。TLMPM 使用原来的 4 µs 步长与粒子初始位置，仅将皮、肉的弹性模量统一设为 1 MPa，保留各组织的密度和泊松比。每组各运行一次。[对照数据](depth/force-6mm-controls.json)

| 求解器与改动 | 材料点数 | 前 75 ms 平均反力 | 最大 5 ms 平均力 |
|---|---:|---:|---:|
| CulinaryCut 原配置 | 1,954 | 0.632 N | 4.01 N |
| CulinaryCut 细分每个粒子 | 15,632 | 0.660 N | 3.87 N |
| TLMPM 原配置，皮 12 MPa、肉 1.5 MPa | 58,260 | 18.15 N | 101.94 N |
| TLMPM 两层均使用 1 MPa | 58,260 | 6.74 N | 41.02 N |

在这段进刀中，CulinaryCut 增加八倍粒子使平均反力上升约 4.5%，TLMPM 降低弹性模量使平均反力下降约 63%。测力通道、刀面接触、摩擦、速度衰减及分离算法的影响尚未逐项测量。

## 复现

在仓库根目录分别运行以下命令。结果目录分开，两个 GPU 算例依次运行。生成报告时使用带 NumPy、SciPy、Pillow、Numba 和 Matplotlib 的 Python，以及 ffmpeg。并排回放使用已有的黄瓜 50 mm/s 归档中的刀具网格。

```bash
runs=outputs/peeling/paired-50
./python.sh scripts/peeling/mpm_budget_probe.py --setting coarser-grid --step-us 4 --full-stroke --wall-limit-s 600 --out "$runs/tlmpm"
./python.sh scripts/peeling/culinarycut_peel.py --compare-nominal --speed 0.05 --wall-limit-s 600 --out "$runs/culinarycut"
python scripts/peeling/paired_report.py "$runs" records/peeling-env/paired-50

depth_runs=outputs/peeling/culinarycut-depth-50
for depth in 3.8 6.0; do
    ./python.sh scripts/peeling/culinarycut_peel.py --compare-nominal --speed 0.05 --depth-mm "$depth" --out "$depth_runs/$depth"
done
python scripts/peeling/culinarycut_depth_report.py "$runs/culinarycut" "$depth_runs" records/peeling-env/paired-50/depth
./python.sh scripts/peeling/mpm_budget_probe.py --setting coarser-grid --step-us 4 --depth-mm 6 --full-stroke --forward-only --wall-limit-s 600 --out "$depth_runs/tlmpm-6.0"
./python.sh scripts/peeling/mpm_budget_probe.py --setting coarser-grid --step-us 3 --depth-mm 6 --full-stroke --forward-only --wall-limit-s 600 --out "$depth_runs/tlmpm-6.0-3us"
./python.sh scripts/peeling/culinarycut_peel.py --compare-nominal --speed 0.05 --depth-mm 6 --subdivide-particles --forward-prefix-ms 75 --wall-limit-s 150 --out "$depth_runs/native-6.0-split"
./python.sh scripts/peeling/mpm_budget_probe.py --setting coarser-grid --step-us 4 --depth-mm 6 --full-stroke --forward-only --forward-prefix-ms 75 --uniform-e-mpa 1 --wall-limit-s 150 --out "$depth_runs/tlmpm-6.0-e1"
```
