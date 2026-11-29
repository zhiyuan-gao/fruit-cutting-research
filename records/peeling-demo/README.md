# 黄瓜单刀削皮实验

[阶段一的苹果、牛油果与黄瓜削皮对照](stage-one.md)

[近景与纵剖面对照视频](peeling.mp4) · Isaac Sim 时间采样回放（本地生成文件 `records/peeling-demo/peeling.usdc`） · [逐刀结果](results.json) · [网格传力检查](transfer.json) · [验收](acceptance.json) · [力与力矩](wrench.csv)

三个工况从同一根黄瓜的同一块未切表面开始。视频约第 0、6、12 秒依次进入空走、浅削和深削。回放共 252 帧，三组各占 84 帧。Isaac Sim 中选择 CloseupCamera 看整体动作，选择 SectionCamera 看穿过刀路中心的纵剖面。截面按粒子当前坐标取样，皮条横向移动时可能离开截面。视频放慢了动作；精确的仿真时间保存在 USD 的 `peeling:timeSeconds` 和 CSV 中。

## 方法和参数

- 从样本 `examples/cucumber/2026_0000/fruit.usdz` 的上表面三角形取一块约 4 厘米的弯曲表层，距固定采样原点 11.5 mm 处截取并夹持底部。在 0.62 mm 的笛卡尔点阵上按局部表面法向深度近似划分 2.3 mm 的皮层和下面的果肉，共 58,260 个物质点。两种组织沿用该样本的密度、杨氏模量和泊松比。皮的杨氏模量为 11.63 MPa，肉为 1.64 MPa。
- 沿瓜的长轴设置 20 个表面路径点。刀尖沿 28 mm 的路径运动，包含进入和退出表面的过渡段，随后抬刀 13 mm 并观察 4 ms。空走高于表面 3.0 mm，浅削和深削在路径中段的指令深度分别为 1.5 和 3.8 mm。三组使用同一刀具、夹持、重力和时间表。20 点与表面法向的规划思路来自论文，具体刀深、速度、俯仰角和夹持方式是本实验的设定。[How to Peel with a Knife，附录 F](https://arxiv.org/html/2603.03280v2#A6)
- 使用仓库里的三维参考网格 MPM、MUSL 更新、累计做功门槛和摩擦接触。网格间距 1.054 mm，时间步 2 µs，沿长轴速度 0.35 m/s，刀脊相对局部纵向切线抬高 7°，重力 9.81 m/s²。试块基线的等效切割阻力 80 J/m² 和刀面摩擦系数 0.03 均未用真实削皮数据标定。
- 相邻粒子之间的参考连接随材料一起移动。每个子步在刀具坐标系中检查注册刀刃与连接扫过的两个三角形是否相交，命中的连接永久断开。每至多 128 个子步检查一次材料是否已经分成不同连通块。分开后，给新块分配独立的参考网格节点，保留位置、速度和形变；相遇时仍可接触。这些是本仓库为曲面削皮加的实现。该图用六邻接来近似材料连通性，点距限制可辨别的最薄皮条。
- 长度按最大脱离块在初始长轴上的范围加一个粒子间距计算。厚度取该块各横向位置及各纵向位置上、沿高度计数的中位厚度。果肉占比按等体积粒子计算。每组所有粒子的连接均参与统计，视频中可见的粒子子集只用于截面显示。
- 在撤刀后的最终状态，对最大脱离块施加单位虚拟冲量，检查一次实际参考网格传递会有多少分给瓜身。这个数只测网格串力。数值稳定性另查所有子步的刀内粒子及形变梯度的最小行列式。行列式降到零代表局部体积压到零，降为负值代表数值翻转。

## 复现

使用已有 Isaac Sim 镜像、参考黄瓜样本和注册好的刀具。从仓库根目录执行下列命令。视频渲染使用装有 NumPy、SciPy、Pillow、Numba、Noto CJK 字体和 ffmpeg 的宿主环境。

```bash
for case in air shallow deep; do
  ./python.sh scripts/peeling/trial.py "$case" --material-profile asset-v1 --out outputs/peeling/thick
done
python scripts/peeling/report.py outputs/peeling/thick records/peeling-demo
./python.sh scripts/peeling/check_transfer.py outputs/peeling/thick records/peeling-demo
python scripts/peeling/acceptance.py records/peeling-demo
python scripts/peeling/movie.py outputs/peeling/thick records/peeling-demo/peeling.mp4
./python.sh scripts/peeling/export.py outputs/peeling/thick records/peeling-demo/peeling.usdc
./python.sh scripts/peeling/check_isaac.py records/peeling-demo/peeling.usdc
```

每个实测脱离块在主视图中有独立的 Piece 节点，可在 Isaac Sim 里单独选中。

回放是离线保存的形变和刀具位姿。仿真内核运行在 Warp 中，进入 Isaac Sim 后可以从不同角度拖动时间轴观察。CSV 的分量沿求解器坐标轴记录，X 为横切方向，Y 为表面向外，负 Z 为走刀方向；力为材料作用在刀上的反力，力矩参考点为刀具局部坐标 (0, 0, 40 mm)。每行的力与力矩按这一采样区间的冲量求平均。

## 单刀验收

| 刀路 | 最大脱离条长度 | 中位厚度 | 果肉体积占比 |
| --- | ---: | ---: | ---: |
| 空走 | 无脱离 | — | — |
| 浅削 | 17.36 mm | 0.62 mm | 0% |
| 深削 | 19.84 mm | 2.48 mm | 13.36% |

三组全程均未检测到刀内粒子或局部体积翻转。深削还脱落了一个单粒子小块；表中按最大的连续皮条统计。撤刀后的一次虚拟冲量检查中，瓜身从两条主皮条收到的网格冲量均为零。浅削的中位厚度只有一层粒子，真实薄皮的弯曲刚度、回弹幅度和受力还需更细的采样与实物数据检验。

初试把夹持底面设在采样原点下方 8 mm。深削在 16.61 ms 首次出现局部体积翻转，另一次短程回查将最早的一批异常定位在原始表面下约 7.8 mm 的果肉。增厚到 11.5 mm 后，完整深削的最小体积比提高到 0.231。[夹持深度对照](fixture-depth.json)

整瓜的长刀路另按实际外形拟合了三条 210 mm 的轨迹，各含 20 个表面路点。原来的刀刃工作位置在中央路径的 201 个检查姿态中有 18 个发生刀柄碰瓜；改用同一刀刃上距原工作位置 60 mm 的刃段并重新注册刀尖后，三个路径的检查姿态均有刀柄间隙。这组结果只涉及轨迹和刀柄几何。[整瓜长刀路与刀柄间隙](whole-path.json)

## 连续走刀的检查方法

两刀实验把刀刃接触的活动区域嵌在完整瓜形上，夹持区域静止。刀回到下一条路径时保留材料的位置、速度、形变、断开的连接和摩擦历史。两次切口各有独立的侧别记录；只要在其中任一条切口上位于对侧，两个速度场就不能直接交换动量。每个粒子的累计切割功保留到第二刀。该实现支持本实验的两刀。

在同一份外表面上分别检查刀具与夹持区、已脱离材料与夹持区。前者使用原始刀具的全部三角形，沿一对短刀路检查 707 个刀具姿态；后者用真实果体的外表面检查实测回放帧中的脱离粒子。两项检查都独立于动态区域内部的刀具接触检查。[刀姿对照](tool-clearance-study.json)

[两刀诊断视频](serial.mp4) · 整瓜诊断回放（本地生成文件 `records/peeling-demo/serial.usdc`） · [两刀力与力矩](serial-24deg-wrench.csv) · [两刀验收结果](serial-acceptance.json)

短刀路相隔 9 mm，两刀中央工作点的指令深度均为 1.5 mm。计算中只有接触区域参与形变，其余瓜体保持夹持形状。24° 刀姿下，两刀分别新增了以 18.6 mm、22.32 mm 皮条为主的独立材料块，均未检测到粒子进入刀身。第二条含 17.39% 果肉，仿真时间 337.27 ms 首次出现局部材料翻转，最小体积比为 −0.371。两刀运行判为诊断结果，长刀路停留在几何验证阶段。[逐刀测量](serial-24deg.json) · [切后网格传力](serial-transfer.json) · [脱离粒子与夹持区](serial-held-particles.json)

第二刀移到侧面后，沿原始未削瓜面的几何回查显示，刀刃工作点最深约 1.51 mm，而同一刃段的其他位置最深约 3.92 mm。用第二刀开始时仍连在瓜身上的粒子重建表面，估计最深约 2.83 mm，仍超过名义皮厚 2.3 mm。该估计使用开刀前的表面，刀下的材料还会继续变形。下一项实验应同时测量整段刀刃的深度分布和翻转位置，保留这两刀作为对照。[刀刃深度回查](whole-edge-depth.json)

复现两刀诊断时，从仓库根目录依次运行下列命令。可在 Isaac Sim 中选 WholeCamera 看整瓜，选 CloseupCamera 查看两刀的局部材料。

```bash
./python.sh scripts/peeling/trial.py serial --material-profile asset-v1 --pitch 24 --out outputs/peeling/whole-serial
./python.sh scripts/peeling/fixture.py records/peeling-demo/whole-serial-clearance.json 24
python scripts/peeling/serial_report.py outputs/peeling/whole-serial/serial.npz records/peeling-demo/serial-24deg.json
./python.sh scripts/peeling/check_transfer.py outputs/peeling/whole-serial/serial.npz records/peeling-demo/serial-transfer.json
./python.sh scripts/peeling/check_held_particles.py outputs/peeling/whole-serial/serial.npz records/peeling-demo/serial-held-particles.json
./python.sh scripts/peeling/edge_depth.py outputs/peeling/whole-serial/serial.npz records/peeling-demo/whole-edge-depth.json
python scripts/peeling/acceptance.py records/peeling-demo --serial
python scripts/peeling/serial_movie.py outputs/peeling/whole-serial/serial.npz outputs/peeling/held-20mm.npz records/peeling-demo/serial.mp4
./python.sh scripts/peeling/export.py outputs/peeling/whole-serial records/peeling-demo/serial.usdc --serial
./python.sh scripts/peeling/check_isaac.py records/peeling-demo/serial.usdc
```
