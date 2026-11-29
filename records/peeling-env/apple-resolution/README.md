# 苹果局部削皮的粒距对照

在同一块苹果表面上比较 0.20 mm 和 0.10 mm 两档空间分辨率，每档运行一次。[双画面回放](comparison.mp4)上排放大刀口，下排用固定视野跟踪削片。每个画面跟踪初态离中央最近的一排材料点。离刀速度和体积统计使用三维试块中的全部材料点。

## 实测结果

| 测量 | 0.20 mm | 0.10 mm |
| --- | ---: | ---: |
| 从起刀到走刀终点的仿真时间 | 0.128 s | 0.128 s |
| 含抬刀和观察的仿真时间 | 0.220 s | 0.220 s |
| 完成整次运行的实际耗时（RTX 4070） | 6 分 17 秒 | 35 分 25 秒 |
| 初始表面覆盖 / 各列皮层点数 | 100%，1–2 层 | 100%，2–3 层 |
| 完全脱离的削片数 / 初态沿程跨度 | 1 片，4.20 mm | 1 片，4.30 mm |
| 削下的果肉体积 | 9.504 mm³ | 10.041 mm³ |
| 削片中的果肉体积分数 | 81.6% | 82.1% |
| 走刀段的平均合力 / 2 ms 平均后的峰值 | 2.49 N，4.73 N | 2.17 N，4.21 N |
| 走刀段刀具对材料的净做功 | 0.676 mJ | 0.616 mJ |
| 首个持续离刀区间起始采样时间 | 109.056 ms | 112.640 ms |
| 离刀质心速率 / 其中向上速度 | 0.450 m/s，0.418 m/s | 0.394 m/s，0.375 m/s |
| 粒心进入刀面的事件数 / 同时在刀内最多点数 | 161 次，24 个 | 4,485 次，740 个 |
| 保存帧中最大的粒心进入深度 | 0.032 mm | 0.202 mm |
| 最小局部体积比 | 0.660 | 0.681 |

对本次同一刀路，加密后削下的果肉体积增加约 5.7%，两档都削下了一片带肉的皮。三维切割力曲线的相对 L2 差异为 14.5%（以细档为分母）。细档观察到的粒心穿入深度已接近 0.2185 mm 的果皮厚度。力和离刀速度的物理准确度仍待验证。每档各切一刀，只覆盖这块局部试块和这一种入刀。[测量结果](metrics.json) · [粗档的两个时刻](coarse-preview.png)

两组在 0.220 s 内都执行了 1,100,000 个物理子步，其中走刀占 640,000 个。两次运行串行使用同一张 RTX 4070。实际耗时按各自求解器日志从创建到最后输出计，包括初始化、诊断和保存，不含事后制作对照图和视频。作为参照，旧苹果 28 mm 刀路的走刀段为 0.560 s，加上撤刀和观察共 0.824 s，归档日志历时约 40 分 25 秒。

## 试块与刀路

- 使用同一苹果资产的外表面，取宽 2.4 mm、长 6.0 mm 的局部试块。两组共用间隔 0.10 mm 的表面高度图，沿局部表面法线近似厚度标记表层。初始果皮厚 0.2185 mm。
- 两组沿用苹果组织参数。果皮弹性模量 11.6 MPa，密度 850 kg/m³。果肉弹性模量 4.3 MPa，密度 852.7 kg/m³。刀面静、滑动摩擦系数均为 0.03，等效切割阻力为 80 J/m²。组织参数来源见[材料记录](../material-baseline.md)。
- 从原先 28 mm 参考刀路上截取入刀的 6.4 mm。刀刃沿试块长轴以 50 mm/s 前进，同时按表面轮廓逐渐切入，名义深度为 1.6 mm，刀姿相对表面坡度偏转 18°。刀从试块的自由端切出，总走刀时间为 128 ms。随后上提 4 mm，用时 80 ms，停刀观察 12 ms。试块底部固定，侧面和两端自由。
- 材料点分别在两种间距的体素中心布置。背景网格同步由 0.34 mm 加密至 0.17 mm，接触检测半径由 0.10 mm 降至 0.05 mm。刀刃判定区域中依赖网格宽度的长度也随之缩小。两组共用 200 ns 的积分步长、同一组刀位姿和 0.256 ms 的连通性刷新间隔。共同步长低于两档的稳定步长估计。

## 指标口径

- [切割力曲线](force.png)和[分箱数据](force.csv)仅覆盖走刀段。每 2 ms 累加刀具所受的三维反作用冲量，再除以 2 ms。合力峰值是这些平均向量中的最大模长，含入刀前的走刀段计入全程平均。沿长轴走刀的方向为 −Z。
- 削片按未切断的材料连接识别，含固定底部的块作为果身。带肉量等于所有已脱离果肉点在初态的代表体积之和，各点体积为粒距的三次方。
- 按材料点数选择最大的含皮脱离块。先确认它和其余块之间的连接都已断开，再检查整个块与刀面和其他材料的间隙。至少连续 1 ms 的保存帧都无几何接触，取第一帧记录的质量加权质心速度。每 0.512 ms 保存一帧，阶段交界另存一帧。该速度是采样估计。
- 每个积分步检查局部体积比和接触缓冲，记录粒心朝刀内穿过刀面的事件。重复进入会重复计数。另用保存帧计算观测到的粒心最大进入深度，全程两帧之间可能有更深的瞬态进入。

## 粒子规模与已有工作

| 对照 | 模拟对象 | 材料点数 |
| --- | --- | ---: |
| 本项目，0.20 / 0.10 mm | 同一苹果 2.4 × 6.0 mm 局部表面及其下方果肉 | 8,848 / 70,813 |
| 本项目，原 50 mm/s 视频 | 原尺寸局部试块，粒距 0.62 mm | 苹果 91,083，黄瓜 58,260，牛油果 79,083 |
| BladeMaster 表 I | 刀尖划刻、连续切片、重力切割等演示 | 3,584–8,960 |
| BladeMaster 图 10 | 多刀扩展性测试 | 约 9,000、18,000、36,000、72,000 |
| CulinaryCut 开源回放 | 整颗苹果锯切 | 75,403 |
| RoboNinja 开源环境 | 围绕硬核放置软组织 | 初始候选 42,000，按硬核形状剔除重叠点 |

BladeMaster 的香蕉力曲线另用 20 组同分辨率采样和一组 64 倍粒子数的加密对照。CulinaryCut 的苹果配置使用 2 mm 名义粒距和一组材料弹性参数。上述 75,403 是其苹果锯切首帧 PLY 文件头的点数，作者的导出函数逐个写出材料点的位置。[BladeMaster 表 I、图 9 和图 10](https://arxiv.org/pdf/2609.27342#page=7) · [CulinaryCut 苹果配置](https://github.com/Chayoso/EEF-Cutting-Simulation/blob/c18304aa83744da0021472c0a63430005a4fc28c/configs/apple.yaml#L17-L27) · [苹果首帧](https://raw.githubusercontent.com/Chayoso/EEF-Cutting-Simulation/c18304aa83744da0021472c0a63430005a4fc28c/exports_apple_saw_cut/frame_000000.ply) · [导出代码](https://github.com/Chayoso/EEF-Cutting-Simulation/blob/c18304aa83744da0021472c0a63430005a4fc28c/io_utils/output_manager.py#L54-L69)

RoboNinja 的 42,000 由作者环境配置推算。软组织初始长方体体积为 0.20 × 0.175 × 0.15 个仿真长度单位的立方，乘以每单位体积 8,000,000 个点得到候选数。实际参与动力学的点数随硬核改变。[环境配置](https://github.com/real-stanford/roboninja/blob/0d90994d1a23d5f595b53f83ba0abff3643bd848/roboninja/env/tc_env.py#L18-L66) · [采样和剔除逻辑](https://github.com/real-stanford/roboninja/blob/0d90994d1a23d5f595b53f83ba0abff3643bd848/cut_simulation/engine/bodies/bodies.py)

保持原苹果试块尺寸，全域 0.20、0.10 mm 分别需要 2,531,504 和 20,404,048 个材料点。这两个数字来自初态采样计数。本次完整动力学比较使用表中第一行的小试块。[原试块的采样记录](../apple-initial-skin/summary.json)

## 运行命令

从项目根目录运行，给每次新试验使用空目录。

```bash
./python.sh scripts/peeling/apple_resolution.py 0.20 outputs/peeling/apple-resolution/020
./python.sh scripts/peeling/apple_resolution.py 0.10 outputs/peeling/apple-resolution/010
python scripts/peeling/apple_resolution_report.py outputs/peeling/apple-resolution records/peeling-env/apple-resolution
python scripts/peeling/apple_resolution_movie.py outputs/peeling/apple-resolution records/peeling-env/apple-resolution/comparison.mp4
```

分析使用 NumPy、SciPy、Matplotlib 和 Warp。视频使用 Pillow、SciPy、Noto Sans CJK 字体和 FFmpeg。原始位置与速度分别保存在每档输出目录的 `positions.npy` 和 `velocities.npy`。对应时刻、刀位和材料连接在 `motion.npz`，逐步冲量、做功和体积检查在 `trace.npz`。
