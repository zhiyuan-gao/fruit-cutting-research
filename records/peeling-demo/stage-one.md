# 黄瓜、苹果与牛油果的单刀削皮演示

[苹果和牛油果浅削合辑](apple-avocado-shallow.mp4) · [苹果完整视频](apple/peeling.mp4) · [牛油果完整视频](avocado/peeling.mp4) · [黄瓜基线](README.md)

每组从未切过的样本开始。苹果和牛油果的完整视频依次播放空走、浅削、中间刀深和深削。中间画面是参与形变的局部材料，右图沿刀路中央取截面。左图将同一批动态粒子嵌回原始水果外形，其余果身固定。合辑中两种水果各占 6.25 秒。[苹果 1.2 mm 单刀](apple/light.mp4) · [牛油果 2.0 mm 单刀](avocado/shallow.mp4)

以下是 `asset-v1` 归档数据。当前削皮环境使用的文献基线见[物性依据与适用范围](../peeling-env/material-baseline.md)。

## 样本和设置

| 样本 | 名义皮厚 mm | 皮 / 肉密度 kg/m³ | 皮 / 肉杨氏模量 MPa | 皮 / 肉泊松比 | 浅削 / 深削指令 mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 黄瓜 | 2.3 | 1059.75 / 965.81 | 11.63 / 1.64 | 0.296 / 0.349 | 1.5 / 3.8 |
| 苹果 | 2.0 | 850 / 850 | 11.60 / 4.155 | 0.33 / 0.33 | 1.6 / 3.2 |
| 成熟牛油果 | 2.5 | 960 / 980 | 1.30 / 0.226 | 0.32 / 0.33 | 2.0 / 4.0 |

皮厚取自资产组织配置，重新采样时按到局部外表面的近似法向距离划分皮和肉。各组织密度、弹性模量及泊松比来自对应的 2026_0000 样本。它们是模型输入。苹果侧面和牛油果上表面的活动区域与苹果核、种子、梗及牛油果核的包围盒分开。苹果材料（本地生成文件 `examples/apple/2026_0000/sample.json`） · [苹果皮层](../../assets/tissues/apple.json) · 牛油果材料（本地生成文件 `examples/avocado/2026_0000/sample.json`） · [牛油果皮层](../../assets/tissues/avocado.json) · 黄瓜材料（本地生成文件 `examples/cucumber/2026_0000/sample.json`）

苹果和牛油果共用同一把刀和时间表。在局部表面取 20 个路径点，刀刃中央走 28 mm，速度 0.35 m/s，刀脊相对局部切线抬高 18°，撤刀高度 13 mm。空走高出表面 3 mm，浅削与深削分别取名义皮厚的 0.8 倍和 1.6 倍。指令深度是刃段中央的轨迹设置，皮条厚度由脱离的材料计算。第一轮深削出现数值异常后，各补跑一次中间刀深，苹果取 2.6 mm，牛油果取 3.0 mm，保留原深削结果。原黄瓜单刀对照采用 7° 刀姿。苹果与牛油果将工作点沿原刀刃移了 60 mm，并扩大活动区域，以便完整刀具绕开固定果身。每条路径检查 403 个刀姿，并用刀具顶点的最大运动量计算相邻检查点之间的间隙下界。[苹果整刀间隙](apple/clearance.json) · [牛油果整刀间隙](avocado/clearance.json)

三种水果的采样间距均为 0.62 mm，背景网格间距 1.054 mm，时间步 2 µs。等效切割阻力共用 80 J/m²，刀面摩擦系数共用 0.03。两项均沿用试块基线，尚待对应水果与刀具的实测数据标定。可用这些演示对照每种水果不同刀深的分离结果。跨水果的差异同时受几何、刀路、组织参数和粒子排布影响。

## 实际脱离与数值检查

厚度是最大脱离块在初始采样列中的中位厚度，果肉占比按该块中果肉粒子占总体积的比例计算。深削两组的主翻片仍连着果身，表中只把实际与果身断开的材料算作脱落。

| 工况 | 中央指令深度 mm | 实际脱离物 | 条中果肉占比 | 检查结果 |
| --- | ---: | --- | ---: | --- |
| 苹果 浅削 | 1.6 | 18.60 mm 长，1.24 mm 厚 | 0.0% | 最小 J = 0.465；局部体积均为正；检测到 1 次粒心穿入 |
| 苹果 中间 | 2.6 | 19.84 mm 长，1.86 mm 厚 | 12.2% | 最小 J = -0.088；出现局部翻转；检测到 24 次粒心穿入 |
| 苹果 深削 | 3.2 | 只脱离小碎块 | — | 最小 J = -0.064；出现局部翻转；检测到 29 次粒心穿入 |
| 牛油果 浅削 | 2 | 19.84 mm 长，1.24 mm 厚 | 0.0% | 最小 J = 0.355；局部体积均为正；未检测到粒心穿刀 |
| 牛油果 中间 | 3 | 20.46 mm 长，2.48 mm 厚 | 7.8% | 最小 J = -0.462；出现局部翻转；未检测到粒心穿刀 |
| 牛油果 深削 | 4 | 只脱离小碎块 | — | 最小 J = -0.660；出现局部翻转；未检测到粒心穿刀 |

1.6 mm 苹果和 2.0 mm 牛油果浅削所得皮条的中位厚度都是两层粒子。按脱离主皮条原来覆盖的采样列回查，苹果有 1,005 / 1,128 列在果身上仍有皮，牛油果有 903 / 962 列仍有皮。该检查使用初始位置索引。它描述皮条下方的残皮，不能直接换算成整果已削净面积。

局部体积比 J 是一个粒子所代表的材料单元的有向体积比。整体皮条弯曲、翻面都可以保持 J 为正。J 降至零时，这个单元沿至少一个方向被压扁；变成负值时，局部朝向在数值解中发生倒置。苹果 2.6 mm 在 77.07 ms 首次翻转，79.87 ms 才检测到主皮条分离。牛油果 3.0 mm 对应 75.30 ms 和 79.36 ms。因此，这两刀的带肉率仅供诊断。苹果 1.6 mm 的浅削全程 J 为正，但出现一个子步的粒心轻微进入刀体，最大深度约 0.00019 mm。它的主皮条撤刀后中位抬升约 113 mm，弹出幅度尚未验证。苹果 2.6 mm 有少量碎片进入固定果身的记录，深削中个别碎片还有异常大的位移。[体积比曲线](volume-ratio.png) · [苹果逐刀结果](apple/results.json) · [牛油果逐刀结果](avocado/results.json) · [苹果中间刀深的固定果身检查](apple/middle-body-check.json)

另用苹果做了 **1.2 mm 轻削**，得到长 18.6 mm、中位厚度 0.62 mm 的皮条，最小 J 为 0.680，全程无粒心穿刀。主皮条下方 918 个原始采样列中有 917 列仍留有皮。一个单粒子碎屑移动了 1.16 m，切后碎屑轨迹仍是数值异常。该刀与苹果其他工况只改变中央指令深度，复现时在 shallow 命令上加 `--depth-mm 1.2` 并指定单独的输出目录。[苹果轻削视频](apple/light.mp4) · [逐刀数据](apple/light-result.json) · [切后传力检查](apple/light-transfer.json)

力与力矩记录使用各自试块的求解器坐标轴，列名和单位见 CSV。四档工况分别使用各自的完整原始记录。两种水果的深削工况均未通过单刀数值验收。[苹果受力](apple/wrench.csv) · [牛油果受力](avocado/wrench.csv) · [苹果验收](apple/acceptance.json) · [牛油果验收](avocado/acceptance.json)

## 查看与复现

苹果 Isaac Sim 回放（本地生成文件 `records/peeling-demo/apple/peeling.usdc`） · 牛油果 Isaac Sim 回放（本地生成文件 `records/peeling-demo/avocado/peeling.usdc`）

在 Isaac Sim 中拖动时间轴，0–83 帧为空走，84–167 帧为浅削，168–251 帧为中间刀深，252–335 帧为深削。WholeCamera 显示整果，CloseupCamera 显示刀口，SectionCamera 显示截面。已脱离的粒子团有独立的 Piece 节点。视频使用慢动作播放，真实的仿真时间显示在画面中。

从仓库根目录运行。将 fruit 改为 avocado 即可复现牛油果。宿主机的 python 需提供 NumPy、SciPy、Numba 和 Pillow，视频编码调用 ffmpeg。

```bash
fruit=apple
run="outputs/peeling/stage-one/$fruit"
out="records/peeling-demo/$fruit"
mkdir -p "$run" "$out"
for case in air shallow middle deep; do
    ./python.sh scripts/peeling/trial.py "$case" --material-profile asset-v1 --fruit "$fruit" --out "$run"
done
./python.sh scripts/peeling/fruit_context.py "$fruit" "$run" "$out/clearance.json"
python scripts/peeling/report.py "$run" "$out"
./python.sh scripts/peeling/check_transfer.py "$run" "$out"
python scripts/peeling/acceptance.py "$out"
for case in shallow middle deep; do
    ./python.sh scripts/peeling/check_held_particles.py "$run/$case.npz" "$out/$case-body-check.json"
done
python scripts/peeling/movie.py "$run" "$out/peeling.mp4"
./python.sh scripts/peeling/export.py "$run" "$out/peeling.usdc"
./python.sh scripts/peeling/check_isaac.py "$out/peeling.usdc"
```
