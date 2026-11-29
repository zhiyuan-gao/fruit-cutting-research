# 60 mm 黄瓜刀路的 MPM 提速对照

同一根固定黄瓜，使用预先保存的 643 个刀位。每条完整刀路对应 1.284 s 仿真时间，粒距 1 mm、背景网格 2.108 mm、物理子步 4 µs。材料、摩擦、固定夹具和刀具保持一致。在同一张 RTX 4070 上依次执行，每次给 600 s 墙钟预算，计入启动和保存，单独导出的录像不计入。每条轨迹均使用全局材料点编号及同一张材料连接图判断最后是否形成独立带肉皮条。[刀位](preplanned/60mm/plan.npz)

## 两个试验开关

- `--window-halfwidth-mm 18`。以刀刃为中心，沿瓜轴前后各 18 mm 使用完整 MPM。在区域外，保留刀具包围盒及余量内的材料、已扫过区域上层 9.5 mm、断开连接的端点、已分离的块和仍在明显变形或运动的点。刀具移动或转动折合约 1 mm 时重新选点，发生分离时立即更新。休眠材料保留位置与形变，速度清零，其网格节点构成固定边界。活动材料照常积分，远处的支撑属于近似。所有粒子仍参加邻居索引，完整材料连接图用于验收。[移动区域](../../../src/peeling_env/moving_region.py)
- `--grouped-transfer`。同一参考网格单元中的粒子对同一网格节点的质量、动量和冲量先在 GPU 上求和，再写入网格。两次粒子到网格的传递都采用这一办法。运行时读取每个粒子实际使用的节点和切口侧别，在切口两侧以及不同切片的私有节点分别求和。这个开关单独启用时全部 32,846 个粒子参与动力学。浮点求和顺序会改变。[GPU 实现](../../../src/mpm_cutting/grouped_transfer.py) · [写入一致性检查](../../../scripts/peeling/check_grouped_transfer.py)

## 同一 60 mm 刀路的实测

独立皮长用未变形时的瓜轴坐标量取，只统计已经与瓜身断开、也含有果肉的块上最长的连续果皮。力取平削段每个 2 ms 区间的平均反力向量，再对向量的大小取时间平均。最后两组列出的 58.4 mm 是有效刀路前缀。

| 设置 | 墙钟时间 | 有效刀路 | 独立皮长 | 平削平均反力 | 有效区间最低体积比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原设置，之前归档 | 333.17 s | 60 mm | 49 mm | 31.85 N | 0.365 |
| 原设置，本次复跑 | 320.45 s | 60 mm | 0 mm | 55.75 N | 0.019 |
| 仅 GPU 汇总写入 | 217.25 s | 60 mm | 49 mm | 29.85 N | 0.407 |
| 仅移动区域 | 266.38 s | 58.4 mm | 0 mm | 33.13 N | 0.297 |
| 移动区域与 GPU 汇总写入 | 190.24 s | 58.4 mm | 0 mm | 34.00 N | 0.240 |

GPU 汇总写入在完整回合中节省 32.2% 的时间。其平削期 20 ms 平均三维力相对归档轨迹的均方根差为 3.45 N，而两次原设置之间的同一差值为 36.41 N。原设置复跑最后有约 44 mm 果皮跨在切口上，仍与瓜身相连。已有样本说明同样的名义设置会给出不同的切片结果，一次成功不足以估计成功率或校准绝对力值。两种写入实现也已在 CPU 和 RTX 4070 上逐网格节点核对质量、动量、冲量及二次动量传递。[同步剖面录像](optimization-60mm/comparison.mp4) · [反力图](optimization-60mm/force-comparison.png) · [对照数据](optimization-60mm/comparison.json)

两组移动区域分别平均更新约 22,067 和 22,078 个点。最后有效时刻，切口上方的连续皮长均为约 49 mm，仍与瓜身相连。出刀时两组都在 1.252–1.254 s 的窗口检出体积翻转，最低有向体积比分别为 −0.742 和 −0.160。求解器在每个物理子步检查每个活动点的形变梯度行列式。这个值到零时局部材料塌成零体积，变负时局部形变已穿过自身。果皮整体向后翻卷或独立脱落可以全程保持正值。观察到相同的出错时机，尚未定位造成翻转的具体操作。[窗口单独运行记录](optimization-60mm/window/result.json) · [组合运行记录](optimization-60mm/combined/result.json)

## 忽略一次翻转会怎样

单独用相同的移动区域设置和同一份 60 mm 刀位复跑，并在发生翻转后保留求解器原状态继续积分。这一次首次翻转提前到 0.897336 s、约 40.7 mm。不同次运行的失效位置有差异，此试验不能重建之前两次在 58.4 mm 处失效的后果。

这次有 73 个 4 µs 子步检测到至少一个材料点体积比非正，累计 0.292 ms。最低体积比 −0.0492，到 0.898 s 的第一个 2 ms 记录点，所有材料点已回到正值，最低为 0.0290。前一个、发生翻转的、后一个区间的平均刀力大小分别为 42.9、46.1、39.8 N。当时的材料连通块数均为 4。诊断又运行到 0.914 s，比首次翻转晚 16.664 ms；一个点的速度达到 27.5 m/s，触发本次诊断的保护上限。翻转前 3.3 ms 的记录已经测到 29.5 m/s，当前数据无法将高点速归因于此次翻转。点速是样本中单个最快材料点的速度。

这个例子中，刀上没有同步出现巨大的力尖峰，只看 2 ms 记录点的瞬时形变也会漏掉错误。局部形变参与弹性力和后续运动计算，恢复正值并不能验证中间的能量、接触力或已经断开的连接。已知刀位和翻转之前的记录可保留，翻转之后的状态只用于诊断。点速在翻转前便已有异常，正体积也不是力值可信的充分条件。[翻转前后实测图](optimization-60mm/window-inversion-probe/response.png) · [逐窗口原始数据](optimization-60mm/window-inversion-probe/inversion.json)

## 整瓜尺度计时

在同一条 299.46 mm、7.184 s 的整瓜刀路上，换用完整的 182,638 个材料点，分别执行开头 6 个 2 ms 区间。6 次反力都是零。下表取后 5 个区间平均，用于测量进刀前的计算成本，省去初始化、录像与写盘。

| 设置 | 活动点数 | 模拟 2 ms 的实际耗时 |
| --- | ---: | ---: |
| 原设置 | 182,638 | 1.982 s |
| 仅 GPU 汇总写入 | 182,638 | 1.190 s |
| 仅移动区域 | 8,785 | 0.423 s |
| 移动区域与 GPU 汇总写入 | 8,785 | 0.392 s |

整条刀路包含 3,592 个区间。若要在 600 s 内完成，每个区间连同摊销的启动与保存开销平均只能用 0.167 s。组合方法在进刀前仍为该预算的 2.35 倍。若一直维持这一速度，整条约 23.5 分钟。切入后刀面接触增加，已掀起的皮条继续参与求解，实际整瓜耗时仍待完整测量。[原设置](optimization-60mm/full-approach/reference.json) · [仅 GPU 汇总](optimization-60mm/full-approach/grouped.json) · [仅移动区域](optimization-60mm/full-approach/window.json) · [组合](optimization-60mm/full-approach/combined.json)

## 减少材料点与统一组织参数的短程对照

在相同的 60 mm 刀位文件上，三组各执行开头 160 ms，均使用全部采样点、GPU 汇总写入、2.108 mm 背景网格和 4 µs 物理子步。取 100–160 ms 进刀段的 30 个区间，记录每次推进 2 ms 的墙钟时间和刀上三维区间平均反力的模长，再分别取平均。正式默认设置未修改。

| 粒距、材料 | 粒子数 | 每 2 ms 墙钟 | 平均刀力 |
| --- | ---: | ---: | ---: |
| 1 mm，原有皮肉参数 | 32,846 | 0.2868 s | 26.80 N |
| 1 mm，皮肉均用果肉的密度、弹性模量和泊松比 | 32,846 | 0.2857 s | 12.06 N |
| 1.6 mm，原有皮肉参数 | 7,378 | 0.1689 s | 29.48 N |

单次进刀对照中，统一材料参数的耗时差约 0.4%，反力下降约 55%。保留组织参数并减少材料点，进刀耗时降低 41%，反力比原组高约 10%。粗采样时接触半径和每点质量按粒距换算，试块边界重新离散导致质量从 32.47 g 变为 29.94 g。三组在短测中都保持正体积，未运行到皮条脱离。依当前弹性波速公式，两层材料和全用果肉参数的步长上限估计分别为 10.68 和 25.01 µs；此界只覆盖弹性波，两组短测实际均为 4 µs。[基线](resolution-material-probe/reference.json) · [全用果肉参数](resolution-material-probe/pulp.json) · [减少点数](resolution-material-probe/coarse.json)

在同一根黄瓜上按整条 299.46 mm 路线的几何范围实际重新采样，1、1.6、2 和 2.8 mm 粒距分别得到 182,638、42,799、23,104 和 8,091 个材料点。这项测量只生成初始几何。当前标称平削深度 3.25 mm、组织分界 2.48 mm，粗采样时薄层内带肉量的估计对粒子排布更敏感。[采样计数及质量](resolution-material-probe/counts.json) · [对照脚本](../../../scripts/peeling/franka_resolution_entry.py)

BladeMaster 表 I 的连续切片示例用 7,922 点和 1 ms 子步，材料块采用 20 kPa 的弹性模量。香蕉实物对照单列于图 9，另报告 20 次不同采样的均值及 64 倍粒子数的加密结果。[原文 §IV-B–D](https://arxiv.org/html/2609.27342v2#S4.SS2)

## 粗采样走到出刀时的结果

沿用相同的 60 mm 专家刀位、分层材料与 2.108 mm 参考网格。每个算例均开启 GPU 汇总写入，所有点参与三维 MPM。每个时间步的接触参数继续按原步长规则缩放。独立皮长量取与瓜体分离、含果肉的同一块上最长的连续果皮，按初始瓜轴计长。表中的刀力是平削段各 2 ms 区间平均力向量的模长，再取时间平均；提前停止的组只纳入有效数据。

| 粒距 | 点数 | 子步 | 有效行程 | 独立带肉皮 | 平削平均力 | 墙钟（含启动和保存） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 mm（之前的 GPU 汇总组） | 32,846 | 4 µs | 60 mm | 49 mm | 29.85 N | 217.25 s |
| 1.6 mm | 7,378 | 4 µs | 60 mm | 0 mm | 41.24 N | 130.99 s |
| 1.6 mm | 7,378 | 5 µs | 58.8 mm | 48 mm | 39.08 N | 103.86 s |
| 2 mm | 4,282 | 4 µs | 60 mm | 46 mm | 29.54 N | 115.81 s |

1.6 mm / 4 µs 组中，切口上方有 46.4 mm 连续皮仍与瓜身相连。1.6 mm / 5 µs 组在有效前缀中已产生独立皮条，随后发生体积翻转。2 mm / 4 µs 组的独立块含 283 个果皮点、91 个果肉点。对 2 mm 组，原有界面拟合器在 389 个平削窗口中有 179 个无法估计进肉深度。这个诊断需要完整瓜肉交界附近足够多的采样；缺测本身不能作为失去接触的标记。各组仅运行一次，原设置也有复跑未脱皮的情况。尚无法确定成功率、最少点数或最大稳定子步。[全部结果](resolution-material-probe/complete-comparison.json) · [2 mm 皮条数据](resolution-material-probe/full-60mm-2mm-4us/strip-length.json)

使用 Isaac 回放的原始果皮网格更新算法，对每组在 0.1–1.2 s 的 12 个同步时刻，从刀刃中心周围 15 mm 半径内选取相同的初始表面顶点。2 mm / 4 µs 组相对 1 mm / 4 µs 组的三维顶点位置差中位数 0.36 mm，95 分位 1.95 mm。在这 12 段 100 ms 上，逐段平均三维反力的差值取均方根为 10.77 N。数值衡量两次仿真输出之差。还没有双相机实测 RGB-D 或实机刀力对照。当前外皮有纹理网格，切口内露出的果肉仍直接用粒子显示。[策略频率下的曲面与力对照](resolution-material-probe/policy-signal-comparison.json) · [回放曲面](../../../scripts/peeling/franka_cucumber.py) · [完整刀路试验脚本](../../../scripts/peeling/franka_flesh_stroke.py)

## 整瓜 2 mm 采样与换卡估算

对 299.46 mm 路线采用 2 mm 均匀粒距，得到 23,104 个点。保留皮肉物性、4 µs 子步及 GPU 汇总写入，连续跑过前 0.55 s，覆盖接近、进刀和最初的平削。RTX 4070 上每个 2 ms 区间平均实际耗时 0.350 s（略去首个预热区间）；有载进刀 0.349 s，初段平削 0.360 s。整条规划 7.184 s，对应 3,592 个区间。以全前缀均速与初段平削速度分别外推，完整材料计算约 21.0 与 21.6 分钟，未计入启动、数据保存、机器人物理和 RGB-D 采集。后续长皮接触和出刀仍未实测。[4070 逐区间耗时及反力](resolution-material-probe/full-2mm-prefix-timing.json)

若换卡让相同材料推进实际提速 1.5、2、3 倍，按初段平削外推的时间分别为 14.4、10.8、7.2 分钟，仅材料计算进入 10 分钟需要约 2.16 倍。现有测试机只有 RTX 4070，以上是条件换算。RTX 5090 的峰值 FP32 约 104.8 TFLOPS，对比 RTX 4070 的约 29 TFLOPS；GPU 小内核启动、原子操作与 CPU–GPU 同步会影响端到端结果。[NVIDIA 5090 架构白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) · [NVIDIA 4070 规格](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/)

## 复现

在仓库根目录运行。以下循环将四组结果写入一个新的研究目录，可与此前归档的 60 mm 轨迹比较。

```bash
plan=records/peeling-env/franka/preplanned/60mm
study=outputs/peeling/franka/optimization-60mm-repeat
for method in reference window grouped combined; do
    out="$study/$method"
    mkdir -p "$out"
    args=()
    case "$method" in window|combined) args+=(--window-halfwidth-mm 18);; esac
    case "$method" in grouped|combined) args+=(--grouped-transfer);; esac
    /usr/bin/time -f %e -o "$out/wall-seconds.txt" timeout 600 ./python.sh \
        scripts/peeling/franka_flesh_stroke.py "$out" --from-plan "$plan" \
        --wall-limit-s 600 "${args[@]}" > "$out/run.log" 2>&1
    python3 scripts/peeling/franka_strip_length.py "$out"
done
python3 scripts/peeling/franka_speed_report.py "$study" "$plan"
python3 scripts/peeling/franka_speed_movie.py "$study"
```

单独核对 GPU 汇总传递、整瓜开头计时，以及翻转后短时继续积分的诊断，可使用以下命令。诊断只在单独的进程和目录运行，保持原有示范采集的停止条件。出现翻转后最多续跑 40 ms，遇到非有限数值、接触缓冲溢出、在翻转后采样到的点速度超过 25 m/s 或刀路结束时提前结束。诊断完成后再执行报告命令，可输出翻转前后的对照图。

```bash
./python.sh scripts/peeling/check_grouped_transfer.py --device cuda:0
./python.sh scripts/peeling/franka_transfer_probe.py \
    records/peeling-env/franka/preplanned/full-franka "$study/full-approach/combined.json" \
    --window-halfwidth-mm 18 --grouped-transfer
./python.sh scripts/peeling/franka_inversion_probe.py \
    "$plan" "$study/window-inversion-probe" --window-halfwidth-mm 18
```


## 重跑粒距和组织对照

[完整 2 mm 样本](resolution-material-probe/full-60mm-2mm-4us/README.md)包含复跑与从粒子重新测量的命令。相同的公开入口支持 `--spacing-mm 1.6 --step-us 4` 和 `--spacing-mm 1.6 --step-us 5`。以下命令在仓库根目录执行，默认结果写入本地 outputs/peeling/franka/resolution-material-probe。

```bash
for mode in counts reference pulp coarse; do
    ./python.sh scripts/peeling/franka_resolution_entry.py "$mode"
done
./python.sh scripts/peeling/franka_full_geometry_timing.py
```

重新生成粗采样实验后，可用 [刀位和反力对照](../../../scripts/peeling/franka_compare_resolution.py) 及 [10 Hz 曲面与刀力对照](../../../scripts/peeling/franka_policy_signal_probe.py) 重建汇总。两者的 `--study` 指向包含 full-60mm-4us、full-60mm-5us、full-60mm-2mm-4us 三个子目录的本地结果目录，`--fine` 指向含完整 1 mm 轨迹的 grouped 回合。[论文设置对照](../paper-settings.md)
