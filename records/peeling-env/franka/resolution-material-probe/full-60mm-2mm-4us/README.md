# 黄瓜 60 mm 规定刀路的完整 MPM 记录

归档回合包含从进刀到退刀的 1.284 s。刀走完 60 mm，最终分离的最大带肉皮条包含 283 个皮点与 91 个肉点，初始瓜轴方向长度为 46 mm。RTX 4070 实测耗时 115.81 s，包含启动和写盘。此回合使用预先保存的刀位驱动材料；机器人传感通道另有独立样例。[刀路参数](plan-config.json) · [实际步长与粒距](numerics.json) · [连通性测量](strip-length.json)

| 文件 | 内容 |
| --- | --- |
| [plan.npz](plan.npz) | 预定时间、刀位、四元数 xyzw、阶段与参考深度，单位为秒和米。 |
| [stroke.npz](stroke.npz) | 643 行刀具时序，包含初始状态。每 2 ms 记录一个刀位及区间反力和力矩。131 帧粒子位置存于 particles，frame_index 将每帧映射到 trace 的对应行。skin 标记组织，edges 与 break_tick 可重建任意时刻的断键。component_ids 给出最终连通块。 |
| [result.json](result.json) | trace 的列顺序、入刀事件、终点和接触诊断。原运行里 detached 的轴向跨度用了固定 1 mm 的末端修正。按实际粒距 2 mm 测得的连续皮长以 strip-length.json 为准。 |
| [strip-length.json](strip-length.json) | 按未断连接重新构图，在独立且带肉的一块上取最长相连皮层的初始轴向跨度，再加一个粒距。可用下方命令从原始粒子重新测量。 |
| [repeat.json](repeat.json) | 用公开脚本重新执行同一配置的独立回合摘要。两次都走完 60 mm 并得到 46 mm 皮条，具体粒子组成与峰值力存在差异。 |

皮条量的是材料分离，深度拟合量的是刀与局部皮肉界面的相对位置。归档回合的 389 个平削采样中有 179 个缺少足够邻点用于拟合界面。归档峰值力为 221.76 N，尚待实物对照。[分辨率、测力与适用范围](../../speed-study.md)

在仓库根目录，准备好 SciPy 和 NumPy 即可重测归档样本。下列命令只读数据。

```bash
sample=records/peeling-env/franka/resolution-material-probe/full-60mm-2mm-4us
PYTHONPATH=scripts/peeling python3 -c 'from pathlib import Path; import sys; from franka_strip_length import measure; print(measure(Path(sys.argv[1]))["longest"])' "$sample"
```

重跑物理需要按仓库 README 准备容器、参考黄瓜资产及刀具源文件。在新的输出目录运行，保留原始归档。

```bash
out=outputs/peeling/franka/repeat-60mm-2mm
mkdir -p "$out"
/usr/bin/time -f %e -o "$out/wall-seconds.txt" ./python.sh scripts/peeling/franka_flesh_stroke.py "$out" --from-plan "$sample" --spacing-mm 2 --step-us 4 --grouped-transfer --wall-limit-s 600
python3 scripts/peeling/franka_strip_length.py "$out"
```

[Franka 的双视角 RGB-D 样帧](../../whole-ik-peel/rgbd-frame.npz)取自另一次整瓜显示试验的 0.5 s。[机器人动作、关节力矩与腕力时序](../../three-axis-contact/telemetry.npz)来自三维动作轻接触试验。这三份数据有各自的时间轴，训练用同步回合需要在同一次采集中记录对应通道。
