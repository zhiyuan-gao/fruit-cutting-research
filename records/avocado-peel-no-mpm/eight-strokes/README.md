# 同一颗牛油果连续八刀

[三视角视频](eight-strokes.mp4) · [逐刀入刀、中段、退刀对照图](eight-strokes.jpg) · [实测统计](summary.json)

这是一次脚本专家 episode。Isaac Sim 5.1 的 PhysX 从头到尾积分同一个 Franka 关节系统。每次退刀后，Franka 抬高刀具，环境绕果实长轴转动牛油果，刀具回到下一条刀路的入口。七次转果和空中回程都计入仿真时间。视频左侧是固定近景，右侧是工作台全景和腕部 D435。对照图每行对应一刀，从左至右是入刀、中段、退刀。

**本次实测**

仿真时长 56.72 s，记录 28,360 个关节控制区间。每个视角有 1,143 个独立 RGB-D 时刻。最终累计去皮面积占完整原始外表面的 73.29%。

| 刀次 | 果实摆角 | 新增去皮面积（cm²） | 累计去皮面积（cm²） |
| --- | --- | --- | --- |
| 1 | 0° | 32.36 | 32.36 |
| 2 | 104° | 32.85 | 65.21 |
| 3 | 144° | 23.59 | 88.80 |
| 4 | 314° | 27.47 | 116.27 |
| 5 | 284° | 21.70 | 137.96 |
| 6 | 46° | 26.27 | 164.23 |
| 7 | 180° | 23.24 | 187.47 |
| 8 | 238° | 27.11 | 214.58 |

**刀路与果实状态**

八条刀路来自原工作区 `outputs/avocado-hass-20261203/moderate/stroke-00{1..8}/reference.npz`。使用 `lineage.npz` 中的摆角和位移做坐标配准。额外七条参考关节轨迹及八个摆位已保存到 `configs/avocado-peel/sequence.npz`。各刀次使用正式 USDZ 的同一套外表面三角面编号。每个面只在刀刃首次扫过时计面积，转果和下一刀都继承其状态。

第一刀沿用单刀预览的关节目标。后续各刀保留原轨迹相对果实的刀刃位姿，在同一机械臂构型附近做逆运动学，并按刚性果实支撑在砧板上的位置校正刀路高度。转动由环境施加，支撑高度使用完整外壳的轮廓。转果期间逐个控制时刻核对实际刃口最低点到整颗果实最高点的垂直间隙。果皮按几何规则移除，果皮条的形变与跌落省略。

**复跑**

从分支 `experiment/avocado-peeling-no-mpm` 的根目录运行。模型缓存、GPU、FFmpeg 和本地 Isaac 镜像的准备方式见[单刀说明](../README.md)。

```bash
cd /home/zgao/FAME_RL/avocado-peeling-no-mpm
set -e
mkdir -p outputs
episode=$(mktemp -d -p outputs avocado-eight-XXXXXX)
./python.sh scripts/avocado_peel/run.py simulate "$episode" --eight
for i in {1..8}; do
    ./python.sh scripts/avocado_peel/run.py render "$episode" --eight --chapter "$i"
done
../cucumber-d435-isaac51/.venv/bin/python scripts/avocado_peel/preview.py "$episode" --eight
```

这次的完整落盘数据位于 `outputs/avocado-eight-continuous/`。根目录的 `control.npz` 含全程关节状态、实测连杆位姿、动作和仿真时间，`sequence.npz` 保存同一时钟上的果实角度及每刀的起止下标。八个 `stroke-NN/` 目录各自保存 RGB-D、面片首次去皮的全局下标、可重渲染场景和统计。前一段的末帧与下一段的首帧共用一个全局时刻。视频使用统一的 20 Hz 时钟并补入精确终点，末尾定格一秒。

预览程序从磁盘读回数据，检查七处衔接的时刻与去皮面积、全部已去皮面的首次接触时刻、每个视角的 RGB-D 与控制帧对齐，并核对编码后的视频帧数。
