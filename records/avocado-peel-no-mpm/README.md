# 牛油果单刀预览

用 Isaac Sim 5.1 的固定基座单臂 Franka 重跑已验证八刀轨迹中的第一刀，完成 1 个 episode。左侧是固定近景，右侧是工作台全景和腕部 D435。[三视角视频](one-stroke.mp4) · [入刀、中段与退刀后的画面](one-stroke.jpg)

同一颗果实连续执行八条刀路的结果见[八刀视频、对照图与复跑说明](eight-strokes/README.md)。

| 实测项 | 结果 |
| --- | --- |
| 仿真时长 | 3.838 s |
| 关节控制 | 1,919 个 2 ms 区间，PhysX 每个区间积分 4 次 |
| 相机采样 | 每个视角 78 帧，20 Hz 加精确终点 |
| 第一次露出果肉 | 0.070 s |
| 终点累计露出 | 7,016 个外表面三角面，32.36 cm² |

本次预览采用原工作区 `outputs/avocado-hass-20261203/moderate/stroke-001/reference.npz` 的七轴关节目标。关节指令、刀刃采样、刀具质量和惯量已存入 `configs/avocado-peel/`。机械臂执行和相机图像均为本次运行生成。果实固定在砧板位置，外皮、果肉和果核来自分支内的 `assets/models/avocado.usdz`。

去皮面积按刀刃实际扫过的原模型外表面三角形计算。每隔 2 ms 用实测腕部姿态更新刀刃位置，检查朝上的表面三角形中心。若中心的水平投影距取样刀刃不超过 0.8 mm，且刀刃已位于表面以下 0–5 mm，就将该三角形永久标记为已去皮。画面由此露出模型的果肉层。此模型省略果皮脱落运动、接触力反馈与 MPM 求解。视频在末帧额外停留 1 秒。

## 在本机复跑一条

以下命令使用本机已验证的 `fruit-cutting-research:local` Docker 镜像、NVIDIA GPU、FFmpeg 和原工作区的 Python 环境。新工作区只需从原工作区复制一次已缓存的 Franka、厨房模型与贴图。

```bash
cd /home/zgao/FAME_RL/avocado-peeling-no-mpm
original=/home/zgao/FAME_RL/cucumber-d435-isaac51
mkdir -p .cache/franka/EmbodiedSWE
cp -an "$original/.cache/franka/EmbodiedSWE/robobench" .cache/franka/EmbodiedSWE/
mkdir -p outputs
episode=$(mktemp -d -p outputs avocado-single-XXXXXX)
./python.sh scripts/avocado_peel/run.py simulate "$episode"
./python.sh scripts/avocado_peel/run.py render "$episode"
"$original/.venv/bin/python" scripts/avocado_peel/preview.py "$episode"
```

这次实测的完整数据位于 `outputs/avocado-1cut/`。重新运行时，数据和视频写入命令生成的新目录。

| 文件 | 内容 |
| --- | --- |
| `control.npz` | 1,920 个状态时刻的七轴位置、速度、实测连杆世界位姿。动作是从当前状态发出的下一时刻绝对关节目标，单位 rad |
| `peel.npz` | 原模型的外表面面号、面积、首次去皮的控制帧下标（−1 表示仍有皮）、各相机观测对应的控制帧下标 |
| `rgbd.npz` | 三个视角的 RGB、光轴深度（m，0 表示无效）、相机内参、光学坐标系世界位姿、仿真时间戳 |
| `scene.usdc` | 用本次实测连杆轨迹和累计去皮状态生成的可重渲染场景 |
| `summary.json`、`isaac.json` | 本次采集统计与 Isaac Sim 构建号 |
| `one-stroke.mp4`、`one-stroke.jpg` | 三视角视频与固定近景关键帧 |

预览程序从磁盘读回数据，核对首末观测、关节与动作长度、时间戳对齐、逐帧有效深度、相机运动、累计去皮面积及视频帧数。

## 采集果形静态预览

[六种果形与尺寸](shape-gallery.png) · [标准果和两种边界果形的轮廓叠图](shape-outlines.png)。尺寸单位为 mm。六个编号均取自[50 条采集配置](../../configs/avocado-peel/fixed-pose-50.yaml)。静态图使用正式 USDZ 的外皮网格、UV 和颜色贴图，所有样本共用正交相机、布光和砧板基准高度。轮廓图按实际比例投影网格。

在本机从仓库根目录执行 `../cucumber-d435-isaac51/.venv/bin/python scripts/avocado_peel/shape_gallery.py` 可使用 Blender 重新生成两张图。

固定摆位的 50 条八刀数据使用独立索引管理。[批量采集、查看进度与断点续跑](fixed-pose-50.md)
