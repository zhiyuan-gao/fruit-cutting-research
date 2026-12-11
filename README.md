# 黄瓜与牛油果削皮数据采集

这个分支用于在 Linux 服务器上采集 Franka 削皮示范。每颗果实独立运行，下一刀在上一刀留下的果肉和切口上继续。每刀单独存档，转果、清理轻微粘连和机械臂复位发生在相邻两刀之间。训练与策略评估留待后续版本。

## 服务器和本地各做什么

| 机器 | 工作 | 产物 |
| --- | --- | --- |
| H800 服务器 | 材料在 GPU 上计算，可用 Taichi 或 Warp。Isaac Sim 6.1 的 PhysX 在 CPU 上算机械臂，每 2 ms 交换一次刀具运动和受力。服务器用 USD 在 CPU 上检查切口几何、材料交接和关节记录。 | 每刀的粒子、切口、实际及目标轨迹、关节力矩、检查点与物理验收记录 |
| 有受支持 RTX 显卡的本机 | 读取已经完成的物理状态，用 Isaac Sim 6.1 渲染，再按时间戳对齐观测与专家动作。 | 固定与腕部 RGB-D、相机标定、视频、每刀训练数据和筛选表 |

NVIDIA 对完整 Isaac Sim 要求带 RT Core 的 GPU。H800 属于 Hopper 计算卡。服务器模式使用单独的 Kit 进程，只加载 PhysX 和张量扩展，不启动 RTX。CPU 机械臂积分、切削反力和关节力矩继续参与同一刀的计算。本机已验证这套流程，H800 实测的命令见下文。[Isaac Sim 6.1 硬件要求](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/requirements.html) · [NVIDIA 的 Hopper 功能表](https://docs.omniverse.nvidia.com/simready/latest/common/technical-requirements.html)

## 单包部署到 H800

SSH 登录这台 8 卡 H800 服务器，在数据盘建一个项目目录。下面以 `/data/$USER/fruit-peeling` 为例，账号是 `zgao` 时就是 `/data/zgao/fruit-peeling`。

```bash
export PEEL_ROOT="/data/$USER/fruit-peeling"
mkdir -p "$PEEL_ROOT"
```

把压缩包上传到这个目录。在同一个终端执行下面的命令，将第一行换成实际包名。

```bash
pkg='fruit-peeling-h800-<提交号>.tar.gz'
tar -xzf "$PEEL_ROOT/$pkg" -C "$PEEL_ROOT"
cd "$PEEL_ROOT/${pkg%.tar.gz}"
sha256sum --quiet -c SHA256SUMS
mkdir -p "$PEEL_ROOT/peel-tests" "$PEEL_ROOT/peel-runs"
```

后面的命令都从解压出的项目目录执行。测试报告保存在 `$PEEL_ROOT/peel-tests/`，正式数据和检查点保存在 `$PEEL_ROOT/peel-runs/`。

## 安装和输入

两台机器使用本分支的同一提交，并从各自的仓库根目录执行命令。Linux 上需要 NVIDIA 驱动、curl、uv。本地录像还需要 FFmpeg、ffprobe 和 Noto CJK 字体。Taichi 和 Warp 使用 Python 3.11，Isaac 使用 Python 3.12。已有相应环境时可直接设置下面的两个可执行文件路径。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r configs/cucumber-peel/requirements.txt
uv venv --python 3.12 .venv-isaac
uv pip install --python .venv-isaac/bin/python --extra-index-url https://pypi.nvidia.com 'isaacsim[all,extscache]==6.1.0.0'
export SIM_PY="$PWD/.venv/bin/python"
export MPM_RENDER_PYTHON="$PWD/.venv-isaac/bin/python"
```

包内已含 `bench-inputs/` 测试输入、`bundles/` 下的 23 个果实输入包，以及 `.cache/franka/` 下的机械臂和厨房场景。每个果实输入包都有 USDZ、粒子初态、首刀计划和支撑面。[模型清单](configs/peel-pipeline/collection-targets.json) · [场景来源](configs/cucumber-peel/assets.lock.json)

## 在 H800 上测试

登录服务器后运行 `nvidia-smi`，选一张空闲卡。下面用 0 号卡。先在牛油果上短跑一次，检查物理计算、断点恢复和七个关节的力矩记录。

```bash
nvidia-smi
export PEEL_BENCH_GPU=0
CUDA_VISIBLE_DEVICES="$PEEL_BENCH_GPU" "$SIM_PY" -m scripts.peel_pipeline.smoke bundles/avocado/fruit-001 "$PEEL_ROOT/peel-tests/h800-first"
```

### 4 卡或 8 卡怎样跑

在项目目录运行。完整测试包含短测、完整第一刀和并发测试。按可用卡数和要跑的范围，选下面一条命令。

**4 卡，完整测试**
```bash
"$SIM_PY" -m scripts.peel_bench.review test "$PEEL_ROOT/peel-tests/test-4gpu" --gpus 0 1 2 3
```

**4 卡，只测并发**

```bash
"$SIM_PY" -m scripts.peel_bench.review load "$PEEL_ROOT/peel-tests/load-4gpu" --gpus 0 1 2 3
```

**8 卡，完整测试**

```bash
"$SIM_PY" -m scripts.peel_bench.review test "$PEEL_ROOT/peel-tests/test-8gpu" --gpus 0 1 2 3 4 5 6 7
```

**8 卡，只测并发**

```bash
"$SIM_PY" -m scripts.peel_bench.review load "$PEEL_ROOT/peel-tests/load-8gpu" --gpus 0 1 2 3 4 5 6 7
```

| 阶段 | 4 卡 | 8 卡 |
| --- | --- | --- |
| 短测、完整第一刀 | 每个阶段用前两张卡，一张测黄瓜，一张测牛油果，每张卡依次跑两个后端 | 同左 |
| 并发 | 卡 0、1、2、3 分别负责黄瓜 Warp、黄瓜 Taichi、牛油果 Warp、牛油果 Taichi。每卡依次测 1、2、4 进程 | 卡 0–3 各测对应组合的 1、2 进程。同时，卡 4–7 各测同一顺序下对应组合的 4 进程。每组 4 个进程都在同一卡上 |

上表按示例卡号排列。两种布局的并发测试都测 36 轮，每档 3 次。在命令指定的目录里打开 `summary.md` 查看每档的墙钟耗时和卡的 UUID。多卡同测时的耗时包括共享 CPU 和磁盘造成的等待。中断后用同一命令继续。只用一张卡时可改用 `--gpu 0` 和单独的输出目录。

### 测试内容和结果

| 阶段 | 运行内容 | 主要看什么 |
| --- | --- | --- |
| 0.2 秒短测 | 从原黄瓜和牛油果已有的第 4 秒带载存档开始，每种果实 Warp、Taichi 各跑 3 次，轮换先后。计时前预热 5 个控制区间。 | 预热后每墙钟秒推进的仿真秒数、成功轮数、显存峰值。 |
| 完整第一刀 | 黄瓜用正式模型 C01，牛油果用 fruit-001。每个后端从同一份未削过的模型和刀路开始，各跑一次直到出刀并保存。允许正式求解器在原刀路上调节与重试。 | 从启动到保存、到验收结束各用了多少秒，实际刀刃接触跨度、自然脱落皮条长度、清理后皮条长度、断开连接总数及两版差异、刀具反力峰值和 RMS。每刀保存三路七关节力矩、原始结果和日志。 |
| 单卡并发 | 黄瓜和牛油果各测 Warp、Taichi，每个组合测 1、2、4 进程。每个进程从同一带载存档预热 5 个控制区间，再模拟 1 秒（500 个控制区间，每个 2 毫秒）。 | 每组从启动到全部退出的实测墙钟时间，完成相同 4 份短任务的估算墙钟时间，以及整卡显存峰值。 |

`summary.json` 保存各阶段原始指标、GPU UUID 和路径。某一版完整第一刀失败或需要复核时，报告保留原因，两种后端都会进入并发测试。用相同的卡、顺序和计时长度重跑同一测试组合，会复用该目录中的成功轮次。若目录中已有旧版 0.2 秒的并发结果，给新的 1 秒测试另选输出目录。

可用 `--cucumber warp` 等参数单独补测某个组合。根据本机既往采集峰值，初始按黄瓜每进程 7 GiB、牛油果 8 GiB 预算，并为整卡预留 1 GiB。显存不足会记录原因并跳过该档。同规格另一张卡或驱动小版本变化会在引用短测结果时注明。单项显存采样缺失会标注，物理及计时结果仍保留。

如需单独重建汇总，运行 `"$SIM_PY" -m scripts.peel_bench.review summary "$bench_dir"`。单项命令也可使用 `scripts.peel_bench.run compare|full|load`；`load` 必须显式给 `--backend warp` 或 `--backend taichi`。可选的 `replay`、`transfer` 仍分别用于旧整刀回放和粒子速度更新的单项测速。

## 用 8 张卡正式采集

测速完成后，在服务器上运行一次下面的命令，从 `nvidia-smi` 自动读取 8 张卡的 UUID，生成 `devices.json` 和两份果实清单。采集时每张卡同时处理一颗，先跑黄瓜，再跑牛油果。

```bash
"$SIM_PY" - <<'GPU_LIST'
import json
import subprocess
from pathlib import Path

uuids = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
).splitlines()
devices = {"gpus": [{"uuid": uuid.strip()} for uuid in uuids]}
Path("devices.json").write_text(json.dumps(devices, indent=2))
GPU_LIST
"$SIM_PY" -m scripts.peel_pipeline.cohort plan cucumber bundles devices.json cucumber-jobs.json
"$SIM_PY" -m scripts.peel_pipeline.cohort plan avocado bundles devices.json avocado-jobs.json
```

准备正式采集时再根据汇总结果设置 `CUCUMBER_BACKEND` 和 `AVOCADO_BACKEND`，取值为 `warp` 或 `taichi`。这两个变量只用于下方正式采集命令。

```bash
"$SIM_PY" -m scripts.peel_pipeline.collect run cucumber-jobs.json "$PEEL_ROOT/peel-runs" --defer-render --prepare-only
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json "$PEEL_ROOT/peel-runs" --defer-render --prepare-only
PEEL_MPM_BACKEND="${CUCUMBER_BACKEND:?请选择黄瓜后端}" "$SIM_PY" -m scripts.peel_pipeline.collect run cucumber-jobs.json "$PEEL_ROOT/peel-runs" --defer-render
PEEL_MPM_BACKEND="${AVOCADO_BACKEND:?请选择牛油果后端}" "$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json "$PEEL_ROOT/peel-runs" --defer-render
```

`--prepare-only` 先核对输入。中断后重用同一份清单和输出目录，程序会跳过已完成的果实。

| 内容 | 位置或设置 |
| --- | --- |
| 黄瓜 | 8 个模型，2.0 mm 粒子间距 |
| 牛油果 | 15 个模型，1.6 mm 粒子间距，首刀检查果核间隙 |
| 完成条件 | 全周表面向内 12 mm 的材料层，按原定中段 80% 去皮面积结束，每颗刀数可变 |
| 进度与错误 | `$PEEL_ROOT/peel-runs/.status/<任务>.json`、每颗的 `worker.log`、`physics-collection.json` 和每刀 `clock-history.json` |
| 失败和恢复 | 单果失败会记录原因，队列继续处理其他果实，最后以非零退出码汇总。修正后重跑原命令。硬中断可重做未完整保存的尝试，主动暂停会先写有效的控制区间检查点。 |
| 数据量 | 历史完整黄瓜与牛油果各有一颗、各用 9 刀。按每颗 9 刀预算为 72 刀黄瓜和 135 刀牛油果。人工目标是分别选 50 刀和 100 刀。 |

暂停一颗牛油果、之后继续采集的示例。

```bash
"$SIM_PY" scripts/cucumber_peel/pause_collection.py "$PEEL_ROOT/peel-runs/avocado-fruit-001"
PEEL_MPM_BACKEND="${AVOCADO_BACKEND:?请选择牛油果后端}" "$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json "$PEEL_ROOT/peel-runs" --defer-render --resume
```

## 搬回本地并渲染

等一颗的 `physics-collection.json` 中 `reached` 为 `true` 后，复制整个果实目录。保留相对符号链接及其指向的检查点、前序尝试和模型。`rsync -a` 应复制目录内容到本地数据盘，而不是只复制最终的 NPZ 或 USD。首次部署可先用一刀已通过物理验收的存档验证本地渲染。数据在两台机器可以放在不同绝对路径。

```bash
mkdir -p /data/local-peel/avocado-fruit-001
REMOTE_PEEL_ROOT=/data/你的服务器用户名/fruit-peeling  # 填写服务器上实际使用的 PEEL_ROOT
rsync -a "server:$REMOTE_PEEL_ROOT/peel-runs/avocado-fruit-001/" /data/local-peel/avocado-fruit-001/
"$SIM_PY" -m scripts.peel_pipeline.render /data/local-peel/avocado-fruit-001
```

`render` 可接收多个果实目录。它逐刀重建场景，生成图像、录像并验收。重跑会复用已完整发布的刀。物理验收和最终发布各有独立清单，待渲染的刀不会混进训练集。一颗未达目标时，已发布的单刀可预览；整批正式筛选等待各果实完成。

- **图像**：`rgbd.npz` 保存 10 Hz 同步的固定 RGB-D（640 × 416）、腕部 D435 RGB-D（640 × 360）、米制光轴深度及标定。视频为 `demo.mp4`。
- **运动与力**：`training.npz`、`controls.npz` 和 `joint-torques.npz` 保留实际运动、专家目标、每 2 ms 的刀具六维反力以及每 0.5 ms 的七关节指令、实际施加和轴向投影测量力矩。
- **验收**：`physics-audit.json` 记录材料、关节和几何检查。`recording-audit.json` 和 `dataset.json` 记录本地最终验收及相对路径。

## 人工筛选与测试

在本地对每个果实完成渲染后生成筛选表。逐刀看录像，将要保留的条目的 `selected` 改为 `true`。黄瓜选 50 刀，牛油果选 100 刀。工具检查数量、来源和重复条目后输出最终清单。

```bash
"$SIM_PY" -m scripts.peel_pipeline.cohort review cucumber /data/local-peel cucumber-review.json
"$SIM_PY" -m scripts.peel_pipeline.cohort finalize cucumber-review.json cucumber-selected.json
"$SIM_PY" -m scripts.peel_pipeline.cohort review avocado /data/local-peel avocado-review.json
"$SIM_PY" -m scripts.peel_pipeline.cohort finalize avocado-review.json avocado-selected.json
"$SIM_PY" -m unittest discover -s scripts/peel_pipeline -t .
```

## 从源模型重建输入（可选）

如需重建包，`--assets` 指向含 `cucumber/` 和 `avocado/` 的资产库，`--research-outputs` 指向含 `food2sim-comparison/` 的原始模型目录。标定随分支提供。输入准备使用 CUDA 上的 Warp 查询表面距离，切削动力学支持 Taichi 和 Warp。

```bash
"$SIM_PY" -m scripts.peel_pipeline.cohort build-inputs cucumber bundles --assets /data/peeling-assets
"$SIM_PY" -m scripts.peel_pipeline.cohort build-inputs avocado bundles --assets /data/peeling-assets --research-outputs /data/food-models
```

若需从历史工作目录重建测试输入，可使用以下命令。后两项接收一刀已验收数据的 `data/` 目录。重新选择 `--step` 可检查同一刀后段的负载，所选步必须有检查点和对应粒子帧。

```bash
"$SIM_PY" -m scripts.peel_bench.inputs replay /path/to/fruit-cutting-research bench-inputs/replay
"$SIM_PY" -m scripts.peel_bench.inputs load /path/to/cucumber/stroke-001/data bench-inputs/cucumber --step 2000
"$SIM_PY" -m scripts.peel_bench.inputs load /path/to/avocado/stroke-001/data bench-inputs/avocado --step 2000
```

机械臂和厨房使用锁定版本的 RoboBench 资产，腕部 D435 使用 RealSense 官方模型和 Franka 官方支架。[RealSense 许可](demo/cucumber-peel/sleeve/RealSense-LICENSE.txt) · [Franka 原厂支架](https://franka.de/hubfs/RealSenseD435_Camera_Mount.stl)
