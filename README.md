# 黄瓜与牛油果削皮数据采集

这个分支用于在 Linux 服务器上采集 Franka 削皮示范。每颗果实独立运行，下一刀在上一刀留下的果肉和切口上继续。每刀单独存档，转果、清理轻微粘连和机械臂复位发生在相邻两刀之间。训练与策略评估留待后续版本。

## 服务器和本地各做什么

| 机器 | 工作 | 产物 |
| --- | --- | --- |
| H800 服务器 | Taichi 在 GPU 上计算材料。Isaac Sim 6.1 的 PhysX 在 CPU 上算机械臂，每 2 ms 交换一次刀具运动和受力。服务器用 USD 在 CPU 上检查切口几何、材料交接和关节记录。 | 每刀的粒子、切口、实际及目标轨迹、关节力矩、检查点与物理验收记录 |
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

两台机器使用本分支的同一提交，并从各自的仓库根目录执行命令。Linux 上需要 NVIDIA 驱动、curl、uv。本地录像还需要 FFmpeg、ffprobe 和 Noto CJK 字体。Taichi 使用 Python 3.11，Isaac 使用 Python 3.12。已有相应环境时可直接设置下面的两个可执行文件路径。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r configs/cucumber-peel/requirements.txt
uv venv --python 3.12 .venv-isaac
uv pip install --python .venv-isaac/bin/python --extra-index-url https://pypi.nvidia.com 'isaacsim[all,extscache]==6.1.0.0'
export SIM_PY="$PWD/.venv/bin/python"
export MPM_RENDER_PYTHON="$PWD/.venv-isaac/bin/python"
```

包内已含 `bench-inputs/` 测试输入、`bundles/` 下的 23 个果实输入包，以及 `.cache/franka/` 下的机械臂和厨房场景。每个果实输入包都有 USDZ、粒子初态、首刀计划和支撑面。[模型清单](configs/peel-pipeline/collection-targets.json) · [场景来源](configs/cucumber-peel/assets.lock.json)

## 在一张 H800 上测试

登录服务器后运行 `nvidia-smi`，选一张空闲卡。下面用 0 号卡。先在牛油果上短跑一次，检查物理计算、断点恢复和七个关节的力矩记录。

```bash
nvidia-smi
export PEEL_BENCH_GPU=0
CUDA_VISIBLE_DEVICES="$PEEL_BENCH_GPU" "$SIM_PY" -m scripts.peel_pipeline.smoke bundles/avocado/fruit-001 "$PEEL_ROOT/peel-tests/h800-first"
```

在同一张卡上比较 Warp 与 Taichi，再分别测试黄瓜和牛油果的单卡 1、2 进程吞吐。每档重复 3 次。

```bash
mkdir -p "$PEEL_ROOT/peel-tests"
bench_dir=$(mktemp -d "$PEEL_ROOT/peel-tests/bench-XXXXXXXX")
echo "$bench_dir"
"$SIM_PY" -m scripts.peel_bench.run replay bench-inputs/replay "$bench_dir/replay" --gpu "$PEEL_BENCH_GPU"
for fruit in cucumber avocado; do
    "$SIM_PY" -m scripts.peel_bench.run transfer "bench-inputs/$fruit" "$bench_dir/transfer-$fruit" --gpu "$PEEL_BENCH_GPU"
    "$SIM_PY" -m scripts.peel_bench.run load "bench-inputs/$fruit" "$bench_dir/load-$fruit" --gpu "$PEEL_BENCH_GPU" --levels 1 2
done
```

| 测试 | 实际运行的内容 | 如何读结果 |
| --- | --- | --- |
| `replay` | 旧黄瓜单刀，用当时配对的 Warp 和 Taichi 直接登记求解器，从相同初态重放同一段 3.284 秒的刀路。两者各推进 821,000 个 MPM 子步。 | 比较两种历史实现的整刀物理速度。报告包括刀具反力、断开的连接和最终粒子位置差异。当前整圈模型新增了切口两侧独立传力、支撑面接触和机械臂反馈，历史整刀倍率不能直接套用。 |
| `transfer` | 从当前黄瓜或牛油果正在削皮的存档取出速度和切开的网格，单独测由周围 27 个网格节点更新每个粒子速度的计算。Taichi 使用采集求解器中的同一函数，Warp 使用等价实现。两者结果都与 NumPy 双精度参考核对。 | `median_updates_per_wall_s` 越高，此项更新越快。其他 MPM 步骤、机械臂及 I/O 各有自己的开销。 |
| `load` | 从同一带载存档启动多个独立的 Taichi MPM + CPU PhysX 进程，每个都有独立的果实、机械臂、控制器和输出。预热后一起计时，实际推进粒子，写检查点并校验三路七关节力矩。 | `best_measured_process_count` 是所有重复均成功的档位里，总吞吐最高的进程数。`largest_completed_count` 是成功测过的最高档位。两者分别对黄瓜与牛油果计算。 |

在 `$bench_dir/load-cucumber/report.json` 和 `$bench_dir/load-avocado/report.json` 中看 `best_measured_process_count`。它给出合计吞吐最高的进程数。`trials` 里有每轮耗时和显存峰值。并发短测从已削到第 4 秒的存档开始，每个进程再推进 0.2 秒的动作。

本机 RTX 5090 上，双进程的总吞吐比单进程低约 4%，所以 H800 首轮只测 1、2 个进程。根据此前完整采集的显存峰值，测试按黄瓜每进程 7 GiB、牛油果 8 GiB 做预算，额外预留 1 GiB。双进程起测分别需要至少 15 GiB 和 17 GiB 空闲显存。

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

准备全部输入并启动采集。在同一终端依次执行。

```bash
"$SIM_PY" -m scripts.peel_pipeline.collect run cucumber-jobs.json "$PEEL_ROOT/peel-runs" --defer-render --prepare-only
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json "$PEEL_ROOT/peel-runs" --defer-render --prepare-only
"$SIM_PY" -m scripts.peel_pipeline.collect run cucumber-jobs.json "$PEEL_ROOT/peel-runs" --defer-render
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json "$PEEL_ROOT/peel-runs" --defer-render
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
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json "$PEEL_ROOT/peel-runs" --defer-render --resume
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

如需重建包，`--assets` 指向含 `cucumber/` 和 `avocado/` 的资产库，`--research-outputs` 指向含 `food2sim-comparison/` 的原始模型目录。标定随分支提供。输入准备使用 CUDA 上的 Warp 查询表面距离，切削动力学使用 Taichi。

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
