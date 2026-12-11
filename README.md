# 黄瓜与牛油果削皮数据采集

这个分支用于在 Linux 服务器上采集 Franka 削皮示范。每颗果实独立运行，下一刀在上一刀留下的果肉和切口上继续。每刀单独存档，转果、清理轻微粘连和机械臂复位发生在相邻两刀之间。训练与策略评估留待后续版本。

## 服务器和本地各做什么

| 机器 | 工作 | 产物 |
| --- | --- | --- |
| H800 服务器 | Taichi 在 GPU 上计算材料。Isaac Sim 6.1 的 PhysX 在 CPU 上算机械臂，每 2 ms 交换一次刀具运动和受力。服务器用 USD 在 CPU 上检查切口几何、材料交接和关节记录。 | 每刀的粒子、切口、实际及目标轨迹、关节力矩、检查点与物理验收记录 |
| 有受支持 RTX 显卡的本机 | 读取已经完成的物理状态，用 Isaac Sim 6.1 渲染，再按时间戳对齐观测与专家动作。 | 固定与腕部 RGB-D、相机标定、视频、每刀训练数据和筛选表 |

NVIDIA 对完整 Isaac Sim 要求带 RT Core 的 GPU。H800 属于 Hopper 计算卡。服务器模式使用单独的 Kit 进程，只加载 PhysX 和张量扩展，不启动 RTX。CPU 机械臂积分、切削反力和关节力矩继续参与同一刀的计算。H800 上的这条组合路径需要在目标服务器实测。多张 H800 可以各算一颗果实。[Isaac Sim 6.1 硬件要求](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/requirements.html) · [NVIDIA 的 Hopper 功能表](https://docs.omniverse.nvidia.com/simready/latest/common/technical-requirements.html)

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

复制独立的 `bundles/` 到服务器或挂载的数据盘。每个包包含对应的水果 USDZ、粒子初态、刀具、首刀计划、支撑面和逐文件 SHA-256。Git 中只放代码、标定、设备示例和 23 个源模型的清单。首次准备时从锁定的公开地址取 Franka 与厨房资产并校验。隔离网络可从同一提交已准备好的机器复制整个 `.cache/franka/`。[模型清单](configs/peel-pipeline/collection-targets.json) · [场景来源及校验和](configs/cucumber-peel/assets.lock.json)

如需重建包，`--assets` 指向含 `cucumber/` 和 `avocado/` 的资产库，`--research-outputs` 指向含 `food2sim-comparison/` 的原始模型目录。标定随分支提供。输入准备使用 CUDA 上的 Warp 查询表面距离，切削动力学使用 Taichi。

```bash
"$SIM_PY" -m scripts.peel_pipeline.cohort build-inputs cucumber bundles --assets /data/peeling-assets
"$SIM_PY" -m scripts.peel_pipeline.cohort build-inputs avocado bundles --assets /data/peeling-assets --research-outputs /data/food-models
```

## 先试一张卡，再发任务

`smoke` 使用新目录，在一个真实输入包上推进 14 个控制区间、保存状态，再从第 14 个区间恢复到第 17 个，逐位核对同一时间戳的粒子、切口和三路力矩。此测试不采集完整示范。出现错误时可查看对应目录的 `test.log` 和 `physx.log`。首次编译 Taichi 内核需要额外时间。

```bash
nvidia-smi --query-gpu=index,name,uuid --format=csv
CUDA_VISIBLE_DEVICES=0 "$SIM_PY" -m scripts.peel_pipeline.smoke bundles/avocado/fruit-001 /data/peel-tests/h800-first
```

复制 `configs/peel-pipeline/devices.example.json` 为 `devices.json`，在 `gpus` 数组中为每张计算卡填写实际 UUID。以下命令使用 `/data/peel-runs` 作为所有果实的父目录。首次生成两份清单，此后重用同一清单和输出目录。两个命令依次使用同一组卡，同一品类内部按果实并行。

```bash
"$SIM_PY" -m scripts.peel_pipeline.cohort plan cucumber bundles devices.json cucumber-jobs.json
"$SIM_PY" -m scripts.peel_pipeline.cohort plan avocado bundles devices.json avocado-jobs.json
"$SIM_PY" -m scripts.peel_pipeline.collect run cucumber-jobs.json /data/peel-runs --defer-render --prepare-only
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json /data/peel-runs --defer-render --prepare-only
"$SIM_PY" -m scripts.peel_pipeline.collect run cucumber-jobs.json /data/peel-runs --defer-render
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json /data/peel-runs --defer-render
```

`--prepare-only` 解包并核对输入，不推进削皮动作。先试跑单颗时，复制对应清单，只在 `jobs` 数组保留那颗的原条目。之后运行完整清单，已完成的果实会自动跳过。有受支持 RTX 的机器也能一站式采集，在设备配置填写 `kit_index` 后省略 `--defer-render`。

| 内容 | 位置或设置 |
| --- | --- |
| 黄瓜 | 8 个模型，2.0 mm 粒子间距 |
| 牛油果 | 15 个模型，1.6 mm 粒子间距，首刀检查果核间隙 |
| 完成条件 | 全周表面向内 12 mm 的材料层，按原定中段 80% 去皮面积结束，每颗刀数可变 |
| 进度与错误 | `/data/peel-runs/.status/<任务>.json`、每颗的 `worker.log`、`physics-collection.json` 和每刀 `clock-history.json` |
| 失败和恢复 | 单果失败会记录原因，队列继续处理其他果实，最后以非零退出码汇总。修正后重跑原命令。硬中断可重做未完整保存的尝试，主动暂停会先写有效的控制区间检查点。 |
| 数据量 | 历史完整黄瓜与牛油果各有一颗、各用 9 刀。按每颗 9 刀预算为 72 刀黄瓜和 135 刀牛油果。人工目标是分别选 50 刀和 100 刀。 |

主动暂停和续跑的示例。暂停作用于指定果实，其他卡继续工作。若要让整批停下来，应同时停止领取剩余任务，或为正在执行的各果实分别请求暂停后关闭调度端。

```bash
"$SIM_PY" scripts/cucumber_peel/pause_collection.py /data/peel-runs/avocado-fruit-001
"$SIM_PY" -m scripts.peel_pipeline.collect run avocado-jobs.json /data/peel-runs --defer-render --resume
```

## 搬回本地并渲染

等一颗的 `physics-collection.json` 中 `reached` 为 `true` 后，复制整个果实目录。保留相对符号链接及其指向的检查点、前序尝试和模型。`rsync -a` 应复制目录内容到本地数据盘，而不是只复制最终的 NPZ 或 USD。首次部署可先用一刀已通过物理验收的存档验证本地渲染。数据在两台机器可以放在不同绝对路径。

```bash
mkdir -p /data/local-peel/avocado-fruit-001
rsync -a server:/data/peel-runs/avocado-fruit-001/ /data/local-peel/avocado-fruit-001/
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

机械臂和厨房使用锁定版本的 RoboBench 资产，腕部 D435 使用 RealSense 官方模型和 Franka 官方支架。[RealSense 许可](demo/cucumber-peel/sleeve/RealSense-LICENSE.txt) · [Franka 原厂支架](https://franka.de/hubfs/RealSenseD435_Camera_Mount.stl)
