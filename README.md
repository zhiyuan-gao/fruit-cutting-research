# Fruit cutting physics for Isaac Sim

Generate eight fruits with separate anatomical meshes and simulate their soft tissues with CulinaryCut MPM. The fruit templates link shape, internal anatomy and material parameters. The avocado and peach have fixed pits that stop the blade. Apple and watermelon seeds are individually movable rigid bodies.

**[Watch the eight-fruit demo](demo/fruit-cutting-films.html)**. Download the HTML and open it in a browser. The file contains one 32.25-second, double-speed film with synchronized exterior and interior views.

**[Download the eight USDZ models for Isaac Sim](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.1.0/fruit-models-usdz-v0.1.0.zip)**. Extract the ZIP and open any fruit's USDZ directly in Isaac Sim. All textures are embedded. These are the reference samples generated with seed 2026 and index 0.

## 黄瓜削皮进展 · 2026-12-03

### 相比上次提交的变化

上一版已用 Isaac Sim 6.1 和 Taichi 采集旧刀、旧底座的削皮演示，并提供新刀架和底座的运动学预览。本次将新装配接入物理求解，在同一根黄瓜上完成了两次连续削皮，并验证了从两台相机的 RGB-D 图像到专家动作和关节力矩的时间对齐。本页给出新装配的实测汇总，原始采集文件暂存于本地。[上一版 f684ff3](https://github.com/zhiyuan-gao/fruit-cutting-research/tree/f684ff3aa6af561ab10886eb184da2701a184b48)

- **刀具和腕部相机。** 新刀架的内衬贴合闭合夹爪的两侧和指尖。相机一侧给黑色 Franka 官方支架留出空间，模型中刀架与支架的最小间隙为 2.55 mm。Taichi 区分刀刃与刀架外壳，记录外壳接触，只有刀刃工作区可以切开组织。相机使用官方 D435 网格及标称 RGB 光学位姿，物理模型采用的 180 g 负载覆盖刀具和刀架。[完整装配 USD](demo/cucumber-peel/sleeve/hand-assembly.usda) · [安装图](demo/cucumber-peel/sleeve/wrist-installation.png) · [贴合面剖面](demo/cucumber-peel/sleeve/sleeve-contact-section.png) · [Franka 支架模型](https://franka.de/hubfs/RealSenseD435_Camera_Mount.stl) · [D435 网格](https://github.com/realsenseai/realsense-ros/blob/960306819f45006ca3f903aa046bed32c509679a/realsense2_description/meshes/d435.dae) · [光学坐标来源](https://github.com/realsenseai/realsense-ros/blob/960306819f45006ca3f903aa046bed32c509679a/realsense2_description/urdf/_d435.urdf.xacro) · [RealSense 许可](demo/cucumber-peel/sleeve/RealSense-LICENSE.txt)
- **连续采集与暂停。** 每刀单独保存。下一刀沿用上一刀剩下的材料、变形和断开的连接，同时核对刀具、安装姿态、底座、负载和支撑高度图。两刀之间的清理、转瓜与机械臂复位发生在记录之外。暂停在有效的 2 ms 控制区间结束时保存。第一刀从第 57 个区间恢复后，暂停前的控制记录、关节力矩及已采样材料状态逐项一致。[状态交接检查](scripts/cucumber_peel/continuation.py) · [采集入口](scripts/cucumber_peel/run.py)
- **策略训练数据。** 固定相机（640 × 416）和腕部 D435（640 × 360）以 10 Hz 同步保存 RGB、与彩色图逐像素对齐的光轴深度及相机内外参。深度单位为米，0 表示无效，数值来自仿真几何，真实 D435 的近距离缺测需要另外评估。每张图像按时间戳关联 500 Hz 的机械臂状态和经反馈修正的下一步目标刀位、刀姿。刀口载荷按控制区间保存，七关节力矩以 2 kHz 分别记录请求值、实际施加值和 PhysX 轴向投影反馈。缺少专家目标刀姿的旧存档会被标出。已保存的三维回放可离线调整相机重新渲染；当前位姿和分辨率在脚本中设置。[动作定义与时间对齐](scripts/cucumber_peel/training.py) · [相机位姿](scripts/cucumber_peel/stage.py) · [RGB-D 渲染](scripts/peeling/franka_camera.py)

### 新装配的两刀验证

两刀使用整圈 2.0 mm 粒子，在 RTX 5090 上通过 Isaac Sim 6.1.0.0 和 Taichi 1.7.4 完成仿真。物理耗时包含局部重算，渲染单列。

| 刀次 | 起始粒子数 | 动作时长 | 每个相机的 RGB-D 帧数 | 最长自然脱落皮条 | 物理耗时 | 渲染流程耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 63,085 | 9.306 秒 | 94 | 25.0 cm | 36 分 47 秒 | 1 分 37 秒 |
| 2 | 60,539 | 10.950 秒 | 110 | 26.0 cm | 45 分 28 秒 | 1 分 52 秒 |

两刀都到达计划出刀位置。按距离两端各 10 mm 以外的原始瓜身中段表面积计算，累计自然去皮率为 **24.24%**，人工清理增加的面积为零。第二刀在动作第 1.234 秒后检测到局部材料翻转，从第 1 秒的存档重算至第 2 秒，随后恢复 4 微秒的常规步长。

**关节出力。** 第一刀有 11.13%、第二刀有 22.21% 的 2 ms 控制区间里，至少一个关节的请求力矩达到电机上限。J6 的峰值请求分别为 44.34 和 97.24 N·m，两次的实际施加峰值均为 12.00 N·m。两刀所有 0.5 ms 子步的实际施加力矩均在设定范围内。训练文件的动作标签使用目标刀位、刀姿；力矩日志可用于区分正常跟踪、持续受阻和恢复过程。

**关节摆幅。** 取每个关节在一刀内实际角度的最大值减最小值，再对各刀等权平均。旧装配 10 刀包含早期 8 刀和其后采用反馈控制的 2 刀。后者削皮角度为 0°、62°，与新装配的 0°、64° 接近。样本量和实际刀路有差异，表中数值描述这些已执行的动作。

| 平均摆幅（度） | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧刀、旧底座（10 刀） | 107.4 | 31.2 | 77.1 | 17.2 | 84.2 | 38.0 | 57.9 |
| 其中最近的旧装配 2 刀 | 105.7 | 35.8 | 89.0 | 16.2 | 101.7 | 38.0 | 76.5 |
| 新刀、新底座（2 刀） | 79.5 | 53.0 | 51.3 | 19.1 | 52.6 | 58.3 | 49.1 |

### 运行和下一步

完成下方的环境安装后，用同一输出目录启动、暂停或续跑。安装说明中的 `prepare`、`simulate` 和 `render` 也可分别运行。

```bash
.venv/bin/python scripts/cucumber_peel/run.py collect --output outputs/new-sleeve --strokes 2
.venv/bin/python scripts/cucumber_peel/run.py pause --output outputs/new-sleeve
.venv/bin/python scripts/cucumber_peel/run.py collect --resume --output outputs/new-sleeve --strokes 2
```

下一步将用新装配覆盖更多转瓜角度，按每刀的实际跟踪误差、J6 力矩触顶时间和去皮面积评估轨迹，并在独立轨迹上闭环评估位姿模仿策略。当前的削皮结果和力矩来自仿真，真机跟踪能力与腕部深度质量仍待实测。

### 旧刀与旧底座的已发布演示

The following two strokes used the feedback controller and the original mount and base. Each `demo.mp4` shows the computed fruit deformation. Wall time includes rejected physics attempts and excludes rendering. The contact span measures axial travel from the first blade-edge contact to the furthest contact. The connected strip recovered from each stroke measured 25.6 cm.

| Recording | Initial particles | Action | Blade contact span | Physics wall time | Rind at the end of the stroke |
| --- | ---: | ---: | ---: | ---: | --- |
| [Stroke 1 video](demo/cucumber-peel/feedback/stroke-001/data/demo.mp4) | 63,085 | 10.458 s | 25.12 cm | 36 min 15 s | Strip released during the cut |
| [Stroke 2 video](demo/cucumber-peel/feedback/stroke-002/data/demo.mp4) | 60,499 | 11.872 s | 26.11 cm | 52 min 18 s | One tether remained and was released during simulated cleanup |

The feedback collection paused during stroke 3. An earlier controller completed eight primary passes on a separate cucumber and removed 68.8% of its middle surface area including simulated cleanup. Its per-pass measurements are available for comparison. [Feedback collection index](demo/cucumber-peel/feedback/dataset.json) · [Earlier eight-stroke summary](demo/cucumber-peel/earlier-eight-strokes.csv)

### 上一版的底座选型与刀路预览

The closed-gripper sleeve carries a horizontal blade modeled on the outline of the 80 mm Victorinox Swiss Classic 6.7603. The selected base is 9.5 cm closer to the board and 9.8 cm lower, at 76 cm above the floor. The two USD scenes replay the recorded tool paths with newly solved joint poses. The cucumber geometry in each scene shows the surface at the start of that stroke. After installing the physics dependencies below, run `.venv/bin/python scripts/cucumber_peel/run.py prepare` once from the repository root to resolve the pinned robot, fruit and kitchen assets before opening the scenes in Isaac Sim. The two previews now display the assembled wrist camera and sleeve on the archived motion. [Hand assembly](demo/cucumber-peel/sleeve/hand-assembly.usda) · [First motion preview](demo/cucumber-peel/sleeve/workcell/stroke-01.usdc) · [Second motion preview](demo/cucumber-peel/sleeve/workcell/stroke-02.usdc)

![Old and proposed robot placements at the same blade pose](demo/cucumber-peel/sleeve/workcell/robot-posture.png)

With the same historical wrenches and an assumed 180 g tool and sleeve, the estimated peak demand on the most heavily loaded joint went from 157.3% to 156.7% of its limit on stroke 1 and from 149.3% to 130.0% on stroke 2. The first stroke spent 10.8% of its intervals over a limit in the new layout, compared with 10.6% previously. These are inverse-dynamics estimates. Both setups use the original action timing. [Placement and clearance](demo/cucumber-peel/sleeve/workcell/placement.json) · [Torque comparison](demo/cucumber-peel/sleeve/workcell/placement-overview.png)

## Cucumber peeling with Isaac Sim 6.1 and Taichi

Isaac Sim 6.1 integrates the seven-axis Panda using a fixed-base PhysX articulation. Taichi CUDA advances a 12 mm thick shell around the cucumber with 63,085 particles at 2 mm spacing. At each 2 ms coupling boundary the arm receives the preceding Taichi wrench, takes four 0.5 ms torque-driven steps, and returns the measured knife poses to the material solver. Headless Isaac RTX renders the accepted states after each individual stroke.

- The first blade pass starts on the shoulder of the cucumber. Its nominal path has a 4.3 mm peak entry depth, a 2.85 mm working depth, and a 26.04 cm axial distance between surface crossings. During the steady cut, pressure from the top flap guides the blade from 18° toward 4° relative to the surface. Pressure from the flesh below lets the controller steepen it again. At the rounded tip the blade can withdraw on a rising line while the arm continues to the planned axial endpoint. If the wrist stalls during withdrawal, it retries from before the exit. It plays the existing 1 s vertical lift on the physical clock, so slowing forward travel can no longer prevent the blade from rising. The steady-cut rake adjustment and executed poses are recorded at 500 Hz in `controls.npz`. The calibrated URDF and fixed hand-to-knife transform provide the kinematics for subsequent passes and withdrawal. The hand, fingers and blade contribute their combined mass and inertia to the wrist. Isaac and Taichi exchange the measured blade wrench and actual poses over a local socket.
- The torque log records controller commands, PhysX actuation readback and PhysX axis-projected joint forces in three distinct arrays. The rigid-body mass matrix used for control includes the configured joint rotor inertia. A known-load check independently compares the observed velocity impulse with the knife Jacobian prediction.
- The 2 mm particle rest positions, material coefficients, cut-bond rule and normal 4 µs step remain those of the baseline. The contact kernel first checks for predicted overlap over the current material timestep. Nearby disconnected material still gets the same cut-bond/grid-node check. The benchmark compares per-particle impulses and the complete accepted contact-pair set between both predicates on identical saved states.
- The regular material timestep is 4 µs. A material inversion restores a valid checkpoint and retries locally with 2 µs steps, then 1 µs if needed. After a successful block it resumes 4 µs. If the planned withdrawal still inverts tissue, the controller first tries the same path again at half the axial and lifting speed. A shorter withdrawal, when used, starts before the unstable segment and records its reason. The checkpoint includes the PhysX joint positions, velocities, simulation clock, controller memory and last exchanged wrench.
- The cucumber rotates between recordings. When a local strip stands more than a particle spacing above the flesh supporting it, the planner estimates the underlying roof from nearby deep pulp particles. A previously lifted lip remains present in the contact simulation. Each new stroke inherits retained particles, previously severed bonds and its predecessor's deformed material. When a lifted strip has a few tethers, the material evolves with the blade clear for 24 ms before the strip is removed and the cucumber is rotated. This wait is outside both recordings. The transition archive retains position, velocity, deformation and bond history. Physical separation and artificial release are logged separately. For a stalled follow-up route the runner preserves the failed attempt. On a stalled shoulder route it screens alternative elbow postures against the loads observed at each place along that approach, including the point where travel stalled. It checks clearance and locally stretches the timing if a candidate needs more time to respect joint speed limits. It replays the same knife path and retains the original grip. Once this posture adjustment is used, subsequent strokes screen the next route against loads recorded on the preceding stroke before cutting. If a lane still stalls, the runner returns to the preceding accepted fruit state and selects a different angle. It excludes the failed sector on that fruit state using half the measured strip width.
- Fully detached material continues moving as Taichi particles. It contacts a 1 mm height map sampled from the chopping board and worktop meshes, with the kitchen floor at world height zero. The normal response prevents penetration and applies Coulomb friction with an assumed coefficient of 0.30. Detached particles retain the sub-float32 remainder of each position update, including when a checkpoint is restored. This prevents a flying fragment from accumulating different rounding errors at its two ends. The post-run audit checks the clearance of every detached particle in every recorded frame. The fixed core supports the cucumber body. The material model omits aerodynamic drag. The audit reports the maximum displacement of detached fragments and how many particles travelled more than one metre from their rest positions.

### Feedback control and route selection

New collections compare up to three distinct cucumber angles from the current fruit state. Each candidate gets a full knife path, an elbow search, joint-speed checks and a sampled clearance check. The load estimate uses up to four preceding recordings, including the location along the cucumber and the phase of the cut. The selection weighs the estimated joint effort against the area of fresh rind a pass would reach. `route-screen.json` records the candidates, scores and planning time.

During a peel the controller can briefly unload the wrist, adjust blade pitch and move the edge locally deeper or shallower. It checks measured axial progress over 100 ms, contact with flesh at the blade edge, tracking lag and applied joint torque. The first deeper correction allows up to 0.8 mm of additional commanded depth while the flap loads the blade from above. Upward force from the body calls for a shallower correction. The limits are controller settings. Actual removed pulp volume is calculated from removed pulp particles and their rest volume. The `unjam` samples in `controls.npz` record the intervention, and the recording audit lists trigger times and removed volume.

The GPU contact observer counts pulp near the tip, pulp along the curved cutting edge and attached material near the blade during withdrawal. The `contact_observation` setting also accepts `original`, `cached` and `compare`. Comparison mode checks all three counts on the same live state every control interval and records their timings in `result.json`. The joint and wrench streams retain their existing sample rates.

### Run the reference stroke

The tested machine uses Linux, an RTX 5090 and NVIDIA driver 595.99.02. Install Git, curl, FFmpeg (including ffprobe), and the Noto CJK font (Ubuntu package `fonts-noto-cjk`). Use separate Python environments for Taichi and for the Isaac PhysX worker and RTX renderer. The following commands run from the root of this branch.

```bash
git clone --branch feature/taichi-cucumber-peeling --single-branch https://github.com/zhiyuan-gao/fruit-cutting-research.git
cd fruit-cutting-research
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r configs/cucumber-peel/requirements.txt
uv venv --python 3.12 .cache/isaac61
uv pip install --python .cache/isaac61/bin/python --extra-index-url https://pypi.nvidia.com 'isaacsim[all,extscache]==6.1.0.0'
.venv/bin/python scripts/cucumber_peel/run.py collect --strokes 1
```

If Isaac Sim 6.1 is already installed in a Python environment, set `MPM_RENDER_PYTHON` to its absolute Python executable path. The PhysX worker and the renderer both use this interpreter. The Taichi process and offline geometry planner run without MuJoCo or an Isaac 5.1 installation. The headless renderer sets the Isaac Sim EULA acceptance flag. The first run downloads the public v0.1.0 fruit archive and the pinned Franka and kitchen assets. Each input is checked against SHA-256. The scene builder relinks the upstream kitchen island textures to their pinned copies, so the counter and stand can look different from the archived video. The model builder verifies the calibrated vertices and normals in all three cucumber layers. The repository includes the solver's initial grid, bond graph, joint reference and surface ownership map as ordinary Git files. [Input checksums](configs/cucumber-peel/inputs.sha256.json) · [External robot and scene assets](configs/cucumber-peel/assets.lock.json)

For separate stages, use the same Python entry point with `prepare`, `simulate`, and `render` in that order. `inspect` rebuilds and checks the geometric centre section. To also regenerate every particle centre and its rind label, install `open3d==0.19.0` into the physics environment and run `inspect --check-shell`. An existing copy of the exact fruit ZIP can be supplied with `--reference-archive PATH` to `prepare`, `inspect` or `collect`.

### Outputs and interpretation

The first stroke is written to `outputs/cucumber-peel/stroke-001/data/`. Supply `--output DIR` to choose another collection directory. Allow several GB per stroke for checkpoints, particle frames and the USD scene.

| File | Recorded contents |
| --- | --- |
| `joint-torques.npz` | Joint positions and velocities, reference angles, commanded_Nm, applied_Nm, measured_projected_Nm, effort limits, blade wrench and link poses |
| `controls.npz`, `rollout.npz` | Executed blade poses, cutting phase, contact and depth corrections, sampled particle states and bond-cut times |
| `material-end.npz`, `lineage.npz`, `cleanup.npz` | Final material state, original particle and edge IDs, naturally detached material and simulated cleanup events |
| `clock-history.json`, `physics-resources.csv` | Attempt wall times and step sizes, process GPU memory, device utilization and power |
| `scene.usdc`, `demo.mp4`, `validation.json` | Isaac replay, two presentation views at 50 Hz, per-stroke material and joint-to-blade pose checks |
| `rgbd.npz`, `training.npz`, `training.json` | Calibrated 10 Hz observations, observation-to-control indices, measured state and expert action increments, plus a link to the raw torque streams |
| `handoff-check.json`, `collection.md` | Material and assembly continuity for each subsequent stroke, and collection-wide coverage split by natural separation and simulated cleanup |

A follow-up cut that stalls can withdraw locally if its latest measured checkpoint already contains a connected strip at least as long as the blade's front-to-back extent. The original stall, checkpoint position, new withdrawal and final separation are recorded separately. Isaac and Taichi simulate the lift under the same torque and contact limits. Each recording distinguishes the original planned axial span, the new nominal span after shortening, the measured axial distance from first blade-edge contact with the flesh to furthest contact, and the longest connected strip removed. A shorter withdrawal inherits the exact approach and cutting history. The following pass plans a new full-length route on the surviving fruit.

On a curved rind, two neighbouring mesh vertices can straddle an empty lattice site. When the direct route between their particles is missing, the replay checks recorded material bonds in the adjacent cells. It removes the triangle when its last local bonded route is cut. This uses the saved particle motion and bond timestamps.

The initial checkpoint spacing is one simulated second. When a preceding cut needed smaller material steps, subsequent cuts save a checkpoint every 100 control intervals (0.2 simulated seconds). On the tested GPU a full checkpoint took about 0.9 wall seconds in strokes five through seven. The closer checkpoints limit the amount of fine integration to replay and preserve the ordinary solver step.

If a joint moves more than 1% above its rated speed, the runner restores a checkpoint before the excursion. The retry bounds the combination of feedforward joint velocity and position-error correction to the same 90% speed target as the reference controller. The motor still acts through its ordinary torque limits. PhysX integrates and reports the resulting joint velocity, which is checked again. The attempt history identifies the rejected run and the controller reports how often it limited the requested tracking speed.

The [archived single-stroke video](demo/cucumber-peel/demo.mp4) and the timing in this paragraph come from the earlier **MuJoCo + Taichi** baseline. Its recording covers **8.000 s of action** in 401 frames. Physics took **36 min 04 s** wall time on the RTX 5090, excluding rendering. Peak process GPU memory was **1,380 MiB**. The longest lifted strip measured about **27.8 cm** including one particle spacing. One 2.12 mm tether remained at the end of the recorded motion. Cleanup released that tether before reuse of the material. The observed middle-area removal was 1.60 cm² by natural separation plus 93.73 cm² from the lightly attached flap. At least one motor hit its torque limit in 28.95% of control intervals. CUDA atomics can produce run-to-run differences. [Stroke summary](demo/cucumber-peel/stroke-summary.json) · [Replay and physics audit](demo/cucumber-peel/validation.json)

`collect --strokes N` plans up to N strokes on the same material and stops when the cleaned area reaches 80% of original skin area between the two 10 mm end margins. The first stroke additionally audits the former bridge against the particle/grid and replay data. Per-stroke measurements and video timing are written to `recording-audit.json`. You can check the clock transitions on a completed first stroke using the command below. It runs two short real segments, compares the accepted particle frames, joint torques and cut times across both transitions, and writes `clock-restart-check.json`.

```bash
PYTHONPATH=src .venv/bin/python scripts/cucumber_peel/check_clock_restart.py outputs/cucumber-peel/stroke-001/data
```

## Peeling with MPM and a Franka arm

The Gymnasium environment covers cucumber, apple and avocado. The Isaac Sim environment adds a single Franka Panda, a fixed knife mount and a supported cucumber, with fixed-view and wrist-view RGB-D cameras. [Three-fruit environment](records/peeling-env/README.md) · [Franka controls and sensors](records/peeling-env/franka/README.md)

| Inspect | What the record contains |
| --- | --- |
| [15 peeling episodes](demo/peeling-episodes.html) · [Three fruits at 50 mm/s](demo/peeling-50mm-s.html) | Download either HTML file and open it locally for offline playback. The 15 episodes use the earlier material profile. |
| [Complete 60 mm cucumber sample](records/peeling-env/franka/resolution-material-probe/full-60mm-2mm-4us/README.md) | Prescribed tool poses, force and moment, material snapshots and connectivity. The 4,282-point run produced a 46 mm detached peel with flesh in 116 s on an RTX 4070. |
| [60 mm Franka replay](records/peeling-env/franka/preplanned/60mm/nominal.mp4) · [Four optimization runs](records/peeling-env/franka/optimization-60mm/comparison.mp4) | The Franka replay uses the 1 mm reference run. The comparison includes runs stopped by local element inversion. |
| [Two-view RGB-D frame and calibration](records/peeling-env/franka/whole-ik-peel/rgbd-frame.npz) · [Actions, seven joint torques and wrist wrench](records/peeling-env/franka/three-axis-contact/telemetry.npz) | Robot observation examples from two separate trials. Each file has its own timestamps. |
| [Settings reported by other papers (中文)](records/peeling-env/paper-settings.md) · [Particle counts, force and timings (中文)](records/peeling-env/franka/speed-study.md) | Source configurations, local measurements and whole-cucumber runtime projections. |

## Cutting physics experiments

| Experiment | Watch | Inspect the measurements |
| --- | --- | --- |
| Whole cucumber, one cut. Withdraw the knife, push one piece, then bring the faces back into contact. | [Cut and recontact](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.2.0/cucumber-cut-and-recontact.mp4) | [Per-frame record](records/cucumber-piece-trial.json) · [Tracked particle crossing the blade](records/cut-alignment.png) · [Continuous collision check](records/cut-alignment-ccd.json) |
| CRESSim-MPM. Give the right piece an outward velocity and compare with an unloaded run. On the native shared grid the right and left pieces moved an additional 8.93 and 8.59 mm. The separate-grid comparison reuses the passive trajectory and tests outward motion only. | [Side-by-side controls, Chinese captions](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.2.0/cressim-cucumber-results-zh.mp4) | [Displacements, solver revision and limitations](records/cressim-cucumber.json) · [Build and run](scripts/cressim_trial/README.md) |
| Elastic cucumber-flesh coupon, 6 × 12 × 6 mm. Compare a partial and a through cut, apply a load to one side, then close and reopen the cut. | [Half cut and through cut](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.2.0/coupon-cuts.mp4) | [Result figure](records/coupon-results.png) · [26 numerical cases](records/cutting-physics-coupon.json) · [Six-axis wrench CSVs](records/coupon-wrench) |

These simulations use prescribed knife motion. In the coupon, shifting the knife by 0.5 mm relative to the particle rows changed the downstroke work from 2.81 to 8.40 mJ at the same speed and resistance. This sensitivity remains an obstacle to estimating cutting resistance from real force data. Stress-driven cracking and robot calibration are planned. [Research plan and parameters (中文)](CUTTING_PHYSICS_PLAN.md) · [Research handoff (中文)](HANDOFF.md)

Open any of the five USD time series in Isaac Sim and scrub the timeline to inspect recorded states. [Download the replays](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/tag/v0.2.0)

## Reproduce the reference samples

The commands below target Linux x86-64 with an NVIDIA GPU, NVIDIA Container Toolkit, Docker, Python 3 and curl. The container uses Isaac Sim 5.1.0. Review the [Isaac Sim container requirements and terms](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_container.html) before running it.

Run these commands in the repository root. The fetcher downloads each public input from its recorded URL and checks its SHA-256. It reuses already verified files. The largest inputs are the three reference point clouds for the interior colors.

```sh
python3 scripts/fetch_sources.py
python3 prepare_bullet.py
docker build -t fruit-cutting-research:local .
./python.sh scripts/prepare_models.py
./python.sh generate.py --fruit all --seed 2026 --count 1 --out examples
./python.sh validate.py --reference
```

Open `examples/<fruit>/2026_0000/fruit.usdz` in Isaac Sim to inspect the textured meshes, material bindings and individual rigid bodies. The default banana sample is green. Each sample directory also contains `mpm.npz` (registered soft particles and rigid geometry) and `sample.json` (maturity, shape, material values and USD prim paths). Template USDZ files are built locally under `templates/<fruit>/base.usdz`.

`scripts/prepare_models.py --fruit banana` builds a single template after fetching the inputs. To generate more samples, choose a new output directory or use `--start` for new indices. For example, the following command samples three yellow bananas.

```sh
./python.sh generate.py --fruit banana --stage yellow --count 3 --seed 42 --out outputs/yellow
```

## Run a cut and inspect the solver state

```sh
./python.sh simulate.py examples/orange/2026_0000 --speed 4 --report outputs/orange.json --stage outputs/orange.usdc
./python.sh validate_isaac.py --cut outputs/orange.usdc
```

Open `outputs/orange.usdc` in Isaac Sim and scrub the timeline to see MPM particles grouped by tissue, the actual blade pose, and the rigid bodies for fruits that contain them. Each timeline frame represents one recorded state. The `mpm:simulationTime` attribute on `/World` gives physical time in seconds. Omit `--stage` to run just the simulation. The 4 m/s command reproduces the reference test speed. It is a numerical test setting.

The default straight stroke places the grip beyond the fruit and stops at the board or a fixed pit. For custom control, construct `FruitSimulation` from a generated sample, use `command(position, velocity, quaternion, angular)` and advance with `step(ticks)`. `state()` returns soft particle positions, velocities, tissue IDs, segment IDs, the knife pose and the transforms of the rigid prims. Positions are in metres in USD Z-up coordinates. Quaternions use wxyz. `src/mpm_cutting` also contains the upstream solver adapter and its Isaac surface view.

## Single-cut cucumber trial in Isaac Sim

Run the numerical experiment on the reference cucumber and open its time-sampled stage in Isaac Sim.

```sh
./python.sh piece_trial.py examples/cucumber/2026_0000 --out outputs/cucumber-piece-trial
./python.sh validate_isaac.py --cut outputs/cucumber-piece-trial/cucumber.usdc
```

The stage shows `/World/Fruit/Whole` during the partial cut. Once the material separates, `Piece_001` and `Piece_002` become visible under `/World/Fruit`. Each Xform follows its mass center and contains points grouped by tissue with stable particle IDs. Scrub the timeline and inspect `mpm:phase` and `mpm:simulationTime` on `/World`. The saved USD plays back computed MPM states. In a running Python simulation, `FruitSimulation(..., track_pieces=True)` exposes `state()["piece_ids"]`. After separation, `set_piece_force(piece_id, [fx, fy, fz])` applies a held total world-space force in N, distributed by particle mass. A zero vector releases the load.

The trial uses one transverse stroke across a 24 mm slot between supports. It traces the lower edge of the registered knife mesh and samples the board in the board's own SDF coordinates. In the initial material configuration, neighbors within 1.25 particle spacings form a graph. Links whose endpoints have acquired opposite cut-side labels cease to connect the material. This detects a remaining bridge at the sampled resolution and preserves piece IDs when cut faces touch again. The graph is evaluated from the MPM cut history, independently of the display.

The trial applies the same velocity decay of 300 per second throughout, then branches from the withdrawn state for a matched unloaded control. It measures each piece's axial displacement, compressive grid contacts and the signed axial separation of originally neighboring particles across the cut. The support, 4 m/s knife speed and distributed load are numerical test conditions. Validation covers a single cut on the reference cucumber. [Reference trial measurements](records/cucumber-piece-trial.json)

## Reproduce the coupon measurements

After preparing the reference samples above, run the following commands from the repository root. The full suite uses the original whole-cucumber recording as a positive control for the blade-crossing detector. The published recording is about 116 MiB.

```sh
./python.sh scripts/prepare_tools.py
mkdir -p outputs/cucumber-piece-trial
archive=outputs/cucumber-piece-trial/cucumber.usdc
if [ ! -f "$archive" ]; then
    curl -fL https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.2.0/cucumber.usdc -o "$archive.part" && mv "$archive.part" "$archive"
fi
echo "4e141d2a76f088bc2651cb8e28f2cc06703fe203c6e224a62bdfa6336f00d97e  $archive" | sha256sum -c -
./python.sh cut_physics_trial.py full --speed 0.05 --keff 80 --out outputs/cut-physics/full80
scripts/cut_physics/run_trials.sh
```

The single-run command writes the centered cut's force, torque and energy traces. The suite runs the sampling and timestep comparisons, the native CulinaryCut controls, and the cut-piece manipulation tests. It also regenerates the report, figure and coupon USD replay. To compare the published curves directly, use `full80.csv` (centered), `offset80.csv` (0.5 mm lateral shift) and `native-full.csv` (centered CulinaryCut control). All three use 0.05 m/s. The two reference-grid runs use a fixed effective cutting resistance of 80 J/m². Each CSV row ends one averaging window. Times are seconds, depth is millimetres, and the three force and three moment columns give world-frame knife reactions in N and N·m about the wrist reference point. [Published traces](records/coupon-wrench) · [Solver and trial settings](cut_physics_trial.py)

### Single-cut BladeMaster reproduction

The current research entry point adds the paper's MUSL momentum transfer and persistent contact friction to the reference-grid coupon. It runs intact indentation, through-cutting and post-cut manipulation. A single trial writes results to its own directory. The full study also measures variation across 20 particle layouts. [Method and scope](CUTTING_PHYSICS_PLAN.md#blademaster-单刀复现) · [Force curves](records/blademaster-coupon/forces.png)

```bash
./python.sh cut_physics_trial.py full --blademaster --sample-seed 11 --out outputs/blademaster-single
./python.sh scripts/cut_physics/piece_probe.py outputs/blademaster-single
./python.sh scripts/cut_physics/blademaster_check.py
./python.sh scripts/cut_physics/blademaster_study.py
./python.sh scripts/cut_physics/blademaster_study.py --report
```

## Model contents

| Fruit | Modeled structures |
|---|---|
| Apple | Peel, flesh, soft core, five moving seeds and stalk |
| Avocado | Peel, flesh and fixed pit |
| Banana | Peel including the stalk, and flesh. Green and yellow stages have different flesh stiffness |
| Cucumber | Peel, flesh and a continuous soft seed chamber |
| Orange | Peel, ten segments and segment membranes |
| Peach | Peel, flesh, fixed stone and stalk |
| Strawberry | Outer layer, flesh and central pith. Surface achenes appear in the texture |
| Watermelon (`melon`) | Green and white rind layers, flesh and 54 moving seeds. The rind layers share a display mesh |

Each `templates/<fruit>/template.json` records sampling bounds, units, stage overrides and the basis for each material value. `anatomy.npz` stores the registered tissue and lobe labels and their voxel-to-USD transform. Shapes and tissues share a smooth deformation during sampling. The [measurement table](records/fruit-tissue-measurements.csv) records reported values, test conditions and paper links. Tissue stiffness and density include measurements and engineering estimates. Seed adhesion, cutting force and tissue-specific fracture toughness still require experimental calibration.

## Validation

`validate.py --reference` compares the eight reference samples against the [recorded particle, rigid-body and texture hashes](records/reference-samples.json). It also checks USD texture resolution, component topology, physics assignments and repeatability. Run the contact probes on a generated sample with `./python.sh validate.py --physics examples/avocado/2026_0000` or `./python.sh validate.py --physics examples/apple/2026_0000`. Isaac Sim stage checks run with `./python.sh validate_isaac.py`.

The [fixed-pit cut](records/avocado-through-to-pit.json), [orange stroke](records/orange-through-cut.json), [apple seed trajectory](records/apple-seed-track.json) and [handle clearance](records/gallery-handle-clearance.json) are numerical records from the film's reference runs. GPU contact trajectories and small surface or shading details can vary with the numerical stack.

## Upstream sources

- **CulinaryCut** supplies the baseline solver, seven fruit exteriors, cutting tool and board. The local adapter applies the swept-fracture patch to a temporary copy at runtime. [Pinned EEF-Cutting-Simulation revision](https://github.com/Chayoso/EEF-Cutting-Simulation/tree/c18304aa83744da0021472c0a63430005a4fc28c)
- **EmbodiedSWE** supplies the whole avocado and peel albedo. Its preparation script repairs one missing triangle, scales the fruit by 1.4 and generates the ellipsoid pit used in the RoboNinja demo. [Pinned avocado asset](https://huggingface.co/datasets/EmbodiedSWE/robobench-assets/tree/62fab5b70ccb0103c60c4ca39236abae2cc8e900/robobench/suites/packing/assets/clear_organic_objects/avocado)
- **GaussianFluent and FruitNinja** supply the registered watermelon, apple and orange reference point clouds used by the tissue preparation scripts. [Pinned model files](https://huggingface.co/hbpencil01/GaussianFluent/tree/bb5817eb88b1eff64e4271b445a22b9fc42c0925/model)
- The interior detail recipes use photographs by Paolo Neo (banana), USDA (peach flesh), Patrick Tregenza (peach stone), Judgefloro (cucumber) and 5snake5 (strawberry). [Banana](https://commons.wikimedia.org/wiki/File:Banana_high_detail.jpg) · [Peach flesh](https://commons.wikimedia.org/wiki/File:USDA_Eat_Healthy_Food_Group_Gallery_serving_size_half_large_peach.jpg) · [Peach stone](https://commons.wikimedia.org/wiki/File:Flavorcrest_peaches.jpg) · [Cucumber](https://commons.wikimedia.org/wiki/File:21Cucumber_slices.jpg) · [Strawberry](https://commons.wikimedia.org/wiki/File:Strawberry_Half.jpg)

The [source manifest](sources.lock.json) records download URLs and SHA-256 digests. The repository contains the code, research data and finished HTML. Each model in the release archive has an individual checksum. The archive includes its source credits and upstream notices.
