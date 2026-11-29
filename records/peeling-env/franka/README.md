# 单臂 Franka 黄瓜削皮环境

在 Isaac Sim 5.1 / Isaac Lab 2.3.2 中，Panda 的七个关节驱动手上的刀。每个 2 ms 耦合窗口结束后，读取刀刚体实际走过的两端位姿，用 500 个 4 µs MPM 子步推进同一块黄瓜。累加子步冲量得到区间平均力和力矩，转换到刀刚体质心，在下一个 2 ms 耦合窗口内施加。刀身通过固定关节连接到手部，切割接触只在 MPM 里计算。原来的规定刀位试验仍可独立运行。

[机器人和刀口双视角视频](demo.mp4) · [刀位和反力曲线](tracking.png) · [数值结果](measurements.json)

[完整 2 mm 粒距的黄瓜材料记录](resolution-material-probe/full-60mm-2mm-4us/README.md) · [论文与本地设置](../paper-settings.md)

## 首轮结果

同一条轻压指令保持到 0.60 s 时，在空气中刀刃位于参考面下方 2.95 mm，有黄瓜时位于参考面上方 0.30 mm。0.40–0.60 s 内，黄瓜平均向上顶刀 0.36 N。轻压全过程的三维反力峰值为 1.52 N，最后 0.20 s 为零。持刀臂在有接触时出现额外的位姿偏移，抬刀后失去接触。

| 控制方式 | 同一刀路空载前进 | 有黄瓜时前进 | 有黄瓜时三维反力峰值 | 完整回合耗时 |
|---|---:|---:|---:|---:|
| 末端阻抗 | 7.12 mm | 7.17 mm | 0.80 N | 143 s |
| 差分逆运动学与关节位置控制 | 18.00 mm | 17.22 mm | 4.16 N | 138 s |

前进距离取 0.56 s 名义平削窗口，目标距离为 28 mm。两组平削各有 0 条连接断开，最终均为一个连通块。按任务协议，切割检测在前进阶段启用，退刀阶段继续计算刀面接触；两组在名义平削窗口结束后的接触反力都为零。第二种控制方式在空气中的刀刃最低点位于参考面下 2.62 mm，在黄瓜上仅到参考面下 0.08 mm。参考面是试块坐标基准，局部实际表面会变形。当前六次运行仅覆盖这一种试块和起点，不能估计通用成功率或真实削皮力。两次接触平削的回合耗时包含容器启动与结果写入，视频另行录制。

可在 Isaac Sim 打开轻压回放（本地生成文件 `outputs/peeling/franka/press/scene.usdc`）、阻抗平削回放（本地生成文件 `outputs/peeling/franka/peel/scene.usdc`）或逆运动学平削回放（本地生成文件 `outputs/peeling/franka/ik-peel/scene.usdc`），选择 `FruitCamera` 看整瓜，`KnifeCamera` 看刀口，`WorkCamera` 看机械臂。

## 整瓜显示与接触范围

黄瓜原始网格沿长轴约 314 mm，果皮共 249,480 个三角面（含内外表面），其中 9,902 个三角面属于可随局部粒子变形的网格。空载对照保留空场。实际机器人动作与局部 MPM 仍在原坐标下耦合。[整瓜显示实现](../../../scripts/peeling/franka_cucumber.py)

用完整刀具网格逐个核对首轮归档的实际刀位，每 2 ms 检查一次，与局部试块以外的静态果面求交。轻压有 527/650 个采样刀位相交，阻抗平削有 68/474 个，逆运动学平削有 163/474 个。逆运动学平削的相交样本出现在 0.168–0.492 s。以 0.20 s 为例，求交点沿试块局部 Z 方向最远到 +48.17 mm，该侧 MPM 采样区止于 +20.5 mm。当前腕力只包含局部 MPM 反力，这三条回放可用于检查运动，不能作为完整刀具受力的专家示范。

## 测试设置

- 使用 EmbodiedSWE 的单臂 Panda、工作台、底座、砧板和 Franka 控制器。手部安装现有切割试验里的刀，刀质量借用上游的 0.18 kg，质心和惯量由该刀网格按均匀密度估算。机器人和刀采用理想重力补偿，黄瓜照常受重力。装刀变换和质量分布有待与实机核对。[上游 Franka 配置](https://github.com/EmbodiedSWE/EmbodiedSWE/blob/67f44e8a2ca51c3e133867e5e669377778e8f97d/robobench/robots/franka.py)
- 黄瓜取真实表面下的组织试块，共 14,783 个粒子，粒距 1 mm、背景网格 2.108 mm，底部仅夹持两侧，中央留空 24 mm。Isaac 使用同一样本的完整带纹理果皮网格。接触区的显示顶点随局部粒子位移，远处果面固定。台面和砧板一起下移 33.89 mm，使板面与完整网格最低点平齐。夹持作用在 MPM 粒子上，整瓜没有额外的刚体碰撞。早期归档信号中的砧板距离使用原板面，新运行按整瓜板面记录。[组织及夹持试验](../cucumber-coarse-strip/vertical-force/README.md)
- 阻抗基线使用上游的笛卡尔弹簧阻尼力矩计算，平移刚度 100 N/m、旋转刚度 30 N·m/rad。目标按预定路径插值，绕开上游手柄动作的平滑滤波。另做同一作者的差分逆运动学控制对照，每 20 ms 更新一次关节位置目标，在 Isaac 的 2 ms 物理步上由关节驱动器跟踪。两组共用 10 Hz 的任务修正接口、50 mm/s 的名义进给和同样的刀具物性。[阻抗控制源码](https://github.com/EmbodiedSWE/EmbodiedSWE/blob/67f44e8a2ca51c3e133867e5e669377778e8f97d/robobench/controllers/task_space.py) · [逆运动学源码](https://github.com/EmbodiedSWE/EmbodiedSWE/blob/67f44e8a2ca51c3e133867e5e669377778e8f97d/robobench/controllers/diff_ik.py)
- 轻压和空载使用同一目标，关闭向前切割。平削使用 7° 的参考角和中部 3.8 mm 的目标深度，刀路有浅入和浅出。前段目标行程 28 mm，持续 0.56 s，然后抬刀并停留。两组平削都从瓜面上方开始。动作命令及实际刀位分别存档，回放取实际刀位。
- 每 2 ms 记录手部坐标系下的六维接触力与力矩、关节位置、目标及实际刀位。虚拟腕部读数由 MPM 接触冲量和力臂换算，含有一个机器人步的耦合延迟。实机传感器的噪声、刀重偏置和标定误差尚待测量。每 20 ms 留一帧材料点和机器人各连杆的位姿。
- 首轮报告对应归档时的 500 Hz 阻抗控制。当前入口也支持下面的实测刀位三维动作和数值观测策略回调。

## 策略观测

第一阶段的果体固定在世界坐标中。局部试块底部两侧的 MPM 网格节点受夹持约束，刀口附近的组织可以变形和分离。整瓜外形和近刀区域沿用同一个黄瓜样本。

策略观测使用一台固定 RGB-D 和一台随手掌运动的腕部 RGB-D，并结合刀具实际位姿、上一步动作和腕部六维力/力矩。实机标定数据到位后再对齐镜头内参、安装位姿和传感噪声。当前 Isaac 实时场景与回放共用一套相机定义，已实现从实测轨迹回放按 10 Hz 同步导出两路 RGB 和光轴深度。录像用的全景相机独立于策略观测。[双相机样帧（左固定、右腕部）](fixed-wrist-rgb.jpg) · [一帧双视角 RGB-D 及相机标定](whole-ik-peel/rgbd-frame.npz)

## 实测刀位三维动作

每 0.1 s 发送一个 `[前进毫米, 压入毫米, 抬刀背角度]` 动作。每个窗口从实际刀刃位姿出发。沿初始已配准果面的纵向切线前进，沿法线朝内压入，正俯仰角抬高刀背。三个负值分别对应回退、抬起和降低刀背。切线和法线按当前刀位在静止参考面上计算，在本窗口内固定。目标在 0.1 s 内线性插值，零动作维持窗口起点的实测位姿，刀的实际移动仍由动力学决定。最后一条动作结束即结束该回合。实机需以标定或相机观测获得参考面。[动作坐标实现](../../../src/peeling_env/franka_actions.py)

`--delta-actions 文件.json` 读取任意条数的三维增量。[前进、暂停和回退序列](three-axis-actions.json) 可直接复跑。也可用 `--policy 模块名:函数名 --decisions 次数`，通过可导入的 Python 函数在每个决策时刻接收最新的时间、刀位（MPM 坐标系，米和 xyzw 四元数）、七个关节的位置、速度、指令力矩、反馈力矩和手部坐标系下的六维腕力，返回同单位的三维增量。双相机图像沿用回放导出入口。原有 `--actions` 二维归一化修正和无动作文件的 50 mm/s 参考刀路仍可单独运行。底层默认笛卡尔阻抗。[普通刀削皮的末端动作](https://arxiv.org/html/2603.03280v2#S3) · [Franka 削皮的阻抗控制](https://arxiv.org/html/2404.06570#S3.SS3)

| 轨迹字段 | 定义 |
|---|---|
| `time_s`、`joint_names` | 每个 2 ms 耦合窗口的结束时间，七关节按 Panda joint1 至 joint7 排序。 |
| `joint_pos_rad`、`joint_vel_rad_s` | 窗口末实测关节位置与速度。 |
| `joint_torque_command_Nm`、`joint_torque_feedback_Nm` | 最近一次伺服步发出的关节力矩指令，以及该步后独立读取的 PhysX 关节轴向反馈力矩。反馈包含驱动与运动负载，直接与实机外力矩估计对比前需要标定。位置控制模式下显式力矩指令为零，位置命令保存在 `joint_position_target_rad`。[Isaac Sim 关节传感器](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/sensors/isaacsim_sensors_physics_articulation_force.html) |
| `wrist_wrench_hand_N_Nm` | 同一时间戳下，MPM 窗口内刀具接触冲量换算至手部原点的平均反力与力矩（前三轴 N、后三轴 N·m）。它在下一个 2 ms 窗口作用于机械臂；只覆盖局部 MPM 接触。 |
| `action_time_s`、`action_feed_mm_press_mm_pitch_deg` | 三维模式下每个 10 Hz 窗口的起始时间与原始动作。 |
| `action_measured_start_xyz_quat_xyzw`、`action_goal_xyz_quat_xyzw` | 同窗口的实测起点和请求终点。每 2 ms 插值目标与实际刀位也保存在原 `signals` 字段中。 |

在本机空载复位测试中，原 500 Hz 阻抗伺服出现交替力矩，刀位误差超过原有 0.5 mm 门限。默认阻抗伺服改为 1 kHz；`--impedance-hz 500` 可测试旧时序。差分 IK 仍以 50 Hz 更新目标、500 Hz 步进关节驱动。两种控制模式均每 2 ms 记录一次反馈，材料继续以 4 µs 步进。

### 黄瓜接触回合验证

18 个动作覆盖 1.8 s，在 RTX 4070 上用时 238 s。关节反馈、指令、腕部真值共 900 个同步样本。三维腕力峰值 0.962 N，手部原点的力矩模长峰值 0.118 N·m，材料保持一个连通块。以下实际位移取世界 +X 方向（标称纵向），动作来自窗口起点的参考果面切线。

| 0.1 s 决策窗口 | 策略前进增量 | 刀刃实际轴向位移 |
|---|---:|---:|
| 第 13 个 | +4 mm | +0.76 mm |
| 第 14 个 | 0 mm，保持当前刀位 | +0.62 mm |
| 第 15 个 | −4 mm | +0.16 mm |
| 第 16 个 | −4 mm | −0.54 mm |
| 第 17 个 | −4 mm | −0.70 mm |

[机器人动作、关节力矩及腕力时序](three-axis-contact/telemetry.npz) · Isaac 回放（本地生成文件 `outputs/peeling/franka/three-axis-contact/scene.usdc`） · [运行结果](three-axis-contact/result.json)

## 无扰动的黄瓜标称轨迹

夹具固定黄瓜。走刀沿长轴从局部 +14 mm 到 −14 mm；在中央 14 mm 范围，刃心参考深度为纵剖面外表面下 3.8 mm，包括 2.48 mm 皮层和 1.32 mm 目标带肉厚度。参考曲线有平滑进刀和出刀段。专家每 100 ms 根据实测刀位和前方瓜身表皮材料点的中位位移更新目标，进给请求上限 5 mm/窗口。三次都使用同一黄瓜、同一夹持、32° 标称刀背角、1 mm 粒距、4 µs MPM 子步，没有人为深浅扰动。32° 是本地几何预检通过的姿态，控制增益是仿真实验设置，均待真机标定。

视频依次按实速和四倍慢放播放，灰色轮廓取实测刀身穿过试块中央纵剖面的截线。红点是实际刃心投影，蓝十字是同一时刻的控制目标。CSV 的带肉深度是参照刀前方瓜身材料位移得到的近似值，单点分辨率为毫米级。是否存在独立带肉皮条另用材料连通关系、组织标签与切片原始位置检查。

- [手部阻抗试验录像](nominal-first/nominal.mp4) 使用 2000 N/m 平移刚度。
- [刀刃阻抗试验录像](nominal-blade/nominal.mp4) 使用 3500 N/m 平移刚度和限幅 18 N 的法向误差积分。控制器将刃心的力和力臂换算为关节力矩。实际横向偏移最大 13.07 mm。
- [固定刀路的录像](nominal-lane/nominal.mp4) 将横向目标固定在夹具中央，保持非俯仰方向的刀姿，并为进给误差加入限幅 16 N 的积分。进入中央区域前，前瞻进给量上限为 2.75 mm/窗口。每回合最多 30 个决策窗口，末尾留出五个窗口供退刀。完整状态与动作（本地生成文件 `outputs/peeling/franka/nominal-lane/trajectory.npz`） · 固定与腕部 RGB-D（本地生成文件 `outputs/peeling/franka/nominal-lane/rgbd.npz`） · [材料与几何核验](nominal-lane/audit.json)

三次机器人回合均未获得连续带肉皮条，归档用途为标称试验与诊断。侧向固定目标的回合记录 2.80 s 模拟时间，墙钟 443.16 s。刀刃最大轴向位移 31.17 mm，中段 17 个材料截面采样时刻里有 6 次估计在果肉侧。462 条断键只分离出两个单粒子碎屑。退刀命令结束仍有 12.75 N 接触力。腕部接触力峰值 32.55 N，刀具对局部 MPM 之外固定果面的连续间距下界为 3.20 mm。动作阶段标签表示命令，在训练前还需用实际分离与退刀状态验收。

另外让同一 MPM 试块直接执行未变形果面上的 32° 标称曲线，去掉机械臂的跟踪误差。沿轴向以 50 mm/s 前进时，最后一个有效耦合窗口结束于 0.538 s；出刀段在 0.540 s 的窗口检测到局部负体积比（−0.293），提前终止。这个对照表明这条精确几何刀路本身也遇到了数值失效；它和机器人回合的响应不能当作同一种失效。[理想跟踪对照记录](nominal-prescribed-control/diagnostic.json) · [对照脚本](../../../scripts/peeling/franka_prescribed_probe.py)

复现固定刀路的试验与录像：

```bash
out=outputs/peeling/franka/nominal-lane
./python.sh scripts/peeling/franka_trial.py --case peel --nominal --legacy-lookahead --edge-servo --hold-lane --nominal-stiffness 3500 --out "$out"
./python.sh scripts/peeling/check_franka_telemetry.py "$out"
./python.sh scripts/peeling/franka_nominal_check.py "$out"
./python.sh scripts/peeling/franka_replay.py "$out/trajectory.npz" "$out/scene.usdc"
./python.sh scripts/peeling/franka_camera.py "$out/scene.usdc"
./python.sh scripts/peeling/franka_camera.py "$out/scene.usdc" --rgbd
python3 scripts/peeling/franka_nominal_movie.py "$out"
```

### 根据实际刀位依次选点

固定刀路的旧录像在 0.60 s 处，实际刃心约在瓜面下 4.33 mm，仍在中央平削段。此时程序已把出刀斜坡上高出瓜面 0.93 mm 的位置选作下一个目标。[旧录像的纵向剖面图](nominal-waypoints/target-selection.png)

当前标称专家沿同一纵剖面设置 20 个有序路点。进刀和平滑出刀各跨 7 mm，中间 14 mm 包含 12 个平削路点。每 100 ms 根据前方仍连在瓜身上的材料更新当前路点的空间位置。实际刃心距离当前目标 0.7 mm 以内、刀姿误差 4° 以内，才发下一个路点。30 个窗口用完即结束回合，只有实际到达最后一个路点才会触发抬刀。新录像中紫圈表示本次要到达的路点，蓝十字表示当前时刻的插值指令。

选点规则参考普通刀削皮实验的模型规划基线。作者按果面点云和法线规划刀姿，在 Kinova 上保持当前目标，所有关节的目标角误差降到 0.05 rad 以内才允许前进，并允许人工修正。我们用仿真中的皮肉分界设定带肉深度，改用刀刃的位置和姿态判断是否到达。0.7 mm、4° 和带肉 1.32 mm 是本地试验设置。[论文附录 F](https://arxiv.org/html/2603.03280v2#A6) · [作者的选点代码](https://github.com/ToruOwO/how-to-peel/blob/c831b22faa76f3556d97fc006d97b3122b13b0b0/policies.py#L590-L612)

一次同条件复跑完成 3.0 s 仿真，用时 421.3 s。刀到达前 3 个路点，之后 25 个决策窗口始终请求第 4 个进刀点。该点在皮肉分界内侧 0.26 mm。2.90 s 时刀刃比目标高 1.90 mm，横向相差 1.12 mm，沿走刀方向相差 0.07 mm，姿态差 0.52°。材料始终是一个连通块，断键数为零，本回合归入诊断录像。[录像](nominal-waypoints/nominal.mp4) · 原始控制目标与实际轨迹（本地生成文件 `outputs/peeling/franka/nominal-waypoints/trajectory.npz`）

复现此选点规则的机器人回合：

```bash
./python.sh scripts/peeling/franka_trial.py --case peel --nominal --edge-servo --hold-lane --nominal-stiffness 3500 --out outputs/peeling/franka/nominal-waypoints
```

### 固定刀路：斜向进肉后转为平削

当前运动学标称专家把刀刃作为 Franka 的工具中心点，指定位置和朝向，由逆运动学计算关节角。黄瓜沿用两侧底部支撑、1 mm 粒距、4 µs MPM 子步。刀先斜向前下方进入黄瓜。每 2 ms，用刀前 0.3–3.5 mm 内仍连着的皮肉粒子对估计变形后的界面，同时读取刀刃扫断的果肉连接。连续两次测得刃心在界面内至少 1 mm，且刃心 2 mm 范围内有最近 20 ms 切断的果肉–果肉连接，才转为平削。这些判据是本地示范的验收设置，界面深度受粒距和局部拟合影响。入刀达到相对原表面 7.5 mm 仍未进肉时结束尝试。

入刀沿与瓜面约 45° 的方向前进，刀背相对瓜面抬高 32°。进肉后刀路平滑过渡至原表面下 3.8 mm。平削中若刃心回到皮侧或界面无法估计，停止该次尝试。物理回放保存实际粒子、组织标签、每条断键的物理时刻和刀上六维反力；机械臂回放只保存运动学关节目标。录像在开始平削时定格，紫线标出刀前局部估计的皮肉分界。

一条完整标称回合在 0.234 s 确认进肉，估计越过界面 1.50 mm，刃心附近有 6 条近期断开的果肉连接。平削期间，刃心在界面内约 1.48–3.40 mm。0.874 s 完成抬刀，主片含 883 个果皮点和 309 个果肉点，初始材料坐标中的轴向长度约 19 mm。计算与轨迹写出耗时约 112 s。刀具与本地 MPM 区外的固定果面之间，连续间距下界为 0.495 mm。出刀时全回合最小局部体积比为 0.056；有较强局部压缩，尚缺实机力曲线校准。[进肉定格](flesh-entry-nominal/flesh-entry.jpg) · [完整录像](flesh-entry-nominal/nominal.mp4) · [MPM 结果](flesh-entry-nominal/result.json) · [运动学与几何检查](flesh-entry-nominal/geometry.json)

对照回合使用 `--hold-entry-depth`。同样在 0.236 s 确认进肉，把额外的入刀深度保持到平削末尾后，出刀阶段出现局部体积翻转，仅保留到 0.624 s 的有效状态。[对照结果](flesh-entry/result.json)

```bash
out=outputs/peeling/franka/flesh-entry-nominal
timeout 600 ./python.sh scripts/peeling/franka_flesh_stroke.py "$out" --feedback-entry
./python.sh scripts/peeling/franka_flesh_replay.py "$out" outputs/peeling/franka/nominal-waypoints/trajectory.npz
./python.sh scripts/peeling/franka_camera.py "$out/scene.usdc"
python scripts/peeling/franka_flesh_movie.py "$out"
```

### 沿瓜轴削长条

长刀路沿整瓜网格的真实上表面取样，并把参与 MPM 的区域延长到入刀点后方和出刀点前方。平削的轴向进给为 50 mm/s，使用 1 mm 粒距、4 µs 子步和同一套皮、肉、摩擦参数。开始平削前仍需用变形后的皮肉界面及断开的果肉连接确认入刀。

验收时用最终仍连着的材料连接重新划分每一块。取与瓜身完全断开、同时含有皮和肉的块，再在该块内找到仅靠果皮连接便能连成一整条的部分。长度沿瓜轴按切割前的组织坐标测量，并计入一个粒距。这使卷曲或拉伸后的显示长度不会夸大结果。用同一方法复核，之前的 28 mm 刀路削得 19 mm 连续带肉瓜皮。

| 刀路 | 出刀结果 |
| --- | --- |
| 70 mm，原刀刃位置及 32° 刀角 | 实际前进约 49 mm 后出现局部体积翻转，提前结束。[结果](long-peel/70mm/strip-length.json) |
| 46 mm，原刀刃位置及 32° 刀角，平削深度 3.25 mm | 完成抬刀，仅脱落两颗单独的果皮点。从切口中已断开的竖向材料连接重建上层材料，末端仍有 9 条连接跨过切面。[结果](long-peel/46mm/strip-length.json) |
| 74 mm，黄瓜对准刀刃中段，刀角 20° | 抬刀完成，平削时刃心位于变形后皮肉界面下 1.37–3.47 mm。根据已切开的纵深列估计，切口上方有约 64 mm 的连续果皮，仍有 12 条连接跨过估计切面。仅脱落两颗果皮点。全回合用时 502 s。[录像](long-peel/74mm-midblade/nominal.mp4) · [结果](long-peel/74mm-midblade/strip-length.json) |
| 50 mm，原刀刃位置，出刀段延长到 15 mm 并持续向前上方走刀 | 出刀末端出现局部体积翻转，最后有效时刻 1.058 s。[结果](long-peel/50mm-draw/strip-length.json) |
| 54 mm，入刀点沿瓜轴前移 26 mm，回到原来 19 mm 示范的出刀位置 | 出刀时出现局部体积翻转，最后有效时刻 1.096 s。[结果](long-peel/54mm-upstream/strip-length.json) |
| 56 mm，在预计终点先用实刀切一道横口，再从起点平削 | 平削接近横口时，刃心越过局部估计的皮肉界面，触发停止，此时反力达到 287 N。[结果](long-peel/56mm-score/strip-length.json) |
| 69 mm，黄瓜绕竖直轴掉头，向变细的一端水平出刀 | 348 s 完成仿真。约 50 mm 的皮肉被掀起，收刀后有 3 对初始相距 1 mm 的点仍记作相连，实际间距分别约 40、53、54 mm。最终连通图把长皮归入瓜身。[录像](long-peel/69mm-taper/nominal.mp4) · [点对与长度](long-peel/69mm-taper/strip-length.json) |
| 36 mm，入刀点前移 8 mm，回到原短刀路的出刀位置 | 完成抬刀，仍有 9 条连接拉长到初始长度的 10 倍以上，没有独立带肉皮条。[结果](long-peel/36mm-upstream/strip-length.json) |
| 64 mm，向瓜尖出刀，刀刃按瓜面的横坡倾斜 | 仿真时刻约 0.55 s，平削中出现局部体积翻转，未得到完整回合。[结果](long-peel/64mm-taper-tilt/strip-length.json) |
| 34 mm，保留原起点及 3.8 mm 平削深度，延长 6 mm 刀路 | 完整抬刀，切口上方约 25 mm 连续果皮仍连着瓜身。[结果](long-peel/34mm/strip-length.json) |

瓜尖实验用同一几何形状、组织物性、固定支撑规则及粒距。在瓜变细处保持刀刃高度和朝向，依靠表面自身下降让刀离开果肉。上述 3 对点的最终间距与其他完整连接明显分开，下一长的完整连接约 3.2 mm。仅在离线诊断中屏蔽这 3 条边，会出现一个含 2,976 点、轴向跨度约 50 mm 的片。仿真和正式验收始终保留这 3 条边。视频末帧红线显示它们的侧投影。当前拓扑规则记录刀刃实际扫过的连接，单凭点间拉长不会触发断裂。

再次运行同一条 69 mm 刀路时，每个 4 µs 子步另存这 3 对点在刀具坐标系内的起止位置。复跑在 1.122 s 后的区间因局部体积翻转提前结束。在此前的 280,500 步里，独立的几何检查排除了刀刃扫过这 3 对点。此时这 3 对仍相距 1.17–1.35 mm，另有 5 对完整连接已经拉至约 47–48 mm。两次出现异常的点对不同，这次检查无法反推首次回合最后一刻的逐步运动。刀路已经实际经过果肉，但在判定长片已分离及可重复采集方面仍有缺口。[同条件复跑](long-peel/69mm-taper-repeat/strip-length.json) · [逐子步核查](long-peel/69mm-taper-repeat/pair-audit.json)

复现瓜尖刀路和带红线的录像：

```bash
out=outputs/peeling/franka/long-peel/69mm-taper
timeout 600 ./python.sh scripts/peeling/franka_flesh_stroke.py "$out" --feedback-entry --start-mm 30 --end-mm -39 --working-depth-mm 3.5 --pitch-deg 30 --tangent-window-mm 6 --entry-padding-mm 16 --blade-station-mm -60 --tip-section
python scripts/peeling/franka_strip_length.py "$out"
./python.sh scripts/peeling/franka_flesh_replay.py "$out" outputs/peeling/franka/nominal-waypoints/trajectory.npz --fruit-shift-x-mm -4.5
./python.sh scripts/peeling/franka_camera.py "$out/scene.usdc"
python scripts/peeling/franka_flesh_movie.py "$out"
```

复跑并核查上次过度拉长的材料点对可使用 `./python.sh scripts/peeling/franka_probe_links.py "$out" "$out-repeat"`，再执行 `python scripts/peeling/check_franka_swept_pairs.py "$out-repeat"`。

## 开刀前规划整条路线

同一 60 mm 规划现有原设置复跑、移动 MPM 区域、GPU 网格汇总写入、两者组合四组结果，另有整瓜尺度的短时计时。[提速试验、录像及体积翻转诊断](speed-study.md)

在固定黄瓜的上表面中心线上，先找能够容纳刀深、两端也能估算表面倾角的最长连续区间。也可以指定起点和终点。按未受压的瓜面规划斜向入刀、沿面平削和抬刃出刀。默认斜向进到表面下 7.1 mm，平削段的标称深度为 3.25 mm。把全部刀位、角度和时刻保存为 `plan.npz` 后才开始执行。专家将保存的刀位直接输入三维 MPM，Franka 回放通过固定刀座反解关节角。关节限速检查覆盖运动学，实际控制器的加速度与带载跟踪仍待验证。

正常回合在最后一个预定刀位结束。变形后测得的果肉深度、果肉连接断开和采样时刀对果肉的冲量都用于记录。中途脱离果肉、随后重新接触，或暂时估计不出界面时，继续执行下一个刀位。MPM 状态失效的回合单独标记为无效。`result.json` 记录是否走到终点，`strip-length.json` 通过切后连通性测量实际分离的带肉皮条长度。

这根黄瓜的轴向长度为 314.4 mm。固定取上表面中线，可规划行程 299.46 mm，其中平削约 278 mm。最初的时间表在瓜尖附近要求的关节速度最高为 URDF 限值的 6.89 倍。保留全部原始刀位、在转角较快处增加时间后，全程 7.184 s，最高关节速度为限值的 85.4%，3593 个刀位均有逆解。刀具与局部 MPM 以外的静态瓜面相交数为零。上述数值来自整瓜刀路的运动学核验。[纵剖面刀路](preplanned/full-franka/planned-path.png) · [已减速的刀路](preplanned/full-franka/plan.npz) · [关节和间隙检查](preplanned/full-franka/plan-geometry.json)

整瓜刀路的第一次三维 MPM 运行采用 182,638 个材料点，含启动和保存共用时 585.97 s。10 分钟预算触发保存时，已运行 0.558 s 物理时间，轴向推进 17.60 / 299.46 mm，280 个采样刀位与计划逐点一致。在 0.390 s 确认刀刃进入果肉。停止时计有 479 条材料连接断开，切口上方的连续果皮估计长 14 mm，整块材料仍连通，独立带肉皮条长度为 0 mm。整个有效片段的最小局部体积比为 0.574，最后一帧仍在平削。全程出刀后的皮长尚未知。[有效片段录像](preplanned/full-mpm/nominal.mp4) · [实测轨迹与停止原因](preplanned/full-mpm/result.json) · [连接与皮条核验](preplanned/full-mpm/strip-length.json)

84 mm 刀路在 1.098 s 首次测到平削时刃心回到皮肉分界上方，该判据在旧专家里会结束回合。此后刀刃按预定路线又前进 21.5 mm，并重新深入果肉。出现该信号时仍有果肉点受刀面作用。最终在轴向进给 72.2 mm 处出现局部体积翻转，回合判为无效，未计入到达终点的示范。765 个有效刀位逐个与计划吻合。切口上方的连续果皮估计为 66 mm，末帧没有独立带肉皮条。[实际 MPM 录像](preplanned/84mm/nominal.mp4) · [逐点核验](preplanned/84mm/path-check.json) · [材料状态](preplanned/84mm/strip-length.json)

60 mm 刀路完整走到终点，643 个刀位、角度和时刻逐个与开刀前的计划一致。出刀时在 1.242 s 首次采样到刀对所有果肉点的接触冲量为零，之后又短暂接触并继续前进 2.1 mm 至终点。最终完全脱离瓜身的带肉皮条沿原瓜轴长 49 mm，含 2621 个相连的果皮点和 1070 个果肉点。含启动与写盘的物理回合用时 333 s。此回合刀具反力峰值约 205 N，力值仍需实机校验。[MPM 录像](preplanned/60mm/nominal.mp4) · [刀位核对](preplanned/60mm/path-check.json) · [连通性与长度](preplanned/60mm/strip-length.json)

生成整瓜规划、核对关节速度，并在需要时沿同一刀路预先减速：

```bash
base=outputs/peeling/franka/preplanned
cal=outputs/peeling/franka/nominal-waypoints/trajectory.npz
./python.sh scripts/peeling/franka_flesh_stroke.py "$base/full" --plan-only
./python.sh scripts/peeling/franka_flesh_replay.py "$base/full" "$cal" --plan-only --fruit-shift-x-mm -10.23
# 减速结果写入新目录；已有结果可直接跳到下一行复核。
./python.sh scripts/peeling/franka_retime_path.py "$base/full" "$base/full-franka"
./python.sh scripts/peeling/franka_flesh_replay.py "$base/full-franka" "$cal" --plan-only --fruit-shift-x-mm -10.23
python3 scripts/peeling/franka_path_plot.py "$base/full-franka" --video
```

直接执行已减速的整瓜刀路时，以下命令将每一条刀位指令送入三维 MPM，在 600 秒墙钟预算内留出时间保存最后有效材料状态。可以对未到终点的片段照常测量皮条长度。

```bash
out="$base/full-mpm-repeat"
timeout 600 ./python.sh scripts/peeling/franka_flesh_stroke.py "$out" --from-plan "$base/full-franka" --wall-limit-s 600
python3 scripts/peeling/franka_strip_length.py "$out"
python3 scripts/peeling/check_franka_preplanned.py "$out"
```

复跑完整到达终点的 60 mm 实验。将规划、执行和验收分开，物理回合的墙钟预算为 10 分钟。

```bash
./python.sh scripts/peeling/franka_flesh_stroke.py "$base/60mm-plan" --plan-only --start-mm 14 --end-mm -46
timeout 600 ./python.sh scripts/peeling/franka_flesh_stroke.py "$base/60mm-repeat" --from-plan "$base/60mm-plan"
python3 scripts/peeling/check_franka_preplanned.py "$base/60mm-repeat"
python3 scripts/peeling/franka_strip_length.py "$base/60mm-repeat"
./python.sh scripts/peeling/franka_flesh_replay.py "$base/60mm-repeat" "$cal" --fruit-shift-x-mm -16
./python.sh scripts/peeling/franka_camera.py "$base/60mm-repeat/scene.usdc"
python3 scripts/peeling/franka_flesh_movie.py "$base/60mm-repeat"
```

## 复现

从水果研究仓库根目录运行。准备脚本使用工作区的 Isaac Lab v2.3.2，按固定版本下载 EmbodiedSWE 代码并校验所用资产的 SHA-256。首次准备需要网络；各次仿真在仓库现有离线容器里执行。Kit 与 MPM 分别在本地进程中运行，以各自兼容的 Warp 版本交换数据。

```bash
git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git .cache/IsaacLab-v2.3.2
python3 scripts/peeling/prepare_franka.py --lab .cache/IsaacLab-v2.3.2
base=outputs/peeling/franka
for trial in air press air-peel peel; do
    ./python.sh scripts/peeling/franka_trial.py --case "$trial" --out "$base/$trial"
done
./python.sh scripts/peeling/franka_trial.py --controller diff_ik --case air-peel --out "$base/ik-air"
./python.sh scripts/peeling/franka_trial.py --controller diff_ik --case peel --out "$base/ik-peel"
for trial in press peel ik-peel; do
    ./python.sh scripts/peeling/franka_replay.py "$base/$trial/trajectory.npz" "$base/$trial/scene.usdc"
    ./python.sh scripts/peeling/franka_camera.py "$base/$trial/scene.usdc"
done
./python.sh scripts/peeling/franka_camera.py "$base/ik-peel/scene.usdc" --rgbd
python3 scripts/peeling/franka_report.py "$base" records/peeling-env/franka --video
```

复跑三维接触回合并检查各通道可使用以下命令。

```bash
out=outputs/peeling/franka/three-axis-contact
./python.sh scripts/peeling/franka_trial.py --case peel --delta-actions records/peeling-env/franka/three-axis-actions.json --out "$out"
./python.sh scripts/peeling/check_franka_telemetry.py "$out"
```

可给平削命令传入 `--actions actions.json`。文件包含六对范围在 [−1, 1] 的刀高、俯仰修正，每个完整的 100 ms 窗口最多调整 0.15 mm、0.5°。最后一个走刀窗口按剩余时长缩放。缺省为零修正。相机回放引用准备脚本下载的本地机器人和桌面资产，保留工作区相对目录即可在 Isaac Sim 中打开。

双相机导出文件 `rgbd.npz` 保存在对应回放目录。两路共用 `time_s`（仿真秒），`fixed_rgb` 和 `wrist_rgb` 为 RGB8，`*_depth_m` 为米制 float32 光轴深度，0 表示缺测。每路附有 `*_K` 和逐帧的 `*_world_from_optical`，光学坐标轴向右、向下、向前，K 使用整数像素中心。本次样本为 640 × 416，从 0.0 到 0.9 秒共 10 组。
