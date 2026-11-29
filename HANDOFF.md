# 水果切割仿真研究交接

[完整黄瓜样本和复跑](records/peeling-env/franka/resolution-material-probe/full-60mm-2mm-4us/README.md) · [切割与削皮论文的粒距、步长和控制设置](records/peeling-env/paper-settings.md)

同一条 60 mm 刀路，2 mm 粒距、4 µs 子步、4,282 个点的全区 MPM 在 116 s 内走完，得到 46 mm 独立带肉皮条。按策略频率比较，逐 100 ms 平均力向量相对 1 mm 参考的均方根差为 10.8 N。这个设置仍需实机和重复测试。按同粒距生成整瓜路线的 23,104 个点，已在 RTX 4070 上连续执行前 0.55 s；依初段平削速度外推，整条材料计算约 21.6 分钟。[短刀路与策略信号](records/peeling-env/franka/speed-study.md#粗采样走到出刀时的结果) · [整瓜计时与换卡估算](records/peeling-env/franka/speed-study.md#整瓜-2-mm-采样与换卡估算)

60 mm 黄瓜刀路已做四组 MPM 提速对照。仅在 GPU 上汇总同一参考单元的网格写入，保留全部 32,846 个材料点，用时 217 s，得到 49 mm 独立带肉皮。原设置本次复跑用时 320 s，果皮仍与瓜身相连；此前的同设置归档曾得到 49 mm。两个启用移动区域的回合都在出刀后段 58.4 mm 附近出现局部体积翻转。各组同用 4 µs 物理子步。[提速与稳定性记录](records/peeling-env/franka/speed-study.md) · [四组同步录像](records/peeling-env/franka/optimization-60mm/comparison.mp4)

固定黄瓜上的 Franka 标称专家现在开刀前保存整条刀路。途中丢失果肉接触时继续按计划走，到预定终点才正常结束。在 314.4 mm 长的黄瓜上得到 299.46 mm 的上表面中线路线，已离线核对关节角和速度。已用这条路线启动三维 MPM。首次在 10 分钟预算内轴向前进 17.60 mm，切口上方约 14 mm 连续瓜皮仍与瓜身相连。计入启动和写盘耗时 586 s，回合因时间预算结束，整条路线的最终皮长仍未知。[整瓜 MPM 回放](records/peeling-env/franka/preplanned/full-mpm/nominal.mp4) · [皮条测量](records/peeling-env/franka/preplanned/full-mpm/strip-length.json) · [整瓜预定路线动画](records/peeling-env/franka/preplanned/full-franka/planned-path.mp4) · [运行和验收](records/peeling-env/franka/README.md#开刀前规划整条路线)

60 mm 三维 MPM 刀路已完整执行，形成一条完全脱离瓜身的 49 mm 连续带肉瓜皮。出刀时曾采样到刀对果肉的接触冲量为零，此后仍按计划前进 2.1 mm 到达终点。本次用时 333 s，峰值反力 205 N 待实测校验。另一次 84 mm 试刀在 72.2 mm 处发生材料局部体积翻转，保留为失败记录。[60 mm 录像](records/peeling-env/franka/preplanned/60mm/nominal.mp4) · [皮条测量](records/peeling-env/franka/preplanned/60mm/strip-length.json) · [84 mm 失败回放](records/peeling-env/franka/preplanned/84mm/nominal.mp4)

早期按进肉信号决定走刀的实验最长试到 74 mm。刀刃中段掀起约 64 mm 连续瓜皮；黄瓜掉头后向变细的一端水平出刀，约 50 mm 的皮肉仅剩 3 条连接，初始 1 mm 的点距已拉到 40–54 mm。上述长片仍与瓜身连通。完整切下并确认独立的带肉皮条基线为约 19 mm。[长刀路录像、连接核验与复现](records/peeling-env/franka/README.md#沿瓜轴削长条) · [19 mm 基线及进肉判据](records/peeling-env/franka/README.md#固定刀路斜向进肉后转为平削)

Isaac Sim 已接入单臂 Franka Panda 和固定装刀。首轮黄瓜试块有空载、轻压、平削及控制器对照，可查看实际刀路和回传反力。[机器人视频、数据与复现](records/peeling-env/franka/README.md)。新增以实测刀位为起点的 10 Hz 前进、压入、俯仰动作接口及七关节指令力矩、反馈力矩与腕力的同步记录。[三维动作与黄瓜回合验证](records/peeling-env/franka/README.md#实测刀位三维动作)


当前削皮研究采用三维 MPM。瓜身活动区和已掀起的皮条都保留材料点、速度和形变状态，通过刀口断开的连接识别削片。采集目标为 50 mm/s、10 Hz 控制、整条 352 mm 黄瓜刀路和每回合 600 秒墙钟上限。历史二维薄带实验仅归档。[MPM 预算验证](records/peeling-env/mpm-budget/README.md)

2026-11-28 起，削皮环境与单刀 demo 沿长轴以 50 mm/s 走刀。新视频先按真实仿真时间播放，再以四分之一速度回放。[三果 50 mm/s 回放](demo/peeling-50mm-s.html)

2026-11-27 的削皮环境默认加载 `literature-v2`，按组织记录实测强度参照并按最快材料波速限制子步。[强度、硬度、物理步长和三果检查](records/peeling-env/strength-and-timestep.md)

黄瓜刀面摩擦现取静摩擦 0.34、滑动摩擦 0.11。附加法向阻尼已做开关对照，默认关闭。落片的回弹明显减少，整刀仍出现果皮飞离。[对照视频、数值和复算](records/peeling-env/blade-damping.md)

归档视频采用旧资产参数。富士薄皮在当前粒距下覆盖不连续，成熟牛油果皮模量仍待测。[实测依据、两版参数及验证顺序](records/peeling-env/material-baseline.md)

2026-11-26 的归档记录如下。八种水果模型发布于 v0.1.0。本次 v0.2.0 归档三轮切割物理实验，包括整根黄瓜的切后操纵、CRESSim-MPM 对照，以及均匀果肉试块的力与力矩测量。

无扰动的 Franka 标称平削已保存录像、动作、腕力、七关节力矩和双视角 RGB-D。固定刀路试验出现切口，但尚未获得独立的带肉皮条。详见[标称轨迹、录像与核验](records/peeling-env/franka/README.md#无扰动的黄瓜标称轨迹)。

## 先找到成果

| 想做什么 | 入口 |
| --- | --- |
| 训练接口与三种水果的单刀回归 | [Gymnasium 削皮环境、动作和评分](records/peeling-env/README.md) |
| 查看单刀削黄瓜皮 | [近景视频、Isaac Sim 回放和单刀物理验收](records/peeling-demo/README.md) |
| 看半切、全切和切后操纵 | [三轮实验的视频与测量](README.md#cutting-physics-experiments) · [五个可在 Isaac Sim 中打开的回放](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/tag/v0.2.0) |
| 查看当前试块的力和力矩 | [实验图](records/coupon-results.png) · [三组曲线 CSV](records/coupon-wrench) · [参数、验收结果及后续研究](CUTTING_PHYSICS_PLAN.md) |
| 看八种水果的外观与内部结构 | 下载[演示 HTML](demo/fruit-cutting-films.html) 并在浏览器打开。32.25 秒的双倍速合集可离线播放。 |
| 在 Isaac Sim 查看水果模型 | 从 [v0.1.0 Release](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/tag/v0.1.0) 下载模型压缩包。解压后用 **File → Open** 选择任一 USDZ。西瓜在压缩包中叫 `watermelon.usdz`，在生成器中叫 `melon`。 |
| 改代码或复现实验 | 从[运行说明](README.md#reproduce-the-reference-samples)准备 Isaac Sim 5.1.0、CUDA 和 Docker 环境。 |

## 八种水果怎么建模

七种水果沿用 CulinaryCut 的外形与果皮贴图。牛油果复用 RoboNinja 演示里的 EmbodiedSWE 整果 USD，沿用 1.4 倍缩放，补齐缺失的一个三角形。内部组织由本项目在三维体积中分区，再生成 USD 节点、软组织粒子与刚体几何。苹果、橙子和西瓜还参考了 GaussianFluent / FruitNinja 点云；部分果肉颜色细节来自照片及程序化着色。原始外表面本身不能给出整套内部解剖结构。[模型准备代码](scripts/prepare_models.py) · [上游输入及校验值](sources.lock.json)

| 模板 | 当前参考样本的组成与物理处理 |
| --- | --- |
| 香蕉 `banana` | 果皮和果肉是独立节点，梗只属于果皮。参考样本为绿蕉；绿、黄阶段关联外皮颜色和果肉刚度。 |
| 橙子 `orange` | 外皮和十瓣果肉可分别查看，物理分区区分皮、肉和瓣膜。瓣膜有材料标签，参考 USDZ 中共有 11 个网格。当前为无籽橙。 |
| 牛油果 `avocado` | 果皮、果肉与独立椭球硬核。核固定，刀碰核会被挡住。模板有较硬和成熟两个阶段，发布样本为成熟阶段。 |
| 苹果 `apple` | 果皮、果肉、软果芯、独立短柄和五颗可动刚体籽。每颗籽都能按 USD 路径追踪。 |
| 黄瓜 `cucumber` | 果皮、果肉与连续的软籽腔。已按用户要求移除独立籽粒。 |
| 桃子 `peach` | 果皮、果肉、固定桃核与独立短柄。 |
| 草莓 `strawberry` | 外层、红色果肉和中央髓部。表面的瘦果保留在外皮贴图中。 |
| 西瓜 `melon` | 绿色外皮、白色瓜皮层、红瓤和 54 颗独立可动刚体籽。两层瓜皮共享一个显示网格，物理材料分开。英文展示沿用 *watermelon rind*。 |

每种水果的 [模板目录](templates) 保存 `template.json` 和 `anatomy.npz`。前者记录材料范围、单位、依据及成熟度覆盖值，后者保存组织、瓣区标签与体素到 USD 的坐标变换。生成器按种子采样尺寸、轴向比例、锥度、弯曲、内部偏移及材料参数，用同一变形保持内外结构对齐。香蕉和牛油果支持按成熟度采样；其余六种目前只有参考外观。文献实测、跨品种换算和工程估计在模板中分别标明。[生成器](generate.py) · [组织物性测量表](records/fruit-tissue-measurements.csv)

## 切割机制与验证范围

- **上游原版接口。** 早期工作先把 CulinaryCut 的刀具、粒子、状态和接触力接入 Isaac Sim，并与上游按相同子步做对照。香蕉曾做过直切和中途转刀 32° 的试验，退刀 0.5 秒后，在 48 mm 截面测得粒子间隙中心分别为 −0.06 mm 和 +11.32 mm。这证明粒子响应实际刀路，单凭开口画面不能证明永久断裂。这组早期香蕉试验保存在原始工作区的 `isaac-mpm-cutting/docs/handoff.md`。
- **本项目的扩展。** 当前 `FruitSimulation` 默认启用单条切口扩展。算法根据相邻刀具位姿和实际接触的刀刃扫过区域，记录粒子的切口侧别，并在切口邻域分别更新两侧动量。早期压合与回拉试验中，10,357 个标记粒子的侧别保持稳定。已验证范围是一次下切形成的一条弯折切口；处理多条相交切口还需扩展现有算法，按材料设置断裂韧性还需建模和标定。GaussianFluent 提供了三维分区的参考，其碎裂求解器和 β 参数未接入。[切口实现](src/mpm_cutting/fracture.py) · [求解入口](simulate.py)
- **显示与物理。** 分开的 USD 网格提供可见的组件。软组织的密度和弹性按粒子材料编号赋值，硬核和籽另有碰撞几何。Release 的 USDZ 适合直接查看；运行切割还需要生成的 `mpm.npz` 和 `sample.json`。`simulate.py --stage` 导出按组织着色的粒子、刀和刚体时间线。HTML 展示的是另行制作的多镜头成片。
- **运动与参数。** 当前演示由程序规定直刀轨迹，场景有重力和砧板接触。4 m/s 是快速数值测试速度。机器人末端闭环控制、实物刀力标定、籽与果肉黏附，以及橙瓣沿膜自然脱开均是后续课题。用户要求刀柄始终在果体外；切块掉落或翻倒不作为验收条件。

| 已有证据 | 结果 |
| --- | --- |
| [八种参考样本](records/reference-samples.json) · [Isaac Sim 打开检查](records/isaac-stage-checks.json) | 从干净副本重建后，软粒子和刚体数组、外皮贴图哈希与演示样本一致。八个 USDZ 在 Isaac Sim 中均能解析网格和贴图。显示网格与早期样本的最大表面位置差约 1.1 µm，部分果肉顶点颜色略有差异。 |
| [牛油果碰核](records/avocado-through-to-pit.json) | 居中直切时，刃口前进约 22.7 mm 后遇到固定硬核，记录间隙约 0.030 mm。 |
| [苹果籽追踪](records/apple-seed-track.json) | 视频追踪的是 `Seed_004`，首次刀籽接触在 11.34 ms，记录位移 10.83 mm。 |
| [橙子参考刀路](records/orange-through-cut.json) · [刀柄间距](records/gallery-handle-clearance.json) | 无籽橙的归档试验从表皮切至砧板。干净副本另一次复跑导出了 121 帧时间线。八种水果的视频逐帧检查中，刀柄与水果表面的最小水平间距约 46.8 mm。 |

## 黄瓜单刀切块实验

在 Isaac Sim 打开 [黄瓜时间线](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.2.0/cucumber.usdc)。归档复跑的第 8 帧为半切，场景显示 `/World/Fruit/Whole`；第 19 帧首次显示 `Piece_001` 和 `Piece_002`。每块下有各组织的粒子节点。每帧对应的物理时间和实验阶段记录在 `/World` 的 `mpm:simulationTime` 和 `mpm:phase`。

固定参考样本、24 mm 宽支撑槽、4 m/s 单次下切，使用刀具网格下缘和注册到世界坐标的砧板 SDF。部分切割仍保留材料邻接路径。切穿后以材料图的两个连通分量给粒子分配块 ID。撤刀后仅对一块施加按质量分配的外力，使用同一撤刀状态的无载分支作对照。复跑的受力块和另一块沿施力方向分别多移动 14.80 mm 和 0.58 mm。第 70 帧检测到切面再接触，第 87 帧再次分开，两块粒子归属稳定。此结果覆盖当前离散分辨率的单刀数值试验。鼠标拖拽、夹爪接触、多刀分块和实物受力验证仍待开发。[逐帧仿真记录](records/cucumber-piece-trial.json) · [实验入口](piece_trial.py) · [运行说明](README.md#single-cut-cucumber-trial-in-isaac-sim)

Isaac Sim 5.1 已打开归档复跑的 88 帧时间线，逐帧检查可见节点，共 114,517 个粒子 ID，分块前后均无遗漏或重复。[切口与粒子的逐帧对照](records/cut-alignment.png) 能看到切面附近有一条细长的粒子带。按初始切面两侧各 25 mm 的范围检查，第 43 帧归入同一果块的 59,830 对原始邻点中，有 1,208 对间距超过 5 mm，最大为 19.33 mm；参考邻接半径为 2.5 mm。后续研究切面完整性时应单独检查这类局部拉伸。

## CRESSim-MPM 黄瓜对照

用原版 GPU MLS-MPM 和同一份 114,517 粒子黄瓜复跑单刀。原生平面切刀的接触厚度为 4 mm，使用 4 m/s 下切。半切撤刀后，两处上层组织各向外移动 4 mm，原始跨切口邻点的中位轴向间距比固定夹持多增加 0.24 mm，底部几乎无变化。全切撤刀后仅给右块 0.6 m/s 的向外速度，扣除无载对照，原生单网格中右、左块分别多移动 8.93 和 8.59 mm。较小时间步下分别为 7.84 和 7.99 mm。切透后采用两个独立网格时，右块多移动 5.72 mm。左块共用同一无载轨迹，额外位移按构造为零；此分支仅检验向外移动。回弹、刀口附近的局部压缩和重复运行稳定性仍限制物理结论。[演示视频](https://github.com/zhiyuan-gao/fruit-cutting-research/releases/download/v0.2.0/cressim-cucumber-results-zh.mp4) · [测量及局限](records/cressim-cucumber.json) · [复现步骤](scripts/cressim_trial/README.md)

## 果肉试块与下一轮工作

当前研究主线已回到 BladeMaster 的单刀粒子接触、持续摩擦历史和 MUSL 二次动量传递。可用同一套输入复现浅压、全切和撤刀后推一块的对照。常规分辨率下，20 种粒子排法的切透做功为 6.61–10.48 mJ，加密组为 4.00 mJ。切片已有间隙后只推右块，另一块的额外位移接近零。启用推进功阈值时，排法 11 在两种分辨率均出现接触净供能，因而本轮力与能量尚不能用于材料标定。原有浅压面积积分试验作为对照保留。[方法、进度与复现命令](CUTTING_PHYSICS_PLAN.md#blademaster-单刀复现) · [逐次力曲线](records/blademaster-coupon/forces.png)

早期全切时，刀在两排粒子中间下切与横移 0.5 mm 下切的做功分别为 2.81 和 8.40 mJ。固定刀具、试块和刀路后，仅改变粒子排法，在还没切开时就测到了力的差异。[原试块记录](records/cutting-physics-coupon.json) · [采样与切割功对照](CUTTING_PHYSICS_PLAN.md#固定刀路的采样对照)

上一轮浅压对照按刀面与果肉接触的面积计算压力。网格 2 mm、材料点间距 0.5 mm 时，六种排法在同一深度的最大力差从 0.941 N 降到 0.023 N，六组的粒子中心都留在刀外。进一步细化到 0.5 mm 网格和 0.25 mm 材料点后，最大压深 1.1 mm 时观察到一次进入。压到 0.8 mm 后撤回，两种表面分辨率均通过粒子不进刀检查。背景网格还会改变下压功。该浅压分支的测试范围和几何失效对照见[浅压实验](CUTTING_PHYSICS_PLAN.md#浅压时按刀面接触面积积分)和[力与间隙对照图](records/surface-indentation/grid-and-penetration.png)。

## 从哪里继续

只看成果可直接打开上面的 HTML 或 USDZ。要改模型或运行求解器，先按 [README 的复现步骤](README.md) 下载并校验 62 个固定版本的上游文件、准备 PyBullet、构建镜像、生成基础模型和八份参考样本。以下命令在仓库根目录、完成上述准备后运行。

```bash
# 检查参考样本的网格、粒子、材料与贴图
./python.sh validate.py --reference

# 重跑无籽橙的直切，保存数值与可在 Isaac Sim 中查看的时间线
./python.sh simulate.py examples/orange/2026_0000 --speed 4 --report outputs/orange.json --stage outputs/orange.usdc
./python.sh validate_isaac.py --cut outputs/orange.usdc
```

如果下一步是研究**材料**，先从测量表选定水果、组织和对比指标，保留固定随机种子的参考样本。如果要研究**机器人控刀**，接入点是 `FruitSimulation.command(...)`、`step(ticks)` 和 `state()`，外部坐标为 USD Z-up、长度为米、四元数为 wxyz。当前优先验证试块切割功对数值采样的敏感性。

延续用户已经确认的约定：平滑表面时保留原来的水果轮廓，苹果和桃子的短柄单独建模；展示时区分可见结构与实际接触的结构，八种水果的合集使用英文，切割实验另外提供中文结果视频。Git 保留研究代码、模板、物性记录和最终 HTML；成品 USDZ 随 Release 分发，上游资产按清单获取，历次渲染、剪辑和 HTML 生成脚本留在旧工作区。
