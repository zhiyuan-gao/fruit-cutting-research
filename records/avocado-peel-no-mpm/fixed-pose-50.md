# 固定摆位的 50 条八刀专家数据

每条 episode 对应一颗果实，从完整外皮开始，连续执行八刀。果实的初始水平中心和姿态固定，最低点贴砧板。50 种果形来自正式 USDZ 的三轴缩放，长、宽各在标准值的 ±3% 内，高度在 ±2% 内。刀路随各果面的尺寸和切线方向调整。八刀之间抬刀、翻果，累计保留去皮状态。

[采集清单](../../configs/avocado-peel/fixed-pose-50.yaml)给出了所有编号、三轴缩放、采集种子和划分。标准果 `avocado-000` 复用已采的完整八刀数据，其余 49 颗逐条采集。新果实每刀的 Replicator 种子由该果的采集种子与刀号派生并保存在该刀的统计中。标准果使用原始记录，种子为空。训练、验证、测试集按果实分别划入 40、5、5 条，同一条的八刀在同一个划分内。

## 在本机启动和查看进度

在实验工作区运行以下命令。本机使用已缓存模型、Isaac Sim 5.1 Docker 镜像和原工作区的 Python 环境。后台服务在终端关闭后继续采集。

```bash
cd /home/zgao/FAME_RL/avocado-peeling-no-mpm
systemd-run --user --unit=avocado-peel-fixed-pose-50 --collect \
  --working-directory="$PWD" \
  /home/zgao/FAME_RL/cucumber-d435-isaac51/.venv/bin/python -u \
  scripts/avocado_peel/collect.py
```

```bash
cat outputs/fixed-pose-50/progress.json
journalctl --user -u avocado-peel-fixed-pose-50 -n 12 --no-pager
du -sh outputs/fixed-pose-50 outputs/avocado-eight-continuous
```

`verified` 为磁盘回读通过的总条数，`completed_new` 为其中新采的条数，`failed` 为当前有采集错误且尚未通过回读的编号数。`new_episodes_per_hour` 用新通过条数除以采集器累计运行小时数，显式暂停时间从分母扣除。`verified_data_bytes` 统计已入索引的数据；上面的 `du` 可另外查看包含在采临时数据的实际磁盘占用。进度文件还给出当前果实编号及已落盘的刀数。

## 暂停、续采与读取

在仓库根目录执行 `touch outputs/fixed-pose-50/pause.request`。采集器在当前物理阶段或当前刀渲染结束后暂停。进度显示 `paused` 且服务退出后，执行 `rm outputs/fixed-pose-50/pause.request`，再运行上面的启动命令。采集器核对清单摘要，跳过已入索引的果实，保留在采果实已写完的刀。临时目录与正式目录同盘，整条通过回读后原子改名并更新索引。

读取端以 `outputs/fixed-pose-50/index.json` 中的 `episodes` 为准。各条的 `path` 相对索引目录解析，标准果指向原始目录。以下命令读出各划分的已验收数据，并从每条的动作文件取第一帧。

```bash
../cucumber-d435-isaac51/.venv/bin/python - <<'PY'
import json
from pathlib import Path
import numpy as np

root = Path("outputs/fixed-pose-50")
for row in json.loads((root / "index.json").read_text())["episodes"].values():
    with np.load(root / row["path"] / "control.npz") as controls:
        action = controls["action_target_joint_rad"][0]
        print(row["id"], row["split"], row["strokes"], action.tolist())
PY
```

每条保留 500 Hz 的关节位置、速度、目标关节动作和仿真时间戳，三个视角（固定近景、腕部 D435、全景）保留 20 Hz RGB、米制深度、相机内外参和时间戳。每刀另存边界帧，按 `observation_control_index` 合并相邻刀的重复端点。验收时从磁盘读回三视角所有帧，检查时序、深度、动作和标定数据，以及每刀新增去皮面积和跨刀面片状态。

首次新增的果实入索引后，可从原始数据生成八刀三视角视频与入刀、中段、退刀对照图。预览单独写入另一个目录。

```bash
../cucumber-d435-isaac51/.venv/bin/python scripts/avocado_peel/preview.py \
  outputs/fixed-pose-50/avocado-001 --eight \
  --preview-dir outputs/fixed-pose-50-previews/avocado-001
```
