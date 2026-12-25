# soda_green 单 SKU 采集与批量自动标注

本工程已加入 `soda_green` 专用工作流。目标是：

```text
D435 RGB 采集（每段 10 秒）
        ↓
同一目录保存 5–7 段原始 MP4
        ↓
批量统一到 10 FPS
        ↓
逐视频运行 LocateAnything + SAM3 + OBB/Pose
        ↓
自动合并为一个 soda_green 数据目录
```

## 1. SKU 定义

SKU 配置：

```text
configs/sku/soda_green.yaml
```

类别名固定为：

```text
soda_green
```

该 YAML 按提供的真实商品照片定义：亮绿色铝制易拉罐、银色罐顶、白色 Watsons 标识、黑金色插画/游戏风图案。由于当前任务只有一个 SKU，关闭了冗余的多类 crop 复核和颜色硬判定，避免顶视图银色罐盖或黑色图案较多时被颜色规则误伤。

## 2. D435 采集

D435 采集脚本：

```text
tools/capture_d435_video.py
```

只记录 RGB MP4，不记录深度。默认参数：

- 每段：10 秒
- 原始分辨率：1280×720
- 原始 FPS：30
- 默认计划采集：7 段
- 默认打开 **D435 实时可视窗口**，窗口持续显示当前 RGB 画面
- READY 状态按 `Space` 或 `Enter` 开始当前 10 秒录制，便于先调整相机视角或商品朝向
- READY 状态按 `Q` 或 `Esc` 结束采集，例如计划 7 段但只采 5 段
- REC 状态会显示已录制时间、剩余时间和进度条；按 `Q` / `Esc` 会先把当前 10 秒完整录完，再退出
- 窗口上的状态文字只用于预览，**不会写入保存的 MP4 视频**

D435 依赖单独安装：

```bash
python -m pip install -r requirements-d435.txt
```

只采集视频：

```bash
python run_soda_green_dataset.py capture --count 7
```

也可以直接使用底层脚本：

```bash
python tools/capture_d435_video.py \
  --output-dir data/soda_green/raw_videos \
  --sku-name soda_green \
  --count 7 \
  --duration 10
```


### 实时窗口操作

默认窗口名：`D435 soda_green Capture`。

```text
LIVE | READY
  Space / Enter  -> 开始当前 10 秒视频
  Q / Esc        -> 结束整个采集

REC 3.2/10.0s
  自动持续录满 10 秒
  Q / Esc        -> 当前 10 秒录完后结束，不产生残缺视频
```

如果机器没有图形桌面，或者通过纯 SSH 无法打开 GUI，可显式关闭实时窗口：

```bash
python run_soda_green_dataset.py capture --count 7 --no-preview
```

关闭窗口后会回退为原来的终端 Enter/q 交互。实时窗口默认宽度为 960，可以调整：

```bash
python run_soda_green_dataset.py capture --count 7 --preview-width 1280
```

原始视频默认保存为：

```text
data/soda_green/raw_videos/
├── soda_green_001.mp4
├── soda_green_002.mp4
├── ...
└── capture_manifest.json
```

## 3. 一条口令批量标注全部视频

已经采集好视频后，只需要执行一次：

```bash
python run_soda_green_dataset.py annotate
```

脚本会自动扫描 `data/soda_green/raw_videos/` 下的所有视频并顺序处理，不需要对每个视频单独输入标注命令。

处理逻辑：

```text
soda_green_001.mp4
  → soda_green_001_10fps.mp4
  → Pipeline 标注

soda_green_002.mp4
  → soda_green_002_10fps.mp4
  → Pipeline 标注

...

全部结束
  → 合并最终 dataset/
```

原始 D435 视频按 30 FPS 保存，但进入自动标注前统一重采样为 **10 FPS**。因此每个 10 秒视频最终约产生 **100 张训练图片**；5–7 段视频约对应 **500–700 张图片**。

在 10 FPS 视频上，默认 `--det-every 10`，即 LocateAnything 约每秒重新检测一次，SAM3 在视频内负责连续分割和跟踪。

## 4. 从采集到标注全部一次执行

如果希望一次口令完成“采集 + 批量标注”，执行：

```bash
python run_soda_green_dataset.py all --count 7
```

运行后会自动弹出 D435 实时窗口。第 1 段采集前先在窗口中观察画面、调整视角，按 `Space` 或 `Enter` 开始录制；录满 10 秒后窗口继续实时显示，此时可调整下一视角，再按键采第 2 段。所有采集结束后会自动进入批量标注阶段。

如果希望连续自动录制，不等待 Enter：

```bash
python run_soda_green_dataset.py all --count 7 --auto-start --interval 2
```

## 5. 最终数据目录

统一输出根目录：

```text
data/soda_green/
├── raw_videos/              # D435 原始 10 秒视频
├── videos_10fps/            # 自动转换后的 10 FPS 视频
├── runs/                    # 每段视频完整 Pipeline 中间结果/缓存/预览
├── batch_state.json         # 批处理状态，可用于恢复
└── dataset/                 # 最终合并训练数据
    ├── sku_config.yaml
    ├── dataset_manifest.json
    ├── all_annotations.json
    ├── obb_dataset/
    │   ├── soda_green_001_frame_000000.jpg
    │   ├── soda_green_001_frame_000000.json
    │   ├── ...
    │   └── soda_green_007_frame_000099.json
    └── pose_dataset/
        ├── soda_green_001_frame_000000.jpg
        ├── soda_green_001_frame_000000.json
        └── ...
```

最终文件名自动加入原视频前缀，所以多个视频的 `frame_000000` 不会互相覆盖。

`obb_dataset/` 是主要 OBB 训练/复核数据，每张图对应一个 X-AnyLabeling/LabelMe JSON。`pose_dataset/` 保留同一 OBB，同时给 `soda_green` 输出固定顺序的四个 Pose 点：

```text
0 = top-left
1 = bottom-left
2 = top-right
3 = bottom-right
```

`all_annotations.json` 是跨全部视频的统一索引，记录每张 10 FPS 图片来自哪个视频、对应时间、OBB/Pose 文件以及 Pipeline 的检测结果。

## 6. 断点恢复

批处理为每个视频保留独立实验目录和 Pipeline cache。中断后直接重新执行：

```bash
python run_soda_green_dataset.py annotate
```

已经完成的视频会跳过；未完成的视频继续使用原 Pipeline 的 Locate/SAM3 checkpoint 机制恢复。全部视频完成后重新生成统一 `dataset/`，避免重复文件。

如果需要强制重新生成 10 FPS 视频：

```bash
python run_soda_green_dataset.py annotate --force-preprocess
```

如果需要强制重新运行每个视频的 Pipeline：

```bash
python run_soda_green_dataset.py annotate --force-pipeline
```

## 7. 本机路径不同的情况

底层仍沿用 `run_pipeline.py` 的现有默认 LocateAnything / SAM3 / X-AnyLabeling-Server 路径。如果本机目录不同，可覆盖：

```bash
python run_soda_green_dataset.py annotate \
  --project-root /path/containing/sam3Main \
  --xany-server-root /path/to/X-AnyLabeling-Server \
  --locate-checkpoint /path/to/LocateAnything-3B \
  --sam-checkpoint /path/to/sam3_checkpoint
```

也可以把额外参数继续传给原 Pipeline：

```bash
python run_soda_green_dataset.py annotate \
  --pipeline-extra --min-free-vram-gb 4 --disable-mask-previews
```
