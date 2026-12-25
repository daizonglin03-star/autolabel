# Video OBB + Semantic-Support Stable Pose Pipeline

本项目是一套视频与图像序列 OBB + 四点 Pose 自动标注 Pipeline。Pose 四点直接按照人工参考标注的“真实 SKU 四个语义角”定义：瓶装/罐装 SKU 的上方两点落在瓶盖/顶部结构的左、右外缘角，下方两点落在瓶底真实底座的左、右外缘角，不再收缩到瓶底中央接触线。盒装、袋装和其他 SKU 使用同一套轮廓支撑点规则，因此无需按 SKU 名称写特例。商品倾斜时使用 SKU 自身方向；时序阶段先补偿 track 的平移和旋转，再只平滑剩余的形状噪声，并允许在当前 SAM 边缘附近保留亚像素稳定点，避免逐帧硬吸附导致抖动。

现在项目分成两层：

1. **通用视觉 Pipeline**：LocateAnything → SAM3 → Stable Track → Temporal Voting → Refine → OBB → 可选四点 Pose → Dataset；
2. **SKU 配置层**：类别、prompt、aliases、`pose_enabled`、显示颜色、可选外观复核规则全部放在 YAML 中。

因此新增 SKU 时，不再需要修改 Python 主流程。

> 已验证的 v6 7 类行为仍保留。`--dataset-profile v6` 继续走原来的内置兼容路径；推荐的新方式是 `--sku-config configs/sku/v6.yaml`。两套 v6 类别配置和 appearance sanity 决策已做兼容性测试。

---

## 1. 项目结构

```text
video_obb_pipeline_project/
├── run_pipeline.py
├── README.md
├── VALIDATION.md
├── requirements.txt
│
├── configs/
│   └── sku/
│       ├── README.md
│       ├── v6.yaml                  # 当前 7 类 SKU 的外部化版本
│       └── custom_example.yaml      # 新 SKU 示例
│
├── video_obb_pipeline/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py                    # 路径、v6 legacy 常量
│   ├── sku_config.py                # YAML 加载、校验、规范化
│   ├── runtime.py                   # RAM/VRAM guard、cache、模型释放
│   ├── geometry.py                  # bbox / mask 几何
│   ├── locate.py                    # LocateAnything native batch / NMS / keyframes
│   ├── sam3.py                      # SAM3 chunk / resume / refine
│   ├── tracking.py                  # stitch / matching / temporal voting / fragment merge
│   ├── semantics.py                 # 通用 YAML appearance sanity + v6 legacy sanity
│   ├── visualization.py             # 类别颜色、mask preview
│   ├── annotation.py                # mask -> OBB / keypoint / X-AnyLabeling shape
│   ├── reference.py                 # 旧 dataset profile 兼容层
│   ├── render.py                    # temporal OBB repair + 最终输出
│   └── cli.py                       # orchestration
│
├── examples/
│   ├── run_40s.sh
│   ├── run_10min.sh
│   └── run_custom_sku.sh
│
├── tools/
│   ├── check_equivalence.py
│   ├── validate_sku_config.py
│   ├── validate_obb_dataset.py
│   ├── validate_pose_dataset.py
│   └── inspect_mask.py
│
├── tests/
│   ├── smoke_test.py
│   └── test_sku_config.py
│
└── legacy/
    └── final_monolith.py
```

---

## 2. 核心数据流

```text
SKU YAML
  │
  ├─ label / prompt / aliases
  ├─ keypoint rule
  ├─ class color
  └─ optional appearance sanity
  │
  ▼
LocateAnything
  ├─ sparse keyframes
  ├─ native batch
  ├─ per-class query
  └─ semantic verify
  │
  ▼
SAM3 Video
  ├─ RTX 5090 memory-safe chunk
  ├─ overlap
  ├─ checkpoint/resume
  └─ raw masks
  │
  ▼
Stable Track
  ├─ raw ID stitching
  ├─ Locate ↔ SAM association
  ├─ temporal voting
  ├─ fragment merge
  └─ duplicate/handoff merge
  │
  ▼
Mask-isolated Track Semantic Recheck
  ├─ SAM mask 去背景/货架/夹爪
  ├─ 多帧分散采样
  └─ closed-set prompt-order ensemble
  │
  ▼
Config-driven Appearance Sanity（可选，mask 像素统计）
  │
  ▼
SAM3 Image Refine
  │
  ▼
OBB / Dataset Export
```

几何、跟踪、长视频分块和 OBB 导出与 SKU 名称无关。

---

## 3. 环境和外部依赖

项目可以独立放置，不要求位于 `X-AnyLabeling/` 目录中。

推荐目录：

```text
/home/yhn/Documents/dzl/X-anglabeling/
├── X-AnyLabeling/
├── X-AnyLabeling-Server/
├── sam3Main/
└── video_obb_pipeline_project/
```

默认复用：

```text
LocateAnything:
/home/yhn/LocateAnything-3B

SAM3 source:
/home/yhn/Documents/dzl/X-anglabeling/sam3Main

X-AnyLabeling-Server:
/home/yhn/Documents/dzl/X-anglabeling/X-AnyLabeling-Server
```

进入已有环境：

```bash
conda activate locateanything
```

---

## 4. 当前 v6 的推荐运行方式

### 40 秒测试

```bash
cd /home/yhn/Documents/dzl/X-anglabeling/video_obb_pipeline_project

python run_pipeline.py \
  /home/yhn/Downloads/test_first_40s.mp4 \
  --experiment-name exp_40s_v6_yaml \
  --sku-config configs/sku/v6.yaml \
  --det-every 25 \
  --det-batch-size 4 \
  --disable-viewpoint-trigger \
  --nms-iou 0.65 \
  --label-iou 0.30 \
  --semantic-verify-iou 0.35
```

### 10 分钟正式视频

```bash
python run_pipeline.py \
  /path/to/your_10min_video.mp4 \
  --experiment-name exp_10min_v6_yaml \
  --sku-config configs/sku/v6.yaml \
  --det-every 50 \
  --det-batch-size 4 \
  --disable-viewpoint-trigger \
  --sam-chunk-frames 0 \
  --sam-chunk-overlap -1 \
  --min-free-vram-gb 5 \
  --min-available-ram-gb 10 \
  --nms-iou 0.65 \
  --label-iou 0.30 \
  --semantic-verify-iou 0.35
```

原来的方式仍兼容：

```bash
--dataset-profile v6
```

如果同时给出 `--sku-config` 和 `--dataset-profile`，**`--sku-config` 优先**。

---

## 5. 新增 SKU：不改 Python

复制示例：

```bash
cp configs/sku/custom_example.yaml configs/sku/my_skus.yaml
```

最小配置只需要：

```yaml
schema_version: 1
profile: my_skus

classes:
  - label: pepsi_classic
    prompt: Pepsi classic cola bottle with blue Pepsi logo and dark cola liquid
    aliases: [Pepsi, 百事可乐]

  - label: master_kong_iced_tea
    prompt: Master Kong iced black tea bottle with red yellow label and tea drink branding
    aliases: [Master Kong iced tea, 康师傅冰红茶]
```

然后先校验：

```bash
python tools/validate_sku_config.py configs/sku/my_skus.yaml
```

运行：

```bash
python run_pipeline.py \
  /path/to/video.mp4 \
  --experiment-name exp_new_skus \
  --sku-config configs/sku/my_skus.yaml \
  --det-every 25 \
  --det-batch-size 4 \
  --disable-viewpoint-trigger
```

此时后面的 SAM3、Track、Temporal Voting、OBB、JSON 输出都不需要修改。

### 一个重要限制

“配置支持新 SKU”不等于“保证 LocateAnything 一定能正确识别所有新 SKU”。

新 SKU 的最终效果主要依赖：

- prompt 是否具有区分性；
- SKU 包装在画面中是否足够清晰；
- 与相似商品之间是否存在明显视觉区别；
- LocateAnything 是否能 grounding 到该类别。

所以这是 **零代码扩类**，不是“零验证扩类”。新 SKU 建议先跑 20–40 秒验证视频。

---

## 6. SKU YAML 字段

详细说明见：

```text
configs/sku/README.md
```

常用字段：

```yaml
classes:
  - label: coca_cola_classic
    display: coca_cola_classic
    prompt: Coca Cola classic drink bottle with Coca Cola logo and dark red black label
    aliases: [Coca-Cola, Coca Cola, Coke, 可口可乐]
    priority: 120
    annotation_type: rotation
    # pose_enabled 省略时默认 true；只有明确不需要 Pose 才写 false
    # pose_enabled: false
    # Pose uses semantic directional-support corners plus motion compensation.
    # Optional temporal tuning; normally leave defaults unchanged.
    pose_temporal_alpha: 0.20
    pose_temporal_max_step_ratio: 0.04
    keypoint_face: fixed_face
    color_bgr: [70, 70, 230]
```

其中 `label` 是最终 OBB JSON 中的类别名。

### Pose 控制接口

Pose 是 **默认开启、按 SKU 显式关闭** 的：

```yaml
classes:
  - label: oreo_strawberry
    prompt: Oreo strawberry flavor cookie package with Oreo branding and strawberry design
    # 不写 pose_enabled => 默认 true

  - label: some_obb_only_sku
    prompt: product that explicitly does not need pose annotation
    pose_enabled: false
```

- 未写 `pose_enabled`：默认 `true`，输出 OBB + 4 个 Pose 点；
- `pose_enabled: false`：该 SKU 明确只输出 OBB；
- 四点顺序固定为：`top-left` → `bottom-left` → `top-right` → `bottom-right`，即 **左上、左下、右上、右下**；
- 四点是 **SKU 真实轮廓的四个语义角**：顶部结构左右外缘 + 底部结构左右外缘；瓶底不会再收缩到中央接触线；
- 对瓶/罐/不规则商品，先建立随 SKU 旋转的局部坐标系，再从局部顶部/底部寻找第一个稳定横截面：TL/TR 落在**瓶盖/真实顶边左右端点**，BR/BL 落在**瓶底/真实底边左右端点**，即使商品倾斜也不会退化成图像水平扫描；
- 顶/底搜索保留原始主连通 mask，不使用可能抹掉窄瓶盖的 morphology-open 结果；连续多行稳定性用于排除单像素 SAM 毛刺；
- 对纸盒/规则包装，仅在轮廓四边形拟合 IoU 足够高且顶部/底部没有明显“收颈”时才使用真实透视四角；瓶盖窄、瓶身宽的 SKU 会强制走端点语义，不再被误判成四边形；
- 同一 `track_id` 的曲面/不规则 SKU 在 **SKU 自身旋转坐标系** 中做短时序滤波，补偿平移、缩放和面内旋转后再吸附到当前帧外轮廓，因此倾斜/转动时也不会明显抖动；
- `pose_temporal_alpha` 默认 `0.20`，越小越稳；`pose_temporal_max_step_ratio` 默认 `0.04`，限制单帧形状跳变。通常无需针对 SKU 修改；
- `pose_surface_inset` 仅为兼容旧 YAML 继续接受，当前不使用它把关键点向内移动；
- 旧的 `has_keypoints` / `keypoint_mode` 仍兼容，显式旧字段仍会被尊重。

全局上可以用：

```bash
--disable-pose-dataset-export
```

关闭 Pose 数据集导出；这不会改变各 SKU YAML 中的 Pose 定义。

### prompt 规则

当前本地 LocateAnything backend 会把逗号和换行作为类别分隔符，所以 YAML loader 会拒绝包含逗号或换行的 prompt。

错误示例：

```yaml
prompt: Pepsi bottle, blue logo, dark liquid
```

正确示例：

```yaml
prompt: Pepsi bottle with blue logo and dark cola liquid
```

---

## 7. 通用 Appearance Sanity

这一步是可选的。

没有 appearance rule：

```text
LocateAnything
  ↓
Temporal Voting
  ↓
最终标签
```

有 appearance rule：

```text
LocateAnything candidates
  ↓
Temporal Voting
  ↓
当前 Track 多帧 **SAM mask 内像素** 颜色特征
  ↓
YAML ordered rules
  ↓
候选类别内重新选择
```

默认 `require_candidate: true`，因此规则不能凭颜色从空气中创造一个 Locate 从未提出的 SKU。

例如：

```yaml
appearance_sanity:
  enabled: true
  max_frames_per_track: 15
  rules:
    - target: pepsi_classic
      reason: dark_blue_pepsi_bottle
      require_candidate: true
      all:
        - {feature: dark, op: ">=", value: 0.25}
        - {feature: blue, op: ">=", value: 0.05}
```

支持的通用特征：

```text
white
dark
red
orange
yellow
green
blue
sat_mean
val_mean
```

支持：

```text
all
any
require_candidates
exclude_candidates
```

规则按顺序执行，第一个命中规则生效。

如果一个 SKU 暂时没有可靠外观规则，**不要硬写规则**，让它保持 Locate temporal voting 即可。

---

## 8. Pipeline 行为也可以由 SKU 配置声明

```yaml
pipeline:
  skip_crop_recheck: false
  static_fragment_merge: true
  duplicate_handoff_merge: true
```

含义：

- `skip_crop_recheck`: 是否跳过 Track crop Locate 二次分类。推荐 `false`，复核会用 SAM mask 隔离 SKU，并做多帧 + prompt-order ensemble；
- `static_fragment_merge`: 是否启用静态货架场景的跨边界 fragment merge；
- `duplicate_handoff_merge`: 是否启用小碎片 / handoff duplicate merge。

新场景如果不是静态货架，建议 `static_fragment_merge: false`。

---

## 9. 实验可复现性

使用外部 SKU YAML 时，每次实验目录都会自动保存：

```text
sku_config_snapshot.yaml
experiment_manifest.json
```

`experiment_manifest.json` 中还记录：

- 原始 SKU 配置路径；
- SHA-256；
- effective profile；
- 规范化后的完整 classes；
- 完整命令行参数。

这样即使以后 `configs/sku/my_skus.yaml` 被修改，历史实验仍然能知道当时到底用了什么配置。

---

## 10. 输出目录

默认：

```text
/home/yhn/object_detection/dzl_data/video_OBB/<experiment-name>/
```

结构：

```text
<experiment-name>/
├── experiment_manifest.json
├── sku_config_snapshot.yaml         # 使用 --sku-config 时存在
├── result_video/
├── annotations/
├── obb_dataset/                     # OBB-only：现有数据格式保持不变
├── obb_preview/
├── pose_dataset/                    # OBB + 可选四点 Pose
├── pose_preview/
├── masks/
│   ├── raw/
│   ├── stable/
│   ├── stable_preview/
│   ├── refined/
│   └── refined_preview/
├── cache/
│   ├── locate_cache.json
│   └── sam3_chunk_state/
└── locate_only/
```

`obb_dataset/` 中是一张原图对应一个 X-AnyLabeling/LabelMe-compatible OBB JSON，格式与升级前保持一致。

`pose_dataset/` 使用同一张原图和 X-AnyLabeling/LabelMe-compatible JSON：所有配置 SKU 保留 `rotation` OBB；默认所有 SKU 都额外包含 4 个 `point` shape，只有明确 `pose_enabled: false` 的 SKU 例外。每个点和对应 OBB 使用同一个 `group_id=track_id`。为避免 X-AnyLabeling 在画面中绘制大块蓝色属性文字，shape 的 `description` 和 `attributes` 保持为空；关键点语义由固定点顺序和点标签中的 `top-left / bottom-left / top-right / bottom-right` 保存。

`pose_preview/` 用于人工检查四点语义；默认顺序固定为左上、左下、右上、右下。

---

## 11. RTX 5090 / 长视频

长视频核心原则仍然不变：

```text
LocateAnything
  → sparse keyframe + native batch
  → 完成后释放

SAM3
  → 小 chunk
  → 每个 chunk 完成后释放 session / predictor
  → checkpoint/resume
```

`--sam-chunk-frames 0` 表示自动根据 GPU 显存选择安全 chunk。

10 分钟视频增长的是 chunk 数量和运行时间，不应该让单个 SAM3 session 随总视频长度无限增长。

---

## 12. 验证

无需 GPU 的本地检查：

```bash
python -m compileall -q .
python tests/smoke_test.py
python tests/test_sku_config.py
python tests/test_pose_export.py
python tests/test_semantic_recheck.py
python tools/check_equivalence.py
python tools/validate_sku_config.py configs/sku/v6.yaml
python tools/validate_pose_dataset.py /path/to/experiment/pose_dataset
python run_pipeline.py --help
```

其中：

- `check_equivalence.py` 验证 100 个未改动的核心函数/常量与旧基线 AST 等价；
- CLI、已有 scene-calibration assignment，以及本次 Pose 导出相关 annotation/render 函数属于有意扩展，因此不纳入等价性比较；
- `test_sku_config.py` 验证外部 `v6.yaml` 与内置 v6 类别行为一致；
- `test_pose_export.py` 验证 Pose 默认开启、显式关闭仍有效，并验证四点确实位于实例 mask 前景而不是 OBB 角；
- `test_semantic_recheck.py` 用合成“矿泉水 + 夹爪持可乐”场景验证错误标签可通过 mask-isolated 多帧闭集复核恢复，且不依赖固定位置/库存。

完整 GPU 推理仍建议先用 40 秒视频回归一次，再跑 10 分钟正式数据。

---

## 13. 推荐工作流

以后增加一批 SKU：

```text
1. 新建 configs/sku/xxx.yaml
        ↓
2. validate_sku_config.py
        ↓
3. 20–40 秒视频验证 Locate / 标签
        ↓
4. 如果某几个 SKU 容易混淆，再给它们添加 appearance rule
        ↓
5. 重新验证
        ↓
6. 跑 10 分钟正式视频
        ↓
7. validate_obb_dataset.py 检查最终 OBB 数据集
8. 检查 pose_preview/，确认 pose_enabled SKU 的左上/左下/右上/右下语义正确
```

原则是：**先依赖 LocateAnything + Temporal Voting；只有出现稳定、可解释的 SKU 混淆时，才增加 YAML appearance rule，不要为每个商品预先写死大量规则。**

## 14. Fixed-scene calibration（仅显式 opt-in）

项目仍保留旧 `scene_calibration` 接口用于确实已知固定库存的特殊实验，但 **默认配置不再启用它**。`configs/sku/static_6_11_v6_scene_calibrated.yaml` 现在只是旧文件名兼容入口，内部 `scene_calibration.enabled: false`，正常运行走与其他视频相同的：

```text
Locate temporal evidence
  -> SAM stable track
  -> mask-isolated multi-frame closed-set recheck
  -> mask-aware appearance sanity
```

这样不会因为换一个货架、少一个商品、机械臂拿走商品或实例数量变化，就被旧的固定库存强行分配成错误 SKU。只有你明确掌握某个场景的精确库存并主动把 `scene_calibration.enabled` 改为 `true` 时，才会启用旧的 exact-inventory 路径。

---

## 10. soda_green：D435 多视频采集 + 10 FPS 批量自动标注

项目包含单 SKU `soda_green` 的完整采集工作流：

- SKU YAML：`configs/sku/soda_green.yaml`
- D435 采集：`tools/capture_d435_video.py`
- 多视频批处理：`tools/batch_annotate_videos.py`
- 一键入口：`run_soda_green_dataset.py`
- 详细说明：`SODA_GREEN_WORKFLOW.md`

推荐方式：

```bash
# 只采集：默认 7 段，每段固定 10 秒
python run_soda_green_dataset.py capture --count 7

# 对 raw_videos 下全部视频一次性顺序标注
python run_soda_green_dataset.py annotate

# 或者一次口令完成采集 + 批量标注
python run_soda_green_dataset.py all --count 7
```

批处理会先把每段视频统一到 **10 FPS**，因此 10 秒视频约导出 100 张训练图片；随后逐视频运行现有 LocateAnything + SAM3 Pipeline，最后合并到 `data/soda_green/dataset/`，不会因为不同视频都存在 `frame_000000` 而互相覆盖。
