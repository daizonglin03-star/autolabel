# 目录 3：乐事、呀土豆、可选奥利奥四点 Pose 自动标注

入口：`auto_annotate_3sku_pose_add3_locateanything3b_sam.py`

配置：`configs/sku/retail_3sku_pose_add3_locateanything3b_sam.yaml`

复用项目的 LocateAnything-3B、SAM3、SKU 外观校验和 X-AnyLabeling 导出逻辑。
类别仅为 `lays_classic`、`ya_tudou_red_bag`、`oreo_box`。

## 全量执行

```bash
bash /home/yhn/Documents/dzl/autolabel/run_3sku_pose_add3.sh
```

默认输入：`/home/yhn/Downloads/3sku_pose_add/3`

默认输出：`/home/yhn/Downloads/3sku_pose_add/3_3sku_pose_auto`

打开输出目录的 `dataset/`，即可在 X-AnyLabeling 中查看原图副本及 JSON。
每个实例有一个 rotation 和四个同 group_id 的 point，点序沿用项目约定：
`top-left`、`bottom-left`、`top-right`、`bottom-right`。
已有 JSON 默认跳过，重新生成可加 `--force`。原图目录不会写入标注。

启动脚本直接使用 `/home/yhn/miniforge3/envs/locateanything/bin/python`，无需手动激活环境。
默认 CPU 32 线程、Locate 原生 batch=16、BF16、SDPA、pipeline scheduler、TF32，
SAM 分辨率 1008。同图的各类别 SAM 文本查询共享一次图像编码。

自定义输入、输出和性能参数：

```bash
PIPELINE_THREADS=32 PIPELINE_BATCH_SIZE=16 \
  bash /home/yhn/Documents/dzl/autolabel/run_3sku_pose_add3.sh \
  --input-dir /path/to/images --output-dir /path/to/output
```

## 可见轮廓处理

LocateAnything 批量确认三个 SKU，缺失的袋装类别再补检；奥利奥为可选类别，
不会因不存在而强制执行整图缺类恢复和切片搜索。颜色只提出局部查询位置，
标签仍须由 LocateAnything 确认。画面边缘的小蓝色区域会放大后单独查询奥利奥，
坐标映射回原图供 SAM 分割。

SAM 对整图使用黄色零食袋、红色零食袋、奥利奥盒的提示，几何结果须与同类
Locate 检测对应。这样可以避免只分出袋子上的商标、把两袋合并，或将局部检测框
直接当成完整袋子。额外的水瓶分割用于排除水瓶误标，不导出为 SKU。

同一实例的高度重叠分割候选可以合并少量真实可见片段，以保留被前方包装隔开的袋角。
角点来自各有效可见片段的外轮廓，以最大面积四边形表示侧面、斜面和折叠外形；
四点按图像坐标循环排序，避免窄侧面左右对调。被遮挡、画面以外的角不会凭空补画。
奥利奥必要时执行带文本和 Locate 框的局部分割，并在截断或弱结果时扩大上下文重试。

外观校验使用整个实例掩码，重叠掩码去重。没有每类只能一个目标的限制，
也不会使用测试集的已知数量补标签。没有矩形掩码兜底。

## 已完成的固定 20 张测试

原目录共有 97 张图片，随机种子 `20261023` 固定抽取 20 张。
所有调参、局部裁剪检查和最终测试均只使用这 20 张，其他 77 张未运行。

最终结果：`data/3sku_pose_add3_review20/final/`

| 类别 | 实例数 |
| --- | ---: |
| 乐事 | 20 |
| 呀土豆 | 20 |
| 奥利奥 | 4 |
| 合计 | 44 |

逐张视觉复核未发现漏标、误标或重复实例，包括两个画面边缘局部露出的奥利奥、
侧立袋装、倒放/背面、重叠遮挡及被分隔的可见袋角。
176 个 Pose 点均为不同、有限、图内坐标；四边形凸性、左右/上下语义、同组关系、
类别和 JSON 结构校验通过。最终所有点到对应实例外轮廓的距离为 0 像素。
轮廓一致性检查衡量点与模型掩码的关系；模型边界质量另经逐张视觉检查。

最终完整运行未复用 Locate 缓存，模型加载、检测、SAM 和导出共 **31.69 秒**，
平均 **1.58 秒/张**；Locate 阶段 22.13 秒，SAM 和导出 9.56 秒。
硬件为本机 RTX 5090，32 线程，batch=16。全量耗时取决于图片及补检次数。
这些检查结果覆盖固定 20 张，剩余图片的效果尚未实测。

复现同一测试：

```bash
bash /home/yhn/Documents/dzl/autolabel/run_3sku_pose_add3.sh \
  --sample-size 20 --seed 20261023 \
  --output-dir /home/yhn/Documents/dzl/autolabel/data/3sku_pose_add3_review20/final \
  --force
```

检查结果：

- `contact.jpg`：20 张预览总图。
- `review_pair_1.jpg` 至 `review_pair_10.jpg`：每张合并两幅原分辨率预览。
- `preview/`：逐图四点、点名和掩码叠加。
- `dataset/`：原图副本及 X-AnyLabeling JSON。
- `masks/`：16 位实例 ID 掩码。
- `audit/`：接受/拒绝的候选、来源、分割分数及角点。
- `validation.json`、`visual_review.json`：结构和视觉复核记录。
- `summary.json`：最终运行统计。
- `../sample_manifest.json`：固定随机样本。
- `../manual_inventory.json`：原图可见实例参考，仅用于测试检查。
- `../final_verified.log`：最终完整模型运行日志。

项目结构校验：

```bash
/home/yhn/miniforge3/envs/locateanything/bin/python \
  /home/yhn/Documents/dzl/autolabel/tools/validate_pose_dataset.py \
  /home/yhn/Documents/dzl/autolabel/data/3sku_pose_add3_review20/final/dataset
```
