# 目录 4–8：三 SKU 可见轮廓四点 Pose

模型为项目已有的 LocateAnything-3B + SAM3，输出沿用 X-AnyLabeling 的 rotation + 同组四个 point JSON。只导出 `lays_classic`（乐事）、`ya_tudou_red_bag`（呀土豆）、`oreo_box`（奥利奥）。

每个目录有独立入口 `auto_annotate_3sku_pose_addN_locateanything3b_sam.py` 和配置 `configs/sku/retail_3sku_pose_addN_locateanything3b_sam.yaml`，N 为 4、5、6、7、8。共享实现在 `auto_annotate_3sku_pose_add_locateanything3b_sam.py`。

## 执行

在本项目目录执行，严格逐目录等待，顺序为 4 → 5 → 6 → 7 → 8：

```bash
bash run_3sku_pose_add4_to8.sh
```

默认跳过已输出的图片。指定目录范围，例如只运行目录 6：

```bash
bash run_3sku_pose_add4_to8.sh 6 6
```

重新导出全部图片，复用签名匹配的 Locate 缓存：

```bash
ANNOTATE_FORCE=1 bash run_3sku_pose_add4_to8.sh
```

默认 Python 为 `/home/yhn/miniforge3/envs/locateanything/bin/python`，线程数 32、batch 16。可通过 `ANNOTATE_PYTHON`、`PIPELINE_THREADS`、`ANNOTATE_BATCH_SIZE` 修改。脚本使用 BF16、SDPA、原生批量 Locate 推理；Locate 释放显存后加载 SAM，共享每张图片的 SAM 图像编码。边缘颜色区域只提供复检位置，必须经过 Locate 识别和 SAM 分割后才能生成标注。

## 四点与实例规则

四点顺序为 `top-left`、`bottom-left`、`top-right`、`bottom-right`，按图像方位命名。四点来自实际可见的 SAM 外轮廓，概括可见包装形状；支持背面、窄侧面、倾斜、平放、遮挡和画面截断。隐藏角点不补成假想正面，四点也不等同于完整的像素分割多边形。

没有每类只保留一个实例的数量限制。配置中的 `optional_labels` 表示该类可能缺席，不会禁止它被识别。对遮挡碎片的合并要求共同遮挡物和空间覆盖证据；不会直接用颜色、文件名、固定坐标或样本清单创建标签。屏幕中的商品图像、饮料容器和纸杯等按各目录配置排除。奥利奥局部回退分割另需通过盒体类别复核。

## 输出

各目录输出到原数据旁的独立文件夹，例如 `/home/yhn/Downloads/3sku_pose_add/4_3sku_pose_auto/`：

- `dataset/`：原图副本和 X-AnyLabeling JSON，可直接打开标注。
- `preview/`：四点、四边形和分割叠加预览。
- `masks/`：uint16 实例编号分割图。
- `audit/`：每图识别、分割、拒绝原因和关键点记录。
- `cache/`：带配置及图片签名的 Locate 缓存。
- `summary.json`、`validation.json`、`sku_config.yaml`：执行统计、完整性/几何校验及实际配置。

日志位于 `logs/3sku_pose_add4_to8/`。原始目录中的文件保持不变。

## 验证范围

每个目录以种子 `20261023` 固定随机选取 20 张，清单位于 `data/3sku_pose_addN_review20/sample_manifest.json`。重复调优复用同一组 20 张，不扩大随机测试集；全量运行后另做导出校验和异常输出复核。

固定样本的人工可见实例清单、模型结果、预览、校验和视觉复核记录位于对应目录的 `manual_inventory.json`、`final/validation.json`、`final/review_pair_*.jpg`、`final/visual_review.json`。

全量校验覆盖图片副本一致性、JSON 分组、SKU 白名单、每例四个不同且有限的界内点、点序、凸四边形以及关键点到 SAM 外轮廓的距离。人工逐张视觉复核的范围是每目录固定的 20 张；全量结构校验本身不代表对剩余图片逐张建立了人工真值。

独立复核输出的命令：

```bash
/home/yhn/miniforge3/envs/locateanything/bin/python tools/review_3sku_pose_add.py \
  /home/yhn/Downloads/3sku_pose_add/4_3sku_pose_auto
```

<!-- ACTUAL_RESULTS -->

## 本次实际结果

已按 4 → 5 → 6 → 7 → 8 完成全部 289 张。共导出 704 个实例、2816 个关键点。每目录固定随机 20 张，共 100 张、244 个实例、976 个关键点通过视觉复核及清单校验；全量几何/导出校验错误数为 0，关键点到 SAM 外轮廓最大距离为 0 像素。该距离是对模型分割轮廓的检查，不是与人工像素真值的误差。

| 目录 | 图片 | 乐事 | 呀土豆 | 奥利奥 | 实例 | 关键点 |
|---|---:|---:|---:|---:|---:|---:|
| [4](/home/yhn/Downloads/3sku_pose_add/4_3sku_pose_auto/dataset) | 63 | 63 | 30 | 63 | 156 | 624 |
| [5](/home/yhn/Downloads/3sku_pose_add/5_3sku_pose_auto/dataset) | 57 | 17 | 57 | 57 | 131 | 524 |
| [6](/home/yhn/Downloads/3sku_pose_add/6_3sku_pose_auto/dataset) | 82 | 82 | 19 | 82 | 183 | 732 |
| [7](/home/yhn/Downloads/3sku_pose_add/7_3sku_pose_auto/dataset) | 41 | 41 | 41 | 14 | 96 | 384 |
| [8](/home/yhn/Downloads/3sku_pose_add/8_3sku_pose_auto/dataset) | 46 | 46 | 46 | 46 | 138 | 552 |

## 各目录策略与入口

- 目录 4：[脚本](auto_annotate_3sku_pose_add4_locateanything3b_sam.py)、[YAML](configs/sku/retail_3sku_pose_add4_locateanything3b_sam.yaml)。直立贴靠、背面及窄侧面；呀土豆可缺席，恢复画面边缘小红袋；奥利奥局部分割需盒体证据并排除蓝色饮料容器。
- 目录 5：[脚本](auto_annotate_3sku_pose_add5_locateanything3b_sam.py)、[YAML](configs/sku/retail_3sku_pose_add5_locateanything3b_sam.yaml)。呀土豆平放/斜靠奥利奥，乐事可缺席；恢复背景和边缘黄袋；红袋双提示词结合共同盒体遮挡证据合并分离的可见部分。
- 目录 6：[脚本](auto_annotate_3sku_pose_add6_locateanything3b_sam.py)、[YAML](configs/sku/retail_3sku_pose_add6_locateanything3b_sam.yaml)。乐事平放、奥利奥斜靠，呀土豆可缺席；合并被盒体分开的乐事可见部分；仅允许经 Locate 验证的边缘红袋局部分割，并要求真实碰到画面边缘及零食袋类别证据。
- 目录 7：[脚本](auto_annotate_3sku_pose_add7_locateanything3b_sam.py)、[YAML](configs/sku/retail_3sku_pose_add7_locateanything3b_sam.yaml)。乐事与呀土豆相互倚靠，奥利奥可缺席；保留背面和折叠侧面，恢复右侧截断奥利奥，排除屏幕、杯子、瓶子。
- 目录 8：[脚本](auto_annotate_3sku_pose_add8_locateanything3b_sam.py)、[YAML](configs/sku/retail_3sku_pose_add8_locateanything3b_sam.yaml)。三件商品贴靠，乐事由平放变为竖立窄侧面；奥利奥要求整图语义分割匹配以排除台历；利用屏幕触边证据排除照片中的商品；弱红袋碎片只在共同奥利奥遮挡及覆盖验证通过时加入强实例。

## 实测性能

下表为最后一次全量导出；4、5 复用了全部 Locate 缓存，6、7、8 复用了各自测试的 20 张 Locate 缓存。SAM 仍重新处理了全部图片。

| 目录 | 图片 | 最后全量耗时（秒） | Locate缓存图片 |
|---|---:|---:|---:|
| 4 | 63 | 26.28 | 63 |
| 5 | 57 | 25.55 | 57 |
| 6 | 82 | 116.43 | 20 |
| 7 | 41 | 30.71 | 20 |
| 8 | 46 | 33.87 | 20 |

完整统计、配置摘要、固定样本清单和校验路径见 [汇总报告](data/3sku_pose_add4_to8_report.json)。需要重新生成时，执行 `ANNOTATE_FORCE=1 bash run_3sku_pose_add4_to8.sh`；仅查看已完成结果可直接打开各输出的 `dataset/` 或 `preview/`。
