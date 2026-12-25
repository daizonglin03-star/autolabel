# D435 20261030 Lays 7：前排完整 SKU 自动标注

LocateAnything-3B + SAM3；复用本项目的模型加载、旋转框、可见包装四角和 X-AnyLabeling JSON 导出实现。

只标注完整可见的前排实物包装。后排被遮挡的商品、被手/其他商品/货架遮挡而轮廓不完整的实例、画面边缘截断的实例跳过。各货架层独立处理；类别不按目录名强行指定，也不按固定数量补框。

## 类别

| label | SKU | 标注 |
|---|---|---|
| `lays_classic` | 乐事薯片黄色 | pose |
| `lays_blue` | 乐事薯片蓝色 | pose |
| `lays_green` | 乐事薯片绿色 | pose |
| `oreo_box` | 奥利奥 | pose |
| `arctic_ocean_orange_soda` | 北冰洋 | obb |
| `coca_cola_classic` | 可乐 | obb |
| `sprite_green` | 雪碧 | obb |
| `wuyishan_mineral_water` | 武夷山水 | obb |

Pose 沿用现有格式：一个 rotation 和同 group_id 的四个 point，顺序为 `top-left / bottom-left / top-right / bottom-right`。点取 SAM 实际可见外轮廓。瓶、罐只输出 rotation。北冰洋样本实际为罐装，按用户指定使用 OBB。

## 脚本和场景分组

三套入口共享实现 `auto_annotate_lays7_locateanything3b_sam.py`，均保留 8 类完整目录，以覆盖上下层混合商品；类别是否出现由模型判断。各组 YAML 提供所属文件夹和执行配置。

| 场景组 | 入口 | YAML | 目录 |
|---|---|---|---|
| bags | `auto_annotate_lays7_bags_locateanything3b_sam.py` | `configs/sku/lays7/bags.yaml` | D435_20261030_leshi_1, D435_20261030_Lays_7 |
| mixed | `auto_annotate_lays7_mixed_locateanything3b_sam.py` | `configs/sku/lays7/mixed.yaml` | D435_20261030_oreo_2, D435_20261030_wuyi_3, D435_20261030_LaysClassic_4, D435_20261030_Oren_5, D435_20261030_Oreo_8, D435_20261030_Oren_9 |
| soda | `auto_annotate_lays7_soda_locateanything3b_sam.py` | `configs/sku/lays7/soda.yaml` | D435_20261030_Cola_Sprite_6, D435_20261030_Cola_10 |

## 执行

```bash
# 完整执行，复用已通过固定20张检查的缓存；中断后可重跑
bash run_lays7_frontrow.sh full

# 仅重新运行已经固定的20张测试图，不增加测试样本
bash run_lays7_frontrow.sh review

# 单独运行一个场景组
/home/yhn/miniforge3/envs/locateanything/bin/python \
  auto_annotate_lays7_bags_locateanything3b_sam.py --mode full
```

默认 BF16、SDPA、LocateAnything 原生 batch 16、32 CPU 线程、SAM 分辨率1008，同图复用图像编码，一次只驻留一个模型。批量复核每个候选包装类别，并以掩码外观规则区分薯片颜色/饮料外观；闭集类别混淆时再执行针对性局部复检。没有矩形掩码替代 SAM 的回退。

Locate、SAM 和语义复核按输入文件大小/mtime、模型路径、配置及流程版本签名缓存。每次均重新导出 JSON，并校验几何结构；不通过当前固定20张检查的修改不应直接进入全量。

## 输出

完整输出根目录：`/home/yhn/Downloads/D435_20261030_Lays_7_annotated`。每个原始子文件夹对应一个输出子文件夹：

- `dataset/`：原图副本和 X-AnyLabeling JSON。
- `preview/`：按类别着色的 OBB、pose 四角及实例编号预览。
- `masks/`：uint16 实例 ID 图。
- `instances/`：逐实例布尔掩码，保留可视边界以独立校验。
- `audit/`：每图实际接受/拒绝的实例、几何、类别、掩码来源和拒绝原因。
- `cache/`：带签名的 Locate/SAM/语义复核缓存。
- `sku_config.yaml`：该组实际配置。

根目录 `summary.json`、`validation.json`、`timing_all.json` 为全量统计、结构/几何校验和耗时；`fixed20_*` 记录测试范围。源目录文件不改写。

## 固定20张测试

先按种子20261102从10个目录各随机选2张，再查看原图，之后所有迭代均使用同一组20张。清单为 `data/lays7_review20/sample_manifest.json`。`manual_inventory.json` 是视觉检查的可见实例数量参考，推理脚本不会读取它来创建标注。

最后完整测试：20张、130个实例、268个关键点；20张可见实例数量、SKU类别、前后排/完整性和标注图通过对照检查。导出/几何错误0；关键点到SAM外轮廓最大距离0.0像素。最后测试总耗时63.65秒（含模型加载），其中Locate 24.91秒、SAM 14.87秒、局部类别复核22.77秒。

最后20张原图对照预览为 `data/lays7_review20/final/review_01.jpg` 至 `review_20.jpg`；五张原始分辨率拼图为 `contact_final_1.jpg` 至 `contact_final_5.jpg`；检查记录在 `validation.json` 和 `visual_review.json`。

全量结构/几何检查覆盖所有导出图，视觉逐张对照范围为这固定20张；几何检查针对SAM输出，不等同于与人工像素真值的误差。

## 原始规模

| 子目录 | 图片 |
|---|---:|
| D435_20261030_Cola_10 | 33 |
| D435_20261030_Cola_Sprite_6 | 84 |
| D435_20261030_LaysClassic_4 | 70 |
| D435_20261030_Lays_7 | 37 |
| D435_20261030_Oren_5 | 40 |
| D435_20261030_Oren_9 | 50 |
| D435_20261030_Oreo_8 | 32 |
| D435_20261030_leshi_1 | 53 |
| D435_20261030_oreo_2 | 59 |
| D435_20261030_wuyi_3 | 34 |
| 合计 | 492 |


## 本次全量结果

已完成492张、10个子目录，共3319个实例（pose 1791个、OBB 1528个），7164个关键点。全量导出/几何/原图副本检查错误0；固定20张的可见实例清单仍全部匹配，原始文件哈希全部保持一致。

全量本次耗时1153.80秒（19.23分钟），复用已通过检查的20张缓存。阶段耗时：Locate 520.57秒、SAM 159.08秒、类别复核 446.48秒、导出 27.67秒。

| 子目录 | 图片 | Pose实例 | OBB实例 | 关键点 |
|---|---:|---:|---:|---:|
| D435_20261030_Cola_10 | 33 | 5 | 273 | 20 |
| D435_20261030_Cola_Sprite_6 | 84 | 12 | 499 | 48 |
| D435_20261030_LaysClassic_4 | 70 | 395 | 118 | 1580 |
| D435_20261030_Lays_7 | 37 | 243 | 2 | 972 |
| D435_20261030_Oren_5 | 40 | 62 | 192 | 248 |
| D435_20261030_Oren_9 | 50 | 355 | 224 | 1420 |
| D435_20261030_Oreo_8 | 32 | 148 | 65 | 592 |
| D435_20261030_leshi_1 | 53 | 308 | 6 | 1232 |
| D435_20261030_oreo_2 | 59 | 241 | 61 | 964 |
| D435_20261030_wuyi_3 | 34 | 22 | 88 | 88 |

| SKU | 实例 |
|---|---:|
| 乐事薯片黄色 | 586 |
| 雪碧 | 461 |
| 北冰洋 | 524 |
| 乐事薯片蓝色 | 328 |
| 乐事薯片绿色 | 298 |
| 可乐 | 266 |
| 武夷山水 | 277 |
| 奥利奥 | 579 |

完整汇总见输出根目录 `full_report.json`，全量校验见 `validation.json`。视觉对照范围保持为固定20张；全量统计不表示已对其余图片逐张建立人工真值。
