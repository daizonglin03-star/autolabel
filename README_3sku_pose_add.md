# 乐事 / 呀土豆 / 奥利奥：异常姿态图片四点标注

入口：`auto_annotate_3sku_pose_add_locateanything3b_sam.py`

配置：`configs/sku/retail_3sku_pose_add_locateanything3b_sam.yaml`

## 全量执行

```bash
bash /home/yhn/Documents/dzl/autolabel/run_3sku_pose_add.sh
```

默认读取 `/home/yhn/Downloads/3sku_pose_add/1`，输出到
`/home/yhn/Downloads/3sku_pose_add/1_3sku_pose_auto`。不会在原图目录写标注。
已存在的 JSON 默认跳过；`--force` 可重新导出。

```bash
# 自定义目录
bash /home/yhn/Documents/dzl/autolabel/run_3sku_pose_add.sh \
  --input-dir /path/to/images \
  --output-dir /path/to/output
```

启动脚本使用本机的 `locateanything` Python 环境，不需要先激活 conda。
默认 32 个 CPU 线程、Locate batch=8、CUDA BF16、SDPA、原生 pipeline scheduler
以及 TF32；可用 `PIPELINE_THREADS` / `PIPELINE_BATCH_SIZE` 调整。
不启动多个竞争同一块显卡的模型进程。

## 输出

- `dataset/`：原图副本和可直接由 X-AnyLabeling 打开的 JSON。
- `preview/`：轮廓四点连线、TL/BL/TR/BR 标签和淡色分割叠加。
- `masks/`：实例 ID 掩码。
- `locate_debug/`：检测候选框。
- `audit/`：每图接受和拒绝的候选、SAM 分数及补分割次数。
- `summary.json`：实例数、关键点数、耗时、需要复核的图片。
- `cache/`：带配置、模型参数和原图大小/修改时间校验的检测缓存。

类别为 `lays_classic`、`ya_tudou_red_bag`、`oreo_box`。
每实例有一个 OBB 和四个同组 point，顺序沿用项目的
`top-left`、`bottom-left`、`top-right`、`bottom-right`。

## 实现

复用项目的 LocateAnything-3B 适配器、SKU 配置校验、外观过滤、SAM3 mask
选择和 X-AnyLabeling 导出。先对全图批量做三类检测，再批量补检缺失类别；
颜色连通域只提供待检查区域，仍由 LocateAnything 判类。切片仅用于仍未找到的类别。
不会按固定数量生成实例，也不设置每类最多一个目标。

SAM 对裁剪边界截断或低置信度的结果扩大上下文重试。最终分数低于 0.45 的
候选不导出；不会把检测矩形直接当成精确分割。袋装/盒装的四点从 SAM
实际外轮廓选取，最大化四边形覆盖并避免角点重合，适应侧立、斜面和折叠轮廓。
可见部分决定轮廓，不补画被遮挡的隐藏角。

## 已完成的 10 张测试

从原目录 66 张图中，以随机种子 `20261023` 选了固定 10 张。
所有调参轮次只使用这 10 张，没有运行其余 56 张。

最终结果在 `data/3sku_pose_add_review10/final/`：

- 逐张视觉复核：每图三个可见实例，合计 30 个实例、120 个关键点。
- 没有发现漏标、显示器/水瓶误标或重复实例。
- JSON 结构、四点顺序、四点不同、坐标范围、凸四边形和 mask 边界检查通过。
- 最终一轮模型加载、推理及导出计时 22.31 秒，平均 2.23 秒/图。
- `contact.jpg` 为总览，`validation.json` 为验证记录，`sample_manifest.json` 为样本清单。

这些结果来自上述 10 张抽样，全量的未抽样图片尚未验证。

复现同一组样本：

```bash
bash /home/yhn/Documents/dzl/autolabel/run_3sku_pose_add.sh \
  --sample-size 10 --seed 20261023 \
  --output-dir /home/yhn/Documents/dzl/autolabel/data/3sku_pose_add_review10/reproduce
```

结构校验：

```bash
/home/yhn/miniforge3/envs/locateanything/bin/python \
  /home/yhn/Documents/dzl/autolabel/tools/validate_pose_dataset.py \
  /home/yhn/Downloads/3sku_pose_add/1_3sku_pose_auto/dataset
```
