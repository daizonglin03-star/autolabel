# 奥利奥单 SKU：侧面、端面及斜放图片四点标注

脚本：`auto_annotate_oreo_pose_add_locateanything3b_sam.py`

配置：`configs/sku/retail_oreo_pose_add_locateanything3b_sam.yaml`

## 全量执行

```bash
bash /home/yhn/Documents/dzl/autolabel/run_oreo_pose_add.sh
```

默认输入：`/home/yhn/Downloads/3sku_pose_add/2`

默认输出：`/home/yhn/Downloads/3sku_pose_add/2_oreo_pose_auto`

启动脚本直接使用本机的 `locateanything` Python 环境，不需要提前激活 conda。
默认 32 线程、Locate batch=8、CUDA BF16、SDPA 和原生 pipeline scheduler，
启用 TF32。可用 `PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE` 和
`PIPELINE_PYTHON` 环境变量覆盖。

自定义目录：

```bash
bash /home/yhn/Documents/dzl/autolabel/run_oreo_pose_add.sh \
  --input-dir /path/to/images \
  --output-dir /path/to/output
```

已生成 JSON 的图片默认跳过。重新导出可增加 `--force`；检测缓存会校验配置、
模型参数和图片大小/修改时间。原始图片目录不写标注。

## 标注内容

只导出 `oreo_box` 一个 SKU。每个实例有一个 OBB 和四个共享 `group_id` 的
point，名称与顺序沿用项目规范：`top-left`、`bottom-left`、`top-right`、
`bottom-right`。不会固定每图一个实例，也不设置检测实例数量上限。

- `dataset/`：原图副本与 X-AnyLabeling JSON。
- `preview/`：可见轮廓四点连线及分割叠加。
- `masks/`：实例 ID mask。
- `locate_debug/`：检测候选框。
- `audit/`：每图候选接受/拒绝原因、SAM 分数、重试次数和关键点。
- `summary.json`：数量、耗时以及需要复核的图片。

## 流程

复用项目现有的三 SKU pose-add 实现、LocateAnything-3B 适配器、SAM3 mask
选择、轮廓几何、外观检查和 X-AnyLabeling 导出。单 SKU 入口对类别进行强校验，
不会输出乐事、呀土豆或其他类别。

全图批量检测后，对缺失类别做补检；颜色连通域只提供待识别区域，仍需经过
LocateAnything 判类。仍未找到时才做重叠切片。SAM3 结合 `box` 文本与几何框
分割，改善暗蓝色端面；截断或低分结果扩大上下文重试，不用检测矩形代替分割。

四个点从 SAM 的实际外轮廓选择，反映可见部分；不补画隐藏角。使用项目已有的
商品局部方向为斜放盒子排序，避免图像坐标和差排序导致角点名称反转。
检测框面积阈值为图像的 0.003，用于过滤本组数据中的极小背景碎片。

## 已完成的测试

原目录共 71 张。随机种子 `20261023` 固定抽取 10 张，所有调参轮次只使用
这同一组 10 张，其余 61 张尚未运行。

最终测试输出：`data/oreo_pose_add_review10/final/`

- 逐张视觉复核：10 个可见奥利奥实例，导出 40 个 pose 关键点，未发现漏标或误标。
- JSON 结构、类别、分组、四点顺序、点坐标范围、四点不重合、轮廓位置及局部方向检查通过。
- 40 个点均位于对应 mask 的外轮廓像素上。
- 脚本统计最终一轮 17.87 秒，平均 1.79 秒/图。
- `contact.jpg`：预览总图；`validation.json`：验证记录；`sample_manifest.json`：样本清单。

这些验证结论仅针对上述 10 张抽样图片。

复现同一抽样：

```bash
bash /home/yhn/Documents/dzl/autolabel/run_oreo_pose_add.sh \
  --sample-size 10 --seed 20261023 \
  --output-dir /home/yhn/Documents/dzl/autolabel/data/oreo_pose_add_review10/reproduce
```

全量运行后校验 JSON：

```bash
/home/yhn/miniforge3/envs/locateanything/bin/python \
  /home/yhn/Documents/dzl/autolabel/tools/validate_pose_dataset.py \
  /home/yhn/Downloads/3sku_pose_add/2_oreo_pose_auto/dataset
```
