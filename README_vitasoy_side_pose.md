# 维他奶盒装：条码窄侧面四点 Pose

默认输入 `/home/yhn/Desktop/data_sku/image/vitasoy`，共 369 张图片。
按用户确认，每盒仅标蓝色小字、底部带条码的窄侧面。
四个点保留透视，导出顺序为 **TL、BL、TR、BR**。

## 全量运行

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_vitasoy_side_pose.sh
```

默认输出 `/home/yhn/Desktop/data_sku/vitasoy_side_pose_auto`，原图不被修改。
本次仅测试固定随机抽取的 30 张，尚未运行全量 369 张。

需要自定义输出位置时：

```bash
bash run_vitasoy_side_pose.sh \
  --output-dir /home/yhn/Desktop/data_sku/vitasoy_side_pose_auto
```

同一命令再次执行会复用配置、模型和原图校验一致的推理缓存，重新计算侧面几何并导出。
输出目录绑定其图片清单；全量和抽样请使用不同输出目录。

## 脚本和配置

- `auto_annotate_vitasoy_side_locateanything3b_sam.py`：入口。
- `configs/sku/vitasoy/side_pose.yaml`：SKU、SAM、侧面和显存配置。
- `video_obb_pipeline/vitasoy_side.py`：透视侧面匹配。
- `assets/vitasoy/`：侧面参考和标定来源。
- `tools/review_vitasoy_side.py`：导出校验、整图和逐盒角点预览。

沿用项目的 LocateAnything-3B 本地原生批处理、SAM3 图像分割和 X-AnyLabeling 导出接口。
参考侧面的 SIFT 特征和多参考单应性匹配确定四角，附近直线边缘微调边界；
每个输出侧面须有 LocateAnything 检测支持，且至少 90% 的侧面区域由实际 SAM mask 支持。
SAM 的整盒轮廓与输出侧面多边形分别保存。模型框或普通最小外接矩形不会替代透视四点。

针对背景奥利奥和误检，使用包装色调、SAM 背景包装候选及已匹配整盒的短片段检查。
这些规则只过滤检测候选；四角仍来自当前图片中观察到的条码侧面。

参考仅来自本次 30 张开发样本；处理某张参考来源图片时排除该图片提供的全部参考，
以图片 SHA256 判定，重命名不会绕过排除。推理不读取逐图角点或预期数量表。
这 30 张同时用于标定和回归检查，不能当作独立泛化精度评估。

## 测试复现

固定抽样种子为 `20261109`，图片清单在 `data/vitasoy_review30/sample_manifest.json`。
30 张包含单盒、2/3/4 盒组合、并排和分散摆放、俯视、斜视及模糊图像。
目视数量为 **78 盒**；最终结果应为 **78 个侧面、312 个点**。

最终无推理缓存验证：30/30 张数量与导出检查通过，78 个侧面逐盒目视复核通过，
待复核图片为 0。脚本内计时 **72.91 秒**，含 Python 启动的墙钟计时 **74.62 秒**；
Torch 分配峰值 10.64 GiB、缓存峰值 10.92 GiB，
`nvidia-smi` 实测标注进程峰值 **11812 MiB / 11.535 GiB**，无 OOM。
按该组平均速度估计全量约 **15 分钟**，实际取决于场景和同时运行的 GPU 任务。

```bash
bash run_vitasoy_side_pose.sh \
  --sample-size 30 --seed 20261109 \
  --output-dir data/vitasoy_review30/cold_validation

/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_vitasoy_side.py data/vitasoy_review30/cold_validation \
  --expected-counts data/vitasoy_review30/expected_counts.json
```

`cold_validation/validation.json` 为数量、分组、透视几何和 JSON/YOLO 坐标一致性检查；
`cold_validation/review/contact_*.jpg` 为 30 张整图，
`cold_validation/review/corners_*.jpg` 为 78 个侧面的放大角点图。
目视复核记录另存为 `visual_review.json`。
这些检查与目视复核不构成逐像素角点真值测量，也不保证未测试图片全部无误。

## 输出和性能

- `dataset/`：图片副本与 X-AnyLabeling JSON，类别 `vitasoy`，每盒一个辅助旋转框和四个点。
- `yolo_pose/`：图片、YOLO Pose 标签、`data.yaml`。
- `preview/`：整图叠加结果。
- `masks/`：四点所围侧面区域；`sam_masks/`：对应的实际 SAM 证据。
- `audit/`：参考、匹配分数、模型支持及待复核原因。
- `yolo_pose/needs_review.txt`：缺少可靠侧面或模型支持的图片。
- `summary.json`：耗时、峰值显存、缓存命中和数量。

默认 Locate batch=2，几何计算最多 12 个 CPU 任务并行，Torch 16 线程，SAM 分辨率 1008。
两个模型分阶段加载。Torch 显存分配器预算 11.5 GiB，原生 Locate 支持 OOM 自动减半重试；
CUDA 上下文和驱动显存不属于 Torch 分配器，因此实际进程显存另用 `nvidia-smi` 测量。
最终无推理缓存测试的结果见 `cold_validation/summary.json` 和 `gpu_process_memory.json`。

`accepted.txt` 表示自动条件通过；`data.yaml` 默认 train/val 均指向它，仅方便检查导出。
用于训练前，应按采集序列划分训练集和验证集。
