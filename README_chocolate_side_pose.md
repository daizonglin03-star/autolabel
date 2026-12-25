# 巧克力 Nabati 指定窄侧面四点 Pose

输入：`/home/yhn/Desktop/data_sku/image/chocolate`，314 张。
只标用户参考图所示的整块巧克力威化窄侧面，每盒一个实例。
四点使用真实透视，顺序沿用项目 **TL、BL、TR、BR**。
类别为 `chocolate`。

## 运行

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_chocolate_side_pose.sh
```

输出：`/home/yhn/Desktop/data_sku/chocolate_side_pose_auto`。
原图只读，输出包含图片副本。
可从其他工作目录调用启动脚本，无需手动激活 conda。
支持已有入口的 `--input-dir`、`--output-dir`、`--sample-size`、`--seed`、
`--threads`、`--batch-size`、模型路径、`--no-preview` 等参数。
相同输出目录复用匹配的模型证据缓存，重新计算几何并导出。
图片清单不同需使用不同输出目录。

固定随机 30 张复现：

```bash
bash run_chocolate_side_pose.sh --sample-size 30 --seed 20261202 \
  --output-dir data/chocolate_review30/final
/home/yhn/miniforge3/envs/locateanything/bin/python tools/review_chocolate_side.py \
  data/chocolate_review30/final \
  --expected-counts data/chocolate_review30/expected_counts.json
```

## 实现与输出

- `auto_annotate_chocolate_side_locateanything3b_sam.py`：模型、实例核验、导出入口。
- `configs/sku/chocolate/side_pose.yaml`：SKU、模型、几何阈值和性能配置。
- `video_obb_pipeline/chocolate_side.py`：指定面纹理识别、单应性、ECC 与直线边缘精修。
- `assets/chocolate/`：7 个指定窄面参考，含源图与 SHA256。
- `tools/review_chocolate_side.py`：导出一致性、四角几何和模型支持检查及放大图。

沿用项目已有 LocateAnything-3B 原生 CUDA 批处理和 SAM3 图像适配器。
红色标志只提出搜索区域；SIFT 多实例单应性匹配识别指定窄面，
多参考共识、透视配准和图像直线边缘决定四角。
每个输出面要求 LocateAnything 身份支持及至少 90% 的 SAM 区域覆盖。
有 Locate 或高置信 SAM 支持、但尚未匹配到窄面的区域会触发局部 SIFT 补搜，
使暗光、远景和红色分量断裂的盒子也能完成识别。
SAM 屏幕排除掩码过滤显示器里的商品画面；边界补全处理同一图像边界上
有上下屏幕证据的缺口。屏幕外包络另外过滤超过 85% 落在屏幕内的候选窄面、
超过 78% 落在屏幕内的额外检测框。
未通过模型支持或检测到可能漏标时写入待复核清单。

参考来自固定 30 张中的 6 张，处理源图时排除该源图提供的所有参考。
运行时不读取预期数量或逐图角点表。
`data/chocolate_review30/calibrate_references.py` 只用于重建参考资产。

输出结构：

- `dataset/`：X-AnyLabeling JSON 与图片；每实例一个辅助 rotation 框和四个独立 point。
- `yolo_pose/`：YOLO Pose 图片、标签、`data.yaml`、`all.txt`、`accepted.txt`、`needs_review.txt`。
- `preview/`：叠加预览；`audit/`：各实例的参考、四角、分数与模型支持。
- `masks/`：指定窄面 ID mask；`sam_masks/`：实际 SAM 支持区域。
- `cache/`：模型证据；`summary.json`：耗时、数量、显存和待复核图片。

`data.yaml` 的 train/val 默认都指向 accepted.txt，方便检查导出。
正式训练前应按采集序列划分训练与验证集。

## 验证和性能

只在固定随机 30 张上开发调试，种子 `20261202`。
30/30 张数量及导出检查通过，79 个指定窄面、316 个点，自动待复核项 0。
已查看全部 79 个面的七张角点放大汇总图，未见明显正面误标、跨盒或顶面扩张。
记录位于 `data/chocolate_review30/final/validation.json`、`visual_review.json`，
预览位于其 `review/` 目录。
这 30 张参与参考标定与调参，属于回归检查；未测量独立角点真值误差。

首轮无缓存推理及导出 64.62 秒，包含几何 10.77 秒、模型 52.99 秒，
Torch 峰值已分配 15.05 GiB、预留 15.72 GiB，OOM 重试 0。
32 线程额度，CPU 几何最多 16 路，Torch 16 线程，Locate batch=6；
模型分阶段加载，BF16/SDPA/TF32，SAM 分辨率 1008，Torch 显存分配器上限 25 GiB。
可用 `PIPELINE_BATCH_SIZE`、`PIPELINE_THREADS`、`PIPELINE_LOCATE_TOKENS` 和
`PIPELINE_PYTHON` 覆盖默认值。

全量已完成：314/314 张，829 个指定窄面、3316 个点，自动待复核项 0，
全量 JSON/YOLO 四点坐标、点序及数量检查错误 0。
314 份图片副本与原图逐一 SHA256 一致。
首轮全量 451.76 秒，Torch 峰值已分配 17.52 GiB、预留 18.00 GiB，OOM 0；
最终缓存复用整理 128.90 秒。开发调试仅使用上述固定 30 张；
全量阶段处理了自动异常队列，未另外抽取测试集。
输出目录的 `completion.json`、`summary.json` 和 `validation.json` 保存最终记录。
