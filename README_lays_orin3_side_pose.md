# 绿色乐事 lays_orin3：侧面四点 Pose

入口：`run_lays_orin3_side_pose.sh`；配置：`configs/sku/lays_orin3/side_pose.yaml`。
输入默认为 `/home/yhn/Desktop/data_sku/image/lays_orin3`，当前 374 张。
输出默认为 `/home/yhn/Desktop/data_sku/lays_orin3_side_pose_auto`。

全量运行（开发验证没有运行全量）：

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_lays_orin3_side_pose.sh
```

原图目录不写入标注。重复运行会复用匹配的 LocateAnything / SAM 实例缓存，重新计算
侧面几何、JSON、YOLO 标签和预览。更改图片、模型分割配置或 SKU 配置后，失效缓存会重算。

沿用蓝色乐事修正后的有限侧面折线逻辑：LocateAnything-3B 识别并验证袋体，SAM3
提供实例轮廓；绿色袋体筛选后，用整袋 SIFT 配准及双向稠密光流迁移侧面四角。
商标位置约束参考朝向。四角终止于窄侧面的有限折线端点，SAM 只允许向内部裁切，
不会沿长边向袋顶、底部热封边或相邻宽面扩张。

类别为 `lays_green`。每袋输出一个可见窄侧面，实际透视角点按项目原有的
**TL、BL、TR、BR** 顺序导出。同组 rotation 是辅助框，四个 point 是 Pose 标签。
仅保留窄侧面，不标宽正面、背面及上下封口。

默认 Locate batch 2，SAM 分辨率 1008；两个模型顺序加载，PyTorch 分配器上限
**11.5 GiB**。Torch 16 线程，CPU 几何最多 24 并行，启动参数为 32 线程。
Locate 批量发生 OOM 时自动缩小批量。可用 `PIPELINE_PYTHON`、
`PIPELINE_THREADS`、`PIPELINE_BATCH_SIZE` 覆盖默认值。

固定随机验证样本：种子 **20261110**，30 张、目视 **117 袋**，共 **468 个角点**。
所有调参与验证均只使用这一批 30 张，没有额外抽取其他图片推理。
清单和目视计数分别为 `data/lays_orin3_review30/sample_manifest.json`、
`data/lays_orin3_review30/expected_counts.json`。

侧面标定资产为 `assets/lays_orin3/side_folds_v2.json`，共 73 个参考，来自这批样本中的
20 张。`assets/lays_orin3/provenance.json` 记录原图 SHA256、归一化矩阵和标定点。
生成器在 `data/lays_orin3_review30/calibrate_references.py`。
预测每张图时排除该图来源的全部参考，运行脚本不按文件名或预期数量直接生成坐标。
这批图片参与了标定与优化，属于回归检查，不是独立泛化精度测试。

`data/lays_orin3_review30/final/` 保存缓存重算结果和逐袋放大汇总。
已逐袋检查全部 117 个侧面，未发现明显宽面误标或封口扩张；数量、结构、点序、
LocateAnything/SAM 证据及有限边界检查通过，自动待复核项为 0。
有限侧面的 3 项已有回归测试通过；新入口、几何和复核脚本的编译与 shell 语法检查通过。
反光、褶皱和遮挡可能使实际折线不清晰，自动结构检查不能证明逐像素角点精度。

最终无缓存复跑在 `data/lays_orin3_review30/cold_validation/`：30 张全部重新执行模型，
标注坐标与已逐袋检查的 `final/` 完全一致，最大坐标差为 0 像素。程序记录总耗时
**95.83 秒**，模型阶段 72.76 秒、几何与导出 23.07 秒；峰值已分配显存 **10.64 GiB**，
峰值预留显存 **10.97 GiB**，OOM 重试 0 次、有效批量 2。耗时不包含启动前的 Python
模块导入，显存为本进程的 PyTorch 分配器统计。30 张的速度仅供估算，全量随袋数变化。

复现同一批 30 张（首次使用新输出目录为无缓存推理，重复运行会复用缓存）：

```bash
cd /home/yhn/Documents/dzl/autolabel
bash run_lays_orin3_side_pose.sh \
  --sample-size 30 --seed 20261110 \
  --output-dir data/lays_orin3_review30/cold_validation
/home/yhn/miniforge3/envs/locateanything/bin/python \
  tools/review_lays_orin3_side.py data/lays_orin3_review30/cold_validation \
  --expected-counts data/lays_orin3_review30/expected_counts.json
/home/yhn/miniforge3/envs/locateanything/bin/python -m unittest tests.test_lays_blue_side
```

输出 `dataset/` 包含图片副本和 X-AnyLabeling JSON；`yolo_pose/` 包含 YOLO Pose
图片、标签和 `data.yaml`。`preview/` 为逐图预览，`audit/` 保存模型分数、配准参考、
初始侧面四角与裁切依据；`sam_masks/` 是物理袋体实例，`masks/` 是侧面区域。
`summary.json` 记录耗时、显存、缓存命中和待复核图片；复核工具生成 `validation.json`
及 `review/` 整图和角点汇总。

`accepted.txt` 表示通过自动检查的图片；证据不足的图片进入 `needs_review.txt`。
YOLO `data.yaml` 默认 train / val 都指向 `accepted.txt`，用于检查导出；训练前应按采集
序列划分训练与验证集。
